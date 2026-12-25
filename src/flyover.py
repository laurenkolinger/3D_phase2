"""
Module: src/flyover.py
Purpose: Render one survey's looping 3D flyover video of its delivered
    textured model: a 1920 by 1080 H.264 MP4 of about 80 seconds (Lauren's
    ruling, T20261104-171356) that dives onto the transect at a diver's
    oblique angle, glides along it close and low with a few immersive
    passes, rises into a slow top-down pass favouring the top of the
    frame, and eases back to the start pose so the file loops, with a
    label composited onto every frame (site, transect, survey date, the
    TCRMP period in words) and a scale bar in centimetres while the
    camera is top-down. This is step2_export.py's step_flyover, called as a
    subprocess the same way that file already calls
    tools/texture_tone_apply.py under colour_correction.interpreter (see
    that file's module docstring): Metashape's own Python 3.9 never
    imports this file, so it carries no Python-3.9 constraint.
Inputs: --model (the delivered textured OBJ Voyager 2 exported), --out
    (the MP4 path to write), --readable-id, --result-json (where this
    script's own outcome is recorded), --blender (the Blender executable
    that renders the 3D frames), and optionally --dem and --ortho (the
    DEM and the orthomosaic, read only when --model cannot be read: ADR
    0006's camera path reused on a heightfield grid draped with the
    orthomosaic, so a survey the model export failed on still gets a
    flyover and camera motion, never only a still frame), --site-table,
    --manifest, --ffmpeg and --timeout-s.
Outputs: the MP4 at --out, written only on success; --result-json always,
    either {"path", "frames", "fps", "width_px", "height_px", "seconds",
    "source"} or {"error": "..."}. Exit code 0 on success, 1 otherwise;
    the caller in step2_export.py never raises on either outcome (a
    flyover failure is logged as a note, never a ChunkFailed).
Environment: needs rasterio, numpy and Pillow (only for the DEM/ortho
    fallback and the label), which Metashape's own Python and the
    default test interpreter (vicarius_ui_os/.venv) do not carry; see
    flyover.interpreter's default, the vicarius-tagfab conda environment.
    The 3D render itself happens in a separate Blender subprocess
    (--blender, src/blender_flyover_render.py), Blender's own bundled
    Python, never this interpreter: this file never imports bpy. The
    pure-Python helpers below (readable id parsing, label wording, the
    scale bar's nice-number choice) import nothing beyond the standard
    library, so importing this module, and testing those helpers, works
    under any interpreter; only the DEM/ortho fallback and the PIL-based
    label drawing import rasterio, numpy or Pillow, and they do it
    lazily, on first use (see _numpy, _pil), so a bare interpreter can
    still load this file and run its unit tests.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Optional

import flyover3d_fallback
import flyover3d_path

# -- the output video -------------------------------------------------------------------------

OUTPUT_WIDTH_PX = 1920
OUTPUT_HEIGHT_PX = 1080

# -- the label: composited straight onto each frame, no background band or box (Lauren, --------
# T20261104-171356: "the site, transect and season text, plus the scale bar, go straight onto the
# picture with a soft dark shadow. No band and no box. Text goes bottom-left and the scale bar
# bottom-right as now"). Every size below is a fraction of the canvas's own width, not a fixed
# pixel count, so the same relative design reads the same at any resolution ("sized to read at
# 960 px wide and still look clean at 480 px"): each fraction reproduces this package's own
# previously-tuned pixel size exactly at a 960 px wide canvas, so round 9's own preview changes
# only its background, never its size.

LABEL_TEXT_RGB = (242, 242, 242)
LABEL_SHADOW_RGB = (0, 0, 0)
LABEL_SHADOW_ALPHA = 150  # out of 255: dark enough to read over bright coral, soft enough (with
                         # the blur below) not to read as a hard-edged box
LABEL_FONT_WIDTH_FRACTION = 28.0 / 960.0
LABEL_MARGIN_WIDTH_FRACTION = 28.0 / 960.0
LABEL_SHADOW_OFFSET_WIDTH_FRACTION = 2.0 / 960.0
LABEL_SHADOW_BLUR_WIDTH_FRACTION = 3.0 / 960.0
LABEL_MIN_FONT_PX = 12  # a floor so an unusually small render never asks for illegible text
# A second, lower floor for one narrower case: _fitted_text_font_px shrinks the text below
# LABEL_MIN_FONT_PX, down to this, rather than let it collide with the scale bar's own box (the
# coordinator's report, T20261104-171356: at frame 60, "2023 Annual" ran into the 50 cm bar's own
# left end). 6 px sits comfortably below the 9 px the longest label the registry can produce (the
# longest site full name plus "Post bleaching") actually needs at 480 px wide, confirmed by direct
# measurement in tests/test_flyover_render.py, leaving room for a future, longer site name.
LABEL_AUTOFIT_MIN_FONT_PX = 6
LABEL_SEPARATOR = "  |  "
FONT_BOLD_PATH = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")

SCALE_BAR_NICE_CM = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000)
# The bar's own pixel length is capped at this fraction of the frame's own width (the coordinator's
# own fix for the frame-60 collision above), replacing an earlier fixed 150 px target that had no
# relationship to the frame's own size, or to how much room the label's own text needed.
SCALE_BAR_MAX_WIDTH_FRACTION = 0.18
SCALE_BAR_MIN_VISIBLE_PX = 4.0
SCALE_BAR_THICKNESS_WIDTH_FRACTION = 3.0 / 960.0
SCALE_BAR_TICK_WIDTH_FRACTION = 9.0 / 960.0
SCALE_BAR_MIN_THICKNESS_PX = 1  # a floor so an unusually small render never draws a vanishing line
CM_PER_M = 100.0

# -- identifying a survey -----------------------------------------------------------------------

# The registry's own readable id shape (3D_phase2's CONTEXT.md and tools/texture_tone_trial.py's
# READABLE_ID carry the identical pattern): <site code>_T<transect>_<year><season token>.
READABLE_ID = re.compile(r"^(?P<site>[A-Za-z0-9]+)_T(?P<transect>\d+)_(?P<year>\d{4})(?P<season>ann|_pbl)\Z")
SEASON_WORDS = {"ann": "Annual", "_pbl": "Post bleaching"}
# The platform's site code table, under VICARIUS_ROOT (tools/texture_tone_trial.py names the same parts).
SITE_TABLE_REL = ("modules", "reef_point_seg", "github_repo", "supporting_data", "site_codes.csv")


def default_site_table() -> Path:
    """The platform's site code table, <VICARIUS_ROOT>/modules/reef_point_seg/github_repo/supporting_data/site_codes.csv.

    locations is imported here, not at the top: importing this module stays standard library only.
    """
    import locations
    return locations.vicarius_root().joinpath(*SITE_TABLE_REL)

# -- the Blender render subprocess ---------------------------------------------------------------

BLENDER_DEFAULT = "/snap/bin/blender"
BLENDER_RENDER_SCRIPT = str(Path(__file__).resolve().parent / "blender_flyover_render.py")
# The outer timeout (--timeout-s, this script's own budget) is shared between two phases run one
# after the other: Blender's render and ffmpeg's encode. Each phase's own inner timeout is however
# much of the shared deadline is left when that phase starts, floored here so neither phase is
# ever handed an unusably small budget on an already-late start.
MIN_PHASE_TIMEOUT_S = 15.0
# Blender never touches a GPU (platform rule): CUDA_VISIBLE_DEVICES is cleared on its own
# environment, and scene.cycles.device is always "CPU" (blender_flyover_render.py).
BLENDER_SUBPROCESS_ENV_OVERRIDES = {"CUDA_VISIBLE_DEVICES": ""}
# Every Blender render shares this box with whatever else is running there (a Voyager 2 batch, a
# student's own manual-edit Metashape window): niced down and capped to half the machine's own
# CPU cores by default, so a flyover render never competes for the whole box (Lauren,
# T20261104-171356, round 7: "flyover.py starts Blender at nice 19 with --threads set to half the
# machine's cores... unless a setting says otherwise"). Both are still real parameters
# (render_video's own `nice`/`threads`), so a caller that genuinely needs the whole box, or a
# different niceness, overrides either one explicitly; this is only the default when neither is given.
BLENDER_NICE_DEFAULT = 19
NICE_BIN_DEFAULT = "/usr/bin/nice"


def _default_blender_threads() -> int:
    """Half this machine's own CPU core count, at least 1: the thread cap a Blender render uses
    unless a caller passes an explicit `threads` value of its own."""
    cores = os.cpu_count() or 2
    return max(1, cores // 2)

# -- ffmpeg --------------------------------------------------------------------------------------

FFMPEG_DEFAULT = "/usr/bin/ffmpeg"
FFMPEG_PRESET = "medium"
FFMPEG_CRF = 20
FFMPEG_TIMEOUT_S = 600.0  # this script's own default; flyover.timeout_s in voyager2_defaults.yaml is the caller's
FFMPEG_LOG_TAIL_BYTES = 4000
PARTIAL_SUFFIX = ".rendering"


class FlyoverError(RuntimeError):
    """A flyover video that cannot be rendered; the message says why."""


@dataclass(frozen=True)
class SurveyId:
    """One readable id's parsed parts.

    Attributes:
        site_code: the site code in upper case, for example "MRS".
        transect: the transect number, for example 1.
        year: the survey year, for example 2024.
        season_token: "ann" or "_pbl", the registry's own season token.
    """

    site_code: str
    transect: int
    year: int
    season_token: str


# -- readable id and label wording: pure standard library, always importable --------------------

def parse_readable_id(readable_id: str) -> Optional[SurveyId]:
    """`readable_id` split into its site, transect, year and season, or None when it is not one.

    Example:
        >>> parse_readable_id("MRS_T1_2024_pbl")
        SurveyId(site_code='MRS', transect=1, year=2024, season_token='_pbl')
        >>> parse_readable_id("not-a-readable-id") is None
        True
    """
    found = READABLE_ID.match(readable_id)
    if not found:
        return None
    return SurveyId(site_code=found.group("site").upper(), transect=int(found.group("transect")),
                    year=int(found.group("year")), season_token=found.group("season"))


def season_token(parsed: SurveyId) -> str:
    """The exact token SKETCHFAB_EXCLUDED_SEASONS lists for a survey: its year immediately
    followed by its season token, for example "2023ann" or "2024_pbl". The year is part of the
    token because Lauren's own exclusion ruling is made year by year, never by season alone.

    Example:
        >>> season_token(SurveyId("MRS", 1, 2024, "_pbl"))
        '2024_pbl'
    """
    return f"{parsed.year}{parsed.season_token}"


#  Lauren's own ruling, hardcoded rather than a setting (review, T20261107: "hardcode hide the
# 23 ann and 24 pbl, but keep everything else"): these two survey seasons never reach Sketchfab
# through the automatic per-survey step, no matter what a params file says; every other season
# does, 2025 annual and later included. Each token is a survey year immediately followed by its
# season (ann or _pbl), so the exclusion is decided year by year, never blanket across every
# year's annual or post-bleaching survey. tools/sketchfab_publish.py's own --force still
# overrides this for a deliberate one-off; nothing overrides it for the automatic step.
SKETCHFAB_EXCLUDED_SEASONS = ("2023ann", "2024_pbl")


def skip_reason(readable_id: str) -> Optional[str]:
    """None when readable_id's season is not one of SKETCHFAB_EXCLUDED_SEASONS; otherwise the
    plain reason a caller can fold into its own note or refusal, naming the excluded token.
    Shared by step2_export.py's step_sketchfab (a note, never a failure) and
    tools/sketchfab_publish.py's process_survey (a refusal unless --force), so the wording stays
    identical between the automatic and the retroactive path.

    Example:
        >>> skip_reason("MRS_T1_2023ann")
        'its season, 2023ann, is excluded from Sketchfab'
        >>> skip_reason("MRS_T1_2025ann") is None
        True
    """
    parsed = parse_readable_id(readable_id)
    if parsed is None:
        return None
    token = season_token(parsed)
    if token not in SKETCHFAB_EXCLUDED_SEASONS:
        return None
    return f"its season, {token}, is excluded from Sketchfab"


def period_words(parsed: SurveyId) -> str:
    """The survey's TCRMP period in words.

    Example:
        >>> period_words(SurveyId("MRS", 1, 2024, "ann"))
        '2024 Annual'
        >>> period_words(SurveyId("MRS", 1, 2025, "_pbl"))
        '2025 Post bleaching'
    """
    return f"{parsed.year} {SEASON_WORDS[parsed.season_token]}"


def read_site_names(path: Path) -> dict:
    """{site code: full name} from the platform's site code table, or {} when it cannot be read.

    A missing or unreadable table is never fatal: every caller falls back
    to showing the bare site code.
    """
    try:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
    except (OSError, csv.Error, UnicodeDecodeError):
        return {}
    names = {}
    for row in rows:
        code = (row.get("site_code") or "").strip().upper()
        name = (row.get("site") or "").strip()
        if code and name:
            names[code] = name
    return names


def site_label(site_code: str, site_names: dict) -> str:
    """"Meri Shoal (MRS)", or "Site MRS" when `site_names` has no entry for the code.

    Example:
        >>> site_label("MRS", {"MRS": "Meri Shoal"})
        'Meri Shoal (MRS)'
        >>> site_label("ZZZ", {})
        'Site ZZZ'
    """
    name = site_names.get(site_code)
    return f"{name} ({site_code})" if name else f"Site {site_code}"


def read_survey_date(manifest_path: Path, readable_id: str) -> Optional[date]:
    """The survey date from an existing VIGIL manifest's matching timepoint, or None.

    Best effort, never fatal: a run's own manifest is not written until
    every chunk of the run has finished (tally.py builds it only after
    step2_export.py's whole Metashape subprocess exits), so a fresh run's
    own flyover step never finds one; a transect reprocessed after a manual
    edit fix finds the manifest its last completed run wrote, whose dates
    do not change between re-runs of the same empirical survey.
    """
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    points = manifest.get("timepoints") if isinstance(manifest, dict) else None
    for point in points if isinstance(points, list) else []:
        if isinstance(point, dict) and point.get("label") == readable_id:
            try:
                return date.fromisoformat(str(point.get("date")))
            except ValueError:
                return None
    return None


def label_line(readable_id: str, site_names: dict, manifest_path: Optional[Path]) -> str:
    """The label's one line of text for `readable_id`.

    For example "Meri Shoal (MRS)  |  transect 1  |  7 December 2023  |  2023 Annual" when
    every part is known. The survey date is left out when `manifest_path` is None or the
    manifest holds no matching, parseable date for this id. An id that is not a readable id
    (site code, transect, year and season) is returned unchanged, so a caller never sees a
    label-building failure; the video still renders, with a less specific label.
    """
    parsed = parse_readable_id(readable_id)
    if parsed is None:
        return readable_id
    parts = [site_label(parsed.site_code, site_names), f"transect {parsed.transect}"]
    when = read_survey_date(manifest_path, readable_id) if manifest_path is not None else None
    if when is not None:
        parts.append(f"{when.day} {when.strftime('%B %Y')}")
    parts.append(period_words(parsed))
    return LABEL_SEPARATOR.join(parts)


def nice_scale_cm(m_per_output_px, max_px) -> Optional[tuple]:
    """(round length in centimetres, its length in output pixels): the largest SCALE_BAR_NICE_CM
    candidate whose own pixel length is at least SCALE_BAR_MIN_VISIBLE_PX and at most `max_px`.

    `max_px` is the caller's own cap on the bar's own pixel length (see _max_scale_bar_px), so the
    bar can never grow wide enough to collide with the label's own text (the coordinator's report,
    T20261104-171356: at frame 60, "2023 Annual" ran straight into the left end of the 50 cm bar).

    Returns None when `m_per_output_px` is not a positive, finite number,
    so the caller omits the scale bar rather than draw one against an
    unknown ground sampling distance.

    When every candidate's own pixel length is above `max_px` (an extreme
    close-up, where even 1 cm reads wider than the cap), the smallest
    candidate is returned anyway: a correct bar a little wider than the cap
    still reads, which no bar at all does not. When every candidate is
    narrower than SCALE_BAR_MIN_VISIBLE_PX (an extreme wide shot), the
    largest candidate is returned anyway, for the same reason in the other
    direction (unchanged from before this function took a cap).

    Example:
        >>> nice_scale_cm(0.001, max_px=150.0)
        (10, 100.0)
        >>> nice_scale_cm(0.0008, max_px=150.0)
        (10, 125.0)
        >>> nice_scale_cm(0.0, max_px=150.0) is None
        True
        >>> nice_scale_cm(float("nan"), max_px=150.0) is None
        True
    """
    if (isinstance(m_per_output_px, bool) or not isinstance(m_per_output_px, (int, float))
            or not math.isfinite(m_per_output_px) or m_per_output_px <= 0):
        return None
    best = None  # the largest candidate seen so far that fits both bounds
    smallest = None  # SCALE_BAR_NICE_CM's own first (smallest) candidate, kept in case every
                     # candidate is too wide for max_px
    for cm in SCALE_BAR_NICE_CM:
        px = (cm / CM_PER_M) / m_per_output_px
        if smallest is None:
            smallest = (cm, px)
        if px < SCALE_BAR_MIN_VISIBLE_PX:
            continue
        if px > max_px:
            break  # SCALE_BAR_NICE_CM is ascending, so every later candidate is wider still
        best = (cm, px)
    if best is not None:
        return best
    if smallest[1] < SCALE_BAR_MIN_VISIBLE_PX:  # every candidate was too short to read
        cm = SCALE_BAR_NICE_CM[-1]
        return cm, (cm / CM_PER_M) / m_per_output_px
    return smallest  # every candidate that cleared SCALE_BAR_MIN_VISIBLE_PX was wider than max_px


def _max_scale_bar_px(width_px: int) -> float:
    """The scale bar's own longest allowed pixel length for a canvas `width_px` wide:
    SCALE_BAR_MAX_WIDTH_FRACTION of it, the cap nice_scale_cm's own candidate never exceeds."""
    return width_px * SCALE_BAR_MAX_WIDTH_FRACTION


def _label_margin_px(width_px: int) -> int:
    """The label's own margin, in pixels, for a canvas `width_px` wide: LABEL_MARGIN_WIDTH_FRACTION
    of it, floored at 1 px so a degenerate near-zero width never computes a zero margin."""
    return max(1, round(width_px * LABEL_MARGIN_WIDTH_FRACTION))


# -- lazy imports: numpy and Pillow are never needed to load this module ------------------------

def _numpy():
    """The numpy module, imported on first use (see the module docstring)."""
    import numpy as np
    return np


def _pil():
    """(PIL.Image, PIL.ImageDraw, PIL.ImageFont, PIL.ImageFilter), imported on first use (see the
    module docstring)."""
    from PIL import Image, ImageDraw, ImageFont, ImageFilter
    return Image, ImageDraw, ImageFont, ImageFilter


def to_display_uint8(arr):
    """`arr` mapped to uint8 the way VIGIL displays a 3D registry orthomosaic.

    uint8 passes through unchanged; any other integer dtype is scaled by
    its dtype's own full range (0 to 65535 for uint16), never the array's
    own minimum and maximum, so two reads of the same orthomosaic always
    map identically and a dark survey is not stretched to look bright.
    This is the same rule module `tagfab`'s tagfab/gui/viewer.py names
    _to_display_uint8; the rule is copied here, never the function itself,
    because one module's code is never imported across another module's
    clone. flyover3d_fallback.py imports this one function from this
    module (never anything else) to keep its own uint16-to-uint8 mapping
    identical to this file's.
    """
    np = _numpy()
    if arr.dtype == np.uint8:
        return arr
    scaled_dtype = arr.astype(np.float32)
    if np.issubdtype(arr.dtype, np.integer):
        info = np.iinfo(arr.dtype)
        lo, hi = float(info.min), float(info.max)
    else:
        lo, hi = float(scaled_dtype.min()), float(scaled_dtype.max())
    if hi <= lo:
        return np.zeros(arr.shape, dtype=np.uint8)
    scaled = (scaled_dtype - lo) * (255.0 / (hi - lo))
    return np.clip(scaled, 0, 255).astype(np.uint8)


def _font(size_px: int):
    """The label's font at `size_px`: the platform's DejaVu Sans Bold.

    Raises:
        FlyoverError: when the font file is not installed on this box.
    """
    _image, _draw, image_font, _filter = _pil()
    try:
        return image_font.truetype(str(FONT_BOLD_PATH), size_px)
    except OSError as exc:
        raise FlyoverError(f"the label font {FONT_BOLD_PATH} is not installed: {exc}") from exc


def _label_font_px(width_px: int) -> int:
    """The label's own normal font size for a canvas `width_px` wide, text length aside.

    LABEL_FONT_WIDTH_FRACTION of `width_px`, floored at LABEL_MIN_FONT_PX so an unusually small
    render (for example a quick preview) never asks for illegible text. A caller whose own text
    might be long enough to collide with the scale bar's own box uses _fitted_text_font_px
    instead, which shrinks below this when, and only when, that text needs it.
    """
    return max(LABEL_MIN_FONT_PX, round(width_px * LABEL_FONT_WIDTH_FRACTION))


def _fitted_text_font_px(text: str, width_px: int) -> int:
    """The largest font size, at most _label_font_px(width_px), at which `text`'s own rendered
    width still leaves its own left margin, the scale bar's own worst-case (fully
    SCALE_BAR_MAX_WIDTH_FRACTION-capped) width, its own right margin, and one more margin of gap
    between the two: so the text and the scale bar's own box can never collide, whatever ground
    sampling distance this video's own top-down frames actually draw the bar at (nice_scale_cm's
    own cap means the real bar is never wider than this worst case). Confirmed directly (see
    tests/test_flyover_render.py) that this bound also covers the bar's own caption at 960 and
    480 px wide, the two widths this label is designed for, even though this function only sizes
    against the bar's own line.

    Reserving the bar's own full worst-case width, whether or not this video's own camera path
    ever actually draws a bar that wide, costs a little size even on an ordinary label: at 960 px
    wide, "Meri Shoal (MRS)  |  transect 1  |  2023 Annual" (an in-service label) renders two
    pixels smaller than _label_font_px's own 28 (26, not 28); a longer real site name can cost
    more (confirmed down to 22 at 960 for "Brewers Bay (BWR)  |  transect 3  |  2025 Post
    bleaching"). That is a deliberate trade for a guarantee that holds for this survey's own real
    bar sizes and the worst label the registry can ever produce, not only the one label measured
    by hand; it is not limited to the pathological case alone. Floors at LABEL_AUTOFIT_MIN_FONT_PX,
    not the higher LABEL_MIN_FONT_PX, since avoiding a real collision (T20261104-171356, frame 60:
    "2023 Annual" ran into the scale bar's own left end) is worth a smaller font than this package
    otherwise allows (see that constant).
    """
    natural = _label_font_px(width_px)
    margin = _label_margin_px(width_px)
    available = width_px - 3 * margin - _max_scale_bar_px(width_px)
    image, image_draw, _font_mod, _filter = _pil()
    draw = image_draw.Draw(image.new("RGB", (1, 1)))
    size = natural
    while size > LABEL_AUTOFIT_MIN_FONT_PX and draw.textlength(text, font=_font(size)) > available:
        size -= 1
    return size


@dataclass(frozen=True)
class _TextPlacement:
    """Where _paint_label_content draws the label's own text, and the box it then occupies.

    Attributes:
        draw_xy: the (x, y) position to pass to ImageDraw.text.
        box: (left, top, right, bottom), the text's own rendered bounding box at that position.
    """
    draw_xy: tuple[float, float]
    box: tuple[float, float, float, float]


def _text_placement(draw, text: str, font, height: int, margin: int) -> _TextPlacement:
    """Where `text` draws bottom-left: its own left edge at `margin`, its own bottom edge at
    `height - margin`. The one place this arithmetic lives, so a drawn pixel (_paint_label_content)
    and a tested box (this package's own collision test) can never silently disagree.
    """
    _left, top_t, _right, bottom_t = draw.textbbox((0, 0), text, font=font)
    text_w = draw.textlength(text, font=font)
    draw_y = height - margin - bottom_t
    return _TextPlacement(draw_xy=(margin, draw_y),
                         box=(margin, draw_y + top_t, margin + text_w, draw_y + bottom_t))


@dataclass(frozen=True)
class _ScaleBarPlacement:
    """Where _paint_label_content draws the scale bar's own line, ticks and caption, and the box
    the three together then occupy.

    Attributes:
        bar_y: the line's own y coordinate; its ticks extend `tick_px` above and below it.
        bar_left, bar_right: the line's own x coordinates.
        tick_px, thickness_px: the ticks' own half-height and the line/tick stroke width.
        caption: the "N cm" string.
        caption_xy: the (x, y) position to pass to ImageDraw.text for `caption`.
        box: (left, top, right, bottom) covering the line, its ticks, and the caption together,
            since the caption sits centred over the bar and can run wider than a short bar.
    """
    bar_y: float
    bar_left: float
    bar_right: float
    tick_px: float
    thickness_px: float
    caption: str
    caption_xy: tuple[float, float]
    box: tuple[float, float, float, float]


def _scale_bar_placement(draw, scale: tuple, font, width: int, height: int,
                         margin: int) -> _ScaleBarPlacement:
    """Where `scale` (cm, output px) draws bottom-right, right-aligned on `margin`. The one place
    this arithmetic lives, so a drawn pixel (_paint_label_content) and a tested box (this
    package's own collision test) can never silently disagree.
    """
    cm, px = scale
    caption = f"{cm} cm"
    thickness = max(SCALE_BAR_MIN_THICKNESS_PX, round(width * SCALE_BAR_THICKNESS_WIDTH_FRACTION))
    tick = max(SCALE_BAR_MIN_THICKNESS_PX, round(width * SCALE_BAR_TICK_WIDTH_FRACTION))
    bar_right = width - margin
    bar_left = bar_right - px
    bar_y = height - margin - tick
    caption_w = draw.textlength(caption, font=font)
    _left, cap_top, _right, cap_bottom = draw.textbbox((0, 0), caption, font=font)
    caption_bottom = bar_y - tick - max(1, margin // 3)
    caption_draw_y = caption_bottom - cap_bottom
    caption_draw_x = bar_left + (px - caption_w) / 2.0
    box = (min(bar_left, caption_draw_x), caption_draw_y + cap_top,
          max(bar_right, caption_draw_x + caption_w), bar_y + tick)
    return _ScaleBarPlacement(bar_y=bar_y, bar_left=bar_left, bar_right=bar_right, tick_px=tick,
                             thickness_px=thickness, caption=caption,
                             caption_xy=(caption_draw_x, caption_draw_y), box=box)


def _paint_label_content(draw, width: int, height: int, text: str, scale: Optional[tuple], font,
                         margin: int, fill: tuple, offset: int) -> None:
    """Paint `text` bottom-left and `scale`'s bar and caption bottom-right onto `draw`, every
    position shifted `offset` pixels down and right of its own true position.

    _draw_label calls this twice from the same layout math: once with a dark, part-transparent
    `fill` and `offset` greater than zero for the blurred shadow pass, once with LABEL_TEXT_RGB
    and `offset` zero for the crisp pass on top, so the two passes always agree, pixel for pixel,
    on where everything sits. Reads its own layout from _text_placement and _scale_bar_placement
    (offset applied after), the one place this package computes it, so a drawn pixel and a tested
    box can never disagree.
    """
    text_x, text_y = _text_placement(draw, text, font, height, margin).draw_xy
    draw.text((text_x + offset, text_y + offset), text, font=font, fill=fill)
    if scale is None:
        return
    bar = _scale_bar_placement(draw, scale, font, width, height, margin)
    draw.line([(bar.bar_left + offset, bar.bar_y + offset), (bar.bar_right + offset, bar.bar_y + offset)],
             fill=fill, width=bar.thickness_px)
    for end_x in (bar.bar_left, bar.bar_right):
        draw.line([(end_x + offset, bar.bar_y - bar.tick_px + offset),
                  (end_x + offset, bar.bar_y + bar.tick_px + offset)],
                 fill=fill, width=bar.thickness_px)
    caption_x, caption_y = bar.caption_xy
    draw.text((caption_x + offset, caption_y + offset), bar.caption, font=font, fill=fill)


def _draw_label(canvas, text: str, scale: Optional[tuple], font) -> None:
    """Composite `text` (bottom-left) and `scale` (cm, output px; bottom-right) straight onto
    `canvas` in place, each with a soft dark shadow and no background band or box.

    Lauren approved this design over the earlier opaque bar (T20261104-171356): "the site,
    transect and season text, plus the scale bar, go straight onto the picture with a soft dark
    shadow. No band and no box."

    Reads `canvas`'s own size (never a hardcoded constant), so every size here (text, margin,
    shadow offset and blur, scale bar thickness and ticks) scales with whatever resolution was
    actually rendered, including a quick preview's own lower resolution (see this module's "the
    label" comment above LABEL_TEXT_RGB). `font` should come from _fitted_text_font_px(text,
    width) when `text` might be long (the caller knows the canvas width ahead of building the
    font; see render_video), never a bare _label_font_px, so a long label cannot collide with the
    scale bar's own box; see _fitted_text_font_px for the guarantee this gives.

    `scale` is None outside the top-down beat (flyover3d_path.ground_sampling_distance_m), or
    when the ground sampling distance it returns maps to no SCALE_BAR_NICE_CM candidate at all;
    the scale bar is skipped entirely then, never drawn with no meaning.
    """
    image, image_draw, _font_mod, image_filter = _pil()
    width, height = canvas.size
    margin = _label_margin_px(width)
    offset = max(1, round(width * LABEL_SHADOW_OFFSET_WIDTH_FRACTION))
    blur_radius = max(1.0, width * LABEL_SHADOW_BLUR_WIDTH_FRACTION)

    shadow_layer = image.new("RGBA", canvas.size, (0, 0, 0, 0))
    _paint_label_content(image_draw.Draw(shadow_layer), width, height, text, scale, font, margin,
                        (*LABEL_SHADOW_RGB, LABEL_SHADOW_ALPHA), offset)
    shadow_layer = shadow_layer.filter(image_filter.GaussianBlur(radius=blur_radius))

    composited = image.alpha_composite(canvas.convert("RGBA"), shadow_layer)
    _paint_label_content(image_draw.Draw(composited), width, height, text, scale, font, margin,
                        (*LABEL_TEXT_RGB, 255), 0)
    canvas.paste(composited.convert("RGB"), (0, 0))


def _ffmpeg_command(ffmpeg: str, out_path, width: int, height: int, fps) -> list:
    """The ffmpeg argv that reads `width` by `height` raw RGB24 frames from stdin at `fps` and
    writes `out_path` as H.264 in an MP4 ready to stream before it finishes downloading
    (faststart). `fps` is flyover3d_path.FPS divided by a preview's own frame step when one was
    used (so the file's own real-world duration still matches the full 80-second path, however
    many frames actually depict it), never a hardcoded constant."""
    return [ffmpeg, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{width}x{height}", "-r", str(fps), "-i", "-", "-an",
           "-c:v", "libx264", "-preset", FFMPEG_PRESET, "-crf", str(FFMPEG_CRF),
           "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-loglevel", "error", str(out_path)]


def _write_frames(stdin, frames) -> None:
    """Write every raw RGB24 frame `frames` yields to `stdin`, then close it.

    Runs on its own thread (see _run_ffmpeg_over_frames): a pipe's kernel
    buffer is a few tens of kilobytes, far less than one 1920 by 1080
    frame (about 6.2 MB), so a write blocks as soon as ffmpeg is not
    reading fast enough; running the writes on a thread the caller waits
    on with a timeout, rather than on the thread that calls this
    function, bounds that wait by the same timeout that bounds ffmpeg
    itself, instead of only starting to count after the last frame left
    this function.
    """
    try:
        for frame in frames:
            stdin.write(frame)
    except (BrokenPipeError, OSError):
        pass  # ffmpeg already exited or stopped reading; its return code and log say why
    finally:
        try:
            stdin.close()
        except OSError:
            pass


def _run_ffmpeg_over_frames(ffmpeg: str, out_path, frames, timeout_s: float, width: int, height: int,
                            fps) -> None:
    """Pipe every raw RGB24 frame `frames` yields (each exactly `width` by `height` pixels, raw
    RGB24) into ffmpeg at `fps`, writing `out_path`.

    ffmpeg's stderr goes to a temporary file, never a pipe, so a message
    there can never block the frame writes the way an unread stderr pipe
    can once its kernel buffer fills. The frames themselves are written
    from a background thread (_write_frames) while this function waits on
    the process with `timeout_s`, so a hang anywhere in the pipeline
    (ffmpeg not reading, a stalled disk, a frame that is slow to build) is
    bounded by one wall-clock limit, not only the time after the last
    frame was handed to ffmpeg.

    Raises:
        FlyoverError: when ffmpeg cannot be started, exits non-zero, does
            not finish within `timeout_s`, or exits 0 having written
            nothing.
    """
    try:
        log_file = tempfile.TemporaryFile()
    except OSError as exc:
        raise FlyoverError(f"a temporary file for ffmpeg's log could not be opened: {exc}") from exc
    with log_file:
        try:
            proc = subprocess.Popen(_ffmpeg_command(ffmpeg, out_path, width, height, fps), stdin=subprocess.PIPE,
                                    stderr=log_file)
        except OSError as exc:
            raise FlyoverError(f"ffmpeg ({ffmpeg}) could not be started: {exc}") from exc
        writer = threading.Thread(target=_write_frames, args=(proc.stdin, frames), daemon=True)
        writer.start()
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired as exc:
            proc.kill()
            proc.wait()
            writer.join(timeout=timeout_s)
            raise FlyoverError(f"ffmpeg did not finish within {timeout_s} seconds") from exc
        writer.join(timeout=timeout_s)
        log_file.seek(0)
        log_tail = log_file.read()[-FFMPEG_LOG_TAIL_BYTES:].decode(errors="replace")
    if proc.returncode != 0:
        raise FlyoverError(f"ffmpeg exited {proc.returncode}: {log_tail or '(nothing on its log)'}")
    if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
        raise FlyoverError(f"ffmpeg exited 0 but wrote no video at {out_path}")


# -- picking what to render: the real model, or the DEM/orthomosaic fallback --------------------

def _why_model_unreadable(model_path: Optional[str]) -> Optional[str]:
    """None when `model_path` looks like a renderable OBJ; otherwise one sentence saying why not.

    A cheap, local check only (file exists, is not empty, and contains at
    least one vertex and one face line): this never tries to import the
    file into Blender just to validate it, since that cost (seconds to
    tens of seconds) is exactly what the fallback exists to avoid paying
    twice on a model Blender would refuse anyway.
    """
    if not model_path:
        return "no model path was given"
    if not os.path.isfile(model_path):
        return f"{model_path} does not exist"
    if os.path.getsize(model_path) == 0:
        return f"{model_path} is empty"
    has_vertex = has_face = False
    try:
        with open(model_path, encoding="utf-8", errors="replace") as handle:
            for line in handle:
                if line.startswith("v "):
                    has_vertex = True
                elif line.startswith("f "):
                    has_face = True
                if has_vertex and has_face:
                    break
    except OSError as exc:
        return f"{model_path} cannot be read: {exc}"
    if not (has_vertex and has_face):
        return f"{model_path} has no vertex or no face line (not a renderable OBJ)"
    return None


def _pick_render_source(model_path: Optional[str], dem_path: Optional[str], ortho_path: Optional[str],
                        work_dir: str) -> tuple:
    """(obj path to hand Blender, a note or None): the delivered model, or the DEM/ortho fallback.

    Raises:
        FlyoverError: the model cannot be read and either the DEM or the
            orthomosaic is missing, or flyover3d_fallback itself cannot
            build a mesh from them (see its own FallbackMeshError cases).
    """
    model_issue = _why_model_unreadable(model_path)
    if model_issue is None:
        return model_path, None
    if not dem_path or not ortho_path:
        raise FlyoverError(f"the delivered model cannot be read ({model_issue}), and no DEM or orthomosaic "
                          f"was given to fall back to")
    try:
        fallback_obj = flyover3d_fallback.build_heightfield_obj(dem_path, ortho_path, work_dir)
    except flyover3d_fallback.FallbackMeshError as exc:
        raise FlyoverError(f"the delivered model cannot be read ({model_issue}), and the DEM/orthomosaic "
                          f"fallback also failed: {exc}") from exc
    return fallback_obj, f"the delivered model could not be read ({model_issue}); rendered from the DEM draped with the orthomosaic instead"


# -- the Blender render phase ---------------------------------------------------------------------

def _run_blender_render(blender: str, obj_path: str, frames_dir: str, width: int, height: int,
                        timeout_s: float, decimate_target_faces: Optional[int] = None,
                        samples: Optional[int] = None, frame_step: int = 1,
                        threads: Optional[int] = None, nice: Optional[int] = BLENDER_NICE_DEFAULT,
                        nice_bin: str = NICE_BIN_DEFAULT,
                        diver_altitude_m: float = flyover3d_path.DEFAULT_DIVER_ALTITUDE_M) -> tuple:
    """Run blender_flyover_render.py over `obj_path`, writing PNG frames into `frames_dir`.

    Launched with start_new_session=True, its own process group, so a
    timeout here can clean up Blender and anything it spawned without
    touching this script's own process group (mirrors how step_flyover
    launches this whole script, and how _run_ffmpeg_over_frames launches
    ffmpeg: the same "kill the group, not just the one pid" shape
    throughout this feature).

    Parameters:
        frame_step: render every Nth frame index instead of every one (1,
            the default, renders the full, real flyover; a caller asking
            for a quick preview trades smoothness for a render that
            finishes sooner over the same real-world 80 seconds).
        threads: Cycles' own CPU thread cap; None (the default) resolves
            to _default_blender_threads() (half this machine's own cores),
            never an uncapped render, so a flyover never competes for the
            whole box against whatever else is running there. A caller
            that genuinely needs every core passes that count explicitly.
        nice, nice_bin: `nice_bin -n nice` is prepended to the command
            (BLENDER_NICE_DEFAULT, 19, unless overridden); `nice=None`
            skips the wrapper entirely (every test's own fake blender
            uses this, since niceness is not something a unit test can
            usefully assert on a shared CI box).
        diver_altitude_m: the real survey diver's own altitude above the
            reef during the original dive, forwarded to
            blender_flyover_render.py's own --diver-altitude-m (the
            traverse's own height above the real terrain); defaults to
            flyover3d_path.DEFAULT_DIVER_ALTITUDE_M when the caller does
            not know the survey's own real value.

    Returns:
        (occupancy_extent, z_top, terrain_profile, diver_altitude_m): the
        rendered survey's own full occupancy extent and highest real
        surface point, its own real terrain profile along that extent's
        long axis, and the diver altitude actually used
        (blender_flyover_render.compute_band_and_planes and
        extract_terrain_profile), which every frame's label (the scale
        bar) needs to re-derive the same pose flyover3d_path.camera_pose_at
        used to render it.

    Raises:
        FlyoverError: Blender cannot be started, exits non-zero, does not
            finish within `timeout_s`, or its last line of stdout is not
            the expected machine-readable RESULT record.
    """
    if threads is None:
        threads = _default_blender_threads()
    command = [blender, "--background", "--factory-startup", "-noaudio", "--python",
              BLENDER_RENDER_SCRIPT, "--", "--obj", obj_path, "--frames-dir", frames_dir,
              "--width", str(width), "--height", str(height),
              "--diver-altitude-m", str(diver_altitude_m)]
    if decimate_target_faces is not None:
        command += ["--decimate-target-faces", str(decimate_target_faces)]
    if samples is not None:
        command += ["--samples", str(samples)]
    if frame_step != 1:
        command += ["--frame-step", str(frame_step)]
    command += ["--threads", str(threads)]
    if nice is not None:
        command = [nice_bin, "-n", str(nice)] + command
    env = dict(os.environ, **BLENDER_SUBPROCESS_ENV_OVERRIDES)
    try:
        proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, start_new_session=True, env=env)
    except OSError as exc:
        raise FlyoverError(f"blender ({blender}) could not be started: {exc}") from exc
    try:
        stdout, _stderr = proc.communicate(timeout=timeout_s)
    except subprocess.TimeoutExpired as exc:
        _kill_process_group(proc)
        proc.communicate()
        raise FlyoverError(f"blender did not finish within {timeout_s} seconds") from exc
    if proc.returncode != 0:
        tail = stdout[-FFMPEG_LOG_TAIL_BYTES:] if stdout else "(no output)"
        raise FlyoverError(f"blender exited {proc.returncode}: {tail}")
    result_line = next((line for line in reversed(stdout.splitlines()) if line.startswith("RESULT ")), None)
    if result_line is None:
        raise FlyoverError(f"blender exited 0 but never printed a RESULT line: "
                          f"{stdout[-FFMPEG_LOG_TAIL_BYTES:] if stdout else '(no output)'}")
    try:
        record = json.loads(result_line[len("RESULT "):])
    except json.JSONDecodeError as exc:
        raise FlyoverError(f"blender's RESULT line could not be parsed: {exc}") from exc
    expected = len(range(0, flyover3d_path.TOTAL_FRAMES, frame_step))
    if record.get("frames_rendered") != expected:
        raise FlyoverError(f"blender reported {record.get('frames_rendered')} frame(s) rendered, "
                          f"expected {expected}")
    return (tuple(record["occupancy_extent"]), record["z_top"], tuple(record["terrain_profile"]),
           record["diver_altitude_m"])


def _kill_process_group(proc) -> None:
    """SIGKILL every process in `proc`'s own group (it was started with start_new_session=True).

    Falls back to killing just `proc` itself when the group is already
    gone (ProcessLookupError) or this platform has no process groups
    (AttributeError, os.killpg absent), so this is always safe to call.
    """
    try:
        os.killpg(proc.pid, 9)
    except (ProcessLookupError, PermissionError, AttributeError):
        proc.kill()


def _labelled_frames(frames_dir: str, occupancy_extent: tuple, z_top: float, terrain_profile: tuple,
                     diver_altitude_m: float, label_text: str, font, expected_count: int):
    """Yield one raw RGB24 frame per rendered PNG in `frames_dir`, in frame order, each with the
    label (and, while the camera is top-down, the scale bar) composited onto it.

    Each PNG's own filename (blender_flyover_render.py names every frame by its real
    flyover3d_path frame index, zero-padded) is parsed for the index camera_pose_at needs, never
    assumed from this loop's own position: a preview rendered with a frame step skips indices, so
    the Nth file on disk is not frame N. The scale bar's own ground-sampling-distance math reads
    each canvas's actual pixel size, never a hardcoded constant, so a smaller preview resolution
    gets a correctly-scaled bar, not production's own.

    Raises:
        FlyoverError: when `frames_dir` holds a different number of PNGs
            than `expected_count` (Blender's own RESULT count already
            checked this once; this is the second, independent check
            against what is actually on disk), or a filename that is not
            a bare frame index.
    """
    image, _draw, _font_mod, _filter = _pil()
    paths = sorted(Path(frames_dir).glob("*.png"))
    if len(paths) != expected_count:
        raise FlyoverError(f"{frames_dir} holds {len(paths)} rendered frame(s), expected {expected_count}")
    for path in paths:
        try:
            frame_index = int(path.stem)
        except ValueError as exc:
            raise FlyoverError(f"{path} is not named by a bare frame index") from exc
        t_s = frame_index / flyover3d_path.FPS
        pose = flyover3d_path.camera_pose_at(t_s, occupancy_extent, z_top, terrain_profile,
                                             diver_altitude_m)
        canvas = image.open(path).convert("RGB")
        gsd = flyover3d_path.ground_sampling_distance_m(pose, canvas.width, canvas.height)
        scale = nice_scale_cm(gsd, _max_scale_bar_px(canvas.width)) if gsd is not None else None
        _draw_label(canvas, label_text, scale, font)
        yield canvas.tobytes()


def render_video(model_path: Optional[str], dem_path: Optional[str], ortho_path: Optional[str], out_path,
                 label_text: str, blender: str, ffmpeg: str, timeout_s: float,
                 work_root: Optional[str] = None, width: Optional[int] = None,
                 height: Optional[int] = None, decimate_target_faces: Optional[int] = None,
                 samples: Optional[int] = None, frame_step: int = 1,
                 threads: Optional[int] = None, nice: Optional[int] = BLENDER_NICE_DEFAULT,
                 nice_bin: str = NICE_BIN_DEFAULT,
                 diver_altitude_m: float = flyover3d_path.DEFAULT_DIVER_ALTITUDE_M) -> dict:
    """Render `label_text`'s looping 3D flyover of `model_path` (or its DEM/ortho fallback) to `out_path`.

    Two phases share `timeout_s` from one deadline clock: Blender's
    render, then ffmpeg's encode. Renders to a PARTIAL_SUFFIX path beside
    `out_path` first and only replaces `out_path` once ffmpeg has exited 0
    and written a non-empty file, so a crash or a kill mid-render never
    leaves a broken video at the delivered path; a stale partial file from
    an earlier crashed attempt is removed before this one starts. The
    frames directory (and, when the fallback ran, its synthetic OBJ and
    texture) are removed when this function returns, success or failure.

    Parameters:
        work_root: an existing directory this call's own throwaway working
            folder is created under (`tempfile.mkdtemp(dir=work_root)`);
            None (the default) uses the system temporary directory. A
            caller working under a specific scratch convention (for
            example an interactive trial run) passes its own path here
            rather than leaving potentially several gigabytes of frames
            under the system default.
        width, height: the rendered and delivered video's own pixel size;
            None (the default for each) reads this module's own current
            OUTPUT_WIDTH_PX / OUTPUT_HEIGHT_PX at call time (never bound
            once when this function is defined, so monkeypatching those
            constants, as the test suite's own fast_render fixture does,
            still works). A caller asking for a smaller, quicker preview
            passes smaller values here; every downstream step (the label
            bar, the scale bar's own geometry, the ffmpeg command) reads
            the actual rendered size, never a hardcoded constant, so this
            is the only place resolution is chosen.
        decimate_target_faces, samples: forwarded to
            blender_flyover_render.py when given, overriding its own
            defaults (a faster, lower-quality preview render).
        frame_step: render and deliver every Nth frame of the full
            80-second path instead of every one (1, the default, is the
            real production flyover); the delivered video's own frame
            rate is reduced by the same factor, so a quick preview still
            plays back over the real 80 seconds, just less smoothly, not
            sped up. Per-frame Blender cost at this resolution is
            overhead-dominated (confirmed directly: a 2.25x reduction in
            samples and triangle count together cut per-frame time by
            well under 2.25x), so this is the only lever that reliably
            trades smoothness for a bounded wall-clock render time.
        diver_altitude_m: the real survey diver's own altitude above the
            reef during the original dive; the traverse's own height above
            the real terrain (flyover3d_path.camera_pose_at). Defaults to
            flyover3d_path.DEFAULT_DIVER_ALTITUDE_M; a caller that knows
            this survey's own real, recorded altitude (today, read by hand
            from Voyager 1 or Voyager 2's own processing report, "Flying
            altitude": no structured file carries it yet) passes it here.

    Returns:
        {"frames", "fps", "width_px", "height_px", "seconds", "source"}.

    Raises:
        FlyoverError: see _pick_render_source, _run_blender_render,
            _font and _run_ffmpeg_over_frames.
    """
    width = OUTPUT_WIDTH_PX if width is None else width
    height = OUTPUT_HEIGHT_PX if height is None else height
    if not isinstance(frame_step, int) or frame_step < 1:
        raise FlyoverError(f"frame_step must be a whole number of 1 or more, got {frame_step!r}")
    expected_frames = len(range(0, flyover3d_path.TOTAL_FRAMES, frame_step))
    output_fps = flyover3d_path.FPS / frame_step
    started = time.monotonic()
    deadline = started + timeout_s
    work_dir = tempfile.mkdtemp(prefix="flyover3d_", dir=work_root)
    frames_dir = os.path.join(work_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)
    try:
        source_obj, note = _pick_render_source(model_path, dem_path, ortho_path, work_dir)
        font = _font(_fitted_text_font_px(label_text, width))

        blender_timeout = max(MIN_PHASE_TIMEOUT_S, deadline - time.monotonic())
        occupancy_extent, z_top, terrain_profile, diver_altitude_m = _run_blender_render(
            blender, source_obj, frames_dir, width, height, blender_timeout, decimate_target_faces,
            samples, frame_step, threads, nice, nice_bin, diver_altitude_m)

        out_path = Path(out_path)
        try:
            out_path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            raise FlyoverError(f"the output folder {out_path.parent} could not be created: {exc}") from exc
        partial = out_path.with_name(out_path.stem + PARTIAL_SUFFIX + out_path.suffix)
        try:
            if partial.exists():
                partial.unlink()
        except OSError as exc:
            raise FlyoverError(f"a stale partial render {partial} could not be removed: {exc}") from exc

        frames = _labelled_frames(frames_dir, occupancy_extent, z_top, terrain_profile,
                                 diver_altitude_m, label_text, font, expected_frames)
        ffmpeg_timeout = max(MIN_PHASE_TIMEOUT_S, deadline - time.monotonic())
        _run_ffmpeg_over_frames(ffmpeg, partial, frames, ffmpeg_timeout, width, height, output_fps)
        try:
            os.replace(partial, out_path)
        except OSError as exc:
            raise FlyoverError(f"the finished render {partial} could not be moved to {out_path}: {exc}") from exc
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)
    result = {"frames": expected_frames, "fps": output_fps, "width_px": width,
             "height_px": height, "seconds": round(time.monotonic() - started, 1),
             "source": "fallback_dem_ortho" if note else "model"}
    if note:
        result["note"] = note
    return result


def build_flyover(model: Optional[str], dem: Optional[str], ortho: Optional[str], out: str, readable_id: str,
                  site_table: str, manifest: Optional[str], blender: str, ffmpeg: str, timeout_s: float,
                  work_root: Optional[str] = None, width: Optional[int] = None,
                  height: Optional[int] = None, decimate_target_faces: Optional[int] = None,
                  samples: Optional[int] = None, frame_step: int = 1,
                  threads: Optional[int] = None, nice: Optional[int] = BLENDER_NICE_DEFAULT,
                  nice_bin: str = NICE_BIN_DEFAULT,
                  diver_altitude_m: float = flyover3d_path.DEFAULT_DIVER_ALTITUDE_M) -> dict:
    """Render one survey's flyover; never raises, so its caller is always a subprocess this script
    controls to the end. `work_root`, `width`, `height`, `decimate_target_faces`, `samples`,
    `frame_step`, `threads`, `nice`, `nice_bin` and `diver_altitude_m` are passed straight through
    to render_video (see its own docstring).

    Returns:
        {"path", "frames", "fps", "width_px", "height_px", "seconds",
        "source", "note"?} on success ("note" present only when the
        DEM/orthomosaic fallback ran), {"error": "..."} on any failure,
        including one this function did not anticipate.
    """
    try:
        site_names = read_site_names(Path(site_table)) if site_table else {}
        manifest_path = Path(manifest) if manifest else None
        text = label_line(readable_id, site_names, manifest_path)
        stats = render_video(model, dem, ortho, out, text, blender, ffmpeg, timeout_s, work_root, width,
                             height, decimate_target_faces, samples, frame_step, threads, nice, nice_bin,
                             diver_altitude_m)
        return {"path": str(out), **stats}
    except FlyoverError as exc:
        return {"error": str(exc)}
    except Exception as exc:  # a render is never allowed to crash this subprocess without a reason written back
        return {"error": f"the flyover of {readable_id} failed unexpectedly ({type(exc).__name__}): {exc}"}


def build_parser() -> argparse.ArgumentParser:
    """The flyover CLI's parser."""
    parser = argparse.ArgumentParser(description="Render a looping 3D flyover video of one VOYAGER 2 "
                                               "survey's delivered textured model.")
    parser.add_argument("--model", default=None, help="The delivered textured OBJ to render.")
    parser.add_argument("--dem", default=None, help="The delivered DEM, read only when --model cannot be.")
    parser.add_argument("--ortho", default=None, help="The delivered orthomosaic, draped on the DEM when "
                                                    "--model cannot be read.")
    parser.add_argument("--out", required=True, help="Where to write the MP4.")
    parser.add_argument("--readable-id", required=True, help="The survey's readable id, for the label and "
                                                           "the manifest lookup.")
    parser.add_argument("--result-json", required=True, help="Where this run's outcome is recorded.")
    parser.add_argument("--site-table", default=str(default_site_table()), help="The platform's site code table.")
    parser.add_argument("--manifest", default=None, help="An existing VIGIL manifest to read the survey's "
                                                       "date from, when one is already there.")
    parser.add_argument("--blender", default=BLENDER_DEFAULT, help="The Blender executable that renders "
                                                                 "the 3D frames.")
    parser.add_argument("--ffmpeg", default=FFMPEG_DEFAULT, help="The ffmpeg binary to encode with.")
    parser.add_argument("--timeout-s", type=float, default=FFMPEG_TIMEOUT_S, help="The longest Blender and "
                                                                              "ffmpeg together may run before this script gives up.")
    parser.add_argument("--work-root", default=None, help="An existing directory this run's own throwaway "
                                                        "working folder is created under; the system "
                                                        "temporary directory when not given.")
    parser.add_argument("--width", type=int, default=None, help="The rendered and delivered video's own "
                                                              f"pixel width (default {OUTPUT_WIDTH_PX}; a quick preview asks for less).")
    parser.add_argument("--height", type=int, default=None, help="The rendered and delivered video's own "
                                                               f"pixel height (default {OUTPUT_HEIGHT_PX}).")
    parser.add_argument("--decimate-target-faces", type=int, default=None, help="Overrides "
                                                                              "blender_flyover_render.py's own decimation target (a quick preview asks for fewer).")
    parser.add_argument("--samples", type=int, default=None, help="Overrides blender_flyover_render.py's "
                                                                 "own Cycles sample count (a quick preview asks for fewer).")
    parser.add_argument("--frame-step", type=int, default=1, help="Render and deliver every Nth frame of "
                                                                "the full 80-second path (1, the default, is the real flyover); the delivered "
                                                                "video's own frame rate drops by the same factor, so it still plays back over "
                                                                "the real 80 seconds, just less smoothly.")
    parser.add_argument("--threads", type=int, default=None, help="Caps Blender's own CPU thread count "
                                                                "(unset, the default, caps it to half this machine's own cores; a render "
                                                                "never takes the whole box by default, since other work shares it).")
    parser.add_argument("--nice", type=int, default=BLENDER_NICE_DEFAULT, help=f"Runs Blender under "
                                                                            f"`nice -n <value>` ({BLENDER_NICE_DEFAULT}, the default); pass 0 for no niceness change, "
                                                                            "or a negative value only with the privilege to raise priority.")
    parser.add_argument("--diver-altitude-m", type=float, default=flyover3d_path.DEFAULT_DIVER_ALTITUDE_M,
                        help="The real survey diver's own altitude above the reef during the original "
                             f"dive, metres; the traverse beat flies at this height (default "
                             f"{flyover3d_path.DEFAULT_DIVER_ALTITUDE_M}, used only when the caller does "
                             "not know the survey's own real value).")
    return parser


def main(argv=None) -> int:
    """Parse argv, render the flyover, always write --result-json, and return 0 or 1."""
    args = build_parser().parse_args(argv)
    result = build_flyover(args.model, args.dem, args.ortho, args.out, args.readable_id, args.site_table,
                           args.manifest, args.blender, args.ffmpeg, args.timeout_s, args.work_root,
                           args.width, args.height, args.decimate_target_faces, args.samples,
                           args.frame_step, args.threads, args.nice, NICE_BIN_DEFAULT,
                           args.diver_altitude_m)
    result_path = Path(args.result_json)
    try:
        result_path.parent.mkdir(parents=True, exist_ok=True)
        result_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    except OSError as exc:
        print(f"flyover of {args.readable_id}: could not write the result record {result_path}: {exc}",
             file=sys.stderr)
        return 1
    if "error" in result:
        print(f"flyover of {args.readable_id} failed: {result['error']}", file=sys.stderr)
        return 1
    print(f"flyover of {args.readable_id} written to {result['path']} ({result['frames']} frames, "
         f"{result['seconds']}s, source={result['source']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
