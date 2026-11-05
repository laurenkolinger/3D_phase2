"""
Module: src/flyover.py
Purpose: Render one survey's looping flyover video from its delivered
    orthomosaic: a 1920 by 1080 H.264 MP4 of about 20 seconds that starts on
    the whole survey, glides along the transect's long axis at a closer
    zoom, and returns to the whole view at the start pose, with a label bar
    on every frame (site, transect, survey date, the TCRMP period in words,
    and a scale bar in centimetres). This is step2_export.py's
    step_flyover, called as a subprocess the same way that file already
    calls tools/texture_tone_apply.py under colour_correction.interpreter
    (see that file's module docstring): Metashape's own Python 3.9 never
    imports this file, so it carries no Python-3.9 constraint.
Inputs: --ortho (a delivered 4-band uint16 GeoTIFF orthomosaic), --out (the
    MP4 path to write), --readable-id, --result-json (where this script's
    own outcome is recorded), and optionally --site-table (the platform's
    site code table), --manifest (a VIGIL manifest to read the survey's
    date from, when one already exists), --ffmpeg and --timeout-s.
Outputs: the MP4 at --out, written only on success; --result-json always,
    either {"path", "frames", "fps", "width_px", "height_px", "seconds"} or
    {"error": "..."}. Exit code 0 on success, 1 otherwise; the caller in
    step2_export.py never raises on either outcome (a flyover failure is
    logged as a note, never a ChunkFailed).
Environment: needs rasterio, numpy and Pillow, which Metashape's own Python
    and the default test interpreter
    (/mnt/rip/vicarius_drive/vicarius_ui_os/.venv/bin/python) do not carry.
    Of the conda environments on this box, vicarius-tagfab and
    vicarius-taglab have rasterio; vicarius-tagfab also has Pillow and is
    flyover.interpreter's default. The pure-Python helpers below (readable
    id parsing, label wording, the camera path, the scale bar choice)
    import nothing beyond the standard library, so importing this module,
    and testing those helpers, works under any interpreter; only
    read_decimated, to_display_uint8 and the PIL-based drawing import
    rasterio, numpy or Pillow, and they do it lazily, on first use (see
    _numpy, _rasterio, _pil), so a bare interpreter can still load this
    file and run its unit tests.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Optional

# -- the output video -------------------------------------------------------------------------

OUTPUT_WIDTH_PX = 1920
OUTPUT_HEIGHT_PX = 1080
OUTPUT_ASPECT = OUTPUT_WIDTH_PX / OUTPUT_HEIGHT_PX
FPS = 24
# Three beats: zoom from the whole survey in to one end of the transect, glide to the other end
# at that same close zoom, then zoom back out to the exact starting pose, so the loop point is
# seamless. 5 + 10 + 5 = 20 seconds, the ruling's "about 20 seconds".
DURATION_ZOOM_IN_S = 5.0
DURATION_GLIDE_S = 10.0
DURATION_ZOOM_OUT_S = 5.0
TOTAL_DURATION_S = DURATION_ZOOM_IN_S + DURATION_GLIDE_S + DURATION_ZOOM_OUT_S
TOTAL_FRAMES = round(TOTAL_DURATION_S * FPS)
# The close zoom's long-axis span is the whole survey's long axis divided by this; its short
# axis follows from OUTPUT_ASPECT, so the close crop already matches the frame and needs no
# letterbox.
CLOSE_ZOOM_FACTOR = 3.0
# The decimated working array's longer side, in pixels: large enough that the close zoom (a
# third of that) still has more source pixels than OUTPUT_WIDTH_PX, small enough that the whole
# decimated array is a few tens of megabytes, never the 0.9 to 11.7 GB native orthomosaic.
DECIMATED_LONG_SIDE_PX = 3600
MIN_CROP_PX = 2.0  # the smallest a crop box's width or height is ever allowed to shrink to

# -- the label bar -----------------------------------------------------------------------------

LETTERBOX_RGB = (16, 16, 18)
LABEL_BAR_RGB = (14, 14, 16)
LABEL_TEXT_RGB = (235, 235, 235)
LABEL_BAR_HEIGHT_PX = 72
LABEL_MARGIN_PX = 28
LABEL_FONT_PX = 28
LABEL_SEPARATOR = "  |  "
FONT_BOLD_PATH = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")

SCALE_BAR_NICE_CM = (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000)
SCALE_BAR_TARGET_PX = 150.0
SCALE_BAR_MIN_VISIBLE_PX = 4.0
SCALE_BAR_THICKNESS_PX = 3
SCALE_BAR_TICK_PX = 9
CM_PER_M = 100.0

# -- identifying a survey -----------------------------------------------------------------------

# The registry's own readable id shape (3D_phase2's CONTEXT.md and tools/texture_tone_trial.py's
# READABLE_ID carry the identical pattern): <site code>_T<transect>_<year><season token>.
READABLE_ID = re.compile(r"^(?P<site>[A-Za-z0-9]+)_T(?P<transect>\d+)_(?P<year>\d{4})(?P<season>ann|_pbl)\Z")
SEASON_WORDS = {"ann": "Annual", "_pbl": "Post bleaching"}
DEFAULT_SITE_TABLE = Path("/mnt/rip/vicarius_drive/vicarius/modules/reef_point_seg/github_repo/"
                          "supporting_data/site_codes.csv")

# -- the orthomosaic ----------------------------------------------------------------------------

REQUIRED_BANDS = 4  # red, green, blue, alpha (ADR 0002: every VOYAGER 2 orthomosaic is 16-bit RGBA)
ALPHA_BAND_INDEX = 3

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


@dataclass(frozen=True)
class Box:
    """An axis-aligned crop rectangle in one decimated array's own pixel coordinates."""

    left: float
    top: float
    right: float
    bottom: float

    @property
    def width(self) -> float:
        """The box's extent along its left-right axis."""
        return self.right - self.left

    @property
    def height(self) -> float:
        """The box's extent along its top-bottom axis."""
        return self.bottom - self.top

    @property
    def center(self) -> tuple:
        """The box's (x, y) midpoint."""
        return ((self.left + self.right) / 2.0, (self.top + self.bottom) / 2.0)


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
    """The label bar's one line of text for `readable_id`.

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


def nice_scale_cm(m_per_output_px) -> Optional[tuple]:
    """(round length in centimetres, its length in output pixels) nearest SCALE_BAR_TARGET_PX.

    Returns None when `m_per_output_px` is not a positive, finite number,
    so the caller omits the scale bar rather than draw one against an
    unknown ground sampling distance (an orthomosaic with no world file).

    On a tie (0.001 m per pixel sits exactly as far from 10 cm as from 20
    cm) the smaller, first-found candidate wins, since SCALE_BAR_NICE_CM is
    walked in ascending order and only a strictly closer later candidate
    replaces it.

    Example:
        >>> nice_scale_cm(0.001)
        (10, 100.0)
        >>> nice_scale_cm(0.0008)
        (10, 125.0)
        >>> nice_scale_cm(0.0) is None
        True
        >>> nice_scale_cm(float("nan")) is None
        True
    """
    if (isinstance(m_per_output_px, bool) or not isinstance(m_per_output_px, (int, float))
            or not math.isfinite(m_per_output_px) or m_per_output_px <= 0):
        return None
    best = None
    for cm in SCALE_BAR_NICE_CM:
        px = (cm / CM_PER_M) / m_per_output_px
        if px < SCALE_BAR_MIN_VISIBLE_PX:
            continue
        score = abs(px - SCALE_BAR_TARGET_PX)
        if best is None or score < best[0]:
            best = (score, cm, px)
    if best is None:  # every candidate was too short to read; show the largest one anyway
        cm = SCALE_BAR_NICE_CM[-1]
        return cm, (cm / CM_PER_M) / m_per_output_px
    _score, cm, px = best
    return cm, px


# -- the camera path: pure floats, no array library needed --------------------------------------

def ease_in_out(t: float) -> float:
    """Smoothstep easing: 0 at t=0, 1 at t=1, zero velocity at both ends.

    Example:
        >>> ease_in_out(0.0), round(ease_in_out(0.5), 3), ease_in_out(1.0)
        (0.0, 0.5, 1.0)
    """
    t = min(1.0, max(0.0, t))
    return t * t * (3.0 - 2.0 * t)


def _box_from_center(center: tuple, width: float, height: float) -> Box:
    """A Box of `width` by `height`, clamped to MIN_CROP_PX, centred on `center`."""
    cx, cy = center
    width, height = max(MIN_CROP_PX, width), max(MIN_CROP_PX, height)
    return Box(left=cx - width / 2.0, top=cy - height / 2.0, right=cx + width / 2.0, bottom=cy + height / 2.0)


def _lerp_box(box_a: Box, box_b: Box, frac: float) -> Box:
    """The box between `box_a` and `box_b` at `frac` (0 to 1): centre and size interpolated separately.

    Interpolating the centre and the size, rather than the four edges
    directly, keeps the box's centre moving in a straight line even while
    its size changes. frac 0 and 1 return `box_a` and `box_b` themselves,
    not a recomputed copy: `a + (b - a) * 1.0` is not always bit-identical
    to `b` once both have been through the centre-and-size round trip, and
    camera_pose_at's own first and last frame must be exactly `whole`, not
    merely close to it, for the loop point to be seamless.
    """
    if frac <= 0.0:
        return box_a
    if frac >= 1.0:
        return box_b
    ax, ay = box_a.center
    bx, by = box_b.center
    center = (ax + (bx - ax) * frac, ay + (by - ay) * frac)
    width = box_a.width + (box_b.width - box_a.width) * frac
    height = box_a.height + (box_b.height - box_a.height) * frac
    return _box_from_center(center, width, height)


def long_axis_of(box: Box) -> str:
    """"width" when `box` is at least as wide as it is tall, else "height"."""
    return "width" if box.width >= box.height else "height"


def close_zoom_size(whole: Box, axis: str) -> tuple:
    """(width, height) of the close-zoom crop, always at exactly OUTPUT_ASPECT so it fills the
    frame with no letterbox.

    `axis` names whole's own long axis (where CLOSE_ZOOM_FACTOR applies);
    whole's OTHER axis is its short one, and the crop's matching dimension
    is capped at whole's own extent there. Without the cap, a long, thin
    survey (a transect roughly ten times longer than it is wide) would ask
    for more of the short axis than the survey actually has:
    `_crop_and_fit` would then clamp the read back down to what is really
    there, leaving the close zoom itself letterboxed, a margin of black
    above and below the reef for the whole glide (review note C,
    T20261104-171356). Capping here instead means the short axis always
    fills the frame exactly, and the crop's long-axis dimension follows
    from OUTPUT_ASPECT, which is zoomed in less than CLOSE_ZOOM_FACTOR
    exactly when the survey's own short axis, not the zoom factor, is the
    binding limit.
    """
    if axis == "width":
        candidate_height = (whole.width / CLOSE_ZOOM_FACTOR) / OUTPUT_ASPECT
        height = max(MIN_CROP_PX, min(candidate_height, whole.height))
        return max(MIN_CROP_PX, height * OUTPUT_ASPECT), height
    candidate_width = (whole.height / CLOSE_ZOOM_FACTOR) * OUTPUT_ASPECT
    width = max(MIN_CROP_PX, min(candidate_width, whole.width))
    return width, max(MIN_CROP_PX, width / OUTPUT_ASPECT)


def glide_keyframes(whole: Box) -> tuple:
    """(whole, close_at_start, close_at_end): the three boxes the camera path interpolates between.

    The two close boxes share one size and sit flush with each end of
    `whole`'s long axis (their own edge meets the survey's edge, never
    overshooting past it), so the only thing that changes between them is
    position: a glide, not a second zoom.
    """
    axis = long_axis_of(whole)
    width, height = close_zoom_size(whole, axis)
    if axis == "width":
        half, y = width / 2.0, whole.center[1]
        start = _box_from_center((whole.left + half, y), width, height)
        end = _box_from_center((whole.right - half, y), width, height)
    else:
        half, x = height / 2.0, whole.center[0]
        start = _box_from_center((x, whole.top + half), width, height)
        end = _box_from_center((x, whole.bottom - half), width, height)
    return whole, start, end


def camera_pose_at(t_s: float, whole: Box, close_start: Box, close_end: Box) -> Box:
    """The crop box at `t_s` seconds into the flyover: zoom in, glide, then zoom back out to `whole`.

    Raises:
        ValueError: for a negative time.
    """
    if t_s < 0:
        raise ValueError(f"a flyover time must be 0 or more, got {t_s!r}")
    if t_s <= DURATION_ZOOM_IN_S:
        return _lerp_box(whole, close_start, ease_in_out(t_s / DURATION_ZOOM_IN_S))
    t_s -= DURATION_ZOOM_IN_S
    if t_s <= DURATION_GLIDE_S:
        return _lerp_box(close_start, close_end, ease_in_out(t_s / DURATION_GLIDE_S))
    t_s -= DURATION_GLIDE_S
    return _lerp_box(close_end, whole, ease_in_out(min(1.0, t_s / DURATION_ZOOM_OUT_S)))


# -- lazy imports: numpy, rasterio and Pillow are never needed to load this module --------------

def _numpy():
    """The numpy module, imported on first use (see the module docstring)."""
    import numpy as np
    return np


def _rasterio():
    """(rasterio, rasterio.enums.Resampling), imported on first use (see the module docstring)."""
    import rasterio
    from rasterio.enums import Resampling
    return rasterio, Resampling


def _pil():
    """(PIL.Image, PIL.ImageDraw, PIL.ImageFont), imported on first use (see the module docstring)."""
    from PIL import Image, ImageDraw, ImageFont
    return Image, ImageDraw, ImageFont


def to_display_uint8(arr):
    """`arr` mapped to uint8 the way VIGIL displays a 3D registry orthomosaic.

    uint8 passes through unchanged; any other integer dtype is scaled by
    its dtype's own full range (0 to 65535 for uint16), never the array's
    own minimum and maximum, so two crops of the same orthomosaic always
    map identically and a dark survey is not stretched to look bright.
    This is the same rule module `tagfab`'s tagfab/gui/viewer.py names
    _to_display_uint8; the rule is copied here, never the function itself,
    because one module's code is never imported across another module's
    clone.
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


def valid_bbox(alpha) -> Optional[Box]:
    """The bounding Box of the pixels `alpha` marks valid (not zero), in `alpha`'s own pixel grid.

    Returns None when every pixel is zero (the orthomosaic has no valid pixel at all).
    """
    np = _numpy()
    rows = np.where(alpha.any(axis=1))[0]
    cols = np.where(alpha.any(axis=0))[0]
    if rows.size == 0 or cols.size == 0:
        return None
    return Box(left=float(cols.min()), top=float(rows.min()), right=float(cols.max()) + 1.0,
              bottom=float(rows.max()) + 1.0)


def read_decimated(ortho_path: str, long_side_px: int = DECIMATED_LONG_SIDE_PX) -> tuple:
    """(rgb uint16 array, alpha array, metres per source pixel or None) of `ortho_path`, decimated.

    Reads with rasterio's out_shape, which GDAL serves from the file's own
    overview pyramid when the target is coarser than one (every delivered
    VOYAGER 2 orthomosaic carries overviews), so the full native resolution
    array (0.9 to 11.7 GB) is never built in memory; `long_side_px` bounds
    the longer side of the array this function returns.

    Raises:
        FlyoverError: when the file cannot be opened, carries fewer than
            REQUIRED_BANDS bands, or has a width or height below one pixel.
    """
    rasterio, resampling = _rasterio()
    np = _numpy()
    try:
        dataset = rasterio.open(ortho_path)
    except Exception as exc:  # rasterio's own IO errors, plus whatever GDAL raises for a bad file
        raise FlyoverError(f"the orthomosaic {ortho_path} cannot be opened: {exc}") from exc
    try:
        if dataset.count < REQUIRED_BANDS:
            raise FlyoverError(f"the orthomosaic {ortho_path} has {dataset.count} band(s); a flyover needs "
                              f"at least {REQUIRED_BANDS} (red, green, blue, alpha)")
        if dataset.width < 1 or dataset.height < 1:
            raise FlyoverError(f"the orthomosaic {ortho_path} is {dataset.width} by {dataset.height} pixels")
        long_side = max(dataset.width, dataset.height)
        scale = min(1.0, long_side_px / long_side)
        out_w, out_h = max(1, round(dataset.width * scale)), max(1, round(dataset.height * scale))
        arr = dataset.read(out_shape=(REQUIRED_BANDS, out_h, out_w), resampling=resampling.average)
        transform = dataset.transform
        # A real VOYAGER 2 export writes a square, unrotated pixel (raster_extent.py refuses
        # anything else); no CRS, or a rotation or shear term, means no usable world file.
        has_world_file = dataset.crs is not None and transform.b == 0 and transform.d == 0
        pixel_size_m = abs(transform.a) if has_world_file else None
    finally:
        dataset.close()
    rgb = np.transpose(arr[:3], (1, 2, 0))
    alpha = arr[ALPHA_BAND_INDEX]
    return rgb, alpha, pixel_size_m


def _font(size_px: int):
    """The label bar's font at `size_px`: the platform's DejaVu Sans Bold.

    Raises:
        FlyoverError: when the font file is not installed on this box.
    """
    _image, _draw, image_font = _pil()
    try:
        return image_font.truetype(str(FONT_BOLD_PATH), size_px)
    except OSError as exc:
        raise FlyoverError(f"the label font {FONT_BOLD_PATH} is not installed: {exc}") from exc


def _crop_and_fit(rgb8, box: Box, canvas_size: tuple) -> tuple:
    """(canvas, fit_scale): `box` cropped from `rgb8` and "contain"-fit onto a `canvas_size` canvas.

    The crop is clamped to the array's own bounds first, so a camera pose
    never reads outside the decimated array; it is then resized preserving
    its own aspect ratio and centred on a LETTERBOX_RGB canvas, so a box
    narrower than the frame's 16:9 (the whole survey, most transects) keeps
    letterbox bars top and bottom, and a box already at 16:9 (the close
    zoom, by construction) fills the frame exactly.

    Returns:
        canvas_size's PIL Image, and fit_scale, the output pixels per
        source pixel the resize used, so the caller can convert the
        orthomosaic's own pixel size into this frame's scale.
    """
    image, _draw, _font_mod = _pil()
    height, width = rgb8.shape[0], rgb8.shape[1]
    left = max(0, min(width - 1, round(box.left)))
    top = max(0, min(height - 1, round(box.top)))
    right = max(left + 1, min(width, round(box.right)))
    bottom = max(top + 1, min(height, round(box.bottom)))
    crop = rgb8[top:bottom, left:right]
    canvas_w, canvas_h = canvas_size
    fit_scale = min(canvas_w / crop.shape[1], canvas_h / crop.shape[0])
    new_w, new_h = max(1, round(crop.shape[1] * fit_scale)), max(1, round(crop.shape[0] * fit_scale))
    resized = image.fromarray(crop, mode="RGB").resize((new_w, new_h), image.BILINEAR)
    canvas = image.new("RGB", canvas_size, LETTERBOX_RGB)
    canvas.paste(resized, ((canvas_w - new_w) // 2, (canvas_h - new_h) // 2))
    return canvas, fit_scale


def _draw_label(canvas, text: str, scale: Optional[tuple], font) -> None:
    """Draw the label bar onto `canvas` in place: `text` left, `scale` (cm, output px) right.

    `scale` is None when the orthomosaic's pixel size could not be read
    (no world file); the bar then carries the text alone, never a drawn
    bar with no meaning.
    """
    _image, image_draw, _font_mod = _pil()
    draw = image_draw.Draw(canvas)
    bar_top = OUTPUT_HEIGHT_PX - LABEL_BAR_HEIGHT_PX
    draw.rectangle([0, bar_top, OUTPUT_WIDTH_PX, OUTPUT_HEIGHT_PX], fill=LABEL_BAR_RGB)
    _left, top_t, _right, bottom_t = draw.textbbox((0, 0), text, font=font)
    text_y = bar_top + (LABEL_BAR_HEIGHT_PX - (bottom_t - top_t)) // 2 - top_t
    draw.text((LABEL_MARGIN_PX, text_y), text, font=font, fill=LABEL_TEXT_RGB)
    if scale is None:
        return
    cm, px = scale
    caption = f"{cm} cm"
    bar_right = OUTPUT_WIDTH_PX - LABEL_MARGIN_PX
    bar_y = bar_top + LABEL_BAR_HEIGHT_PX * 2 // 3
    bar_left = bar_right - px
    draw.line([(bar_left, bar_y), (bar_right, bar_y)], fill=LABEL_TEXT_RGB, width=SCALE_BAR_THICKNESS_PX)
    for end_x in (bar_left, bar_right):
        draw.line([(end_x, bar_y - SCALE_BAR_TICK_PX), (end_x, bar_y + SCALE_BAR_TICK_PX)],
                 fill=LABEL_TEXT_RGB, width=SCALE_BAR_THICKNESS_PX)
    caption_w = draw.textlength(caption, font=font)
    draw.text((bar_left + (px - caption_w) / 2.0, bar_top + 2), caption, font=font, fill=LABEL_TEXT_RGB)


def _ffmpeg_command(ffmpeg: str, out_path) -> list:
    """The ffmpeg argv that reads OUTPUT_WIDTH_PX by OUTPUT_HEIGHT_PX raw RGB24 frames from stdin at
    FPS and writes `out_path` as H.264 in an MP4 ready to stream before it finishes downloading
    (faststart)."""
    return [ffmpeg, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", f"{OUTPUT_WIDTH_PX}x{OUTPUT_HEIGHT_PX}", "-r", str(FPS), "-i", "-", "-an",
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


def _run_ffmpeg_over_frames(ffmpeg: str, out_path, frames, timeout_s: float) -> None:
    """Pipe every raw RGB24 frame `frames` yields into ffmpeg, writing `out_path`.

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
            proc = subprocess.Popen(_ffmpeg_command(ffmpeg, out_path), stdin=subprocess.PIPE, stderr=log_file)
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


def render_video(ortho_path: str, out_path, label_text: str, ffmpeg: str, timeout_s: float,
                 long_side_px: int = DECIMATED_LONG_SIDE_PX) -> dict:
    """Render `label_text`'s looping flyover of `ortho_path` to `out_path`.

    Renders to a `PARTIAL_SUFFIX` path beside `out_path` first and only
    replaces `out_path` once ffmpeg has exited 0 and written a non-empty
    file, so a crash or a kill mid-render never leaves a broken video at
    the delivered path; a stale partial file from an earlier crashed
    attempt is removed before this one starts.

    Returns:
        {"frames", "fps", "width_px", "height_px", "seconds"}.

    Raises:
        FlyoverError: see read_decimated, _font and _run_ffmpeg_over_frames.
    """
    started = time.monotonic()
    rgb16, alpha, pixel_size_m = read_decimated(ortho_path, long_side_px)
    whole = valid_bbox(alpha)
    if whole is None:
        raise FlyoverError(f"the orthomosaic {ortho_path} holds no valid pixel to render a flyover from")
    rgb8 = to_display_uint8(rgb16)
    whole, close_start, close_end = glide_keyframes(whole)
    font = _font(LABEL_FONT_PX)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    partial = out_path.with_name(out_path.stem + PARTIAL_SUFFIX + out_path.suffix)
    if partial.exists():
        partial.unlink()

    def frames():
        """One raw RGB24 frame per TOTAL_FRAMES, in camera-path order."""
        for frame_index in range(TOTAL_FRAMES):
            box = camera_pose_at(frame_index / FPS, whole, close_start, close_end)
            canvas, fit_scale = _crop_and_fit(rgb8, box, (OUTPUT_WIDTH_PX, OUTPUT_HEIGHT_PX))
            scale = nice_scale_cm(pixel_size_m / fit_scale) if pixel_size_m else None
            _draw_label(canvas, label_text, scale, font)
            yield canvas.tobytes()

    _run_ffmpeg_over_frames(ffmpeg, partial, frames(), timeout_s)
    os.replace(partial, out_path)
    return {"frames": TOTAL_FRAMES, "fps": FPS, "width_px": OUTPUT_WIDTH_PX, "height_px": OUTPUT_HEIGHT_PX,
            "seconds": round(time.monotonic() - started, 1)}


def build_flyover(ortho: str, out: str, readable_id: str, site_table: str, manifest: Optional[str],
                  ffmpeg: str, timeout_s: float) -> dict:
    """Render one survey's flyover; never raises, so its caller is always a subprocess this script
    controls to the end.

    Returns:
        {"path", "frames", "fps", "width_px", "height_px", "seconds"} on
        success, {"error": "..."} on any failure, including one this
        function did not anticipate.
    """
    try:
        if not os.path.isfile(ortho):
            raise FlyoverError(f"the orthomosaic {ortho} does not exist")
        site_names = read_site_names(Path(site_table)) if site_table else {}
        manifest_path = Path(manifest) if manifest else None
        text = label_line(readable_id, site_names, manifest_path)
        stats = render_video(ortho, out, text, ffmpeg, timeout_s)
        return {"path": str(out), **stats}
    except FlyoverError as exc:
        return {"error": str(exc)}
    except Exception as exc:  # a render is never allowed to crash this subprocess without a reason written back
        return {"error": f"the flyover of {readable_id} failed unexpectedly ({type(exc).__name__}): {exc}"}


def build_parser() -> argparse.ArgumentParser:
    """The flyover CLI's parser."""
    parser = argparse.ArgumentParser(description="Render a looping flyover video of one VOYAGER 2 survey's "
                                               "delivered orthomosaic.")
    parser.add_argument("--ortho", required=True, help="The delivered orthomosaic GeoTIFF to render.")
    parser.add_argument("--out", required=True, help="Where to write the MP4.")
    parser.add_argument("--readable-id", required=True, help="The survey's readable id, for the label and "
                                                           "the manifest lookup.")
    parser.add_argument("--result-json", required=True, help="Where this run's outcome is recorded.")
    parser.add_argument("--site-table", default=str(DEFAULT_SITE_TABLE), help="The platform's site code table.")
    parser.add_argument("--manifest", default=None, help="An existing VIGIL manifest to read the survey's "
                                                       "date from, when one is already there.")
    parser.add_argument("--ffmpeg", default=FFMPEG_DEFAULT, help="The ffmpeg binary to encode with.")
    parser.add_argument("--timeout-s", type=float, default=FFMPEG_TIMEOUT_S, help="The longest ffmpeg may "
                                                                              "run before this script gives up on it.")
    return parser


def main(argv=None) -> int:
    """Parse argv, render the flyover, always write --result-json, and return 0 or 1."""
    args = build_parser().parse_args(argv)
    result = build_flyover(args.ortho, args.out, args.readable_id, args.site_table, args.manifest,
                           args.ffmpeg, args.timeout_s)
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
         f"{result['seconds']}s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
