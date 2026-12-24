#!/usr/bin/env python3
"""
Module: tools/texture_tone_trial.py
Purpose: The brightness and contrast trial on one Voyager 2 output folder,
    for a person to judge before the correction goes into Voyager 2. For each
    survey (one models/<readable id>/ folder) it measures every texture page,
    chooses the survey's one curve with src/texture_tone.py, writes the
    adjusted pages, an adjusted copy of the orthomosaic preview cropped to
    the model's extent, tone.json, and pictures: the whole survey from the
    top (before above after) and three full-resolution texture crops chosen
    for detail (before beside after). A contact sheet of every survey's
    top-down picture comes last. The source folder is only ever read.
Inputs: the Voyager 2 output folder <SITE>_<T#>_3doutput (models/<id>/<id>.mtl
    and its pages, ortho/<id>/<id>_ortho.tif, vigil_manifest.json for the
    survey dates), an output folder outside it, and --surveys, --threads,
    --site-table, --dry-run. The site names come from the platform's site
    code table (site, site_code columns).
Outputs: in the output folder, for each survey <id>/: model/ (the adjusted
    pages under their own names, a copy of the MTL and a link to the source
    OBJ, so the folder opens as the adjusted model), <id>_preview.jpg and
    <id>_preview.jgw, <id>_topdown_before_after.jpg,
    <id>_crop<N>_before_after.jpg and tone.json; and
    <SITE>_<T#>_tone_overview.jpg. Exit codes: 0 every survey finished,
    3 refused before writing anything, 4 a survey could not be finished
    (its tone.json and the console say why).
Environment: /home/bizon/anaconda3/envs/vicarius-vanguard/bin/python (numpy,
    tifffile, imagecodecs, Pillow, PyYAML); run it at nice -n 19 beside other work.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shutil
import subprocess
import sys
import uuid
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import locations  # noqa: E402
import registry_client  # noqa: E402
import texture_tone as tt  # noqa: E402

AST = timezone(timedelta(hours=-4))
EXIT_OK = 0
EXIT_REFUSED = 3
EXIT_INCOMPLETE = 4
OUTPUT_SUFFIX = "_3doutput"
MANIFEST = "vigil_manifest.json"
SITE_TABLE_REL = ("modules", "reef_point_seg", "github_repo", "supporting_data", "site_codes.csv")
READABLE_ID = re.compile(r"^(?P<site>[A-Za-z0-9]+)_T(?P<transect>\d+)_(?P<year>\d{4})(?P<season>ann|_pbl)\Z")
TRANSECT_NAME = re.compile(r"^(?P<site>[A-Za-z0-9]+)_T(?P<transect>\d+)\Z")
SEASON_WORDS = {"ann": "annual survey", "_pbl": "post-bleaching survey"}
TONE_SCHEMA = "voyager2-texture-tone-trial/1"

# Pictures. The top-down panels are 2400 pixels wide (about 4 mm a pixel on a 10 m transect), the
# crops are 512 texels square at full resolution, and the contact sheet holds each survey's panels
# within 2400 by 600 pixels so four surveys fit on one sheet.
READABLE_WIDTH_PX = 2400
CROP_TEXELS = 512
CROPS_PER_SURVEY = 3
SHEET_WIDTH_PX = 2400
SHEET_PANEL_MAX_HEIGHT_PX = 600
# The valid box found on the coarsest overview level is grown by this many of its pixels before the
# readable level is read inside it.
COARSE_MARGIN_PX = 2
# A crop is never taken where more than 2 percent of its texels are blown out in a channel.
MAX_SATURATED_IN_CROP = 0.02
# Two crops from one page sit at least this many crop widths apart.
MIN_CROP_SPACING_BLOCKS = 2
SURROUND_RGB = (32, 32, 32)
TEXT_RGB = (232, 232, 232)
MUTED_RGB = (170, 170, 170)
FONT_PATH = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf")
TITLE_PX = 20
SMALL_PX = 15
MARGIN_PX = 16
GAP_PX = 12
LINE_GAP_PX = 6
JPEG_QUALITY = 90
JPEG_SUBSAMPLING_444 = 0
WORLD_FILE_DECIMALS = 12

NOTE_WORDS = {
    "highlight_guard": "the brightest colours already reach white, so more brightness or contrast would clip them",
    "shadow_guard": "the darkest tones would be pushed to black",
    "no_flattening": "brightening the middle tones would have needed less contrast, which the correction never applies",
    "no_tonal_range": "the survey is one flat colour with no tonal range to correct",
    "exposure_minimum": f"the exposure sits at its lower limit of {tt.EXPOSURE_MIN_STOPS:+.0f} stops",
    "exposure_maximum": f"the exposure sits at its upper limit of {tt.EXPOSURE_MAX_STOPS:+.0f} stops",
    "contrast_minimum": f"the contrast sits at its lower limit of {tt.CONTRAST_MIN}",
    "contrast_maximum": f"the contrast sits at its upper limit of {tt.CONTRAST_MAX}",
}


class TrialRefusal(RuntimeError):
    """The trial cannot start; the message says why. Nothing has been written."""


@dataclass
class Survey:
    """One survey of the output folder and what the trial found for it.

    Attributes:
        readable_id: the survey's readable id, which is also its models/ folder name.
        words: the survey in words for every picture label.
        model_dir: models/<id>/ in the source.
        mtl: the material file naming the pages.
        obj: the model's OBJ, or None when it is missing.
        pages: the texture pages in MTL order.
        ortho: the orthomosaic, or None when it is missing.
        error: why the survey cannot be processed, when it cannot.
    """

    readable_id: str
    words: str
    model_dir: Path
    mtl: Path
    obj: Optional[Path] = None
    pages: list = field(default_factory=list)
    ortho: Optional[Path] = None
    error: str = ""


# -- what the source holds ------------------------------------------------------------------------------

def now_ast() -> str:
    """The current time as YYYY-MM-DD HH:MM AST."""
    return datetime.now(AST).strftime("%Y-%m-%d %H:%M AST")


def say(message: str) -> None:
    """Print one console line with the AST time first."""
    print(f"{datetime.now(AST).strftime('%H:%M:%S')} AST {message}", flush=True)


def read_site_names(path: Path) -> dict:
    """{site code: full name} from the site code table, or {} with a console line when it cannot be read."""
    try:
        with path.open(newline="", encoding="utf-8-sig") as handle:
            rows = list(csv.DictReader(handle))
    except (OSError, csv.Error, UnicodeDecodeError) as exc:
        say(f"the site table {path} cannot be read ({exc}); labels show site codes")
        return {}
    names = {}
    for row in rows:
        code, name = (row.get("site_code") or "").strip().upper(), (row.get("site") or "").strip()
        if code and name:
            names[code] = name
    return names


def read_survey_dates(source: Path) -> dict:
    """{readable id: survey date} from the output folder's VIGIL manifest, or {} when it has none."""
    try:
        manifest = json.loads((source / MANIFEST).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    points = manifest.get("timepoints") if isinstance(manifest, dict) else None
    dates = {}
    for point in points if isinstance(points, list) else []:
        if not isinstance(point, dict):
            continue
        try:
            dates[str(point.get("label"))] = date.fromisoformat(str(point.get("date")))
        except ValueError:
            continue
    return dates


def survey_words(readable_id: str, site_names: dict, dates: dict) -> str:
    """The survey in words, for example "Meri Shoal, transect 1, 2023 annual survey (7 December 2023)".

    A site code the table does not know is shown as "site <code>"; an id that is not a readable id
    is returned as it is.
    """
    found = READABLE_ID.match(readable_id)
    if not found:
        return readable_id
    code = found.group("site").upper()
    site = site_names.get(code) or f"site {code}"
    words = (f"{site}, transect {int(found.group('transect'))}, {found.group('year')} "
             f"{SEASON_WORDS[found.group('season')]}")
    when = dates.get(readable_id)
    if when is not None:
        words += f" ({when.day} {when.strftime('%B %Y')})"
    return words


def transect_name(source: Path) -> str:
    """<SITE>_<T#> of an output folder, from its name (MRS_T1_3doutput gives MRS_T1)."""
    name = source.name
    return name[:-len(OUTPUT_SUFFIX)] if name.endswith(OUTPUT_SUFFIX) else name


def transect_words(name: str, site_names: dict) -> str:
    """A transect in words, "Meri Shoal, transect 1" for MRS_T1; the name itself when it is not <SITE>_T<n>."""
    found = TRANSECT_NAME.match(name)
    if not found:
        return name
    code = found.group("site").upper()
    return f"{site_names.get(code) or 'site ' + code}, transect {int(found.group('transect'))}"


def find_surveys(source: Path, wanted: list, site_names: dict, dates: dict) -> list:
    """Every survey under source/models/, or only the wanted ones, with its pages and orthomosaic.

    A survey whose material file is missing or broken is kept with its error, so the run reports it.

    Raises:
        TrialRefusal when there is no models/ folder, no survey, or a wanted id is not there.
    """
    models = source / "models"
    if not models.is_dir():
        raise TrialRefusal(f"{source} has no models/ folder")
    found = sorted(path.name for path in models.iterdir() if path.is_dir())
    missing = [name for name in wanted if name not in found]
    if missing:
        raise TrialRefusal(f"{models} has no survey {', '.join(missing)} (it has {', '.join(found) or 'none'})")
    surveys = []
    for name in wanted or found:
        model_dir = models / name
        survey = Survey(name, survey_words(name, site_names, dates), model_dir, model_dir / f"{name}.mtl")
        obj = model_dir / f"{name}.obj"
        survey.obj = obj if obj.is_file() else None
        ortho = source / "ortho" / name / f"{name}_ortho.tif"
        survey.ortho = ortho if ortho.is_file() else None
        try:
            survey.pages = tt.texture_pages(survey.mtl)
        except tt.ToneError as exc:
            survey.error = str(exc)
        surveys.append(survey)
    if not surveys:
        raise TrialRefusal(f"{models} holds no survey folder")
    return surveys


def skip_left_out(surveys: list, wanted: list) -> list:
    """The surveys of a default run without the timepoints an admin set aside (or lifted, not yet checked).

    Each skipped survey gets one console line. A survey a person named with
    --surveys stays: naming it is the decision. Nothing is asked of the
    registry when surveys were named.

    Raises:
        TrialRefusal: when the registry library cannot say which are left out
            (name the surveys with --surveys to skip the question), or when
            every survey is left out.
    """
    if wanted:
        return surveys
    try:
        registry_client.configure(test_run=False)
        left = registry_client.left_out_ids([survey.readable_id for survey in surveys])
    except registry_client.RegistryUnavailable as exc:
        raise TrialRefusal(f"{exc}; name the surveys with --surveys to run without that check") from exc
    for survey in surveys:
        if survey.readable_id in left:
            say(f"{survey.readable_id} is {registry_client.left_out_phrase(left[survey.readable_id])}; "
                f"the tone trial leaves it out")
    kept = [survey for survey in surveys if survey.readable_id not in left]
    if not kept:
        raise TrialRefusal("every survey in the folder is left out, so the tone trial has nothing to run")
    return kept


# -- choosing the crops --------------------------------------------------------------------------------------

class DetailScorer:
    """Scores every CROP_TEXELS square of every page by fine detail while the pages are measured.

    Detail is the mean absolute luminance step between neighbouring texels after 2 by 2 averaging
    (which tames sensor noise), as a fraction of full scale. A square holding any background texel,
    or more than MAX_SATURATED_IN_CROP blown-out texels, or cut by the page edge, is never a crop.
    """

    def __init__(self):
        """Start with no squares scored."""
        self.squares = {}

    def __call__(self, page: int, row0: int, band: np.ndarray) -> None:
        """Add one band of one page (the measure_pages observer), split where square rows change."""
        full_scale = tt.full_scale_of(band.dtype)
        mask = tt.valid_mask(band, full_scale)
        saturated = band[..., :tt.COLOUR_SAMPLES].max(axis=-1) == full_scale
        y = tt.luminance(np.ascontiguousarray(band[..., :tt.COLOUR_SAMPLES])).astype(np.float32)
        rows, cols = y.shape[0] // 2 * 2, y.shape[1] // 2 * 2
        binned = y[:rows, :cols].reshape(rows // 2, 2, cols // 2, 2).mean(axis=(1, 3))
        detail = np.zeros_like(binned)
        detail[:, :-1] += np.abs(np.diff(binned, axis=1))
        detail[:-1, :] += np.abs(np.diff(binned, axis=0))
        start = 0
        while start < band.shape[0]:
            row = row0 + start
            take = min(band.shape[0] - start, (row // CROP_TEXELS + 1) * CROP_TEXELS - row)
            self._add_rows((page, row // CROP_TEXELS), mask[start:start + take], saturated[start:start + take],
                           detail[start // 2:(start + take) // 2], full_scale)
            start += take

    def _add_rows(self, square_row: tuple, mask: np.ndarray, saturated: np.ndarray, detail: np.ndarray,
                  full_scale: int) -> None:
        """Add rows that all fall in one square row ((page, square row)) to each whole square's sums."""
        for left in range(0, mask.shape[1] - CROP_TEXELS + 1, CROP_TEXELS):
            sums = self.squares.setdefault((*square_row, left // CROP_TEXELS), [0.0, 0, 0, 0])
            sums[0] += float(detail[:, left // 2:(left + CROP_TEXELS) // 2].sum()) / full_scale
            sums[1] += mask.shape[0] * CROP_TEXELS
            sums[2] += int(np.count_nonzero(~mask[:, left:left + CROP_TEXELS]))
            sums[3] += int(np.count_nonzero(saturated[:, left:left + CROP_TEXELS]))

    def candidates(self) -> list:
        """Whole squares fit to be a crop, as (score, page, square row, square column), best first."""
        whole = CROP_TEXELS * CROP_TEXELS
        fit = [(sums[0] / (sums[1] / 4.0), *key) for key, sums in self.squares.items()
               if sums[1] == whole and sums[2] == 0 and sums[3] <= MAX_SATURATED_IN_CROP * whole]
        return sorted(fit, key=lambda item: (-item[0], item[1], item[2], item[3]))


def choose_crops(candidates: list, count: int = CROPS_PER_SURVEY) -> list:
    """The crops: the best square of each page, best pages first, then the next best squares.

    Two crops of one page are at least MIN_CROP_SPACING_BLOCKS squares apart.

    Returns:
        up to count dicts {page, row0, row1, col0, col1, detail}.
    """
    picks = []

    def far_enough(page: int, row: int, col: int) -> bool:
        """True when no pick on page sits within the minimum spacing of (row, col)."""
        return all(p != page or max(abs(r - row), abs(c - col)) >= MIN_CROP_SPACING_BLOCKS for _, p, r, c in picks)

    seen_pages = set()
    for score, page, row, col in candidates:
        if len(picks) < count and page not in seen_pages:
            picks.append((score, page, row, col))
            seen_pages.add(page)
    for score, page, row, col in candidates:
        if len(picks) >= count:
            break
        if (score, page, row, col) not in picks and far_enough(page, row, col):
            picks.append((score, page, row, col))
    return [{"page": page, "row0": row * CROP_TEXELS, "row1": (row + 1) * CROP_TEXELS, "col0": col * CROP_TEXELS,
             "col1": (col + 1) * CROP_TEXELS, "detail": round(score, 6)} for score, page, row, col in picks]


# -- the orthomosaic seen from the top ----------------------------------------------------------------------------

@dataclass
class TopDown:
    """The survey's orthomosaic cropped to the model's extent, before and after, at a readable size.

    Attributes:
        before, after: the two panels (8-bit RGB, no-data in SURROUND_RGB).
        level: the overview level read (0 is full resolution).
        level_size: (height, width) of that level.
        box: (row0, row1, col0, col1) of the valid pixels at that level, ends excluded.
        world: the preview's world file lines, or None when the orthomosaic has no GeoTIFF placement.
    """

    before: Image.Image
    after: Image.Image
    level: int
    level_size: tuple
    box: tuple
    world: Optional[list]


def choose_level(shapes: tuple, coarse_box: tuple) -> int:
    """The coarsest level on which the valid box is still at least READABLE_WIDTH_PX wide (else level 0)."""
    coarse_width = shapes[-1][1]
    box_width = coarse_box[3] - coarse_box[2]
    chosen = 0
    for level, (_, width) in enumerate(shapes):
        if box_width * width / coarse_width >= READABLE_WIDTH_PX:
            chosen = level
    return chosen


def _level_window(shape: tuple, coarse_shape: tuple, coarse_box: tuple) -> tuple:
    """The coarse valid box scaled to a level, grown by COARSE_MARGIN_PX coarse pixels a side, kept inside it.

    The margin catches a sliver of valid pixels the coarse level dropped when it was reduced.
    """
    ry, rx = shape[0] / coarse_shape[0], shape[1] / coarse_shape[1]
    grow = COARSE_MARGIN_PX
    return (max(0, int((coarse_box[0] - grow) * ry)), min(shape[0], int(np.ceil((coarse_box[1] + grow) * ry))),
            max(0, int((coarse_box[2] - grow) * rx)), min(shape[1], int(np.ceil((coarse_box[3] + grow) * rx))))


def _panel(samples: np.ndarray, mask: np.ndarray, width: int) -> Image.Image:
    """An 8-bit panel of samples, no-data painted SURROUND_RGB, scaled down to width (never up)."""
    rgb = tt.to_8bit(samples[..., :tt.COLOUR_SAMPLES])
    rgb[~mask] = SURROUND_RGB
    image = Image.fromarray(rgb, "RGB")
    if image.width > width:
        image = image.resize((width, max(1, round(image.height * width / image.width))), Image.LANCZOS)
    return image


def _world_file(geometry: Optional[tuple], box: tuple, crop_width: int, preview_width: int) -> Optional[list]:
    """World file lines placing the preview: pixel size, rotation 0, centre of the upper-left pixel."""
    if geometry is None:
        return None
    sx, sy, left, top = geometry
    factor = crop_width / preview_width
    px, py = sx * factor, sy * factor
    centre_x = left + box[2] * sx + px / 2.0
    centre_y = top - box[0] * sy - py / 2.0
    return [f"{value:.{WORLD_FILE_DECIMALS}f}" for value in (px, 0.0, 0.0, -py, centre_x, centre_y)]


def topdown(ortho: Path, lut: np.ndarray, threads: int) -> TopDown:
    """Read the orthomosaic at a reduced level, crop it to its valid pixels and render both panels.

    The coarsest overview level finds the valid box; the level chosen for READABLE_WIDTH_PX is then
    read only inside that box, tile by tile, never whole.

    Raises:
        ToneError when the orthomosaic cannot be read or holds no valid pixel.
    """
    with tt.RasterReader(ortho, threads=threads) as full:
        shapes = full.level_shapes
    coarse_level = len(shapes) - 1
    with tt.RasterReader(ortho, level=coarse_level, threads=threads) as coarse:
        coarse_box = tt.valid_bounding_box(tt.valid_mask(coarse.window(0, shapes[-1][0], 0, shapes[-1][1]),
                                                         coarse.info.full_scale))
    if coarse_box is None:
        raise tt.ToneError(f"the orthomosaic {ortho} holds no valid pixel (alpha 0 or empty everywhere)")
    level = choose_level(shapes, coarse_box)
    with tt.RasterReader(ortho, level=level, threads=threads) as reader:
        r0, r1, c0, c1 = _level_window(shapes[level], shapes[-1], coarse_box)
        samples = reader.window(r0, r1, c0, c1)
        mask = tt.valid_mask(samples, reader.info.full_scale)
        inner = tt.valid_bounding_box(mask)
        if inner is None:
            raise tt.ToneError(f"the orthomosaic {ortho} holds no valid pixel at level {level}")
        crop = samples[inner[0]:inner[1], inner[2]:inner[3]]
        crop_mask = mask[inner[0]:inner[1], inner[2]:inner[3]]
        box = (r0 + inner[0], r0 + inner[1], c0 + inner[2], c0 + inner[3])
        if crop.dtype != lut.dtype:
            raise tt.ToneError(f"the orthomosaic {ortho} is {crop.dtype} but the survey's pages are {lut.dtype}")
        before = _panel(crop, crop_mask, READABLE_WIDTH_PX)
        after = _panel(tt.apply_tone(crop, lut), crop_mask, READABLE_WIDTH_PX)
        world = _world_file(reader.geometry(), box, crop.shape[1], before.width)
    return TopDown(before, after, level, shapes[level], box, world)


# -- pictures --------------------------------------------------------------------------------------------------

def _font(size: int) -> ImageFont.ImageFont:
    """DejaVu Sans at size pixels, or Pillow's own scalable font when DejaVu is not installed."""
    try:
        return ImageFont.truetype(str(FONT_PATH), size)
    except OSError:
        return ImageFont.load_default(size)


def _wrapped(text: str, font: ImageFont.ImageFont, width: int) -> list:
    """text broken into lines no wider than width pixels."""
    measure = ImageDraw.Draw(Image.new("RGB", (1, 1)))
    lines, current = [], ""
    for word in text.split():
        trial = f"{current} {word}".strip()
        if current and measure.textlength(trial, font=font) > width:
            lines.append(current)
            current = word
        else:
            current = trial
    return lines + ([current] if current else [])


def text_block(lines: list, width: int) -> Image.Image:
    """A strip of width pixels holding (text, size, colour) lines, wrapped, on the surround colour."""
    rendered = []
    for text, size, colour in lines:
        font = _font(size)
        rendered.extend((part, font, colour, size) for part in _wrapped(text, font, width - 2 * MARGIN_PX))
    height = sum(size + LINE_GAP_PX for _, _, _, size in rendered) + LINE_GAP_PX
    block = Image.new("RGB", (width, height), SURROUND_RGB)
    draw = ImageDraw.Draw(block)
    y = LINE_GAP_PX
    for part, font, colour, size in rendered:
        draw.text((MARGIN_PX, y), part, font=font, fill=colour)
        y += size + LINE_GAP_PX
    return block


def stack(images: list, width: int) -> Image.Image:
    """images one above another on a surround-coloured sheet width pixels wide, each centred."""
    height = sum(image.height for image in images)
    sheet = Image.new("RGB", (width, height), SURROUND_RGB)
    y = 0
    for image in images:
        sheet.paste(image, ((width - image.width) // 2, y))
        y += image.height
    return sheet


def spacer(width: int, height: int = GAP_PX) -> Image.Image:
    """An empty surround-coloured strip."""
    return Image.new("RGB", (width, height), SURROUND_RGB)


def fit(image: Image.Image, width: int, height: Optional[int] = None) -> Image.Image:
    """image scaled down to fit width (and height when given), never up."""
    scale = min(1.0, width / image.width, (height / image.height) if height else 1.0)
    if scale >= 1.0:
        return image
    return image.resize((max(1, round(image.width * scale)), max(1, round(image.height * scale))), Image.LANCZOS)


def correction_words(curve: tt.ToneCurve) -> str:
    """One sentence on what the curve did to the survey, and what held it back."""
    reasons = [NOTE_WORDS[name] for name in curve.limited_by + curve.bounds_reached if name in NOTE_WORDS]
    if curve.is_identity:
        return "Unchanged: " + ("; ".join(reasons) if reasons else "the survey already meets the targets") + "."
    text = f"Corrected: exposure {curve.exposure_stops:+.2f} stops, contrast {curve.contrast_factor:.3f}"
    return text + (f" (held back because {'; '.join(reasons)})." if reasons else ".")


def survey_block(words: str, curve: tt.ToneCurve, view: TopDown, width: int,
                 panel_height: Optional[int]) -> Image.Image:
    """The labelled top-down picture of one survey: the survey in words, before above after."""
    before = fit(view.before, width - 2 * MARGIN_PX, panel_height)
    after = fit(view.after, width - 2 * MARGIN_PX, panel_height)
    header = text_block([(words, TITLE_PX, TEXT_RGB), (correction_words(curve), SMALL_PX, MUTED_RGB)], width)
    return stack([header, text_block([("Before", SMALL_PX, MUTED_RGB)], width), before,
                  text_block([("After", SMALL_PX, MUTED_RGB)], width), after, spacer(width, MARGIN_PX)], width)


def crop_picture(words: str, number: int, crop: dict, page_count: int, before: np.ndarray,
                 after: np.ndarray) -> Image.Image:
    """One full-resolution texture crop: the survey in words, then before beside after."""
    left = Image.fromarray(tt.to_8bit(before[..., :tt.COLOUR_SAMPLES]), "RGB")
    right = Image.fromarray(tt.to_8bit(after[..., :tt.COLOUR_SAMPLES]), "RGB")
    width = left.width + right.width + GAP_PX + 2 * MARGIN_PX
    where = (f"Texture crop {number} of {CROPS_PER_SURVEY} at full resolution: page {crop['page'] + 1} of "
             f"{page_count}, {crop['row1'] - crop['row0']} by {crop['col1'] - crop['col0']} texels. "
             f"Before on the left, after on the right.")
    header = text_block([(words, TITLE_PX, TEXT_RGB), (where, SMALL_PX, MUTED_RGB)], width)
    pair = Image.new("RGB", (width, left.height), SURROUND_RGB)
    pair.paste(left, (MARGIN_PX, 0))
    pair.paste(right, (MARGIN_PX + left.width + GAP_PX, 0))
    return stack([header, pair, spacer(width, MARGIN_PX)], width)


# -- writing -------------------------------------------------------------------------------------------------------

def _part(path: Path) -> Path:
    """A unique temporary name beside path."""
    return path.with_name(f".{path.name}.{uuid.uuid4().hex}.part")


def save_jpeg(image: Image.Image, path: Path) -> None:
    """Write image as a JPEG (quality JPEG_QUALITY, full colour resolution), whole or not at all."""
    part = _part(path)
    try:
        image.save(part, "JPEG", quality=JPEG_QUALITY, subsampling=JPEG_SUBSAMPLING_444)
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)


def save_text(text: str, path: Path) -> None:
    """Write text to path, whole or not at all."""
    part = _part(path)
    try:
        part.write_text(text, encoding="utf-8")
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)


def link_or_copy_model_files(survey: Survey, model_out: Path) -> dict:
    """Copy the MTL and link the source OBJ beside the adjusted pages, so model/ opens as the adjusted model."""
    part = _part(model_out / survey.mtl.name)
    try:
        shutil.copyfile(survey.mtl, part)
        os.replace(part, model_out / survey.mtl.name)
    finally:
        part.unlink(missing_ok=True)
    record = {"mtl": f"model/{survey.mtl.name}", "obj_link": None}
    if survey.obj is not None:
        link = _part(model_out / survey.obj.name)
        os.symlink(survey.obj, link)
        os.replace(link, model_out / survey.obj.name)
        record["obj_link"] = f"model/{survey.obj.name} -> {survey.obj}"
    return record


def tool_commit() -> str:
    """The short commit of this clone, so tone.json says which code made it ("unknown" when git cannot say)."""
    try:
        done = subprocess.run(["git", "-C", str(SRC.parent), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=30, check=False,
                              stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return done.stdout.strip() if done.returncode == 0 and done.stdout.strip() else "unknown"


# -- one survey -------------------------------------------------------------------------------------------------------

def _measure(survey: Survey, threads: int) -> tuple:
    """Measure the survey's pages, scoring crop squares in the same pass; return (stats, curve, scorer)."""
    scorer = DetailScorer()
    histogram = tt.measure_pages(survey.pages, threads=threads, observer=scorer)
    measured = histogram.stats()
    return measured, tt.solve_tone(measured), scorer


def _write_pages(survey: Survey, lut: np.ndarray, model_out: Path, threads: int) -> tuple:
    """Write every adjusted page; return (page records, stats of the adjusted texels)."""
    after = tt.ToneHistogram(tt.full_scale_of(lut.dtype))

    def observe(page_number: int, row0: int, before: np.ndarray, adjusted: np.ndarray) -> None:
        """Count the adjusted texels of each page's full image under the source's valid mask."""
        if page_number == 0:
            after.add(adjusted, mask=tt.valid_mask(before, after.full_scale))

    records = []
    for page in survey.pages:
        written = tt.write_toned_tiff(page, model_out / page.name, lut, threads=threads, observer=observe)
        records.append({"page": page.name, "adjusted": f"model/{page.name}", "bytes": written["bytes"]})
    return records, after.stats()


def _crop_pictures(survey: Survey, crops: list, model_out: Path, out_dir: Path, threads: int) -> list:
    """Write one before-and-after picture per crop, the after read back from the written page."""
    names = []
    for number, crop in enumerate(crops, start=1):
        page = survey.pages[crop["page"]]
        window = (crop["row0"], crop["row1"], crop["col0"], crop["col1"])
        with tt.RasterReader(page, threads=threads) as source, \
                tt.RasterReader(model_out / page.name, threads=threads) as adjusted:
            picture = crop_picture(survey.words, number, crop, len(survey.pages), source.window(*window),
                                   adjusted.window(*window))
        name = f"{survey.readable_id}_crop{number}_before_after.jpg"
        save_jpeg(picture, out_dir / name)
        names.append(name)
    return names


def _ortho_outputs(survey: Survey, curve: tt.ToneCurve, lut: np.ndarray, out_dir: Path,
                   threads: int) -> tuple:
    """Write the adjusted preview, its world file and the top-down picture; return (record, view)."""
    view = topdown(survey.ortho, lut, threads)
    preview = f"{survey.readable_id}_preview.jpg"
    save_jpeg(view.after, out_dir / preview)
    record = {"source": str(survey.ortho), "level": view.level, "level_size": list(view.level_size),
              "valid_box_at_level": list(view.box), "preview": preview,
              "preview_size": [view.after.width, view.after.height], "world_file": None}
    if view.world is not None:
        world = f"{survey.readable_id}_preview.jgw"
        save_text("\n".join(view.world) + "\n", out_dir / world)
        record["world_file"] = world
    picture = f"{survey.readable_id}_topdown_before_after.jpg"
    save_jpeg(survey_block(survey.words, curve, view, READABLE_WIDTH_PX + 2 * MARGIN_PX, None), out_dir / picture)
    record["picture"] = picture
    return record, view


def _tone_record(survey: Survey, source: Path) -> dict:
    """The parts of tone.json known before any work: who, what, the method's targets and limits."""
    return {
        "schema": TONE_SCHEMA, "readable_id": survey.readable_id, "survey": survey.words, "written_at": now_ast(),
        "source_folder": str(source), "tool": {"file": "tools/texture_tone_trial.py", "commit": tool_commit()},
        "method": {
            "curve": "VIGIL exposure then contrast (display_lut_rgb, unit gains) at the pages' bit depth",
            "low": {"luminance_percentile": tt.LOW_PERCENTILE, "target": tt.TARGET_LOW},
            "median": {"luminance_percentile": tt.MEDIAN_PERCENTILE, "target": tt.TARGET_MEDIAN},
            "high": {"luminance_percentile": tt.HIGH_PERCENTILE, "target": tt.TARGET_HIGH},
            "highlight_guard": {"brightest_channel_percentile": tt.HIGHLIGHT_GUARD_PERCENTILE, "limit": 1.0},
            "shadow_guard": {"luminance_percentile": tt.SHADOW_GUARD_PERCENTILE, "limit": 0.0},
            "minimum_slope": tt.MIN_SLOPE,
            "exposure_range_stops": [tt.EXPOSURE_MIN_STOPS, tt.EXPOSURE_MAX_STOPS],
            "contrast_range": [tt.CONTRAST_MIN, tt.CONTRAST_MAX],
            "background": f"alpha 0, or every channel at or below {tt.BACKGROUND_MAX_FRACTION:.6f} of full scale",
        },
        "pages": [{"page": page.name} for page in survey.pages],
    }


def run_survey(survey: Survey, source: Path, out_root: Path, threads: int) -> tuple:
    """Measure, correct and picture one survey; return (finished, top-down view or None, curve or None).

    Every outcome, an error included, is written to <out_root>/<id>/tone.json.
    """
    out_dir = out_root / survey.readable_id
    model_out = out_dir / "model"
    model_out.mkdir(parents=True, exist_ok=True)
    record = _tone_record(survey, source)
    view, curve, finished = None, None, False
    try:
        if survey.error:
            raise tt.ToneError(survey.error)
        say(f"{survey.readable_id}: measuring {len(survey.pages)} texture pages")
        measured, curve, scorer = _measure(survey, threads)
        record.update(before=measured.as_dict(), curve=curve.as_dict(), bound_reached=bool(curve.bounds_reached),
                      notes=[NOTE_WORDS[n] for n in curve.limited_by + curve.bounds_reached if n in NOTE_WORDS],
                      predicted_after={k: round(curve.predict(getattr(measured, k)), 6)
                                       for k in ("low", "median", "high", "highlight_guard", "shadow_guard")})
        say(f"{survey.readable_id}: {correction_words(curve)}")
        lut = curve.lut(np.uint8 if measured.full_scale == tt.full_scale_of(np.uint8) else np.uint16)
        record["pages"], adjusted = _write_pages(survey, lut, model_out, threads)
        record["after"] = adjusted.as_dict()
        record["model_files"] = link_or_copy_model_files(survey, model_out)
        say(f"{survey.readable_id}: wrote {len(record['pages'])} adjusted pages "
            f"({sum(p['bytes'] for p in record['pages']) / 1e9:.2f} GB)")
        crops = choose_crops(scorer.candidates())
        record["crops"] = [dict(crop, page=survey.pages[crop["page"]].name) for crop in crops]
        record["crop_pictures"] = _crop_pictures(survey, crops, model_out, out_dir, threads)
        if survey.ortho is None:
            raise tt.ToneError(f"the survey has no orthomosaic at ortho/{survey.readable_id}/{survey.readable_id}_ortho.tif")
        record["orthomosaic"], view = _ortho_outputs(survey, curve, lut, out_dir, threads)
        finished = len(crops) == CROPS_PER_SURVEY
        if not finished:
            record["error"] = f"only {len(crops)} of {CROPS_PER_SURVEY} crop squares are free of background"
        say(f"{survey.readable_id}: pictures written to {out_dir}")
    except tt.ToneError as exc:
        record["error"] = str(exc)
        say(f"{survey.readable_id}: not finished: {exc}")
    save_text(json.dumps(record, indent=2) + "\n", out_dir / "tone.json")
    return finished, view, curve


def contact_sheet(name: str, title: str, done: list, out_root: Path) -> Optional[Path]:
    """Write <name>_tone_overview.jpg from every survey that has a top-down view; None when none has.

    Parameters:
        name: <SITE>_<T#>, the file name's start.
        title: the transect in words, for the heading.
        done: (survey, top-down view or None, curve or None) for every survey run.
        out_root: the trial's output folder.
    """
    blocks = [survey_block(survey.words, curve, view, SHEET_WIDTH_PX, SHEET_PANEL_MAX_HEIGHT_PX)
              for survey, view, curve in done if view is not None and curve is not None]
    if not blocks:
        return None
    heading = text_block([(f"{title}: brightness and contrast trial", TITLE_PX + 4, TEXT_RGB),
                          ("Each survey seen from the top, before (upper) and after (lower) its one exposure and "
                           "contrast correction.", SMALL_PX, MUTED_RGB)], SHEET_WIDTH_PX)
    path = out_root / f"{name}_tone_overview.jpg"
    save_jpeg(stack([heading] + blocks, SHEET_WIDTH_PX), path)
    return path


# -- the command line ---------------------------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    """The command line."""
    parser = argparse.ArgumentParser(description="Trial one brightness and contrast correction per survey of a "
                                                 "Voyager 2 output folder, read only, writing elsewhere.")
    parser.add_argument("source", help="the Voyager 2 output folder <SITE>_<T#>_3doutput (only read)")
    parser.add_argument("output", help="the folder the trial writes into (outside the source)")
    parser.add_argument("--surveys", default="", help="readable ids, comma separated (default: every survey except those an admin set aside)")
    parser.add_argument("--threads", type=int, default=tt.DEFAULT_THREADS,
                        help=f"decoding and compression threads, 1 to {tt.MAX_THREADS} (default {tt.DEFAULT_THREADS})")
    parser.add_argument("--site-table", default="", help="site code table with site and site_code columns "
                                                          "(default: the platform's, under VICARIUS_ROOT)")
    parser.add_argument("--dry-run", action="store_true", help="list what the trial would do and write nothing")
    return parser


def check_folders(source: Path, output: Path) -> None:
    """Refuse a missing source, or an output that is the source, inside it, or a file.

    Raises:
        TrialRefusal saying which.
    """
    if not source.is_dir():
        raise TrialRefusal(f"the source {source} is not a folder")
    resolved_source, resolved_output = source.resolve(), output.resolve()
    if resolved_output == resolved_source or resolved_source in resolved_output.parents:
        raise TrialRefusal(f"the output {output} is inside the source {source}, which the trial only reads")
    if output.exists() and not output.is_dir():
        raise TrialRefusal(f"the output {output} exists and is not a folder")


def describe(surveys: list, source: Path, output: Path, threads: int) -> None:
    """Print what a run would read and write (the dry run)."""
    say(f"source (read only): {source}")
    say(f"output: {output}{'' if output.exists() else ' (would be created)'}; threads {threads}")
    total = 0
    for survey in surveys:
        say(f"{survey.readable_id}: {survey.words}")
        if survey.error:
            say(f"  cannot be processed: {survey.error}")
            continue
        sizes = sum(page.stat().st_size for page in survey.pages)
        total += sizes
        try:
            with tt.RasterReader(survey.pages[0]) as first:
                layout = f"{first.info.width} by {first.info.height}, {first.info.dtype.itemsize * 8}-bit, " \
                         f"{'RGBA' if first.info.has_alpha else 'RGB'}"
        except tt.ToneError as exc:
            layout = f"unreadable first page ({exc})"
        say(f"  texture pages: {len(survey.pages)} ({layout}; {sizes / 1e9:.2f} GB as delivered)")
        say(f"  orthomosaic: {survey.ortho if survey.ortho else 'missing, so no preview and no top-down picture'}")
        say(f"  would write {output / survey.readable_id}: model/ ({len(survey.pages)} adjusted pages, the MTL, "
            f"a link to the OBJ), {survey.readable_id}_preview.jpg and .jgw, "
            f"{survey.readable_id}_topdown_before_after.jpg, {CROPS_PER_SURVEY} crop pictures, tone.json")
    say(f"would write {output / (transect_name(source) + '_tone_overview.jpg')}")
    say(f"disk needed: about {total / 1e9:.1f} GB for the adjusted pages; dry run, nothing written")


def main(argv: Optional[list] = None) -> int:
    """Parse, validate, then describe (dry run) or run the trial; return the exit code."""
    args = build_parser().parse_args(argv)
    source, output = Path(args.source), Path(args.output)
    try:
        tt.check_threads(args.threads)
        check_folders(source, output)
        site_table = Path(args.site_table) if args.site_table else locations.vicarius_root().joinpath(*SITE_TABLE_REL)
        site_names = read_site_names(site_table)
        wanted = [name.strip() for name in args.surveys.split(",") if name.strip()]
        surveys = skip_left_out(find_surveys(source, wanted, site_names, read_survey_dates(source)), wanted)
    except (TrialRefusal, tt.ToneError) as exc:
        say(f"refused: {exc}")
        return EXIT_REFUSED
    if args.dry_run:
        describe(surveys, source, output, args.threads)
        return EXIT_OK
    output.mkdir(parents=True, exist_ok=True)
    done, finished_all = [], True
    for number, survey in enumerate(surveys, start=1):
        say(f"survey {number} of {len(surveys)}: {survey.readable_id}")
        finished, view, curve = run_survey(survey, source, output, args.threads)
        finished_all &= finished
        done.append((survey, view, curve))
        say(f"Step {number} complete")
    name = transect_name(source)
    sheet = contact_sheet(name, transect_words(name, site_names), done, output)
    say(f"contact sheet: {sheet if sheet else 'none (no survey has a top-down view)'}")
    say(f"{sum(1 for s, v, c in done if v is not None)} of {len(surveys)} surveys have pictures; "
        f"{'all finished' if finished_all else 'some not finished, see their tone.json'}")
    return EXIT_OK if finished_all and sheet else EXIT_INCOMPLETE


if __name__ == "__main__":
    sys.exit(main())
