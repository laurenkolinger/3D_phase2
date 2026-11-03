"""
Module: src/texture_tone.py
Purpose: One brightness and contrast correction per Voyager 2 survey,
    measured from the valid texels of every texture page of the survey and
    applied in exactly the same way to every page and to the survey's
    orthomosaic, so no seam appears between pages and the products of one
    survey keep one look. The correction is VIGIL's exposure then contrast
    curve (tagfab/enhance/lut.py display_lut_rgb with unit gains, which
    VANGUARD carries byte for byte as vanguard/enhance/lut.py), evaluated at
    the raster's own bit depth and applied to the red, green and blue samples
    alike, so hue is kept and white balance is not touched. Rasters are read
    and written in bands of rows, decoding only the strips or tiles a band
    touches, so an 8192 by 8192 texture page or a 100,000 by 28,000
    orthomosaic is never held whole in memory.
Inputs: texture pages (8- or 16-bit RGB or RGBA TIFF, strips or tiles, the
    empty atlas background zero) named by a model's MTL file, and
    orthomosaics (tiled RGBA BigTIFF whose overview levels follow the full
    resolution image).
Outputs: ToneStats (what a survey measures), ToneCurve (the exposure and
    contrast chosen and the limits that held it back), lookup tables, and
    adjusted TIFF copies written only to the destination a caller names.
Environment: the curve and statistics (tone_lut, ToneCurve, ToneStats,
    apply_tone, valid_mask, luminance, to_8bit, valid_bounding_box) need only
    numpy, so this module imports cleanly anywhere numpy is present,
    including Metashape's own Python 3.9 (step2_export.py's preview step
    applies a survey's already-chosen curve there, in memory, without
    reading or writing any TIFF). Reading and writing TIFF pages
    (RasterReader, write_toned_tiff and everything that calls them) needs
    tifffile and imagecodecs too; those two are imported lazily, on first
    use, by _tiff_backend, and are only ever present in the conda
    environment /home/bizon/anaconda3/envs/vicarius-vanguard. Metashape's
    own Python never reaches that lazy import.
"""
from __future__ import annotations

import os
import re
import sys
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterator, Optional

import numpy as np

_tifffile = None
_imagecodecs = None


def _tiff_backend() -> tuple:
    """Import tifffile and imagecodecs on first use; cached after that.

    Most of this module (the curve, the statistics, apply_tone) is plain
    numpy and works in any Python that has numpy, Metashape's own included.
    Only reading and writing TIFF pages needs tifffile and imagecodecs, so
    that import is deferred to here instead of running at module load,
    where it would make the whole module unimportable inside Metashape.

    Returns:
        (tifffile module, imagecodecs module).

    Raises:
        ToneError: naming this interpreter and the environment that has
            both packages, when either cannot be imported.
    """
    global _tifffile, _imagecodecs
    if _tifffile is None:
        try:
            import imagecodecs as _ic
            import tifffile as _tf
        except ImportError as exc:
            raise ToneError(
                f"reading or writing a TIFF page needs tifffile and imagecodecs, which this Python "
                f"({sys.executable}) does not have; run this step under an interpreter that has them, for "
                f"example the vicarius-vanguard conda environment") from exc
        _tifffile, _imagecodecs = _tf, _ic
    return _tifffile, _imagecodecs


# -- the curve --------------------------------------------------------------------------------------
# VIGIL's sliders run from -3 to +3 stops and from 0.5 to 2.0 contrast (tagfab/gui/compare.py, the
# same ranges VANGUARD enforces as D24 in vanguard/views.py). The automatic correction keeps the
# whole contrast range and two thirds of the exposure range: a texture that needs more than a four
# times gain or cut was badly exposed at capture, amplifying it further mostly amplifies noise, and a
# person should look at it, so reaching either limit is flagged.
EXPOSURE_MIN_STOPS = -2.0
EXPOSURE_MAX_STOPS = 2.0
CONTRAST_MIN = 0.5
CONTRAST_MAX = 2.0
# The solver tries every pair on this grid; 0.01 stop is a 0.7 percent gain step, finer than the eye
# separates and ten times finer than VIGIL's slider.
EXPOSURE_STEP_STOPS = 0.01
CONTRAST_STEP = 0.005
GRID_DECIMALS = 6
# VIGIL's contrast pivots on mid-grey, max / 2 of the sample type (127.5 of 255, 32767.5 of 65535).
CONTRAST_PIVOT = 0.5

# -- what is measured ---------------------------------------------------------------------------------
# Rec. 601 luminance weights, the ones VIGIL's lut.py uses (_LUMA), in parts per thousand so the sum
# is exact integer arithmetic.
LUMA_PER_MILLE = (299, 587, 114)
LUMA_DIVISOR = 1000
# The empty atlas background Metashape leaves between texture charts is zero. A texel whose
# brightest channel is at or below 2/255 of full scale (514 of 65535) is taken as background, which
# also catches compression noise on that background; on the MRS T1 surveys no reef texel is that
# dark (the darkest real texels start near 8/255).
BACKGROUND_MAX_FRACTION = 2.0 / 255.0
# The dark end, the middle and the bright end of a survey's brightness are its 1st, 50th and 99th
# luminance percentiles: the 1 percent at either end (specular glints, deep holes) never decides the
# curve.
LOW_PERCENTILE = 1.0
MEDIAN_PERCENTILE = 50.0
HIGH_PERCENTILE = 99.0
# Guards. At most 0.5 percent of a survey's texels may be pushed past white in any colour channel
# (white and bleached coral keep their detail, and a clipped channel would change a texel's hue),
# and at most 0.5 percent may be pushed to black.
HIGHLIGHT_GUARD_PERCENTILE = 99.5
SHADOW_GUARD_PERCENTILE = 0.5

# -- where the curve should put them ----------------------------------------------------------------
# The dark end goes near black with detail left (4 percent), the bright end near white with room for
# the colour channels that sit above luminance (93 percent), and the middle to 42 percent: a
# well-exposed photograph puts mid-grey near 46 percent in display values, and an underwater reef
# reads naturally a little darker.
TARGET_LOW = 0.04
TARGET_MEDIAN = 0.42
TARGET_HIGH = 0.93
MEDIAN_WEIGHT = 1.0
# The correction never flattens a survey: lifting dark middle tones by lowering contrast washes out
# the shadows, so the overall slope of the curve is at least 1.
MIN_SLOPE = 1.0
# A survey whose dark and bright ends lie within 2 percent of full scale of each other is one flat
# colour (a blank or blown-out page); it is left unchanged.
MIN_TONAL_RANGE = 0.02
# Two objective values closer than this are the same fit; the tie-break prefers the smaller change.
OBJECTIVE_TOLERANCE = 1e-9
TIE_BREAK_WEIGHT = 1e-12
GUARD_TOLERANCE = 1e-9

# -- reading and writing ----------------------------------------------------------------------------
SUPPORTED_DTYPES = (np.dtype(np.uint8), np.dtype(np.uint16))
COLOUR_SAMPLES = 3
ALPHA_SAMPLES = 4
PHOTOMETRIC_RGB = 2
PLANAR_CONTIG = 1
BAND_ROWS = 256
DEFAULT_THREADS = 8
MAX_THREADS = 16
OUTPUT_COMPRESSION = "lzw"
# Adjusted copies are always little endian, the byte order Metashape and this machine use.
OUTPUT_BYTEORDER = "<"
PART_SUFFIX = ".part"
# Descriptive tags copied from a source page to its adjusted copy: ImageDescription, Orientation,
# Software, DateTime, Artist, the GeoTIFF tags and GDAL's metadata and nodata tags. Every structural
# tag (size, samples, compression, offsets) is written fresh by tifffile.
COPIED_TAG_CODES = (270, 274, 305, 306, 315, 33550, 33922, 34264, 34735, 34736, 34737, 42112, 42113)
MODEL_PIXEL_SCALE_TAG = 33550
MODEL_TIEPOINT_TAG = 33922
DECODE_ERRORS = (OSError, ValueError, RuntimeError, EOFError)
MAP_KD = re.compile(r"^\s*map_Kd\s+(?P<name>.+?)\s*$")


class ToneError(ValueError):
    """A raster, page list or value the tone step cannot use; the message names what and why."""


# -- small helpers ------------------------------------------------------------------------------------

def check_threads(threads: object) -> int:
    """Return threads as an int between 1 and MAX_THREADS.

    Raises:
        ToneError when threads is not an integer in that range.
    """
    if isinstance(threads, bool) or not isinstance(threads, int) or not 1 <= threads <= MAX_THREADS:
        raise ToneError(f"threads must be a whole number from 1 to {MAX_THREADS}, got {threads!r}")
    return threads


def _check_dtype(dtype: object) -> np.dtype:
    """Return dtype as a numpy dtype when it is uint8 or uint16.

    Raises:
        ToneError for any other sample type.
    """
    try:
        resolved = np.dtype(dtype)
    except TypeError as exc:
        raise ToneError(f"{dtype!r} is not a sample type: {exc}") from exc
    if resolved not in SUPPORTED_DTYPES:
        raise ToneError(f"samples must be 8- or 16-bit unsigned integers, got {resolved}")
    return resolved


def _finite_number(name: str, value: object) -> float:
    """Return value as a float when it is a finite real number.

    Raises:
        ToneError naming the parameter otherwise.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
        raise ToneError(f"{name} must be a number, got {value!r}")
    number = float(value)
    if not np.isfinite(number):
        raise ToneError(f"{name} must be finite, got {value!r}")
    return number


def full_scale_of(dtype: object) -> int:
    """The largest sample value of an 8- or 16-bit sample type (255 or 65535)."""
    return int(np.iinfo(_check_dtype(dtype)).max)


def background_threshold(full_scale: int) -> int:
    """The brightest-channel value at or below which a texel counts as empty background."""
    return int(round(full_scale * BACKGROUND_MAX_FRACTION))


def _check_block(block: object) -> np.ndarray:
    """Return block when it is an (rows, columns, 3 or 4) array of 8- or 16-bit samples.

    Raises:
        ToneError describing the shape or type that is wrong.
    """
    if not isinstance(block, np.ndarray):
        raise ToneError(f"a block of texels must be a numpy array, got {type(block).__name__}")
    if block.ndim != 3 or block.shape[-1] not in (COLOUR_SAMPLES, ALPHA_SAMPLES):
        raise ToneError(f"a block of texels must have shape (rows, columns, 3 or 4), got {block.shape}")
    _check_dtype(block.dtype)
    return block


# -- the curve ----------------------------------------------------------------------------------------

def tone_lut(exposure_stops: float, contrast_factor: float, dtype: object) -> np.ndarray:
    """Build the lookup table of VIGIL's exposure then contrast curve over every code value of dtype.

    The arithmetic is VIGIL's own (tagfab/enhance/exposure.py and contrast.py): multiply by
    2 ** stops in float32, clip to the type's range and truncate; then (x - max / 2) * factor
    + max / 2 in float32, clip and truncate. At 8 bits each table equals one column of
    display_lut_rgb(stops, factor) with unit gains, bit for bit; at 16 bits it is the same
    curve with 65536 entries, so no precision is lost.

    Parameters:
        exposure_stops: the exposure in stops (0 leaves exposure alone).
        contrast_factor: the contrast factor (1 leaves contrast alone).
        dtype: numpy.uint8 or numpy.uint16.
    Returns:
        an array of full_scale + 1 values of dtype, indexed by input value.
    Raises:
        ToneError for a non-finite parameter, a contrast factor at or below zero, or another type.
    """
    sample_type = _check_dtype(dtype)
    stops = _finite_number("exposure_stops", exposure_stops)
    factor = _finite_number("contrast_factor", contrast_factor)
    if factor <= 0.0:
        raise ToneError(f"contrast_factor must be above zero, got {contrast_factor!r}")
    info = np.iinfo(sample_type)
    ramp = np.arange(int(info.max) + 1, dtype=sample_type)
    if stops == 0.0:
        exposed = ramp.copy()
    else:
        scaled = ramp.astype(np.float32) * (2.0 ** stops)
        exposed = np.clip(scaled, info.min, info.max).astype(sample_type)
    if factor == 1.0:
        return exposed
    mid = info.max / 2.0
    contrasted = (exposed.astype(np.float32) - mid) * factor + mid
    return np.clip(contrasted, info.min, info.max).astype(sample_type)


@dataclass(frozen=True)
class ToneCurve:
    """One survey's correction: VIGIL's exposure and contrast pair and what held it back.

    Attributes:
        exposure_stops: exposure in stops, EXPOSURE_MIN_STOPS to EXPOSURE_MAX_STOPS.
        contrast_factor: contrast factor, CONTRAST_MIN to CONTRAST_MAX.
        bounds_reached: the limits of exposure or contrast the correction sits on
            ("exposure_minimum", "exposure_maximum", "contrast_minimum", "contrast_maximum").
        limited_by: the guards that kept the correction from fitting the targets better
            ("highlight_guard", "shadow_guard", "no_flattening", "no_tonal_range").
    """

    exposure_stops: float
    contrast_factor: float
    bounds_reached: tuple = ()
    limited_by: tuple = ()

    @property
    def slope(self) -> float:
        """How many times the curve stretches the spread of tones (contrast times 2 ** stops)."""
        return self.contrast_factor * 2.0 ** self.exposure_stops

    @property
    def offset(self) -> float:
        """Where the curve sends black, as a fraction of full scale, before clipping."""
        return CONTRAST_PIVOT * (1.0 - self.contrast_factor)

    @property
    def is_identity(self) -> bool:
        """True when the curve changes nothing."""
        return self.exposure_stops == 0.0 and self.contrast_factor == 1.0

    def predict(self, fraction: float) -> float:
        """Where the curve sends a value (a fraction of full scale), clipped to 0 to 1."""
        return float(min(1.0, max(0.0, self.slope * fraction + self.offset)))

    def lut(self, dtype: object) -> np.ndarray:
        """The lookup table of this curve for dtype (see tone_lut)."""
        return tone_lut(self.exposure_stops, self.contrast_factor, dtype)

    def as_dict(self) -> dict:
        """The curve as plain JSON values, with the slope and black offset it implies."""
        record = asdict(self)
        record["bounds_reached"] = list(self.bounds_reached)
        record["limited_by"] = list(self.limited_by)
        record["slope"] = round(self.slope, 6)
        record["black_offset"] = round(self.offset, 6)
        return record


# -- measuring ----------------------------------------------------------------------------------------

def valid_mask(block: np.ndarray, full_scale: int) -> np.ndarray:
    """True for every texel that is not empty background.

    A texel is background when its alpha is 0 (when the block has alpha) or when its brightest
    colour channel is at or below background_threshold(full_scale).

    Parameters:
        block: (rows, columns, 3 or 4) samples.
        full_scale: 255 or 65535, the block's sample range.
    Returns:
        a (rows, columns) boolean array.
    """
    _check_block(block)
    mask = block[..., :COLOUR_SAMPLES].max(axis=-1) > background_threshold(full_scale)
    if block.shape[-1] == ALPHA_SAMPLES:
        mask &= block[..., COLOUR_SAMPLES] > 0
    return mask


def luminance(rgb: np.ndarray) -> np.ndarray:
    """Rec. 601 luminance of (..., 3) integer samples, rounded to the nearest code value.

    The weights are LUMA_PER_MILLE; the arithmetic is in 32-bit integers, so 16-bit samples never
    overflow.

    Returns:
        an array of rgb's dtype with the last axis removed.
    """
    if not isinstance(rgb, np.ndarray) or rgb.shape[-1] != COLOUR_SAMPLES:
        raise ToneError(f"luminance needs (..., 3) samples, got {getattr(rgb, 'shape', type(rgb).__name__)}")
    sample_type = _check_dtype(rgb.dtype)
    total = np.full(rgb.shape[:-1], LUMA_DIVISOR // 2, dtype=np.uint32)
    for channel, weight in enumerate(LUMA_PER_MILLE):
        total += rgb[..., channel].astype(np.uint32) * np.uint32(weight)
    return (total // LUMA_DIVISOR).astype(sample_type)


def histogram_percentile(counts: np.ndarray, percentile: float) -> int:
    """The smallest code value whose cumulative count reaches percentile of the total.

    This is numpy.percentile's "inverted_cdf" method read from a histogram, so the percentiles of
    a quarter of a billion texels need no sorting and no copy of the texels.

    Raises:
        ToneError for an empty histogram or a percentile outside 0 to 100.
    """
    q = _finite_number("percentile", percentile)
    if not 0.0 <= q <= 100.0:
        raise ToneError(f"percentile must be from 0 to 100, got {percentile!r}")
    cumulative = np.cumsum(counts)
    total = int(cumulative[-1]) if cumulative.size else 0
    if total <= 0:
        raise ToneError("a percentile of an empty histogram is undefined")
    rank = max(q / 100.0 * total, np.nextafter(0.0, 1.0))
    return int(np.searchsorted(cumulative, rank, side="left"))


@dataclass(frozen=True)
class ToneStats:
    """What one survey's valid texels measure, every level a fraction of full scale.

    Attributes:
        full_scale: 255 or 65535.
        texels: every texel read, background included.
        valid_texels: texels that are not background.
        low, median, high: luminance at LOW_PERCENTILE, MEDIAN_PERCENTILE and HIGH_PERCENTILE.
        shadow_guard: luminance at SHADOW_GUARD_PERCENTILE.
        highlight_guard: the brightest colour channel at HIGHLIGHT_GUARD_PERCENTILE.
        saturated_fraction: share of valid texels with a colour channel at full scale.
        black_fraction: share of valid texels whose luminance is 0.
    """

    full_scale: int
    texels: int
    valid_texels: int
    low: float
    median: float
    high: float
    shadow_guard: float
    highlight_guard: float
    saturated_fraction: float
    black_fraction: float

    def as_dict(self) -> dict:
        """The statistics as plain JSON values, levels rounded to six decimals."""
        record = asdict(self)
        for key in ("low", "median", "high", "shadow_guard", "highlight_guard",
                    "saturated_fraction", "black_fraction"):
            record[key] = round(record[key], 6)
        return record


class ToneHistogram:
    """Running counts of a survey's valid texels by luminance and by brightest colour channel."""

    def __init__(self, full_scale: int):
        """Start empty for samples of full_scale (255 or 65535).

        Raises:
            ToneError for any other full scale.
        """
        if full_scale not in (full_scale_of(np.uint8), full_scale_of(np.uint16)):
            raise ToneError(f"full_scale must be 255 or 65535, got {full_scale!r}")
        self.full_scale = full_scale
        self.luminance = np.zeros(full_scale + 1, dtype=np.int64)
        self.brightest = np.zeros(full_scale + 1, dtype=np.int64)
        self.texels = 0
        self.valid = 0
        self.saturated = 0

    def add(self, block: np.ndarray, mask: Optional[np.ndarray] = None) -> None:
        """Count the valid texels of block.

        Parameters:
            block: (rows, columns, 3 or 4) samples whose range is this histogram's full scale.
            mask: which texels to count; by default valid_mask(block). An adjusted block is
                counted under its source block's mask, so a texel the curve sends to black still
                counts.
        Raises:
            ToneError when the block's type or the mask's shape does not fit.
        """
        _check_block(block)
        if full_scale_of(block.dtype) != self.full_scale:
            raise ToneError(f"a {block.dtype} block cannot join a histogram of full scale {self.full_scale}")
        if mask is None:
            mask = valid_mask(block, self.full_scale)
        elif mask.shape != block.shape[:2]:
            raise ToneError(f"mask shape {mask.shape} does not match block shape {block.shape[:2]}")
        self.texels += int(mask.size)
        colour = block[..., :COLOUR_SAMPLES][mask]
        if colour.size == 0:
            return
        self.valid += int(colour.shape[0])
        bins = self.full_scale + 1
        self.luminance += np.bincount(luminance(colour), minlength=bins)
        brightest = colour.max(axis=-1)
        self.brightest += np.bincount(brightest, minlength=bins)
        self.saturated += int(np.count_nonzero(brightest == self.full_scale))

    def stats(self) -> ToneStats:
        """The percentiles and shares this histogram holds.

        Raises:
            ToneError when no valid texel was counted.
        """
        if self.valid == 0:
            raise ToneError(f"no valid texels: all {self.texels} texels read are empty background "
                            f"(zero, at most {background_threshold(self.full_scale)} in every channel, "
                            f"or alpha 0)")
        scale = float(self.full_scale)
        return ToneStats(
            full_scale=self.full_scale,
            texels=self.texels,
            valid_texels=self.valid,
            low=histogram_percentile(self.luminance, LOW_PERCENTILE) / scale,
            median=histogram_percentile(self.luminance, MEDIAN_PERCENTILE) / scale,
            high=histogram_percentile(self.luminance, HIGH_PERCENTILE) / scale,
            shadow_guard=histogram_percentile(self.luminance, SHADOW_GUARD_PERCENTILE) / scale,
            highlight_guard=histogram_percentile(self.brightest, HIGHLIGHT_GUARD_PERCENTILE) / scale,
            saturated_fraction=self.saturated / self.valid,
            black_fraction=int(self.luminance[0]) / self.valid,
        )


# -- choosing the curve ---------------------------------------------------------------------------------

def _grid() -> tuple:
    """Every admissible (stops, contrast) pair as two 2-D arrays, the identity pair included."""
    stop_count = int(round((EXPOSURE_MAX_STOPS - EXPOSURE_MIN_STOPS) / EXPOSURE_STEP_STOPS)) + 1
    contrast_count = int(round((CONTRAST_MAX - CONTRAST_MIN) / CONTRAST_STEP)) + 1
    stops = np.round(EXPOSURE_MIN_STOPS + EXPOSURE_STEP_STOPS * np.arange(stop_count), GRID_DECIMALS)
    contrasts = np.round(CONTRAST_MIN + CONTRAST_STEP * np.arange(contrast_count), GRID_DECIMALS)
    return np.meshgrid(stops, contrasts, indexing="ij")


def _fit_and_guards(stats: ToneStats, stops: np.ndarray, contrasts: np.ndarray) -> tuple:
    """The target misfit of every grid pair and a mask per guard of the pairs that keep it.

    Returns:
        (misfit array, {guard name: boolean array}).
    """
    slope = contrasts * np.exp2(stops)
    offset = CONTRAST_PIVOT * (1.0 - contrasts)

    def sent_to(level: float) -> np.ndarray:
        """Where every grid pair sends a level (a fraction of full scale), before clipping."""
        return slope * level + offset

    misfit = ((sent_to(stats.low) - TARGET_LOW) ** 2 + (sent_to(stats.high) - TARGET_HIGH) ** 2
              + MEDIAN_WEIGHT * (sent_to(stats.median) - TARGET_MEDIAN) ** 2)
    guards = {
        "highlight_guard": sent_to(stats.highlight_guard) <= 1.0 + GUARD_TOLERANCE,
        "shadow_guard": sent_to(stats.shadow_guard) >= -GUARD_TOLERANCE,
        "no_flattening": slope >= MIN_SLOPE - GUARD_TOLERANCE,
    }
    return misfit, guards


def _best(misfit: np.ndarray, allowed: np.ndarray, change: np.ndarray) -> tuple:
    """The index of the allowed pair with the least misfit (ties go to the smaller change) and its misfit."""
    scored = np.where(allowed, misfit + TIE_BREAK_WEIGHT * change, np.inf)
    index = np.unravel_index(int(np.argmin(scored)), scored.shape)
    return index, float(misfit[index])


def solve_tone(stats: ToneStats) -> ToneCurve:
    """Choose the exposure and contrast pair that best places a survey's tones.

    Every pair on the grid (EXPOSURE_MIN_STOPS to EXPOSURE_MAX_STOPS by EXPOSURE_STEP_STOPS,
    CONTRAST_MIN to CONTRAST_MAX by CONTRAST_STEP) is scored by how far it puts the luminance
    percentiles low, median and high from TARGET_LOW, TARGET_MEDIAN and TARGET_HIGH (least
    squares, the median weighted MEDIAN_WEIGHT). Pairs that break a guard are never chosen: the
    brightest channel's HIGHLIGHT_GUARD_PERCENTILE may not pass white, luminance at
    SHADOW_GUARD_PERCENTILE may not pass black, and the slope may not fall below MIN_SLOPE. The
    identity pair keeps every guard, so a choice always exists. A guard is named in limited_by
    when dropping it alone would have fitted the targets better; a limit of the grid is named in
    bounds_reached when the chosen pair sits on it.

    Parameters:
        stats: the survey's ToneStats.
    Returns:
        the ToneCurve; the identity with limited_by ("no_tonal_range",) when the survey's dark
        and bright ends are within MIN_TONAL_RANGE of each other.
    Raises:
        ToneError when stats is not a ToneStats or holds no valid texel.
    """
    if not isinstance(stats, ToneStats):
        raise ToneError(f"solve_tone needs ToneStats, got {type(stats).__name__}")
    if stats.valid_texels <= 0:
        raise ToneError("solve_tone needs at least one valid texel")
    if stats.high - stats.low < MIN_TONAL_RANGE:
        return ToneCurve(0.0, 1.0, (), ("no_tonal_range",))
    stops, contrasts = _grid()
    misfit, guards = _fit_and_guards(stats, stops, contrasts)
    change = stops ** 2 + (contrasts - 1.0) ** 2
    every_guard = np.logical_and.reduce(list(guards.values()))
    index, best_misfit = _best(misfit, every_guard, change)
    limited_by = []
    for name in guards:
        others = np.logical_and.reduce([kept for other, kept in guards.items() if other != name])
        if _best(misfit, others, change)[1] < best_misfit - OBJECTIVE_TOLERANCE:
            limited_by.append(name)
    chosen_stops = float(stops[index])
    chosen_contrast = float(contrasts[index])
    bounds = []
    for name, value, limit in (("exposure_minimum", chosen_stops, EXPOSURE_MIN_STOPS),
                               ("exposure_maximum", chosen_stops, EXPOSURE_MAX_STOPS),
                               ("contrast_minimum", chosen_contrast, CONTRAST_MIN),
                               ("contrast_maximum", chosen_contrast, CONTRAST_MAX)):
        if abs(value - limit) < 10.0 ** -GRID_DECIMALS:
            bounds.append(name)
    return ToneCurve(chosen_stops, chosen_contrast, tuple(bounds), tuple(limited_by))


# -- applying -----------------------------------------------------------------------------------------------

def apply_tone(block: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Return a copy of block with its colour samples mapped through lut.

    The same table maps red, green and blue. Background texels (see valid_mask) and the alpha
    sample keep their values, so the empty atlas and the orthomosaic's no-data margin stay
    exactly as they were and a second measurement still recognises them.

    Parameters:
        block: (rows, columns, 3 or 4) samples.
        lut: a table from tone_lut of the block's own sample type.
    Raises:
        ToneError when the table does not fit the block's sample type.
    """
    _check_block(block)
    full_scale = full_scale_of(block.dtype)
    if not isinstance(lut, np.ndarray) or lut.dtype != block.dtype or lut.shape != (full_scale + 1,):
        raise ToneError(f"a {block.dtype} block needs a lookup table of {full_scale + 1} {block.dtype} values, "
                        f"got {getattr(lut, 'shape', None)} {getattr(lut, 'dtype', type(lut).__name__)}")
    colour = block[..., :COLOUR_SAMPLES]
    mapped = lut[colour]
    background = ~valid_mask(block, full_scale)
    mapped[background] = colour[background]
    adjusted = block.copy()
    adjusted[..., :COLOUR_SAMPLES] = mapped
    return adjusted


def to_8bit(samples: np.ndarray) -> np.ndarray:
    """Round 8- or 16-bit samples to the nearest 8-bit value, round(v * 255 / full scale)."""
    full_scale = full_scale_of(samples.dtype)
    if full_scale == 255:
        return samples.astype(np.uint8, copy=True)
    return ((samples.astype(np.uint32) * 255 + full_scale // 2) // full_scale).astype(np.uint8)


def valid_bounding_box(mask: np.ndarray) -> Optional[tuple]:
    """The smallest box holding every True of a 2-D mask, as (row0, row1, col0, col1), ends excluded.

    Returns:
        the box, or None when the mask holds no True.
    """
    if not isinstance(mask, np.ndarray) or mask.ndim != 2:
        raise ToneError(f"a valid-pixel mask must be a 2-D array, got {getattr(mask, 'shape', type(mask).__name__)}")
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(mask.any(axis=0))
    return int(rows[0]), int(rows[-1]) + 1, int(cols[0]), int(cols[-1]) + 1


# -- reading TIFF pages in windows ----------------------------------------------------------------------

@dataclass(frozen=True)
class RasterInfo:
    """The layout of one TIFF page (one image directory).

    Attributes:
        path: the file.
        height, width: pixels.
        samples: 3 (RGB) or 4 (RGB plus alpha).
        dtype: uint8 or uint16.
        full_scale: 255 or 65535.
        tiled: True for tiles, False for strips.
        segment_rows, segment_cols: the rows and columns one strip or tile covers.
    """

    path: Path
    height: int
    width: int
    samples: int
    dtype: np.dtype
    full_scale: int
    tiled: bool
    segment_rows: int
    segment_cols: int

    @property
    def has_alpha(self) -> bool:
        """True when the page carries an alpha sample."""
        return self.samples == ALPHA_SAMPLES


def _page_info(page: tifffile.TiffPage, path: Path) -> RasterInfo:
    """Describe page, refusing any layout this module does not read.

    Raises:
        ToneError naming the file and the unsupported property.
    """
    where = f"{path} (image directory {page.index})"
    if page.photometric != PHOTOMETRIC_RGB:
        raise ToneError(f"{where} is not an RGB image (photometric {int(page.photometric)})")
    if page.planarconfig != PLANAR_CONTIG and page.samplesperpixel > 1:
        raise ToneError(f"{where} stores its samples in separate planes, which this step does not read")
    if page.samplesperpixel not in (COLOUR_SAMPLES, ALPHA_SAMPLES):
        raise ToneError(f"{where} has {page.samplesperpixel} samples per pixel; RGB or RGB plus alpha is needed")
    if page.imagedepth > 1 or getattr(page, "tiledepth", 1) > 1:
        raise ToneError(f"{where} is a volume, not a flat image")
    try:
        dtype = _check_dtype(page.dtype)
    except ToneError as exc:
        raise ToneError(f"{where}: {exc}") from exc
    height, width = int(page.imagelength), int(page.imagewidth)
    if height <= 0 or width <= 0:
        raise ToneError(f"{where} is empty ({height} by {width})")
    if page.is_tiled:
        rows, cols = int(page.tilelength), int(page.tilewidth)
    else:
        rows = int(page.rowsperstrip) if 0 < int(page.rowsperstrip) < height else height
        cols = width
    return RasterInfo(path, height, width, int(page.samplesperpixel), dtype, full_scale_of(dtype),
                      bool(page.is_tiled), rows, cols)


class _PageWindows:
    """Read windows of one TIFF page, decoding only the strips or tiles a window touches."""

    def __init__(self, page: tifffile.TiffPage, path: Path, threads: int):
        """Validate page and remember how its strips or tiles are laid out.

        Raises:
            ToneError when the page's layout or segment count is not one this module reads.
        """
        self.page = page
        self.info = _page_info(page, path)
        self.threads = check_threads(threads)
        info = self.info
        self._segments_down = -(-info.height // info.segment_rows)
        self._segments_across = -(-info.width // info.segment_cols)
        expected = self._segments_down * self._segments_across
        if len(page.dataoffsets) != expected:
            raise ToneError(f"{path} image directory {page.index} has {len(page.dataoffsets)} strips or tiles "
                            f"where its size and layout need {expected}")
        self._decode_args = {"_fullsize": info.tiled}
        if page.compression in (6, 7, 33007, 34892):
            self._decode_args.update(jpegtables=page.jpegtables, jpegheader=page.keyframe.jpegheader)

    def _indices(self, row0: int, row1: int, col0: int, col1: int) -> list:
        """The index of every strip or tile that overlaps the window."""
        info = self.info
        down = range(row0 // info.segment_rows, -(-row1 // info.segment_rows))
        across = range(col0 // info.segment_cols, -(-col1 // info.segment_cols))
        return [d * self._segments_across + a for d in down for a in across]

    def _decode(self, item: tuple) -> tuple:
        """Decode one (bytes, index) segment into (array or None, row, column)."""
        data, index = item
        decoded, position, _shape = self.page.decode(data, index, **self._decode_args)
        return decoded, int(position[2]), int(position[3])

    def window(self, row0: int, row1: int, col0: int, col1: int) -> np.ndarray:
        """Samples of rows row0 to row1 and columns col0 to col1 (ends excluded).

        Returns:
            a new (rows, columns, samples) array of the page's sample type.
        Raises:
            ToneError for a window outside the page or a segment that cannot be read or decoded.
        """
        info = self.info
        bounds = (row0, row1, col0, col1)
        if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in bounds) or not (
                0 <= row0 < row1 <= info.height and 0 <= col0 < col1 <= info.width):
            raise ToneError(f"window rows {row0} to {row1}, columns {col0} to {col1} is not inside "
                            f"{info.path} ({info.height} by {info.width})")
        out = np.zeros((row1 - row0, col1 - col0, info.samples), dtype=info.dtype)
        indices = self._indices(row0, row1, col0, col1)
        offsets = [self.page.dataoffsets[index] for index in indices]
        counts = [self.page.databytecounts[index] for index in indices]
        handle = self.page.parent.filehandle
        try:
            raw = list(handle.read_segments(offsets, counts, indices=indices, sort=True, lock=handle.lock, flat=True))
            if self.threads > 1 and len(raw) > 1:
                with ThreadPoolExecutor(min(self.threads, len(raw))) as pool:
                    decoded = list(pool.map(self._decode, raw))
            else:
                decoded = [self._decode(item) for item in raw]
        except DECODE_ERRORS as exc:
            raise ToneError(f"{info.path} image directory {self.page.index}: a strip or tile in rows {row0} to "
                            f"{row1} cannot be read or decoded ({type(exc).__name__}: {exc})") from exc
        for segment, top, left in decoded:
            if segment is None:
                continue
            tile = segment.reshape(segment.shape[-3], segment.shape[-2], segment.shape[-1])
            r0, r1 = max(row0, top), min(row1, top + tile.shape[0])
            c0, c1 = max(col0, left), min(col1, left + tile.shape[1])
            if r0 < r1 and c0 < c1:
                out[r0 - row0:r1 - row0, c0 - col0:c1 - col0] = tile[r0 - top:r1 - top, c0 - left:c1 - left]
        return out

    def band_rows(self, rows: int = BAND_ROWS) -> int:
        """rows rounded up to whole strips or tiles, so no segment is decoded twice."""
        unit = self.info.segment_rows
        return max(unit, -(-rows // unit) * unit)

    def bands(self, rows: int = BAND_ROWS) -> Iterator[tuple]:
        """Yield (first row, samples) for consecutive full-width bands covering the page."""
        step = self.band_rows(rows)
        for row0 in range(0, self.info.height, step):
            yield row0, self.window(row0, min(row0 + step, self.info.height), 0, self.info.width)


class RasterReader:
    """One level of a TIFF (the full image or one of its overview levels), read in windows."""

    def __init__(self, path: object, *, level: int = 0, threads: int = DEFAULT_THREADS):
        """Open path read only and choose its level (0 is full resolution).

        Raises:
            ToneError when the file is missing, is not a TIFF, has no such level, or the level's
            layout is not one this module reads.
        """
        self.path = Path(path)
        if not self.path.is_file():
            raise ToneError(f"{self.path} is not a file")
        self._tifffile, _ = _tiff_backend()
        try:
            self._tif = self._tifffile.TiffFile(self.path)
        except DECODE_ERRORS as exc:
            raise ToneError(f"{self.path} cannot be opened as a TIFF ({type(exc).__name__}: {exc})") from exc
        try:
            self._levels = self._read_levels()
            if isinstance(level, bool) or not isinstance(level, int) or not 0 <= level < len(self._levels):
                raise ToneError(f"{self.path} has levels 0 to {len(self._levels) - 1}, not {level!r}")
            self.level = level
            self._windows = _PageWindows(self._levels[level], self.path, threads)
        except BaseException:
            self._tif.close()
            raise

    def _read_levels(self) -> list:
        """The full image page then each overview level's page, finest first.

        Raises:
            ToneError when the file holds no image or a level is not a plain page.
        """
        try:
            series = self._tif.series
            levels = [level.pages[0] for level in series[0].levels] if series else []
        except DECODE_ERRORS + (IndexError,) as exc:
            raise ToneError(f"{self.path} has no readable image ({type(exc).__name__}: {exc})") from exc
        if not levels:
            raise ToneError(f"{self.path} holds no image")
        for page in levels:
            if not isinstance(page, self._tifffile.TiffPage):
                raise ToneError(f"{self.path} stores a level as a frame of another page, which this step does not read")
        return levels

    def __enter__(self) -> "RasterReader":
        """Use the reader in a with statement."""
        return self

    def __exit__(self, *exc_info) -> None:
        """Close the file when the with statement ends."""
        self.close()

    def close(self) -> None:
        """Close the file."""
        self._tif.close()

    @property
    def info(self) -> RasterInfo:
        """The chosen level's layout."""
        return self._windows.info

    @property
    def tiff_file(self) -> tifffile.TiffFile:
        """The open tifffile handle, for a writer that walks every image directory."""
        return self._tif

    @property
    def level_shapes(self) -> tuple:
        """(height, width) of every level, finest first."""
        return tuple((int(page.imagelength), int(page.imagewidth)) for page in self._levels)

    def window(self, row0: int, row1: int, col0: int, col1: int) -> np.ndarray:
        """Samples of a window of the chosen level (see _PageWindows.window)."""
        return self._windows.window(row0, row1, col0, col1)

    def bands(self, rows: int = BAND_ROWS) -> Iterator[tuple]:
        """Full-width bands of the chosen level (see _PageWindows.bands)."""
        return self._windows.bands(rows)

    def geometry(self) -> Optional[tuple]:
        """(pixel width, pixel height, left, top) in world units from the level's GeoTIFF tags.

        left and top are the outer corner of the top-left pixel. Returns None when the level has
        no ModelPixelScaleTag and ModelTiepointTag.
        """
        tags = self._levels[self.level].tags
        scale, tiepoint = tags.get(MODEL_PIXEL_SCALE_TAG), tags.get(MODEL_TIEPOINT_TAG)
        if scale is None or tiepoint is None or len(scale.value) < 2 or len(tiepoint.value) < 5:
            return None
        sx, sy = float(scale.value[0]), float(scale.value[1])
        i, j, x, y = (float(tiepoint.value[k]) for k in (0, 1, 3, 4))
        return sx, sy, x - i * sx, y + j * sy


def measure_pages(paths: list, *, threads: int = DEFAULT_THREADS,
                  observer: Optional[Callable] = None) -> ToneHistogram:
    """Count the valid texels of every page of one survey into one histogram.

    Parameters:
        paths: the survey's texture pages, in MTL order.
        threads: decoding threads, 1 to MAX_THREADS.
        observer: called as observer(page number, first row, band) for every band read, so a
            caller can gather its own measures in the same pass.
    Returns:
        the survey's ToneHistogram.
    Raises:
        ToneError when there is no page, a page cannot be read, or the pages differ in bit depth.
    """
    if not paths:
        raise ToneError("a survey needs at least one texture page")
    histogram = None
    for number, path in enumerate(paths):
        with RasterReader(path, threads=threads) as reader:
            if histogram is None:
                histogram = ToneHistogram(reader.info.full_scale)
            elif reader.info.full_scale != histogram.full_scale:
                raise ToneError(f"the pages of one survey must share one bit depth: {path} is {reader.info.dtype}, "
                                f"{paths[0]} is not")
            for row0, band in reader.bands():
                histogram.add(band)
                if observer is not None:
                    observer(number, row0, band)
    return histogram


def texture_pages(mtl_path: object) -> list:
    """The texture pages a model's MTL file names (map_Kd lines), in order, each once.

    Raises:
        ToneError when the MTL cannot be read, names no page, names one with options or outside
        the MTL's own folder, or names one that is missing.
    """
    mtl = Path(mtl_path)
    try:
        text = mtl.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise ToneError(f"the material file {mtl} cannot be read: {exc}") from exc
    folder = mtl.parent.resolve()
    pages = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        found = MAP_KD.match(line)
        if not found:
            continue
        name = found.group("name")
        if name.startswith("-"):
            raise ToneError(f"{mtl} line {line_number}: texture options ({name}) are not supported")
        page = (folder / name).resolve()
        if folder not in page.parents:
            raise ToneError(f"{mtl} line {line_number} names {name}, which is not in the model folder {folder}")
        if not page.is_file():
            raise ToneError(f"{mtl} line {line_number} names the texture page {name}, which is missing")
        if page not in pages:
            pages.append(page)
    if not pages:
        raise ToneError(f"the material file {mtl} names no texture page (no map_Kd line)")
    return pages


# -- writing adjusted copies --------------------------------------------------------------------------------

def _copied_tags(page: tifffile.TiffPage) -> list:
    """The descriptive tags of page (COPIED_TAG_CODES) as tifffile extratags."""
    extratags = []
    for code in COPIED_TAG_CODES:
        tag = page.tags.get(code)
        if tag is None:
            continue
        value = tag.value
        if isinstance(value, str):
            count = 0
        elif isinstance(value, (bytes, tuple, list)):
            count = len(value)
        else:
            count = 1
        extratags.append((code, int(tag.dtype), count, value, True))
    return extratags


def _adjusted_bands(windows: _PageWindows, lut: np.ndarray, page_number: int,
                    observer: Optional[Callable]) -> Iterator[np.ndarray]:
    """Yield the adjusted full-width bands of one page, telling observer about each."""
    for row0, band in windows.bands():
        adjusted = apply_tone(band, lut)
        if observer is not None:
            observer(page_number, row0, band, adjusted)
        yield adjusted


def _strip_bytes(windows: _PageWindows, lut: np.ndarray, page_number: int,
                 observer: Optional[Callable]) -> Iterator[bytes]:
    """Yield the LZW-compressed strips of one adjusted page in order, compressing in parallel."""
    _, imagecodecs = _tiff_backend()
    rows = windows.info.segment_rows
    little_endian = windows.info.dtype.newbyteorder(OUTPUT_BYTEORDER)
    with ThreadPoolExecutor(windows.threads) as pool:
        for band in _adjusted_bands(windows, lut, page_number, observer):
            strips = [band[top:top + rows].astype(little_endian).tobytes() for top in range(0, band.shape[0], rows)]
            yield from pool.map(imagecodecs.lzw_encode, strips)


def _tiles(windows: _PageWindows, lut: np.ndarray, page_number: int,
           observer: Optional[Callable]) -> Iterator[np.ndarray]:
    """Yield the tiles of one adjusted page in order, the edge tiles padded with zeros."""
    info = windows.info
    for band in _adjusted_bands(windows, lut, page_number, observer):
        for top in range(0, band.shape[0], info.segment_rows):
            for left in range(0, info.width, info.segment_cols):
                tile = np.zeros((info.segment_rows, info.segment_cols, info.samples), dtype=info.dtype)
                part = band[top:top + info.segment_rows, left:left + info.segment_cols]
                tile[:part.shape[0], :part.shape[1]] = part
                yield tile


def _write_page(writer: tifffile.TiffWriter, page: tifffile.TiffPage, windows: _PageWindows, lut: np.ndarray,
                page_number: int, observer: Optional[Callable]) -> None:
    """Write the adjusted copy of one page with the source's layout and descriptive tags."""
    info = windows.info
    extrasamples = [int(sample) for sample in page.extrasamples] or None
    common = dict(shape=(info.height, info.width, info.samples), dtype=info.dtype, photometric="rgb",
                  planarconfig="contig", extrasamples=extrasamples, compression=OUTPUT_COMPRESSION,
                  subfiletype=int(page.subfiletype), metadata=None, software=False,
                  extratags=_copied_tags(page), maxworkers=windows.threads)
    if info.tiled:
        writer.write(_tiles(windows, lut, page_number, observer),
                     tile=(info.segment_rows, info.segment_cols), **common)
    else:
        writer.write(_strip_bytes(windows, lut, page_number, observer), rowsperstrip=info.segment_rows, **common)


def _check_written(part: Path, expected: list) -> None:
    """Open the written file and compare every page's size and type to the source's.

    Raises:
        ToneError when the file cannot be read back or a page differs.
    """
    tifffile, _ = _tiff_backend()
    try:
        with tifffile.TiffFile(part) as written:
            found = [(int(p.imagelength), int(p.imagewidth), int(p.samplesperpixel), np.dtype(p.dtype))
                     for p in written.pages]
    except DECODE_ERRORS as exc:
        raise ToneError(f"the adjusted copy {part} cannot be read back ({type(exc).__name__}: {exc})") from exc
    if found != expected:
        raise ToneError(f"the adjusted copy {part} has pages {found}, the source has {expected}")


def write_toned_tiff(source: object, destination: object, lut: np.ndarray, *, threads: int = DEFAULT_THREADS,
                     observer: Optional[Callable] = None) -> dict:
    """Write an adjusted copy of every image directory of a TIFF, band by band.

    Each page (the full image and any overview levels after it) keeps its size, sample type,
    strips or tiles, alpha, subfile type and descriptive tags (GeoTIFF included); colour goes
    through lut (apply_tone), background and alpha stay. The copy is written LZW-compressed,
    as Metashape writes its exports, under a temporary name beside the destination, read back
    and compared page by page, then renamed into place, so a reader never meets half a file
    and two writers of one destination each leave a whole file.

    Parameters:
        source: the TIFF to read (never written).
        destination: the file to write; its folder must exist.
        lut: the table from tone_lut for the source's sample type.
        threads: decoding and compression threads, 1 to MAX_THREADS.
        observer: called as observer(page number, first row, source band, adjusted band).
    Returns:
        {"pages": number of image directories written, "bytes": size of the written file}.
    Raises:
        ToneError when the destination is the source or its folder is missing, or anything cannot
        be read, adjusted or written; no partial file is left behind.
    """
    source_path, destination_path = Path(source), Path(destination)
    check_threads(threads)
    tifffile, _ = _tiff_backend()
    if not destination_path.parent.is_dir():
        raise ToneError(f"the folder of {destination_path} does not exist")
    if destination_path.exists() and source_path.exists() and os.path.samefile(source_path, destination_path):
        raise ToneError(f"refusing to write {destination_path} over its own source")
    part = destination_path.with_name(f".{destination_path.name}.{uuid.uuid4().hex}{PART_SUFFIX}")
    expected = []
    try:
        with RasterReader(source_path, threads=threads) as reader:
            tif = reader.tiff_file
            with tifffile.TiffWriter(part, bigtiff=tif.is_bigtiff, byteorder=OUTPUT_BYTEORDER) as writer:
                for number, page in enumerate(tif.pages):
                    if page.subifds:
                        raise ToneError(f"{source_path} keeps overview levels as sub-directories, "
                                        f"which this step does not write")
                    windows = _PageWindows(page, source_path, threads)
                    _write_page(writer, page, windows, lut, number, observer)
                    expected.append((windows.info.height, windows.info.width, windows.info.samples,
                                     windows.info.dtype))
        _check_written(part, expected)
        os.replace(part, destination_path)
    except ToneError:
        raise
    except DECODE_ERRORS as exc:
        raise ToneError(f"writing the adjusted copy of {source_path} to {destination_path} failed "
                        f"({type(exc).__name__}: {exc})") from exc
    finally:
        if part.exists():
            part.unlink()
    return {"pages": len(expected), "bytes": destination_path.stat().st_size}
