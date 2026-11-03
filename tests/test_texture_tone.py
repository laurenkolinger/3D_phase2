"""
Module: tests/test_texture_tone.py
Purpose: Unit, adversarial and pin tests of src/texture_tone.py: the curve
    (pinned to VANGUARD's display_lut_rgb on frozen values and, when the
    VANGUARD clone is on this machine, on every code value of many settings),
    the percentiles read from histograms, the exclusion of the empty atlas
    background and of alpha 0, the solver's targets, bounds and guards, the
    valid-pixel box, window reads of strip and tile layouts, and the adjusted
    copies of strip pages and of tiled orthomosaics with overview levels.
    Adversarial cases: an all-black page, an all-white page, an 8-bit page, a
    page with alpha, corrupt, empty and truncated TIFFs, a missing page,
    hostile material files, mixed bit depths, a big-endian page, two writers
    of one file, a huge sparse orthomosaic read in windows and a streamed
    write whose memory stays far below the image size.
Inputs: rasters made under pytest's tmp_path; VANGUARD's lut.py read by path
    when present (never imported as a package).
Outputs: none outside tmp_path.
Environment: numpy, tifffile and imagecodecs are not in the default test
    Python (/mnt/rip/vicarius_drive/vicarius_ui_os/.venv), so this file skips
    there with that reason. Run it with
    VOYAGER2_TEST_PYTHON=/home/bizon/anaconda3/envs/vicarius-vanguard/bin/python bash tests/run_all_tests.sh
    and CUDA_VISIBLE_DEVICES="".
"""
from __future__ import annotations

import importlib.util
import os
import sys
import threading
import tracemalloc
import types
from pathlib import Path

import pytest

SKIP_REASON = ("texture tone tests need numpy, tifffile and imagecodecs; run them with "
               "VOYAGER2_TEST_PYTHON=/home/bizon/anaconda3/envs/vicarius-vanguard/bin/python")
np = pytest.importorskip("numpy", reason=SKIP_REASON)
tifffile = pytest.importorskip("tifffile", reason=SKIP_REASON)
imagecodecs = pytest.importorskip("imagecodecs", reason=SKIP_REASON)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import texture_tone as tt  # noqa: E402

VANGUARD_ENHANCE = (Path(os.environ.get("VICARIUS_ROOT") or "/mnt/rip/vicarius_drive/vicarius")
                    / "modules" / "vanguard" / "github_repo" / "vanguard" / "enhance")
FULL16 = 65535

# display_lut_rgb(stops, contrast) with unit gains from VANGUARD's vanguard/enhance/lut.py (a byte
# for byte copy of VIGIL's tagfab/enhance/lut.py), evaluated at these 8-bit codes on 2026-10-31.
SAMPLE_CODES = (0, 1, 2, 17, 64, 100, 127, 128, 129, 200, 254, 255)
FROZEN_VANGUARD = {
    (0.0, 1.0): (0, 1, 2, 17, 64, 100, 127, 128, 129, 200, 254, 255),
    (1.0, 1.0): (0, 2, 4, 34, 128, 200, 254, 255, 255, 255, 255, 255),
    (-1.5, 1.0): (0, 0, 0, 6, 22, 35, 44, 45, 45, 70, 89, 90),
    (0.0, 1.5): (0, 0, 0, 0, 32, 86, 126, 128, 129, 236, 255, 255),
    (0.0, 0.5): (63, 64, 64, 72, 95, 113, 127, 127, 128, 163, 190, 191),
    (2.0, 1.8): (0, 0, 0, 20, 255, 255, 255, 255, 255, 255, 255, 255),
    (0.13, 1.405): (0, 0, 0, 0, 46, 101, 142, 145, 146, 254, 255, 255),
    (-0.7, 0.8): (25, 25, 26, 33, 56, 74, 87, 87, 88, 123, 150, 150),
    (0.05, 1.37): (0, 0, 0, 0, 43, 93, 132, 133, 135, 236, 255, 255),
    (-2.0, 2.0): (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
}


# -- fixtures and helpers ---------------------------------------------------------------------------

def textured(rows, cols, low=0.2, high=0.6, full_scale=FULL16, seed=0, tint=(1.0, 0.96, 0.9)):
    """An RGB block of fine detail whose luminance spans roughly low to high of full scale."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:rows, 0:cols]
    pattern = 0.5 + 0.25 * np.sin(x / 7.0) * np.cos(y / 5.0) + 0.25 * rng.random((rows, cols))
    level = low + (high - low) * np.clip(pattern, 0.0, 1.0)
    rgb = np.stack([level * t for t in tint], axis=-1)
    dtype = np.uint8 if full_scale == 255 else np.uint16
    return np.clip(np.round(rgb * full_scale), 0, full_scale).astype(dtype)


def write_strips(path, block, rowsperstrip=16, byteorder="<"):
    """Write block as a strip TIFF the way Metashape writes texture pages (LZW, no predictor)."""
    extrasamples = ["unassalpha"] if block.shape[-1] == 4 else None
    tifffile.imwrite(path, block, photometric="rgb", compression="lzw", rowsperstrip=rowsperstrip,
                     extrasamples=extrasamples, metadata=None, byteorder=byteorder)
    return Path(path)


GEO_TAGS = [(33550, 12, 3, (0.0005, 0.0005, 0.0), True),
            (33922, 12, 6, (0.0, 0.0, 0.0, -4.9, 3.0, 0.0), True),
            (34735, 3, 8, (1, 1, 0, 1, 1024, 0, 1, 1), True),
            (34737, 2, 0, "Local Coordinates (m)|", True),
            (42112, 2, 0, "<GDALMetadata><Item name=\"DESCRIPTION\" sample=\"0\">Red</Item></GDALMetadata>", True)]


def write_tiled_levels(path, levels, tile=(32, 32)):
    """Write an orthomosaic-like BigTIFF: tiled RGBA levels, overviews as reduced pages, GeoTIFF tags."""
    with tifffile.TiffWriter(path, bigtiff=True) as writer:
        for number, level in enumerate(levels):
            writer.write(level, photometric="rgb", extrasamples=["unassalpha"], tile=tile, compression="lzw",
                         subfiletype=1 if number else 0, metadata=None, extratags=GEO_TAGS)
    return Path(path)


def ortho_levels(rows=200, cols=300):
    """Three levels of an RGBA raster whose valid part is a rectangle; outside it alpha and colour are 0."""
    rgb = textured(rows, cols, 0.1, 0.8, seed=3)
    alpha = np.zeros((rows, cols, 1), np.uint16)
    alpha[40:150, 90:260] = FULL16
    full = np.concatenate([rgb, alpha], axis=-1)
    full[alpha[..., 0] == 0] = 0
    return [full, full[::2, ::2].copy(), full[::4, ::4].copy()]


def stats(low, median, high, highlight=None, shadow=None):
    """ToneStats with the given luminance levels and guards, for solver tests."""
    return tt.ToneStats(full_scale=FULL16, texels=1000, valid_texels=1000, low=low, median=median, high=high,
                        shadow_guard=low * 0.9 if shadow is None else shadow,
                        highlight_guard=min(1.0, high * 1.08) if highlight is None else highlight,
                        saturated_fraction=0.0, black_fraction=0.0)


def guards_hold(curve, s):
    """True when the curve keeps the highlight guard, the shadow guard and the slope floor for s."""
    return (curve.slope * s.highlight_guard + curve.offset <= 1.0 + 1e-9
            and curve.slope * s.shadow_guard + curve.offset >= -1e-9 and curve.slope >= 1.0 - 1e-9)


def load_vanguard_display_lut_rgb():
    """VANGUARD's display_lut_rgb loaded from its three files by path, sys.modules restored afterwards."""
    names = ("tagfab", "tagfab.enhance", "tagfab.enhance.exposure", "tagfab.enhance.contrast")
    saved = {name: sys.modules.get(name) for name in names}

    def load(name, path):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module

    try:
        sys.modules["tagfab"] = types.ModuleType("_probe_tagfab")
        sys.modules["tagfab.enhance"] = types.ModuleType("_probe_tagfab_enhance")
        sys.modules["tagfab.enhance.exposure"] = load("_probe_exposure", VANGUARD_ENHANCE / "exposure.py")
        sys.modules["tagfab.enhance.contrast"] = load("_probe_contrast", VANGUARD_ENHANCE / "contrast.py")
        return load("_probe_lut", VANGUARD_ENHANCE / "lut.py").display_lut_rgb
    finally:
        for name, module in saved.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


# -- the curve ----------------------------------------------------------------------------------------

def test_tone_lut_identity_changes_nothing():
    assert np.array_equal(tt.tone_lut(0.0, 1.0, np.uint16), np.arange(65536, dtype=np.uint16))
    assert np.array_equal(tt.tone_lut(0.0, 1.0, np.uint8), np.arange(256, dtype=np.uint8))


@pytest.mark.parametrize("setting", sorted(FROZEN_VANGUARD))
def test_tone_lut_equals_frozen_vanguard_values(setting):
    table = tt.tone_lut(setting[0], setting[1], np.uint8)
    assert tuple(int(table[code]) for code in SAMPLE_CODES) == FROZEN_VANGUARD[setting]


@pytest.mark.skipif(not (VANGUARD_ENHANCE / "lut.py").is_file(), reason=f"no VANGUARD clone at {VANGUARD_ENHANCE}")
def test_tone_lut_equals_vanguard_display_lut_rgb_on_every_code():
    display_lut_rgb = load_vanguard_display_lut_rgb()
    for stops in (-2.0, -1.25, -0.5, 0.0, 0.01, 0.37, 1.0, 2.0):
        for contrast in (0.5, 0.75, 1.0, 1.005, 1.37, 1.6, 2.0):
            theirs = display_lut_rgb(stops, contrast)
            mine = tt.tone_lut(stops, contrast, np.uint8)
            for channel in range(3):
                assert np.array_equal(theirs[:, channel], mine), (stops, contrast, channel)


@pytest.mark.parametrize("stops,contrast", [(0.0, 1.0), (0.13, 1.405), (-0.7, 0.8), (1.0, 2.0), (-2.0, 0.5),
                                            (0.37, 2.0), (-1.25, 1.6)])
def test_tone_lut_16_bit_is_the_same_curve_at_full_precision(stops, contrast):
    """Both depths follow the ideal curve within their own truncations: the exposure step's (up to one code,
    then scaled by the contrast factor) plus the contrast step's (up to one code). At 16 bits a code is
    1/257 of an 8-bit code, so the 16-bit table is the same curve, 257 times finer."""
    wide, narrow = tt.tone_lut(stops, contrast, np.uint16), tt.tone_lut(stops, contrast, np.uint8)
    for table, full in ((wide, 65535.0), (narrow, 255.0)):
        x = np.arange(table.size) / full
        ideal = np.clip((np.clip(x * 2.0 ** stops, 0, 1) - 0.5) * contrast + 0.5, 0, 1) * full
        assert np.all(np.abs(table.astype(float) - ideal) <= contrast + 1.0)
    codes = np.arange(256)
    assert np.all(np.abs(wide[codes * 257] / 257.0 - narrow[codes]) <= contrast + 1.0)
    assert np.all(np.diff(wide.astype(int)) >= 0)


@pytest.mark.parametrize("stops,contrast,dtype", [
    (float("nan"), 1.0, np.uint16), (0.0, float("inf"), np.uint16), ("1", 1.0, np.uint16), (True, 1.0, np.uint16),
    (0.0, 0.0, np.uint16), (0.0, -1.0, np.uint8), (0.0, 1.0, np.float32), (0.0, 1.0, np.int16), (0.0, 1.0, "nope")])
def test_tone_lut_refuses_bad_parameters(stops, contrast, dtype):
    with pytest.raises(tt.ToneError):
        tt.tone_lut(stops, contrast, dtype)


# -- measuring ----------------------------------------------------------------------------------------

def test_luminance_uses_rec601_weights_without_overflow():
    rgb = np.array([[[65535, 65535, 65535], [65535, 0, 0], [0, 65535, 0], [0, 0, 65535], [0, 0, 0]]], np.uint16)
    assert tt.luminance(rgb).tolist() == [[65535, round(0.299 * 65535), round(0.587 * 65535),
                                           round(0.114 * 65535), 0]]
    assert tt.luminance(np.array([[[255, 255, 255]]], np.uint8)).tolist() == [[255]]
    with pytest.raises(tt.ToneError):
        tt.luminance(np.zeros((2, 2), np.uint16))


def test_histogram_percentile_matches_numpy_inverted_cdf():
    values = np.random.default_rng(5).integers(0, 65536, size=9973)
    counts = np.bincount(values, minlength=65536)
    for q in (0.0, 0.5, 1.0, 37.3, 50.0, 99.0, 99.5, 100.0):
        assert tt.histogram_percentile(counts, q) == int(np.percentile(values, q, method="inverted_cdf")), q


@pytest.mark.parametrize("counts,q", [(np.zeros(256, np.int64), 50.0), (np.ones(256, np.int64), -1.0),
                                      (np.ones(256, np.int64), 100.5), (np.ones(256, np.int64), float("nan"))])
def test_histogram_percentile_refuses_empty_or_out_of_range(counts, q):
    with pytest.raises(tt.ToneError):
        tt.histogram_percentile(counts, q)


def test_valid_mask_excludes_zero_near_zero_and_alpha_zero():
    threshold = tt.background_threshold(FULL16)
    assert threshold == 514
    block = np.array([[[0, 0, 0, 65535], [514, 514, 514, 65535], [515, 0, 0, 65535],
                       [40000, 30000, 20000, 0], [40000, 30000, 20000, 1]]], np.uint16)
    assert tt.valid_mask(block, FULL16).tolist() == [[False, False, True, False, True]]
    rgb8 = np.array([[[0, 0, 0], [2, 2, 2], [3, 0, 0]]], np.uint8)
    assert tt.valid_mask(rgb8, 255).tolist() == [[False, False, True]]


def test_measure_ignores_the_empty_atlas_background(tmp_path):
    content = textured(64, 96)
    padded = np.zeros((160, 96, 3), np.uint16)
    padded[48:112] = content
    alone = tt.measure_pages([write_strips(tmp_path / "alone.tif", content)]).stats()
    with_background = tt.measure_pages([write_strips(tmp_path / "padded.tif", padded)]).stats()
    assert with_background.valid_texels == alone.valid_texels == 64 * 96
    assert with_background.texels == 160 * 96
    for key in ("low", "median", "high", "shadow_guard", "highlight_guard"):
        assert getattr(with_background, key) == getattr(alone, key)


def test_alpha_zero_texels_are_left_out_of_the_measure(tmp_path):
    rgba = np.concatenate([textured(64, 64), np.full((64, 64, 1), FULL16, np.uint16)], axis=-1)
    rgba[:, :32, :3] = FULL16  # bright colour that only alpha marks as background
    rgba[:, :32, 3] = 0
    measured = tt.measure_pages([write_strips(tmp_path / "rgba.tif", rgba)]).stats()
    reference = tt.measure_pages([write_strips(tmp_path / "rgb.tif", rgba[:, 32:, :3].copy())]).stats()
    assert measured.valid_texels == 64 * 32
    assert measured.high == reference.high and measured.saturated_fraction == 0.0


def test_an_all_black_page_has_no_valid_texels(tmp_path):
    page = write_strips(tmp_path / "black.tif", np.zeros((48, 48, 3), np.uint16))
    histogram = tt.measure_pages([page])
    assert histogram.valid == 0 and histogram.texels == 48 * 48
    with pytest.raises(tt.ToneError, match="no valid texels"):
        histogram.stats()


def test_histogram_refuses_a_block_of_another_depth():
    histogram = tt.ToneHistogram(FULL16)
    with pytest.raises(tt.ToneError):
        histogram.add(np.zeros((4, 4, 3), np.uint8))
    with pytest.raises(tt.ToneError):
        histogram.add(np.zeros((4, 4, 3), np.uint16), mask=np.ones((2, 2), bool))
    with pytest.raises(tt.ToneError):
        tt.ToneHistogram(1023)


# -- choosing the curve ---------------------------------------------------------------------------------

def test_a_balanced_survey_is_left_alone():
    curve = tt.solve_tone(stats(0.04, 0.42, 0.93, highlight=0.97, shadow=0.03))
    assert curve.is_identity and curve.bounds_reached == ()


def test_a_flat_survey_is_stretched():
    s = stats(0.20, 0.38, 0.60, highlight=0.65, shadow=0.18)
    curve = tt.solve_tone(s)
    assert curve.slope > 1.5
    assert curve.predict(s.low) < 0.12 and curve.predict(s.high) > 0.75
    assert guards_hold(curve, s)


def test_a_dark_survey_is_brightened():
    s = stats(0.01, 0.10, 0.30, highlight=0.35, shadow=0.008)
    curve = tt.solve_tone(s)
    assert curve.exposure_stops > 0.5 and curve.predict(s.median) > 0.2
    assert guards_hold(curve, s)


def test_a_bright_survey_is_darkened():
    s = stats(0.45, 0.75, 0.95, highlight=0.98, shadow=0.43)
    curve = tt.solve_tone(s)
    assert curve.predict(s.median) < 0.65
    assert guards_hold(curve, s)


def test_an_extreme_survey_is_flagged_at_the_exposure_limit():
    curve = tt.solve_tone(stats(0.002, 0.02, 0.05, highlight=0.06, shadow=0.001))
    assert curve.exposure_stops == tt.EXPOSURE_MAX_STOPS
    assert "exposure_maximum" in curve.bounds_reached


def test_a_narrow_mid_grey_survey_is_flagged_at_the_contrast_limit():
    curve = tt.solve_tone(stats(0.47, 0.50, 0.53, highlight=0.54, shadow=0.46))
    assert "contrast_maximum" in curve.bounds_reached


def test_the_correction_never_flattens_and_says_so():
    s = stats(0.054, 0.306, 0.869, highlight=1.0, shadow=0.046)
    curve = tt.solve_tone(s)
    assert curve.is_identity
    assert "no_flattening" in curve.limited_by and "highlight_guard" in curve.limited_by


def test_the_highlight_guard_holds_the_stretch_back():
    s = stats(0.208, 0.385, 0.717, highlight=0.835, shadow=0.196)
    curve = tt.solve_tone(s)
    assert curve.slope > 1.3 and guards_hold(curve, s)
    assert curve.slope * s.highlight_guard + curve.offset > 0.99
    assert "highlight_guard" in curve.limited_by


@pytest.mark.parametrize("level", [1.0, 0.5, 0.0101])
def test_a_page_of_one_flat_colour_is_left_alone(level):
    curve = tt.solve_tone(stats(level, level, level, highlight=level, shadow=level))
    assert curve.is_identity and curve.limited_by == ("no_tonal_range",)


def test_an_all_white_page_measures_and_is_left_alone(tmp_path):
    page = write_strips(tmp_path / "white.tif", np.full((40, 40, 3), FULL16, np.uint16))
    measured = tt.measure_pages([page]).stats()
    assert measured.saturated_fraction == 1.0 and measured.low == measured.high == 1.0
    assert tt.solve_tone(measured).limited_by == ("no_tonal_range",)


def test_solve_refuses_what_is_not_stats():
    with pytest.raises(tt.ToneError):
        tt.solve_tone({"low": 0.1})
    empty = tt.ToneStats(FULL16, 10, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    with pytest.raises(tt.ToneError):
        tt.solve_tone(empty)


def test_curve_record_carries_slope_and_offset():
    record = tt.ToneCurve(0.05, 1.37, ("contrast_maximum",), ("highlight_guard",)).as_dict()
    assert record["exposure_stops"] == 0.05 and record["contrast_factor"] == 1.37
    assert record["slope"] == pytest.approx(1.37 * 2 ** 0.05, abs=1e-6)
    assert record["black_offset"] == pytest.approx(-0.185, abs=1e-6)
    assert record["bounds_reached"] == ["contrast_maximum"] and record["limited_by"] == ["highlight_guard"]


# -- applying -----------------------------------------------------------------------------------------------

def test_apply_tone_keeps_background_and_alpha():
    block = np.array([[[0, 0, 0, 0], [300, 200, 100, 65535], [30000, 20000, 10000, 0],
                       [30000, 20000, 10000, 65535]]], np.uint16)
    lut = tt.tone_lut(0.5, 1.3, np.uint16)
    out = tt.apply_tone(block, lut)
    assert out[0, 0].tolist() == [0, 0, 0, 0]
    assert out[0, 1].tolist() == [300, 200, 100, 65535]
    assert out[0, 2].tolist() == [30000, 20000, 10000, 0]
    assert out[0, 3, :3].tolist() == lut[[30000, 20000, 10000]].tolist() and out[0, 3, 3] == 65535
    assert block[0, 3, 0] == 30000  # the source block is never changed


def test_one_curve_on_every_channel_keeps_grey_grey_and_keeps_hue():
    block = textured(32, 32, 0.25, 0.55, tint=(0.9, 1.0, 0.7))
    grey = np.repeat(textured(8, 8, 0.2, 0.6, tint=(1.0,)), 3, axis=-1)
    lut = tt.tone_lut(0.2, 1.4, np.uint16)
    out = tt.apply_tone(block, lut).astype(float)
    assert np.all(tt.apply_tone(grey, lut)[..., 0] == tt.apply_tone(grey, lut)[..., 2])
    source = block.astype(float)
    assert np.array_equal(np.argsort(source, axis=-1, kind="stable")[..., 2],
                          np.argsort(out, axis=-1, kind="stable")[..., 2])
    # The hue angle depends only on differences between channels, which one straight curve scales alike.
    ratio_in = (source[..., 1] - source[..., 2]) / (source[..., 1] - source[..., 0])
    ratio_out = (out[..., 1] - out[..., 2]) / (out[..., 1] - out[..., 0])
    assert np.allclose(ratio_in, ratio_out, rtol=0.02)


def test_apply_tone_refuses_a_table_of_another_depth():
    with pytest.raises(tt.ToneError):
        tt.apply_tone(np.zeros((2, 2, 3), np.uint16), tt.tone_lut(0, 1, np.uint8))
    with pytest.raises(tt.ToneError):
        tt.apply_tone(np.zeros((2, 2), np.uint16), tt.tone_lut(0, 1, np.uint16))
    with pytest.raises(tt.ToneError):
        tt.apply_tone([[1, 2, 3]], tt.tone_lut(0, 1, np.uint16))


def test_to_8bit_rounds_to_the_nearest_value():
    assert tt.to_8bit(np.array([0, 128, 129, 257, 385, 386, 65535], np.uint16)).tolist() == [0, 0, 1, 1, 1, 2, 255]
    assert tt.to_8bit(np.array([7, 255], np.uint8)).tolist() == [7, 255]


def test_valid_bounding_box():
    mask = np.zeros((10, 12), bool)
    assert tt.valid_bounding_box(mask) is None
    mask[3, 4] = mask[6, 9] = True
    assert tt.valid_bounding_box(mask) == (3, 7, 4, 10)
    assert tt.valid_bounding_box(np.ones((5, 6), bool)) == (0, 5, 0, 6)
    with pytest.raises(tt.ToneError):
        tt.valid_bounding_box(np.ones((2, 2, 2), bool))


# -- reading and writing TIFFs ------------------------------------------------------------------------------

@pytest.mark.parametrize("layout", ["strips", "tiles"])
def test_windows_match_a_whole_read(tmp_path, layout):
    block = textured(150, 170, seed=9)
    if layout == "strips":
        path = write_strips(tmp_path / "s.tif", block, rowsperstrip=13)
    else:
        path = tmp_path / "t.tif"
        tifffile.imwrite(path, block, photometric="rgb", tile=(32, 48), compression="lzw", metadata=None)
    whole = tifffile.imread(path)
    with tt.RasterReader(path, threads=4) as reader:
        for window in [(0, 150, 0, 170), (12, 14, 0, 170), (31, 97, 45, 170), (149, 150, 169, 170), (5, 6, 7, 8)]:
            assert np.array_equal(reader.window(*window), whole[window[0]:window[1], window[2]:window[3]]), window
        assert np.array_equal(np.concatenate([band for _, band in reader.bands(40)]), whole)
        for bad in [(0, 0, 0, 1), (0, 151, 0, 1), (-1, 2, 0, 1), (0, 1, 5, 4), (0.0, 1, 0, 1)]:
            with pytest.raises(tt.ToneError):
                reader.window(*bad)


def test_adjusted_strip_page_is_the_curve_applied(tmp_path):
    block = textured(100, 80)
    block[:10] = 0
    source = write_strips(tmp_path / "page.tif", block, rowsperstrip=32)
    lut = tt.tone_lut(0.3, 1.25, np.uint16)
    seen = []
    result = tt.write_toned_tiff(source, tmp_path / "out.tif", lut, threads=3,
                                 observer=lambda page, row0, before, after: seen.append((page, row0, before.shape)))
    assert result["pages"] == 1
    with tifffile.TiffFile(tmp_path / "out.tif") as out:
        page = out.pages[0]
        assert page.compression.name == "LZW" and page.rowsperstrip == 32 and not page.is_tiled
        assert page.dtype == np.uint16 and page.shape == (100, 80, 3)
        written = page.asarray()
    assert np.array_equal(written, tt.apply_tone(block, lut))
    assert np.all(written[:10] == 0)
    assert sum(shape[0] for _, _, shape in seen) == 100 and {p for p, _, _ in seen} == {0}
    assert not list(tmp_path.glob(".*.part"))


def test_adjusted_orthomosaic_keeps_levels_alpha_and_geotags(tmp_path):
    levels = ortho_levels()
    source = write_tiled_levels(tmp_path / "ortho.tif", levels)
    lut = tt.tone_lut(-0.2, 1.5, np.uint16)
    tt.write_toned_tiff(source, tmp_path / "ortho_toned.tif", lut, threads=2)
    with tifffile.TiffFile(source) as before, tifffile.TiffFile(tmp_path / "ortho_toned.tif") as after:
        assert after.is_bigtiff and len(after.pages) == len(levels)
        for number, (old, new) in enumerate(zip(before.pages, after.pages)):
            assert new.is_tiled and (new.tilelength, new.tilewidth) == (32, 32)
            assert int(new.subfiletype) == int(old.subfiletype)
            assert new.extrasamples == old.extrasamples
            for code in (33550, 33922, 34735, 34737, 42112):
                assert new.tags[code].value == old.tags[code].value, (number, code)
            data = new.asarray()
            assert np.array_equal(data, tt.apply_tone(levels[number], lut))
            assert np.array_equal(data[..., 3], levels[number][..., 3])
    with tt.RasterReader(tmp_path / "ortho_toned.tif", level=1) as reader:
        assert reader.level_shapes == ((200, 300), (100, 150), (50, 75))
        assert reader.geometry() == pytest.approx((0.0005, 0.0005, -4.9, 3.0))


def test_an_8_bit_page_is_measured_and_adjusted_in_8_bits(tmp_path):
    block = textured(60, 60, 0.25, 0.55, full_scale=255)
    page = write_strips(tmp_path / "eight.tif", block)
    measured = tt.measure_pages([page]).stats()
    assert measured.full_scale == 255
    curve = tt.solve_tone(measured)
    assert curve.slope > 1.0
    tt.write_toned_tiff(page, tmp_path / "eight_out.tif", curve.lut(np.uint8))
    out = tifffile.imread(tmp_path / "eight_out.tif")
    assert out.dtype == np.uint8 and np.array_equal(out, tt.apply_tone(block, curve.lut(np.uint8)))


def test_a_page_with_alpha_keeps_its_alpha(tmp_path):
    rgba = np.concatenate([textured(40, 40), np.full((40, 40, 1), 40000, np.uint16)], axis=-1)
    rgba[:20, :, 3] = 0
    page = write_strips(tmp_path / "alpha.tif", rgba)
    tt.write_toned_tiff(page, tmp_path / "alpha_out.tif", tt.tone_lut(0.4, 1.1, np.uint16))
    out = tifffile.imread(tmp_path / "alpha_out.tif")
    assert np.array_equal(out[..., 3], rgba[..., 3])
    assert np.array_equal(out[:20], rgba[:20])


def test_a_big_endian_page_is_read_and_written_little_endian(tmp_path):
    block = textured(33, 21)
    page = write_strips(tmp_path / "big.tif", block, rowsperstrip=8, byteorder=">")
    lut = tt.tone_lut(0.1, 1.2, np.uint16)
    tt.write_toned_tiff(page, tmp_path / "little.tif", lut)
    with tifffile.TiffFile(tmp_path / "little.tif") as out:
        assert out.byteorder == "<"
        assert np.array_equal(out.pages[0].asarray(), tt.apply_tone(block, lut))


def test_writer_refuses_its_own_source_and_a_missing_folder(tmp_path):
    page = write_strips(tmp_path / "p.tif", textured(16, 16))
    lut = tt.tone_lut(0, 1.2, np.uint16)
    with pytest.raises(tt.ToneError, match="own source"):
        tt.write_toned_tiff(page, page, lut)
    with pytest.raises(tt.ToneError, match="does not exist"):
        tt.write_toned_tiff(page, tmp_path / "missing" / "p.tif", lut)
    with pytest.raises(tt.ToneError):
        tt.write_toned_tiff(page, tmp_path / "x.tif", lut, threads=0)
    with pytest.raises(tt.ToneError):
        tt.write_toned_tiff(page, tmp_path / "x.tif", lut, threads=tt.MAX_THREADS + 1)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["p.tif"]


def test_two_writers_of_one_file_leave_one_whole_file(tmp_path):
    page = write_strips(tmp_path / "p.tif", textured(96, 64))
    lut_a, lut_b = tt.tone_lut(0.2, 1.1, np.uint16), tt.tone_lut(-0.2, 1.3, np.uint16)
    errors = []

    def write(lut):
        try:
            tt.write_toned_tiff(page, tmp_path / "shared.tif", lut, threads=2)
        except tt.ToneError as exc:  # recorded and asserted below
            errors.append(exc)

    workers = [threading.Thread(target=write, args=(lut,)) for lut in (lut_a, lut_b, lut_a, lut_b)]
    for worker in workers:
        worker.start()
    for worker in workers:
        worker.join()
    assert errors == []
    written = tifffile.imread(tmp_path / "shared.tif")
    block = tifffile.imread(page)
    assert any(np.array_equal(written, tt.apply_tone(block, lut)) for lut in (lut_a, lut_b))
    assert not list(tmp_path.glob(".*.part"))


def corrupt_strip_copy(tmp_path, page):
    """A copy of page with its second strip overwritten by 0xFF bytes."""
    data = bytearray(page.read_bytes())
    with tifffile.TiffFile(page) as tif:
        offset, count = tif.pages[0].dataoffsets[1], tif.pages[0].databytecounts[1]
    data[offset:offset + count] = b"\xff" * count
    broken = tmp_path / "corrupt_strip.tif"
    broken.write_bytes(bytes(data))
    return broken


def test_corrupt_empty_and_truncated_tiffs_are_refused_by_name(tmp_path):
    good = write_strips(tmp_path / "good.tif", textured(64, 64), rowsperstrip=16)
    garbage = tmp_path / "garbage.tif"
    garbage.write_bytes(b"this is not a tiff at all")
    empty = tmp_path / "empty.tif"
    empty.write_bytes(b"")
    truncated = tmp_path / "truncated.tif"
    truncated.write_bytes(good.read_bytes()[:3000])
    broken = corrupt_strip_copy(tmp_path, good)
    for bad in (garbage, empty, truncated, broken, tmp_path / "absent.tif"):
        with pytest.raises(tt.ToneError, match=bad.name):
            tt.measure_pages([bad])
    with pytest.raises(tt.ToneError, match=broken.name):
        tt.write_toned_tiff(broken, tmp_path / "out.tif", tt.tone_lut(0, 1.2, np.uint16))
    assert not (tmp_path / "out.tif").exists() and not list(tmp_path.glob(".*.part"))


def test_unsupported_layouts_are_refused(tmp_path):
    grey = tmp_path / "grey.tif"
    tifffile.imwrite(grey, np.zeros((8, 8), np.uint16), photometric="minisblack", metadata=None)
    floats = tmp_path / "float.tif"
    tifffile.imwrite(floats, np.zeros((8, 8, 3), np.float32), photometric="rgb", metadata=None)
    planar = tmp_path / "planar.tif"
    tifffile.imwrite(planar, np.zeros((3, 8, 8), np.uint16), photometric="rgb", planarconfig="separate",
                     metadata=None)
    for bad, reason in ((grey, "not an RGB"), (floats, "unsigned"), (planar, "separate planes")):
        with pytest.raises(tt.ToneError, match=reason):
            tt.RasterReader(bad)
    with pytest.raises(tt.ToneError, match="levels"):
        tt.RasterReader(write_strips(tmp_path / "ok.tif", textured(8, 8)), level=1)


def test_the_pages_a_material_file_names(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    for name in ("a.tif", "a1.tif"):
        write_strips(model / name, textured(8, 8))
    mtl = model / "a.mtl"
    mtl.write_text("newmtl Solid\nKd 1 1 1\n\nnewmtl a\nmap_Kd a.tif\nnewmtl a1\nmap_Kd a1.tif\n"
                   "newmtl again\nmap_Kd a.tif\n", encoding="utf-8")
    assert tt.texture_pages(mtl) == [(model / "a.tif").resolve(), (model / "a1.tif").resolve()]


@pytest.mark.parametrize("line,reason", [
    ("map_Kd a2.tif", "missing"), ("map_Kd ../outside.tif", "not in the model folder"),
    ("map_Kd /etc/passwd", "not in the model folder"), ("map_Kd -s 1 1 1 a.tif", "options"),
    ("", "names no texture page")])
def test_hostile_or_broken_material_files_are_refused(tmp_path, line, reason):
    model = tmp_path / "model"
    model.mkdir()
    write_strips(model / "a.tif", textured(8, 8))
    (tmp_path / "outside.tif").write_bytes(b"x")
    mtl = model / "a.mtl"
    mtl.write_text(f"newmtl a\n{line}\n", encoding="utf-8")
    with pytest.raises(tt.ToneError, match=reason):
        tt.texture_pages(mtl)


def test_unreadable_material_file_is_refused(tmp_path):
    mtl = tmp_path / "bad.mtl"
    mtl.write_bytes(b"map_Kd \xff\xfe.tif\n")
    with pytest.raises(tt.ToneError, match="cannot be read"):
        tt.texture_pages(mtl)
    with pytest.raises(tt.ToneError, match="cannot be read"):
        tt.texture_pages(tmp_path / "absent.mtl")


def test_pages_of_one_survey_must_share_a_bit_depth(tmp_path):
    wide = write_strips(tmp_path / "wide.tif", textured(16, 16))
    narrow = write_strips(tmp_path / "narrow.tif", textured(16, 16, full_scale=255))
    with pytest.raises(tt.ToneError, match="bit depth"):
        tt.measure_pages([wide, narrow])
    with pytest.raises(tt.ToneError):
        tt.measure_pages([])


def test_every_page_of_a_survey_gets_the_same_curve(tmp_path):
    dark = write_strips(tmp_path / "p0.tif", textured(64, 64, 0.15, 0.35, seed=1))
    light = write_strips(tmp_path / "p1.tif", textured(64, 64, 0.30, 0.65, seed=2))
    curve = tt.solve_tone(tt.measure_pages([dark, light]).stats())
    lut = curve.lut(np.uint16)
    for page in (dark, light):
        tt.write_toned_tiff(page, tmp_path / f"{page.stem}_out.tif", lut)
    pairs = {}
    for page in (dark, light):
        before = tifffile.imread(page).reshape(-1, 3)
        after = tifffile.imread(tmp_path / f"{page.stem}_out.tif").reshape(-1, 3)
        for value, mapped in zip(before[:, 0], after[:, 0]):
            assert pairs.setdefault(int(value), int(mapped)) == int(mapped)


def write_sparse_ortho(path, shape, tile, filled):
    """A huge tiled RGBA BigTIFF made of pre-compressed tiles: zero everywhere but the tiles in filled."""
    zero = imagecodecs.lzw_encode(np.zeros((tile, tile, 4), np.uint16).tobytes())
    across = -(-shape[1] // tile)

    def tiles():
        for down in range(-(-shape[0] // tile)):
            for column in range(across):
                if (down, column) in filled:
                    yield imagecodecs.lzw_encode(filled[(down, column)].tobytes())
                else:
                    yield zero

    with tifffile.TiffWriter(path, bigtiff=True) as writer:
        writer.write(tiles(), shape=(shape[0], shape[1], 4), dtype=np.uint16, photometric="rgb",
                     extrasamples=["unassalpha"], tile=(tile, tile), compression="lzw", metadata=None)


def test_a_huge_orthomosaic_is_read_in_windows_without_a_full_copy(tmp_path):
    tile = 512
    shape = (28_000, 100_000)
    patch = np.concatenate([textured(tile, tile, seed=4), np.full((tile, tile, 1), FULL16, np.uint16)], axis=-1)
    filled = {(30, 120): patch, (30, 121): patch[:, ::-1].copy()}
    path = tmp_path / "huge.tif"
    write_sparse_ortho(path, shape, tile, filled)
    full_bytes = shape[0] * shape[1] * 4 * 2
    tracemalloc.start()
    try:
        with tt.RasterReader(path, threads=4) as reader:
            assert (reader.info.height, reader.info.width, reader.info.samples) == (28_000, 100_000, 4)
            window = reader.window(30 * tile + 100, 30 * tile + 700, 121 * tile - 200, 121 * tile + 300)
            corner = reader.window(27_990, 28_000, 99_990, 100_000)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert np.array_equal(window[:412, :200], patch[100:, tile - 200:])
    assert np.array_equal(window[:412, 200:], patch[100:, ::-1][:, :300])
    assert np.all(window[412:] == 0) and np.all(corner == 0)
    assert peak < 64 * 2 ** 20 < full_bytes / 300


def test_a_streamed_write_holds_far_less_than_the_page(tmp_path):
    """Measuring and writing an 8192-row page hold a few bands at a time, never the page."""
    block = np.tile(textured(1024, 2048, seed=6), (8, 1, 1))
    source = write_strips(tmp_path / "tall.tif", block, rowsperstrip=32)
    page_bytes = block.nbytes
    band_bytes = tt.BAND_ROWS * block.shape[1] * block.shape[2] * block.itemsize
    del block
    tracemalloc.start()
    try:
        tt.write_toned_tiff(source, tmp_path / "tall_out.tif", tt.tone_lut(0.1, 1.3, np.uint16), threads=4)
        write_peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.reset_peak()
        tt.measure_pages([source], threads=4).stats()
        measure_peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    for peak in (write_peak, measure_peak):
        assert peak < 12 * band_bytes < page_bytes / 2, (peak, band_bytes, page_bytes)
