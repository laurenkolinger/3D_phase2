"""
Module: tests/test_sketchfab_colour_check.py
Purpose: The colour check's pure Python statistics (src/sketchfab_copy.py's
    page_histograms, merge_histograms, channel_mean_255,
    channel_percentile_255, compare_colour): no numpy, no Metashape,
    needing nothing beyond this file's own tiny synthetic pixel buffers.
Inputs: none outside this file.
Outputs: none.
Environment: runs under the default test Python
    (/mnt/rip/vicarius_drive/vicarius_ui_os/.venv/bin/python).
"""
from __future__ import annotations

import array
import os
import sys

import pytest

CLONE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(CLONE, "src"))

import sketchfab_copy as sc  # noqa: E402


def make_raw(pixels: list, full_scale: int) -> bytes:
    """A flat sample buffer from a list of (r, g, b[, a]) tuples, row-major."""
    typecode = sc.TYPECODE_OF_FULL_SCALE[full_scale]
    flat = array.array(typecode)
    for pixel in pixels:
        flat.extend(pixel)
    return flat.tobytes()


def solid_page(width: int, height: int, colour: tuple, full_scale: int = 255, channels: int = 3) -> dict:
    """page_histograms() of a page every pixel of which is `colour`."""
    raw = make_raw([colour] * (width * height), full_scale)
    return sc.page_histograms(raw, width, height, channels, full_scale, "test page")


def with_padding(width: int, height: int, colour: tuple, pad_pixels: int, full_scale: int = 255,
                 channels: int = 3) -> dict:
    """A page of (width*height - pad_pixels) pixels of `colour` and pad_pixels of pure black padding."""
    background = (0,) * channels
    pixels = [colour] * (width * height - pad_pixels) + [background] * pad_pixels
    raw = make_raw(pixels, full_scale)
    return sc.page_histograms(raw, width, height, channels, full_scale, "test page")


# -- page_histograms: reading one page -----------------------------------------------------------

def test_a_uniform_page_counts_every_pixel_as_valid():
    page = solid_page(4, 4, (100, 120, 140))
    assert page["total"] == 16
    assert page["valid"] == 16
    assert page["r"][100] == 16 and page["g"][120] == 16 and page["b"][140] == 16


def test_black_padding_is_excluded_from_valid_counts():
    page = with_padding(4, 4, (100, 120, 140), pad_pixels=6)
    assert page["total"] == 16
    assert page["valid"] == 10
    assert sum(page["r"]) == 10


def test_a_texel_at_the_background_threshold_is_still_background():
    threshold = sc.background_threshold(255)
    page = solid_page(2, 2, (threshold, threshold, threshold))
    assert page["valid"] == 0  # at or below the threshold in every channel: background, not valid


def test_rgba_alpha_zero_is_background_even_when_colour_is_bright():
    raw = array.array("B", (255, 255, 255, 0) * 4).tobytes()
    page = sc.page_histograms(raw, 2, 2, 4, 255, "rgba page")
    assert page["valid"] == 0


def test_rgba_alpha_nonzero_and_bright_colour_is_valid():
    raw = array.array("B", (10, 20, 30, 255) * 4).tobytes()
    page = sc.page_histograms(raw, 2, 2, 4, 255, "rgba page")
    assert page["valid"] == 4


@pytest.mark.parametrize("channels", [1, 2, 5])
def test_an_unsupported_channel_count_is_refused(channels):
    raw = b"\x00" * (channels * 4)
    with pytest.raises(sc.SketchfabCopyError, match="channels"):
        sc.page_histograms(raw, 2, 2, channels, 255, "bad page")


def test_an_unsupported_full_scale_is_refused():
    with pytest.raises(sc.SketchfabCopyError, match="8- or 16-bit"):
        sc.page_histograms(b"\x00" * 12, 2, 2, 3, 1023, "bad page")


def test_a_buffer_of_the_wrong_length_is_refused():
    with pytest.raises(sc.SketchfabCopyError, match="bytes"):
        sc.page_histograms(b"\x00" * 5, 2, 2, 3, 255, "short page")


# -- merge_histograms: pooling pages, weighted by valid count --------------------------------------

def test_merging_one_page_is_that_page():
    page = solid_page(2, 2, (50, 60, 70))
    merged = sc.merge_histograms([page], "A")
    assert merged["valid"] == 4
    assert merged["r"][50] == 4


def test_pages_with_unequal_valid_counts_pool_weighted_by_their_own_count():
    """A page of 100 texels at one colour and a page of 1 texel at another: the pooled mean sits
    close to the heavier page's colour, not halfway between the two pages' own means (an equal
    weighting of the two means would put the result near the midpoint instead)."""
    heavy = solid_page(10, 10, (200, 200, 200))   # 100 texels
    light = solid_page(1, 1, (0, 200, 0))          # 1 texel; green alone exceeds the background
    # threshold, so this single texel counts as valid even though its red and blue are 0.
    merged = sc.merge_histograms([heavy, light], "A")
    assert merged["valid"] == 101
    mean_r = sc.channel_mean_255(merged["r"], 255)
    # 100 texels at 200 and 1 at 0: (100*200 + 1*0) / 101 is close to 200, far from the naive
    # unweighted average of the two pages' own means ((200 + 0) / 2 = 100).
    assert mean_r > 190


def test_merging_pages_of_different_bit_depths_is_refused():
    page_8 = solid_page(2, 2, (10, 10, 10), full_scale=255)
    page_16 = solid_page(2, 2, (10, 10, 10), full_scale=65535)
    with pytest.raises(sc.SketchfabCopyError, match="bit depth"):
        sc.merge_histograms([page_8, page_16], "A")


def test_merging_no_pages_is_refused():
    with pytest.raises(sc.SketchfabCopyError, match="no page"):
        sc.merge_histograms([], "A")


# -- channel_mean_255 / channel_percentile_255: pure statistics -----------------------------------

def test_mean_of_an_empty_histogram_is_refused():
    with pytest.raises(sc.SketchfabCopyError, match="no non-empty texel"):
        sc.channel_mean_255([0] * 256, 255)


def test_percentile_of_an_empty_histogram_is_refused():
    with pytest.raises(sc.SketchfabCopyError, match="no non-empty texel"):
        sc.channel_percentile_255([0] * 256, 255, 50)


def test_percentile_outside_0_to_100_is_refused():
    histogram = [0] * 256
    histogram[100] = 5
    with pytest.raises(sc.SketchfabCopyError, match="0 to 100"):
        sc.channel_percentile_255(histogram, 255, 101)


def test_a_uniform_histogram_has_every_percentile_at_its_one_value():
    histogram = [0] * 256
    histogram[128] = 1000
    for pct in (5, 50, 95):
        assert sc.channel_percentile_255(histogram, 255, pct) == 128.0


def test_16_bit_and_8_bit_means_rescale_to_the_same_0_to_255_level():
    """100 at 8-bit and 100*257 at 16-bit are the same brightness on a 0-255 scale."""
    hist_8 = [0] * 256
    hist_8[100] = 10
    hist_16 = [0] * 65536
    hist_16[100 * 257] = 10
    mean_8 = sc.channel_mean_255(hist_8, 255)
    mean_16 = sc.channel_mean_255(hist_16, 65535)
    assert abs(mean_8 - mean_16) < 0.02


# -- compare_colour: the end-to-end verdict --------------------------------------------------------

def test_an_identical_texture_passes_with_no_reasons():
    a = [solid_page(8, 8, (90, 110, 130))]
    b = solid_page(8, 8, (90, 110, 130))
    verdict = sc.compare_colour(a, b)
    assert verdict["passed"] is True
    assert verdict["reasons"] == []


def test_a_shifted_curve_fails_on_mean_and_percentiles():
    """B 25 levels brighter than A in every channel: a plausible 'built from photos, not the
    corrected pages' failure mode. Both the mean and every percentile differ by the same 25
    levels, over both MEAN_TOLERANCE_LEVELS and PERCENTILE_TOLERANCE_LEVELS."""
    a = [solid_page(8, 8, (90, 110, 130))]
    b = solid_page(8, 8, (115, 135, 155))
    verdict = sc.compare_colour(a, b)
    assert verdict["passed"] is False
    assert any("mean" in reason for reason in verdict["reasons"])
    assert any("percentile" in reason for reason in verdict["reasons"])
    assert verdict["channels"]["r"]["mean_diff"] == pytest.approx(25.0, abs=0.01)


def test_a_difference_within_tolerance_passes():
    """A one-level shift sits under both tolerances (2 for the mean, 4 for a percentile)."""
    a = [solid_page(8, 8, (90, 110, 130))]
    b = solid_page(8, 8, (91, 111, 131))
    verdict = sc.compare_colour(a, b)
    assert verdict["passed"] is True


def test_a_spread_difference_fails_only_the_percentiles_not_necessarily_the_mean():
    """Two symmetric two-value distributions share the same overall mean (100) but a far
    narrower spread on the B side, so the mean comparison passes while every percentile
    (5th, 50th, 95th) differs well past its own tolerance: a case the mean check alone would
    miss, which is why the colour check tests percentiles too."""
    a_pixels = [(60, 60, 60)] * 32 + [(140, 140, 140)] * 32   # mean 100
    b_pixels = [(95, 95, 95)] * 32 + [(105, 105, 105)] * 32   # mean 100, far tighter spread
    a_raw = make_raw(a_pixels, 255)
    b_raw = make_raw(b_pixels, 255)
    a_page = sc.page_histograms(a_raw, 8, 8, 3, 255, "a")
    b_page = sc.page_histograms(b_raw, 8, 8, 3, 255, "b")
    verdict = sc.compare_colour([a_page], b_page)
    assert verdict["passed"] is False
    assert any("percentile" in reason for reason in verdict["reasons"])


def test_padding_in_either_or_both_sides_never_changes_the_verdict():
    """A and B carry different amounts of empty atlas padding; the verdict depends only on the
    valid texels, which share the same colour on both sides."""
    a = [with_padding(8, 8, (90, 110, 130), pad_pixels=50)]
    b = with_padding(8, 8, (90, 110, 130), pad_pixels=5)
    verdict = sc.compare_colour(a, b)
    assert verdict["passed"] is True


def test_16_bit_source_against_8_bit_export_passes_when_the_colours_agree():
    """A's page at 16-bit, scaled consistently with B's 8-bit export (ADR-level case: the brief's
    'A's pages may be 16-bit TIFF and B's export is 8-bit JPEG')."""
    a = [solid_page(8, 8, (100 * 257, 120 * 257, 140 * 257), full_scale=65535)]
    b = solid_page(8, 8, (100, 120, 140), full_scale=255)
    verdict = sc.compare_colour(a, b)
    assert verdict["passed"] is True
    assert verdict["a_full_scale"] == 65535 and verdict["b_full_scale"] == 255
    assert "16" in verdict["scale"] or "65536" in verdict["scale"]


def test_16_bit_source_against_a_genuinely_different_8_bit_export_fails():
    a = [solid_page(8, 8, (100 * 257, 120 * 257, 140 * 257), full_scale=65535)]
    b = solid_page(8, 8, (150, 170, 190), full_scale=255)
    verdict = sc.compare_colour(a, b)
    assert verdict["passed"] is False


def test_multiple_a_pages_of_slightly_different_colour_pool_before_comparing():
    a = [solid_page(8, 8, (90, 110, 130)), solid_page(8, 8, (92, 112, 132))]
    b = solid_page(8, 8, (91, 111, 131))
    verdict = sc.compare_colour(a, b)
    assert verdict["passed"] is True


# -- texture_pages_from_mtl: a page named but missing -----------------------------------------------

def test_an_mtl_naming_a_missing_page_is_refused(tmp_path):
    mtl = tmp_path / "x.mtl"
    mtl.write_text("newmtl m\nmap_Kd nope.tif\n", encoding="utf-8")
    with pytest.raises(sc.SketchfabCopyError, match="missing"):
        sc.texture_pages_from_mtl(str(mtl))


def test_an_mtl_with_no_map_kd_line_is_refused(tmp_path):
    mtl = tmp_path / "x.mtl"
    mtl.write_text("newmtl m\nKd 1 1 1\n", encoding="utf-8")
    with pytest.raises(sc.SketchfabCopyError, match="no texture page"):
        sc.texture_pages_from_mtl(str(mtl))


def test_an_mtl_naming_each_page_once_even_if_repeated(tmp_path):
    (tmp_path / "page.tif").write_bytes(b"x")
    mtl = tmp_path / "x.mtl"
    mtl.write_text("newmtl m\nmap_Kd page.tif\nnewmtl n\nmap_Kd page.tif\n", encoding="utf-8")
    pages = sc.texture_pages_from_mtl(str(mtl))
    assert pages == [str(tmp_path / "page.tif")]


def test_a_missing_mtl_file_is_refused(tmp_path):
    with pytest.raises(sc.SketchfabCopyError, match="cannot be read"):
        sc.texture_pages_from_mtl(str(tmp_path / "nope.mtl"))


def test_mtl_beside_obj_is_the_same_stem():
    assert sc.mtl_beside_obj("/a/b/MRS_T1_2023ann.obj") == "/a/b/MRS_T1_2023ann.mtl"
