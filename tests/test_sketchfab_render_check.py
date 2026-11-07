"""
Module: tests/test_sketchfab_render_check.py
Purpose: The render-based colour check's pure Python parts (src/sketchfab_copy.py's
    _model_bounds, _render_views, paired_render_histograms): no numpy, no Metashape, needing
    nothing beyond this file's own tiny synthetic vertices and pixel buffers. The Metashape-
    touching parts (_render_view_image, compare_rendered_views's own renderImage calls) are
    covered in tests/test_sketchfab_copy_pipeline.py against the fake.
Inputs: none outside this file.
Outputs: none.
Environment: needs no Metashape, real or fake; runs under the default test Python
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


# -- _model_bounds: a stride-sampled bounding box from plain vertices --------------------------

class _Coord:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z


class _Vertex:
    def __init__(self, x, y, z):
        self.coord = _Coord(x, y, z)


class _StandInModel:
    """Just enough of Metashape.Model for _model_bounds: len() and indexed access to vertices."""

    def __init__(self, coords):
        self.vertices = [_Vertex(*c) for c in coords]


def test_bounds_of_a_single_vertex_is_a_zero_size_box():
    model = _StandInModel([(1.0, 2.0, 3.0)])
    low, high = sc._model_bounds(model)
    assert low == (1.0, 2.0, 3.0)
    assert high == (1.0, 2.0, 3.0)


def test_bounds_span_the_full_min_and_max_of_every_axis():
    model = _StandInModel([(-1.0, 0.0, 5.0), (3.0, -2.0, 1.0), (0.0, 4.0, 0.0)])
    low, high = sc._model_bounds(model)
    assert low == (-1.0, -2.0, 0.0)
    assert high == (3.0, 4.0, 5.0)


def test_bounds_of_no_vertex_is_refused():
    with pytest.raises(sc.SketchfabCopyError, match="no vertex"):
        sc._model_bounds(_StandInModel([]))


def test_a_large_vertex_count_is_stride_sampled_not_fully_scanned():
    """BOUNDS_SAMPLE_TARGET bounds the scan, not the vertex count; a real survey's own extreme
    points (the true min and max) are vanishingly unlikely to fall entirely between the evenly
    spaced samples this takes, and this synthetic case places them at two indices the same
    stride calculation always reaches: 0, and the last multiple of the stride below the vertex
    count."""
    count = sc.BOUNDS_SAMPLE_TARGET * 5
    stride = count // sc.BOUNDS_SAMPLE_TARGET
    coords = [(0.0, 0.0, 0.0)] * count
    coords[0] = (-10.0, -10.0, -10.0)
    coords[count - stride] = (10.0, 10.0, 10.0)
    low, high = sc._model_bounds(_StandInModel(coords))
    assert low == (-10.0, -10.0, -10.0)
    assert high == (10.0, 10.0, 10.0)


# -- _render_views: three views, axes picked from the bounding box's own extents -----------------

def test_three_named_views_are_built():
    bounds = ((0.0, 0.0, 0.0), (6.0, 2.0, 1.0))
    views = sc._render_views(bounds)
    assert [v["name"] for v in views] == ["top_down", "oblique_a", "oblique_b"]
    for view in views:
        assert view["width_px"] == sc.RENDER_IMAGE_PX
        assert view["height_px"] == sc.RENDER_IMAGE_PX
        assert view["f_px"] > 0


def test_the_smallest_extent_is_up_the_top_down_view_sits_above_centre():
    """x: 6 (length), y: 2 (width), z: 1 (the smallest, relief/up), matching the real
    MRS_T1_2023ann survey's own proportions (5.71 by 2.88 by 1.04 m, length by width by relief)."""
    bounds = ((0.0, 0.0, 0.0), (6.0, 2.0, 1.0))
    views = sc._render_views(bounds)
    top_down = next(v for v in views if v["name"] == "top_down")
    center = (3.0, 1.0, 0.5)
    assert top_down["position"][0] == pytest.approx(center[0])
    assert top_down["position"][1] == pytest.approx(center[1])
    assert top_down["position"][2] > center[2]  # above the model, along its own up (z) axis


def test_the_two_obliques_sit_on_opposite_ends_of_the_length_axis():
    bounds = ((0.0, 0.0, 0.0), (6.0, 2.0, 1.0))
    views = sc._render_views(bounds)
    oblique_a = next(v for v in views if v["name"] == "oblique_a")
    oblique_b = next(v for v in views if v["name"] == "oblique_b")
    center_x = 3.0
    assert (oblique_a["position"][0] - center_x) > 0
    assert (oblique_b["position"][0] - center_x) < 0
    # elevated above the model's own mid-height, like the top-down view, so each oblique looks
    # down at the surface rather than edge-on along it
    assert oblique_a["position"][2] > 0.5
    assert oblique_b["position"][2] > 0.5


def test_a_degenerate_bounding_box_is_refused():
    with pytest.raises(sc.SketchfabCopyError, match="no extent"):
        sc._render_views(((0.0, 0.0, 0.0), (0.0, 0.0, 0.0)))


def test_views_are_plain_numbers_no_metashape_type_needed():
    """_render_views itself never imports or constructs a Metashape type (it is pure Python, run
    without Metashape in this file); _render_view_image is what turns a view into a real
    Matrix/Calibration pair, tested separately against the fake."""
    bounds = ((0.0, 0.0, 0.0), (2.0, 1.0, 0.1))
    for view in sc._render_views(bounds):
        for key in ("position", "right", "image_down", "forward"):
            assert isinstance(view[key], tuple) and len(view[key]) == 3
        assert isinstance(view["f_px"], float)


# -- paired_render_histograms: joint validity (alpha in both) and the mean absolute difference --

def make_rgba_raw(pixels: list) -> bytes:
    """A flat RGBA U8 sample buffer from a list of (r, g, b, a) tuples, row-major."""
    flat = array.array("B")
    for pixel in pixels:
        flat.extend(pixel)
    return flat.tobytes()


def test_a_pixel_background_in_either_side_is_excluded_from_both():
    # 1x3 image: pixel 0 valid in both, pixel 1 background in A only, pixel 2 background in B only
    a_raw = make_rgba_raw([(100, 100, 100, 255), (100, 100, 100, 0), (100, 100, 100, 255)])
    b_raw = make_rgba_raw([(100, 100, 100, 255), (100, 100, 100, 255), (100, 100, 100, 0)])
    result = sc.paired_render_histograms(a_raw, b_raw, 3, 1, 4, 4, 255, "test")
    assert result["valid"] == 1
    assert result["a"]["r"][100] == 1
    assert result["b"]["r"][100] == 1


def test_mean_absolute_difference_averages_the_three_channels_over_valid_pixels_only():
    # two valid pixels: (10,10,10) vs (20,10,10) [abs diffs 10,0,0 -> mean 10/3] and
    # (0,0,0) vs (0,0,30) [abs diffs 0,0,30 -> mean 10]; one background-in-B pixel excluded.
    a_raw = make_rgba_raw([(10, 10, 10, 255), (0, 0, 0, 255), (5, 5, 5, 255)])
    b_raw = make_rgba_raw([(20, 10, 10, 255), (0, 0, 30, 255), (5, 5, 5, 0)])
    result = sc.paired_render_histograms(a_raw, b_raw, 3, 1, 4, 4, 255, "test")
    assert result["valid"] == 2
    expected_mad = ((10 / 3) + 10) / 2
    assert result["mad_sum"] / result["valid"] == pytest.approx(expected_mad)


def test_mean_absolute_difference_is_rescaled_to_0_255_for_a_16_bit_render():
    """A real Metashape render came back U16 (full_scale 65535); the review's own reproduction
    on MRS_T1_2024ann first read a mean absolute difference over 370, nearly one and a half
    times the entire 0-255 scale, because this sum was computed on the raw 16-bit samples with
    no rescaling. The same pixel pair as the 8-bit test above, at 16-bit depth, must read the
    identical mad_sum once valid is divided out: scaling commutes with both the absolute
    difference and the mean."""
    def u16(pixels):
        return array.array("H", [v for pixel in pixels for v in pixel]).tobytes()

    scale = 65535 / 255
    a_raw = u16([(round(10 * scale), round(10 * scale), round(10 * scale), 65535)])
    b_raw = u16([(round(20 * scale), round(10 * scale), round(10 * scale), 65535)])
    result = sc.paired_render_histograms(a_raw, b_raw, 1, 1, 4, 4, 65535, "test")
    assert result["valid"] == 1
    assert result["mad_sum"] / result["valid"] == pytest.approx(10 / 3, abs=0.05)


def test_no_pixel_valid_in_both_is_zero_valid_not_an_error():
    a_raw = make_rgba_raw([(10, 10, 10, 0)])
    b_raw = make_rgba_raw([(10, 10, 10, 0)])
    result = sc.paired_render_histograms(a_raw, b_raw, 1, 1, 4, 4, 255, "test")
    assert result["valid"] == 0


def test_a_channel_count_other_than_rgba_is_refused():
    with pytest.raises(sc.SketchfabCopyError, match="alpha"):
        sc.paired_render_histograms(b"\x00" * 3, b"\x00" * 3, 1, 1, 3, 3, 255, "test")


def test_a_wrong_sized_buffer_is_refused():
    with pytest.raises(sc.SketchfabCopyError, match="bytes"):
        sc.paired_render_histograms(b"\x00" * 3, make_rgba_raw([(0, 0, 0, 0)]), 1, 1, 4, 4, 255, "test")


def test_a_and_b_may_carry_different_band_counts_each_reading_its_own_last_band_as_alpha():
    """Review (docs/adr/0008, R-follow-up): a real survey's B came back with one extra band
    ahead of the render's own add_alpha one (5 against A's 4). A's own last band (index 3) and
    B's own last band (index 4, not 3) must each be read as that side's own alpha; a naive
    shared offset would misread B's own native-alpha band as colour or vice versa."""
    # A: 4 bands (r, g, b, alpha). B: 5 bands (r, g, b, native_alpha, render_alpha).
    a_raw = make_rgba_raw([(100, 100, 100, 255)])
    b_matching = make_rgba_raw([(100, 100, 100, 200, 255)])  # band 3 (200) is not alpha here
    result = sc.paired_render_histograms(a_raw, b_matching, 1, 1, 4, 5, 255, "test")
    assert result["valid"] == 1
    assert result["a"]["r"][100] == 1 and result["b"]["r"][100] == 1
    assert result["mad_sum"] == 0  # colour bands agree; band 3 was correctly skipped, not compared

    b_background = make_rgba_raw([(100, 100, 100, 255, 0)])  # band 4 (the real alpha) is 0
    result = sc.paired_render_histograms(a_raw, b_background, 1, 1, 4, 5, 255, "test")
    assert result["valid"] == 0  # B's own last band says background, so the pixel is excluded


def test_a_band_count_under_four_on_either_side_is_refused():
    with pytest.raises(sc.SketchfabCopyError, match="alpha"):
        sc.paired_render_histograms(b"\x00" * 3, make_rgba_raw([(0, 0, 0, 0)]), 1, 1, 3, 4, 255, "test")
    with pytest.raises(sc.SketchfabCopyError, match="alpha"):
        sc.paired_render_histograms(make_rgba_raw([(0, 0, 0, 0)]), b"\x00" * 3, 1, 1, 4, 3, 255, "test")


def test_the_mad_tolerance_is_justified_by_the_review_s_own_numbers():
    """Review: two real surveys' own correct copies read 2.9 to 3.2; this limit leaves headroom
    for that same per-survey registration and anti-aliasing noise while still catching a
    multi-level colour fault (see the constant's own comment for the full reasoning)."""
    assert sc.MAD_TOLERANCE_LEVELS > 3.2
    assert sc.MAD_TOLERANCE_LEVELS <= 10.0  # loose enough to be real headroom, not a rubber stamp
