"""
Module: tests/test_flyover.py
Purpose: src/flyover.py's pure-Python logic: readable id parsing, the
    period and label wording, the site name lookup and its fallback, the
    scale bar's nice-number choice, and the camera path's keyframes and
    timeline math. None of this needs rasterio, numpy or Pillow (see the
    module under test's own docstring), so every test here runs for real
    under the default test interpreter; the heavier, array- and
    subprocess-based behaviour (reading a real orthomosaic, drawing a
    frame, calling ffmpeg) is tests/test_flyover_render.py instead.
Inputs: tiny CSV and JSON fixtures written under pytest's tmp_path.
Outputs: none outside tmp_path.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

CLONE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CLONE / "src"))

import flyover  # noqa: E402


# -- readable id and period wording --------------------------------------------------------------

def test_parse_readable_id_splits_site_transect_year_and_season():
    parsed = flyover.parse_readable_id("MRS_T1_2024_pbl")
    assert parsed == flyover.SurveyId(site_code="MRS", transect=1, year=2024, season_token="_pbl")


def test_parse_readable_id_upper_cases_a_lower_case_site_code():
    assert flyover.parse_readable_id("mrs_T12_2024ann").site_code == "MRS"
    assert flyover.parse_readable_id("mrs_T12_2024ann").transect == 12


def test_parse_readable_id_returns_none_for_text_that_is_not_one():
    assert flyover.parse_readable_id("not a readable id") is None
    assert flyover.parse_readable_id("") is None
    assert flyover.parse_readable_id("MRS_T1_2024") is None  # no season token


def test_period_words_for_both_seasons():
    assert flyover.period_words(flyover.SurveyId("MRS", 1, 2024, "ann")) == "2024 Annual"
    assert flyover.period_words(flyover.SurveyId("MRS", 1, 2025, "_pbl")) == "2025 Post bleaching"


# -- the site table and its fallback --------------------------------------------------------------

def test_read_site_names_reads_the_platform_s_two_columns(tmp_path):
    table = tmp_path / "site_codes.csv"
    table.write_text("site,site_code\nMeri Shoal,MRS\nFlat Cay,FLC\n", encoding="utf-8")
    assert flyover.read_site_names(table) == {"MRS": "Meri Shoal", "FLC": "Flat Cay"}


def test_read_site_names_upper_cases_the_code_and_skips_a_blank_row(tmp_path):
    table = tmp_path / "site_codes.csv"
    table.write_text("site,site_code\nMeri Shoal,mrs\n,\n", encoding="utf-8")
    assert flyover.read_site_names(table) == {"MRS": "Meri Shoal"}


def test_read_site_names_returns_empty_for_a_missing_file(tmp_path):
    assert flyover.read_site_names(tmp_path / "does_not_exist.csv") == {}


def test_read_site_names_returns_empty_for_a_hostile_file(tmp_path):
    """A directory where a file is expected raises IsADirectoryError, caught the same as any OSError."""
    hostile = tmp_path / "site_codes.csv"
    hostile.mkdir()
    assert flyover.read_site_names(hostile) == {}


def test_site_label_with_and_without_a_known_name():
    assert flyover.site_label("MRS", {"MRS": "Meri Shoal"}) == "Meri Shoal (MRS)"
    assert flyover.site_label("ZZZ", {"MRS": "Meri Shoal"}) == "Site ZZZ"
    assert flyover.site_label("ZZZ", {}) == "Site ZZZ"


# -- the survey date, read from an existing VIGIL manifest, best effort --------------------------

def test_read_survey_date_finds_the_matching_timepoint(tmp_path):
    manifest = tmp_path / "vigil_manifest.json"
    manifest.write_text(
        '{"timepoints": [{"label": "MRS_T1_2023ann", "date": "2023-12-07"}, '
        '{"label": "MRS_T1_2024_pbl", "date": "2024-04-22"}]}', encoding="utf-8")
    assert flyover.read_survey_date(manifest, "MRS_T1_2024_pbl").isoformat() == "2024-04-22"


def test_read_survey_date_is_none_for_an_id_the_manifest_does_not_have(tmp_path):
    manifest = tmp_path / "vigil_manifest.json"
    manifest.write_text('{"timepoints": [{"label": "MRS_T1_2023ann", "date": "2023-12-07"}]}', encoding="utf-8")
    assert flyover.read_survey_date(manifest, "MRS_T1_2099ann") is None


def test_read_survey_date_is_none_for_a_missing_manifest(tmp_path):
    assert flyover.read_survey_date(tmp_path / "no_such_file.json", "MRS_T1_2024_pbl") is None


def test_read_survey_date_is_none_for_a_manifest_that_is_not_json(tmp_path):
    manifest = tmp_path / "vigil_manifest.json"
    manifest.write_text("this is not json {{{", encoding="utf-8")
    assert flyover.read_survey_date(manifest, "MRS_T1_2024_pbl") is None


def test_read_survey_date_is_none_for_an_unparseable_date_string(tmp_path):
    manifest = tmp_path / "vigil_manifest.json"
    manifest.write_text('{"timepoints": [{"label": "MRS_T1_2024_pbl", "date": "not-a-date"}]}', encoding="utf-8")
    assert flyover.read_survey_date(manifest, "MRS_T1_2024_pbl") is None


def test_read_survey_date_is_none_when_timepoints_is_not_a_list(tmp_path):
    manifest = tmp_path / "vigil_manifest.json"
    manifest.write_text('{"timepoints": "not a list"}', encoding="utf-8")
    assert flyover.read_survey_date(manifest, "MRS_T1_2024_pbl") is None


# -- the one-line label -------------------------------------------------------------------------

def test_label_line_with_every_part_known(tmp_path):
    manifest = tmp_path / "vigil_manifest.json"
    manifest.write_text('{"timepoints": [{"label": "MRS_T1_2023ann", "date": "2023-12-07"}]}', encoding="utf-8")
    text = flyover.label_line("MRS_T1_2023ann", {"MRS": "Meri Shoal"}, manifest)
    assert text == "Meri Shoal (MRS)  |  transect 1  |  7 December 2023  |  2023 Annual"


def test_label_line_without_a_manifest_omits_the_date(tmp_path):
    text = flyover.label_line("MRS_T1_2023ann", {"MRS": "Meri Shoal"}, None)
    assert text == "Meri Shoal (MRS)  |  transect 1  |  2023 Annual"


def test_label_line_with_a_site_code_the_table_does_not_know():
    text = flyover.label_line("ZZZ_T3_2024ann", {}, None)
    assert text == "Site ZZZ  |  transect 3  |  2024 Annual"


def test_label_line_returns_an_id_that_is_not_a_readable_id_unchanged():
    assert flyover.label_line("some-other-id", {}, None) == "some-other-id"


# -- the scale bar's nice-number choice -----------------------------------------------------------

def test_nice_scale_cm_picks_the_closest_candidate_to_the_target_pixel_width():
    cm, px = flyover.nice_scale_cm(0.0008)  # 10 cm -> 125 px, 20 cm -> 250 px; target is 150 px
    assert cm == 10 and round(px) == 125


def test_nice_scale_cm_is_none_for_a_non_positive_or_non_finite_pixel_size():
    assert flyover.nice_scale_cm(0.0) is None
    assert flyover.nice_scale_cm(-0.001) is None
    assert flyover.nice_scale_cm(float("nan")) is None
    assert flyover.nice_scale_cm(float("inf")) is None
    assert flyover.nice_scale_cm(None) is None
    assert flyover.nice_scale_cm("0.001") is None
    assert flyover.nice_scale_cm(True) is None  # bool is an int subclass; excluded explicitly


def test_nice_scale_cm_falls_back_to_the_largest_candidate_when_every_one_is_too_small():
    """A very coarse pixel size (a tiny, heavily decimated frame) where even 200 m reads under 4 px."""
    cm, px = flyover.nice_scale_cm(1000.0)
    assert cm == flyover.SCALE_BAR_NICE_CM[-1]
    assert px == (cm / flyover.CM_PER_M) / 1000.0


# -- the camera path ------------------------------------------------------------------------------

def test_ease_in_out_bounds_and_midpoint():
    assert flyover.ease_in_out(0.0) == 0.0
    assert flyover.ease_in_out(1.0) == 1.0
    assert flyover.ease_in_out(0.5) == 0.5
    assert flyover.ease_in_out(-5.0) == 0.0  # clamped
    assert flyover.ease_in_out(5.0) == 1.0  # clamped


def test_long_axis_of_picks_the_longer_side_and_ties_go_to_width():
    assert flyover.long_axis_of(flyover.Box(0, 0, 100, 10)) == "width"
    assert flyover.long_axis_of(flyover.Box(0, 0, 10, 100)) == "height"
    assert flyover.long_axis_of(flyover.Box(0, 0, 50, 50)) == "width"


def test_close_zoom_size_divides_the_long_axis_and_keeps_the_output_aspect():
    """A box wide enough that the short axis is not the binding limit: the ordinary 1/3 zoom applies."""
    width, height = flyover.close_zoom_size(flyover.Box(0, 0, 900, 300), "width")
    assert round(width, 3) == 300.0
    assert round(width / height, 3) == round(flyover.OUTPUT_ASPECT, 3)


def test_close_zoom_size_hugs_a_thin_ribbon_s_own_short_axis():
    """A long, thin survey (review note C, T20261104-171356): the close zoom must never ask for more
    of the short axis than the survey actually has, so it fills the frame's height completely
    instead of a letterboxed black margin above and below; the long axis follows, zoomed in less
    than the ordinary CLOSE_ZOOM_FACTOR, because the short axis, not the zoom factor, is binding."""
    whole = flyover.Box(0, 0, 900, 90)  # a 10:1 ribbon, close to MRS_T1_2024ann's and 2025_pbl's own shape
    width, height = flyover.close_zoom_size(whole, "width")
    assert height == whole.height
    assert round(width / height, 3) == round(flyover.OUTPUT_ASPECT, 3)
    assert width < whole.width / flyover.CLOSE_ZOOM_FACTOR


def test_close_zoom_size_hugs_a_thin_ribbon_s_own_short_axis_on_the_height_branch():
    """The same cap, for a survey whose long axis is height instead of width."""
    whole = flyover.Box(0, 0, 90, 900)
    width, height = flyover.close_zoom_size(whole, "height")
    assert width == whole.width
    assert round(width / height, 3) == round(flyover.OUTPUT_ASPECT, 3)
    assert height < whole.height / flyover.CLOSE_ZOOM_FACTOR


def test_glide_keyframes_sit_flush_with_each_end_of_the_long_axis():
    whole = flyover.Box(left=0, top=0, right=900, bottom=100)
    whole_out, start, end = flyover.glide_keyframes(whole)
    assert whole_out == whole
    assert start.left == whole.left  # flush with the left edge, never past it
    assert end.right == whole.right  # flush with the right edge, never past it
    # One zoom level throughout the glide: start and end are built from the same close_zoom_size
    # call, so their width and height agree to float precision, not necessarily to the last bit
    # (each box's own centre differs by hundreds of pixels, and centre +/- half a size does not
    # always cancel identically at very different magnitudes).
    assert start.width == pytest.approx(end.width) and start.height == pytest.approx(end.height)
    assert start.center[1] == end.center[1] == whole.center[1]  # the short axis never moves


def test_camera_pose_at_starts_and_ends_on_the_whole_view_for_a_seamless_loop():
    whole = flyover.Box(left=0, top=0, right=900, bottom=100)
    _whole, start, end = flyover.glide_keyframes(whole)
    at_start = flyover.camera_pose_at(0.0, whole, start, end)
    at_end = flyover.camera_pose_at(flyover.TOTAL_DURATION_S, whole, start, end)
    assert at_start == whole
    assert at_end == whole


def test_camera_pose_at_reaches_the_close_keyframes_at_each_segment_boundary():
    whole = flyover.Box(left=0, top=0, right=900, bottom=100)
    _whole, start, end = flyover.glide_keyframes(whole)
    at_zoom_in_end = flyover.camera_pose_at(flyover.DURATION_ZOOM_IN_S, whole, start, end)
    at_glide_end = flyover.camera_pose_at(flyover.DURATION_ZOOM_IN_S + flyover.DURATION_GLIDE_S, whole, start, end)
    assert at_zoom_in_end == start
    assert at_glide_end == end


def test_camera_pose_at_moves_strictly_between_keyframes_mid_segment():
    """A pose halfway through the glide sits strictly between the two close keyframes, not on either."""
    whole = flyover.Box(left=0, top=0, right=900, bottom=100)
    _whole, start, end = flyover.glide_keyframes(whole)
    mid_t = flyover.DURATION_ZOOM_IN_S + flyover.DURATION_GLIDE_S / 2.0
    mid = flyover.camera_pose_at(mid_t, whole, start, end)
    assert start.left < mid.left < end.left
    assert mid.width == pytest.approx(start.width)  # the glide only moves the centre, never the zoom level


def test_camera_pose_at_rejects_a_negative_time():
    whole = flyover.Box(left=0, top=0, right=900, bottom=100)
    _whole, start, end = flyover.glide_keyframes(whole)
    try:
        flyover.camera_pose_at(-1.0, whole, start, end)
        raise AssertionError("a negative time must raise ValueError")
    except ValueError:
        pass


def test_box_from_center_never_shrinks_below_min_crop_px():
    box = flyover._box_from_center((10, 10), 0.0, 0.0)
    assert box.width == flyover.MIN_CROP_PX and box.height == flyover.MIN_CROP_PX
