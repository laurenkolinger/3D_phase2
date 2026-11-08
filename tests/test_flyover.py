"""
Module: tests/test_flyover.py
Purpose: src/flyover.py's pure-Python logic: readable id parsing, the
    period and label wording, the site name lookup and its fallback, and
    the scale bar's nice-number choice. None of this needs rasterio,
    numpy or Pillow (see the module under test's own docstring), so every
    test here runs for real under the default test interpreter; the
    camera path itself is tests/test_flyover3d_path.py, and the heavier,
    subprocess-based behaviour (Blender, the DEM/ortho fallback, ffmpeg)
    is tests/test_flyover_render.py and tests/test_flyover3d_fallback.py.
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


# -- flyover.SKETCHFAB_EXCLUDED_SEASONS: the token and the shared exclusion reason -----------------
#
# Hardcoded (review, T20261107: "hardcode hide the 23 ann and 24 pbl, but keep everything
# else"), not a setting any longer, so these tests exercise the actual constant directly rather
# than passing a list of their own.

def test_season_token_joins_year_and_season_with_no_extra_separator():
    assert flyover.season_token(flyover.SurveyId("MRS", 1, 2023, "ann")) == "2023ann"
    assert flyover.season_token(flyover.SurveyId("MRS", 1, 2024, "_pbl")) == "2024_pbl"


def test_excluded_seasons_is_exactly_2023ann_and_2024_pbl():
    assert flyover.SKETCHFAB_EXCLUDED_SEASONS == ("2023ann", "2024_pbl")


def test_skip_reason_names_the_excluded_token():
    reason = flyover.skip_reason("MRS_T1_2023ann")
    assert reason == "its season, 2023ann, is excluded from Sketchfab"


def test_skip_reason_is_none_for_a_season_not_excluded():
    assert flyover.skip_reason("MRS_T1_2025ann") is None


def test_skip_reason_excludes_by_year_not_by_season_alone():
    """2023ann excludes only the 2023 annual survey; 2024's own annual survey, a different
    year of the same season, is untouched (Lauren's ruling is year by year)."""
    assert flyover.skip_reason("MRS_T1_2024ann") is None


def test_skip_reason_also_excludes_2024_pbl():
    assert flyover.skip_reason("MRS_T1_2024_pbl") == "its season, 2024_pbl, is excluded from Sketchfab"


def test_skip_reason_is_none_for_an_id_that_is_not_a_readable_id():
    assert flyover.skip_reason("not-a-readable-id") is None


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

def test_nice_scale_cm_picks_the_largest_candidate_that_fits_under_the_cap():
    """At this pixel size, 20 cm (about 190 px) sits numerically closer to an old fixed 150 px
    target than 10 cm (about 95 px) does, so this also pins that the cap, not closeness to any
    target, decides: 20 cm is rejected for exceeding max_px, and 10 cm, comfortably under it, wins
    even though it is the one further from 150."""
    cm, px = flyover.nice_scale_cm(0.00105, max_px=150.0)
    assert cm == 10 and round(px) == 95


def test_nice_scale_cm_is_none_for_a_non_positive_or_non_finite_pixel_size():
    assert flyover.nice_scale_cm(0.0, max_px=150.0) is None
    assert flyover.nice_scale_cm(-0.001, max_px=150.0) is None
    assert flyover.nice_scale_cm(float("nan"), max_px=150.0) is None
    assert flyover.nice_scale_cm(float("inf"), max_px=150.0) is None
    assert flyover.nice_scale_cm(None, max_px=150.0) is None
    assert flyover.nice_scale_cm("0.001", max_px=150.0) is None
    assert flyover.nice_scale_cm(True, max_px=150.0) is None  # bool is an int subclass; excluded


def test_nice_scale_cm_falls_back_to_the_largest_candidate_when_every_one_is_too_small():
    """A very coarse pixel size (a tiny, heavily decimated frame) where even 200 m reads under 4 px."""
    cm, px = flyover.nice_scale_cm(1000.0, max_px=150.0)
    assert cm == flyover.SCALE_BAR_NICE_CM[-1]
    assert px == (cm / flyover.CM_PER_M) / 1000.0


def test_nice_scale_cm_falls_back_to_the_smallest_candidate_when_every_one_is_too_wide():
    """A very fine pixel size (an extreme close-up) where even 1 cm reads wider than the cap: a
    correct bar a little wider than the cap still reads, which no bar at all does not."""
    cm, px = flyover.nice_scale_cm(0.00001, max_px=150.0)
    assert cm == flyover.SCALE_BAR_NICE_CM[0]
    assert px == (cm / flyover.CM_PER_M) / 0.00001


def test_nice_scale_cm_respects_a_generous_cap_exactly_as_before():
    """A cap wide enough that it never binds behaves exactly like picking a candidate under a
    loose ceiling: the largest one that still clears SCALE_BAR_MIN_VISIBLE_PX and the cap."""
    cm, px = flyover.nice_scale_cm(0.001, max_px=1000.0)
    assert cm == 100 and px == 1000.0


# The 3D camera path itself (ease_in_out, the beat schedule, always-above/never-behind/loop-closes)
# is tests/test_flyover3d_path.py, against src/flyover3d_path.py, which this module's render_video
# calls; the DEM/orthomosaic fallback mesh is tests/test_flyover3d_fallback.py.


# -- picking the model: the cheap, local check before ever handing anything to Blender -----------

def test_why_model_unreadable_accepts_a_real_looking_obj(tmp_path):
    obj = tmp_path / "model.obj"
    obj.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
    assert flyover._why_model_unreadable(str(obj)) is None


def test_why_model_unreadable_for_none():
    assert "no model path" in flyover._why_model_unreadable(None)


def test_why_model_unreadable_for_an_empty_string():
    assert "no model path" in flyover._why_model_unreadable("")


def test_why_model_unreadable_for_a_missing_file(tmp_path):
    missing = str(tmp_path / "no_such_model.obj")
    assert "does not exist" in flyover._why_model_unreadable(missing)


def test_why_model_unreadable_for_an_empty_file(tmp_path):
    obj = tmp_path / "model.obj"
    obj.write_bytes(b"")
    assert "is empty" in flyover._why_model_unreadable(str(obj))


def test_why_model_unreadable_for_a_file_with_no_vertex_line(tmp_path):
    obj = tmp_path / "model.obj"
    obj.write_text("f 1 2 3\n", encoding="utf-8")
    assert "no vertex or no face" in flyover._why_model_unreadable(str(obj))


def test_why_model_unreadable_for_a_file_with_no_face_line(tmp_path):
    obj = tmp_path / "model.obj"
    obj.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\n", encoding="utf-8")
    assert "no vertex or no face" in flyover._why_model_unreadable(str(obj))


def test_why_model_unreadable_for_a_hostile_non_obj_file(tmp_path):
    obj = tmp_path / "model.obj"
    obj.write_bytes(b"\x00\x01\xff\xfe not an obj at all")
    assert "no vertex or no face" in flyover._why_model_unreadable(str(obj))


def test_why_model_unreadable_for_a_directory_instead_of_a_file(tmp_path):
    directory = tmp_path / "model.obj"
    directory.mkdir()
    assert "does not exist" in flyover._why_model_unreadable(str(directory))
