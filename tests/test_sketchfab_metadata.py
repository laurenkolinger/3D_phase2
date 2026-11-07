"""
Module: tests/test_sketchfab_metadata.py
Purpose: src/sketchfab_metadata.py's title and description builders: the 48-character title cap
    and its two-step fallback (shorten the season, then fall back to the site code), the
    TCRMP{YYYYMMDD} filmed-date parse, and the description's one-fact-per-line, nothing-fabricated,
    never-"UVI", under-1024-character rules.
Inputs: none outside this file.
Outputs: none.
Environment: runs under the default test Python
    (/mnt/rip/vicarius_drive/vicarius_ui_os/.venv/bin/python).
"""
from __future__ import annotations

import math
import os
import sys

import pytest

CLONE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(CLONE, "src"))

import sketchfab_metadata as sm  # noqa: E402

SITE_NAMES = {"MRS": "Meri Shoal", "SHR": "Seahorse Cottage Shoal", "LBH": "Lang Bank Red Hind FSA"}


# -- build_title ----------------------------------------------------------------------------

def test_a_short_title_needs_no_shortening():
    assert sm.build_title("MRS_T1_2024ann", SITE_NAMES) == "Meri Shoal T1 TCRMP, 2024 Annual"


def test_the_post_bleaching_season_is_title_cased():
    assert sm.build_title("MRS_T1_2025_pbl", SITE_NAMES) == "Meri Shoal T1 TCRMP, 2025 Post Bleaching"


def test_a_long_site_name_shortens_the_season_first():
    """Seahorse Cottage Shoal T1 TCRMP, 2025 Post Bleaching is 53 characters, over the cap;
    shortening the season to PBL brings it to 42, which fits without touching the site name."""
    title = sm.build_title("SHR_T1_2025_pbl", SITE_NAMES)
    assert title == "Seahorse Cottage Shoal T1 TCRMP, 2025 PBL"
    assert len(title) <= sm.TITLE_MAX_CHARS


def test_annual_shortens_to_ann_not_the_bare_token():
    title = sm.build_title("SHR_T10_2024ann", SITE_NAMES)
    assert "2024 Ann" in title
    assert len(title) <= sm.TITLE_MAX_CHARS


def test_a_still_too_long_title_falls_back_to_the_site_code():
    """A synthetic site name long enough that even the shortened season still exceeds the cap."""
    names = {"ZZZ": "A Very Long Hypothetical Site Name For Testing"}
    title = sm.build_title("ZZZ_T1_2025_pbl", names)
    assert title == "ZZZ T1 TCRMP, 2025 PBL"
    assert len(title) <= sm.TITLE_MAX_CHARS


def test_an_unresolved_site_code_is_used_bare_not_a_placeholder():
    assert sm.build_title("XYZ_T2_2024ann", {}) == "XYZ T2 TCRMP, 2024 Annual"


def test_an_id_that_is_not_a_readable_id_is_returned_unchanged():
    assert sm.build_title("not-a-readable-id", SITE_NAMES) == "not-a-readable-id"


def test_every_title_in_this_file_is_within_the_cap():
    for readable_id in ("MRS_T1_2024ann", "MRS_T1_2025_pbl", "SHR_T1_2025_pbl", "SHR_T10_2024ann"):
        assert len(sm.build_title(readable_id, SITE_NAMES)) <= sm.TITLE_MAX_CHARS


# -- filmed_date_words ------------------------------------------------------------------------

def test_filmed_date_is_read_from_the_tcrmp_filename_law():
    assert sm.filmed_date_words("TCRMP20241122_3D_MRS_T1_Proxy.MOV") == "22 November 2024"


def test_filmed_date_reads_only_the_first_of_several_video_names():
    assert sm.filmed_date_words("TCRMP20230107_3D_MRS_T1.MOV;TCRMP20230107_3D_MRS_T1_b.MOV") == "7 January 2023"


def test_filmed_date_is_none_for_no_video_name():
    assert sm.filmed_date_words(None) is None
    assert sm.filmed_date_words("") is None


def test_filmed_date_is_none_for_a_name_with_no_tcrmp_date():
    assert sm.filmed_date_words("some_other_video.mov") is None


def test_filmed_date_is_none_for_an_impossible_month():
    assert sm.filmed_date_words("TCRMP20241399_3D_MRS_T1.MOV") is None


# -- build_description ------------------------------------------------------------------------

def test_a_description_with_every_fact_present():
    text = sm.build_description(date_filmed="22 November 2024", coverage_area_m2=12.34,
                                 coverage_length_m=5.71, coverage_width_m=2.88, scale_error_pct=0.599,
                                 scale_error_mm=4.489, target_faces=999999, texture_size_px=8192)
    lines = text.splitlines()
    assert lines[0] == "Filmed 22 November 2024."
    assert lines[1] == "Covers about 12.3 square metres (5.7 by 2.9 m)."
    assert lines[2] == "Scale measured to within 0.6% (4.5 mm) of true."
    assert lines[3] == "Simplified to a target of 999,999 faces with a 8192px texture."
    assert lines[4] == sm.COLOUR_CORRECTION_LINE
    assert lines[5] == sm.PROGRAM_LINE
    assert lines[6] == sm.ATTRIBUTION_LINE


def test_a_missing_fact_is_left_out_not_blank_or_unknown():
    text = sm.build_description()
    assert "unknown" not in text.lower()
    assert "none" not in text.lower()
    assert "Filmed" not in text
    assert "Covers" not in text
    assert "Scale" not in text
    assert "Simplified" not in text and "Textured" not in text
    # The program and attribution lines always appear, even with every other fact missing.
    assert sm.PROGRAM_LINE in text
    assert sm.ATTRIBUTION_LINE in text
    assert sm.COLOUR_CORRECTION_LINE in text


def test_area_alone_is_shown_without_a_length_and_width_it_does_not_have():
    text = sm.build_description(coverage_area_m2=9.0)
    assert "Covers about 9.0 square metres." in text
    assert "by" not in text


def test_length_and_width_are_never_shown_without_an_area():
    """coverage_length_m and coverage_width_m alone, with no coverage_area_m2, name no fact this
    module was not given explicit permission to assert (the review's own area line pairs them)."""
    text = sm.build_description(coverage_length_m=5.71, coverage_width_m=2.88)
    assert "Covers" not in text


def test_scale_error_percent_alone_is_shown_without_the_absolute_figure_it_does_not_have():
    text = sm.build_description(scale_error_pct=0.6)
    assert "Scale measured to within 0.6% of true." in text


def test_scale_error_absolute_figure_alone_is_shown_without_the_percent_it_does_not_have():
    text = sm.build_description(scale_error_mm=4.5)
    assert "Scale measured to within 4.5 mm of true." in text


def test_face_count_alone_is_shown_without_the_texture_size_it_does_not_have():
    text = sm.build_description(target_faces=500000)
    assert "Simplified to a target of 500,000 faces." in text


def test_texture_size_alone_is_shown_without_the_face_count_it_does_not_have():
    text = sm.build_description(texture_size_px=4096)
    assert "Textured at 4096px." in text


def test_the_description_never_writes_the_string_uvi():
    text = sm.build_description(date_filmed="1 January 2024", coverage_area_m2=1.0, scale_error_pct=1.0,
                                 scale_error_mm=1.0, target_faces=1, texture_size_px=1)
    assert "UVI" not in text


def test_every_description_in_this_file_is_within_sketchfab_s_character_limit():
    text = sm.build_description(date_filmed="22 November 2024", coverage_area_m2=1234.5,
                                 coverage_length_m=567.8, coverage_width_m=90.1, scale_error_pct=12.3,
                                 scale_error_mm=456.7, target_faces=10_000_000, texture_size_px=16384)
    assert len(text) <= sm.DESCRIPTION_MAX_CHARS


def test_a_description_over_the_character_limit_is_refused(monkeypatch):
    """Not reachable from any real combination of these facts (the test above proves the
    largest realistic one fits), but the guard itself must work: forcing one line to the
    oversized string directly proves it, rather than leaving it untested."""
    huge = "x" * (sm.DESCRIPTION_MAX_CHARS + 1)
    monkeypatch.setattr(sm, "_area_words", lambda *args, **kwargs: huge)
    with pytest.raises(ValueError, match="1024"):
        sm.build_description(coverage_area_m2=1.0)


# -- read_obj_vertices, vertical_axis_index, long_axis_angle_degrees, orientation_option --------

def write_obj(tmp_path, vertices) -> str:
    """A minimal real OBJ file of just "v x y z" lines (one triangle face, never read by these
    functions, so the vertex count alone decides whether a model is even valid geometry)."""
    path = tmp_path / "model.obj"
    lines = [f"v {x} {y} {z}" for x, y, z in vertices]
    lines.append("f 1 2 3")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(path)


RECTANGLE = [(-5.0, -1.0, 0.0), (5.0, -1.0, 0.0), (5.0, 1.0, 0.0), (-5.0, 1.0, 0.0), (0.0, 0.0, 0.01)]


def test_read_obj_vertices_reads_every_v_line(tmp_path):
    path = write_obj(tmp_path, RECTANGLE)
    assert sm.read_obj_vertices(path) == RECTANGLE


def test_read_obj_vertices_stops_at_the_first_non_v_line_after_the_block(tmp_path):
    """A multi-gigabyte model's own, much larger face block is never read."""
    path = tmp_path / "model.obj"
    path.write_text("v 0 0 0\nv 1 0 0\nvt 0 0\nTHIS LINE WOULD RAISE IF PARSED AS A VERTEX\n",
                    encoding="utf-8")
    assert sm.read_obj_vertices(str(path)) == [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0)]


def test_read_obj_vertices_of_a_missing_file_is_refused():
    with pytest.raises(sm.SketchfabCopyError, match="cannot be read"):
        sm.read_obj_vertices("/no/such/file.obj")


def test_vertical_axis_index_is_the_smallest_extent():
    """Matches sketchfab_copy._render_views's own verified real-survey proportions (5.71 by 2.88
    by 1.04 m, length by width by relief): z (index 2) is smallest here too."""
    assert sm.vertical_axis_index(RECTANGLE) == 2


def test_vertical_axis_index_of_fewer_than_two_vertices_is_refused():
    with pytest.raises(sm.SketchfabCopyError, match="two vertices"):
        sm.vertical_axis_index([(0.0, 0.0, 0.0)])


def test_long_axis_angle_of_an_axis_aligned_rectangle_is_zero():
    angle, up = sm.long_axis_angle_degrees(RECTANGLE)
    assert angle == pytest.approx(0.0, abs=1e-6)
    assert up == 2


def test_long_axis_angle_of_a_rotated_rectangle_matches_the_rotation():
    theta = math.radians(30.0)
    rotated = [(x * math.cos(theta) - y * math.sin(theta), x * math.sin(theta) + y * math.cos(theta), z)
              for x, y, z in RECTANGLE]
    angle, up = sm.long_axis_angle_degrees(rotated)
    assert angle == pytest.approx(30.0, abs=0.01)
    assert up == 2


def test_long_axis_angle_does_not_depend_on_vertex_order():
    forward_angle, _up = sm.long_axis_angle_degrees(RECTANGLE)
    reversed_angle, _up2 = sm.long_axis_angle_degrees(list(reversed(RECTANGLE)))
    assert forward_angle == pytest.approx(reversed_angle)


def test_orientation_option_is_none_within_tolerance():
    assert sm.orientation_option(0.0, 2, sm.ORIENTATION_TOLERANCE_DEGREES, 2) is None
    assert sm.orientation_option(0.0, 2, -sm.ORIENTATION_TOLERANCE_DEGREES, 2) is None


def test_orientation_option_rotates_by_reference_minus_model_about_the_vertical_axis():
    option = sm.orientation_option(0.0, 2, 30.0, 2)
    assert option == {"axis": [0.0, 0.0, 1.0], "angle": -30.0}


def test_orientation_option_uses_the_model_s_own_vertical_axis_for_the_rotation_axis():
    option = sm.orientation_option(0.0, 1, 30.0, 1)
    assert option["axis"] == [0.0, 1.0, 0.0]


def test_orientation_option_wraps_a_large_difference_to_within_180_degrees():
    option = sm.orientation_option(170.0, 2, -170.0, 2)
    assert option["angle"] == pytest.approx(-20.0)


def test_orientation_option_refuses_when_the_vertical_axis_differs():
    with pytest.raises(sm.SketchfabCopyError, match="vertical axis"):
        sm.orientation_option(0.0, 2, 30.0, 1)
