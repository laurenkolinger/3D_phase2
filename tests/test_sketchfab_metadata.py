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


# -- _significant_percent ----------------------------------------------------------------------

def test_significant_percent_never_rounds_a_real_small_value_to_zero():
    """The fault this fixes: BPT_T2_2025_pbl's own 0.046 read "0.0%" at a flat 1 decimal."""
    assert sm._significant_percent(0.046) == "0.046%"


def test_significant_percent_keeps_one_decimal_once_that_already_gives_two_sig_figs():
    assert sm._significant_percent(12.3) == "12.3%"


def test_significant_percent_of_exactly_zero():
    assert sm._significant_percent(0.0) == "0%"


# -- build_description --------------------------------------------------------------------------

DESCRIPTION_SITE_NAMES = {"BPT": "Black Point", "MRS": "Meri Shoal", "FLC": "Flat Cay"}

FULL_KWARGS = dict(date_filmed="26 March 2025", coverage_area_m2=37.7432, coverage_length_m=10.33,
                   coverage_width_m=1.49, scale_error_pct=0.046, scale_error_mm=0.345,
                   target_faces=1_000_000, texture_size_px=8192)


def test_a_description_with_every_fact_present_matches_lauren_s_own_wording():
    text = sm.build_description("BPT_T2_2025_pbl", DESCRIPTION_SITE_NAMES, **FULL_KWARGS)
    assert text == (
        "The Territorial Coral Reef Monitoring Program (TCRMP), US Virgin Islands, filmed "
        "transect 2 at Black Point on 26 March 2025 during its 2025 post-bleaching survey. "
        "The model is about 10.3 m long and 1.5 m wide (37.7 m² of reef surface), with a "
        "scale error of 0.3 mm (0.046% of scale-bar length). This web version has 1,000,000 "
        "faces and one 8192 px texture. See https://vitcrmp.org and https://vicarlab.org for more.")


# Each dict below is read, not guessed, from the live registry (tcrmp_3d_registry.csv and
# row_facts.csv's own voyager2 section) on 2026-11-07: original_videos for the filmed date,
# coverage_length_m/width_m/area_m2 where recorded, else scan_extent (through
# coverage_length_and_width) and scan_area_m2 the same way tools/sketchfab_publish.py's own
# _coverage_facts falls back (MRS_T1_2024ann predates the coverage_* facts); scale_error_pct and
# scale_error_mm directly; target_faces and texture_size_px at the module defaults, 1,000,000 and
# 8192, since no real survey here was built to anything else.
REAL_DESCRIPTIONS = {
    "BPT_T2_2025_pbl": (
        dict(date_filmed="26 March 2025", coverage_area_m2=37.7432, coverage_length_m=10.33,
            coverage_width_m=1.49, scale_error_pct=0.046, scale_error_mm=0.345,
            target_faces=1_000_000, texture_size_px=8192),
        "The Territorial Coral Reef Monitoring Program (TCRMP), US Virgin Islands, filmed "
        "transect 2 at Black Point on 26 March 2025 during its 2025 post-bleaching survey. "
        "The model is about 10.3 m long and 1.5 m wide (37.7 m² of reef surface), with a "
        "scale error of 0.3 mm (0.046% of scale-bar length). This web version has 1,000,000 "
        "faces and one 8192 px texture. See https://vitcrmp.org and https://vicarlab.org for more."),
    "MRS_T1_2024ann": (
        dict(date_filmed="22 November 2024", coverage_area_m2=15.1335, coverage_length_m=11.02,
            coverage_width_m=1.28, scale_error_pct=0.599, scale_error_mm=4.489,
            target_faces=1_000_000, texture_size_px=8192),
        "The Territorial Coral Reef Monitoring Program (TCRMP), US Virgin Islands, filmed "
        "transect 1 at Meri Shoal on 22 November 2024 during its 2024 annual survey. "
        "The model is about 11.0 m long and 1.3 m wide (15.1 m² of reef surface), with a "
        "scale error of 4.5 mm (0.60% of scale-bar length). This web version has 1,000,000 "
        "faces and one 8192 px texture. See https://vitcrmp.org and https://vicarlab.org for more."),
    "FLC_T3_2024ann": (
        dict(date_filmed="22 October 2024", coverage_area_m2=29.8233, coverage_length_m=10.58,
            coverage_width_m=1.82, scale_error_pct=0.055, scale_error_mm=0.411,
            target_faces=1_000_000, texture_size_px=8192),
        "The Territorial Coral Reef Monitoring Program (TCRMP), US Virgin Islands, filmed "
        "transect 3 at Flat Cay on 22 October 2024 during its 2024 annual survey. "
        "The model is about 10.6 m long and 1.8 m wide (29.8 m² of reef surface), with a "
        "scale error of 0.4 mm (0.055% of scale-bar length). This web version has 1,000,000 "
        "faces and one 8192 px texture. See https://vitcrmp.org and https://vicarlab.org for more."),
}


@pytest.mark.parametrize("readable_id", list(REAL_DESCRIPTIONS))
def test_the_default_template_reproduces_todays_approved_text_for_a_real_survey(readable_id):
    """Review T20261107's own requirement: the new sketchfab.description_template default must
    reproduce today's (pre-template, hand-written) approved wording exactly, for a real survey's
    own real facts, not only for the synthetic numbers above."""
    kwargs, expected = REAL_DESCRIPTIONS[readable_id]
    assert sm.build_description(readable_id, DESCRIPTION_SITE_NAMES, **kwargs) == expected


def test_the_annual_season_reads_lowercase_unhyphenated():
    text = sm.build_description("MRS_T1_2024ann", DESCRIPTION_SITE_NAMES, **FULL_KWARGS)
    assert "during its 2024 annual survey" in text


def test_a_description_with_no_optional_fact_at_all_is_still_whole():
    """date_filmed, the dimensions, the area and the scale error are survey facts the registry
    may or may not carry, each dropped by its own [optional] bracket in the default template
    when missing. target_faces and texture_size_px are settings (sketchfab.max_faces and
    sketchfab.texture_size_px), always a real number in practice, so the default template names
    them outside any bracket (review T20261107) and this still-whole baseline keeps them."""
    text = sm.build_description("BPT_T2_2025_pbl", DESCRIPTION_SITE_NAMES,
                                target_faces=1_000_000, texture_size_px=8192)
    assert text == (
        "The Territorial Coral Reef Monitoring Program (TCRMP), US Virgin Islands, filmed "
        "transect 2 at Black Point during its 2025 post-bleaching survey. "
        "This web version has 1,000,000 faces and one 8192 px texture. "
        "See https://vitcrmp.org and https://vicarlab.org for more.")
    assert "unknown" not in text.lower()
    assert "none" not in text.lower()


def test_a_missing_date_drops_only_its_own_clause():
    kwargs = dict(FULL_KWARGS)
    kwargs["date_filmed"] = None
    text = sm.build_description("BPT_T2_2025_pbl", DESCRIPTION_SITE_NAMES, **kwargs)
    opening_sentence = text.split(". ")[0]
    assert opening_sentence == ("The Territorial Coral Reef Monitoring Program (TCRMP), US Virgin "
                                "Islands, filmed transect 2 at Black Point during its 2025 "
                                "post-bleaching survey")
    assert " on " not in opening_sentence


def test_a_missing_area_drops_only_its_own_parenthetical():
    kwargs = dict(FULL_KWARGS)
    kwargs["coverage_area_m2"] = None
    text = sm.build_description("BPT_T2_2025_pbl", DESCRIPTION_SITE_NAMES, **kwargs)
    assert "The model is about 10.3 m long and 1.5 m wide, with a scale error" in text
    assert "reef surface" not in text


def test_a_missing_scale_ends_the_sentence_after_the_area():
    kwargs = dict(FULL_KWARGS)
    kwargs["scale_error_pct"] = None
    kwargs["scale_error_mm"] = None
    text = sm.build_description("BPT_T2_2025_pbl", DESCRIPTION_SITE_NAMES, **kwargs)
    assert "The model is about 10.3 m long and 1.5 m wide (37.7 m² of reef surface)." in text
    assert "scale error" not in text


def test_a_missing_area_and_scale_ends_the_sentence_after_the_dimensions():
    kwargs = dict(FULL_KWARGS)
    kwargs["coverage_area_m2"] = None
    kwargs["scale_error_pct"] = None
    kwargs["scale_error_mm"] = None
    text = sm.build_description("BPT_T2_2025_pbl", DESCRIPTION_SITE_NAMES, **kwargs)
    assert "The model is about 10.3 m long and 1.5 m wide." in text
    assert "reef surface" not in text and "scale error" not in text


def test_missing_dimensions_drops_the_whole_sentence_scale_included():
    """Review T20261107: the default template nests the scale clause inside the same [optional]
    span as the dimensions sentence itself ("The model is about ... wide[, with a scale error of
    ...].]"), one bracketed unit, not two independent ones; a known scale with no known
    dimensions no longer earns its own standalone sentence (the hand-written code's own former
    fallback, now retired with it) and drops along with the rest, the same as a missing area or
    a missing scale alone already does on their own."""
    kwargs = dict(FULL_KWARGS)
    kwargs["coverage_length_m"] = None
    kwargs["coverage_width_m"] = None
    kwargs["coverage_area_m2"] = None
    text = sm.build_description("BPT_T2_2025_pbl", DESCRIPTION_SITE_NAMES, **kwargs)
    assert "m long" not in text
    assert "scale error" not in text


def test_missing_dimensions_and_scale_leaves_no_trace_of_that_sentence():
    kwargs = dict(FULL_KWARGS)
    kwargs["coverage_length_m"] = None
    kwargs["coverage_width_m"] = None
    kwargs["coverage_area_m2"] = None
    kwargs["scale_error_pct"] = None
    kwargs["scale_error_mm"] = None
    text = sm.build_description("BPT_T2_2025_pbl", DESCRIPTION_SITE_NAMES, **kwargs)
    assert "m long" not in text and "scale error" not in text


def test_a_missing_texture_size_is_refused():
    """texture_px sits outside any [optional] bracket in the default template (review
    T20261107): it is a setting (sketchfab.texture_size_px), always a real number in practice,
    never actually missing for a real publish, so the template treats it as required rather
    than quietly dropping the whole last sentence around a blank."""
    kwargs = dict(FULL_KWARGS)
    kwargs["texture_size_px"] = None
    with pytest.raises(ValueError, match="texture_px"):
        sm.build_description("BPT_T2_2025_pbl", DESCRIPTION_SITE_NAMES, **kwargs)


def test_a_missing_face_count_is_refused():
    """faces is the same way: a setting (sketchfab.max_faces), required by the default template
    rather than optional."""
    kwargs = dict(FULL_KWARGS)
    kwargs["target_faces"] = None
    with pytest.raises(ValueError, match="faces"):
        sm.build_description("BPT_T2_2025_pbl", DESCRIPTION_SITE_NAMES, **kwargs)


def test_an_id_that_is_not_a_readable_id_still_returns_one_complete_sentence():
    text = sm.build_description("not-a-readable-id", DESCRIPTION_SITE_NAMES)
    assert text.endswith("See https://vitcrmp.org and https://vicarlab.org for more.")
    assert "not-a-readable-id" not in text


def test_the_description_never_writes_the_string_uvi():
    text = sm.build_description("BPT_T2_2025_pbl", DESCRIPTION_SITE_NAMES, **FULL_KWARGS)
    assert "UVI" not in text


def test_the_description_never_writes_the_banned_words():
    """Every earlier draft's own wording, explicitly rejected: VICARIUS filmed nothing (the
    program did), "reef strip" and "colour correction" are both out."""
    text = sm.build_description("BPT_T2_2025_pbl", DESCRIPTION_SITE_NAMES, **FULL_KWARGS)
    assert "VICAR Lab team" not in text
    assert "strip" not in text.lower()
    assert "colour" not in text.lower()


def test_no_em_or_en_dash_in_any_description():
    text = sm.build_description("BPT_T2_2025_pbl", DESCRIPTION_SITE_NAMES, **FULL_KWARGS)
    assert "\u2013" not in text and "\u2014" not in text


def test_every_description_in_this_file_is_within_sketchfab_s_character_limit():
    """The longest real site name (Lang Bank Red Hind FSA, 22 characters), the longest season
    word, a double-digit transect, and every number at its largest realistic magnitude."""
    names = {"LBH": "Lang Bank Red Hind FSA"}
    text = sm.build_description("LBH_T10_2025_pbl", names, date_filmed="22 November 2024",
                                 coverage_area_m2=1234.5, coverage_length_m=567.8, coverage_width_m=90.1,
                                 scale_error_pct=12.3, scale_error_mm=456.7, target_faces=10_000_000,
                                 texture_size_px=16384)
    assert len(text) <= sm.DESCRIPTION_MAX_CHARS


def test_an_over_limit_description_drops_the_dimensions_and_scale_sentence_first():
    """Not reachable from any real combination of these facts (the test above proves the
    largest realistic one fits), but the fallback itself must work: render_description_template
    drops the template's own top-level [optional] parts last to first, and the default template
    has exactly two, the date clause and the whole dimensions-and-scale sentence (the scale
    clause nests inside that same span, review T20261107, so it is not a top-level part of its
    own any more; see test_missing_dimensions_drops_the_whole_sentence_scale_included). The
    dimensions-and-scale sentence is the later of the two, so it gives way first. 650 characters
    is verified (not guessed) to sit exactly in that window: 914 characters with only that
    sentence dropped, which the full version would exceed 1024 to reach, while the date clause
    survives (the one drop already brings it under the limit)."""
    huge_site = {"ZZZ": "Z" * 650}
    text = sm.build_description("ZZZ_T1_2024ann", huge_site, **FULL_KWARGS)
    assert "m long" not in text and "scale error" not in text
    assert "on 26 March 2025" in text
    assert len(text) <= sm.DESCRIPTION_MAX_CHARS


def test_an_even_larger_description_drops_the_date_clause_too():
    """One step further than the test above: a site name long enough that dropping only the
    dimensions-and-scale sentence (the later top-level part) still leaves the text over the
    limit, so the date clause (the earlier one) drops as well, cumulatively, not instead. 770
    characters is verified (not guessed) to sit exactly in that window: 1034 characters with only
    the dimensions-and-scale sentence dropped, still over 1024, and 1017 with the date clause
    dropped too."""
    huge_site = {"ZZZ": "Z" * 770}
    text = sm.build_description("ZZZ_T1_2024ann", huge_site, **FULL_KWARGS)
    assert "m long" not in text and "scale error" not in text
    assert "on 26 March 2025" not in text
    assert len(text) <= sm.DESCRIPTION_MAX_CHARS


def test_a_description_over_the_limit_even_without_any_optional_part_is_refused():
    huge_site = {"ZZZ": "Z" * sm.DESCRIPTION_MAX_CHARS}
    with pytest.raises(ValueError, match="1024"):
        sm.build_description("ZZZ_T1_2024ann", huge_site, **FULL_KWARGS)


# -- a custom sketchfab.description_template: {variable}, nestable [optional text] -------------
#
# The Voyager 2 setup window shows the default template "populated with variables" so Lauren can
# edit it per batch (review T20261107); these tests exercise parse_description_template and
# render_description_template directly, through build_description's own description_template
# kwarg, with small templates of their own rather than the long default, so each one isolates a
# single rule of the template syntax.

def test_a_custom_template_replaces_the_default_wording_entirely():
    text = sm.build_description("BPT_T2_2025_pbl", DESCRIPTION_SITE_NAMES,
                                description_template="{site}, transect {transect}.")
    assert text == "Black Point, transect 2."


def test_a_nested_optional_can_drop_without_its_outer_one():
    """The outer [ ] here names no bare variable of its own (only literal text and the nested
    one), so a missing date_filmed drops only the inner [ ], never the outer "(filmed...)" it
    sits inside."""
    text = sm.build_description("BPT_T2_2025_pbl", DESCRIPTION_SITE_NAMES,
                                description_template="{site}[ (filmed[ on {date_filmed}]))]",
                                date_filmed=None)
    assert text == "Black Point (filmed))"


def test_a_nested_optional_fills_in_when_its_own_variable_is_known():
    text = sm.build_description("BPT_T2_2025_pbl", DESCRIPTION_SITE_NAMES,
                                description_template="{site}[ (filmed[ on {date_filmed}]))]",
                                date_filmed="26 March 2025")
    assert text == "Black Point (filmed on 26 March 2025))"


def test_an_outer_optional_drops_its_nested_one_with_it():
    """The outer [ ] here names {date_filmed} directly; when that is missing, the whole outer
    span drops, taking the nested " and {texture_px}" clause down with it even though texture_px
    itself is known, because the nested [ ] is never reached at all once the outer one's own
    render hits the missing date_filmed first."""
    text = sm.build_description("BPT_T2_2025_pbl", DESCRIPTION_SITE_NAMES,
                                description_template="{site}[ {date_filmed}[ and {texture_px}]]",
                                date_filmed=None, texture_size_px=8192)
    assert text == "Black Point"


def test_an_unknown_variable_is_refused_naming_it():
    with pytest.raises(sm.TemplateError, match=r"\{nonsense\}"):
        sm.build_description("BPT_T2_2025_pbl", DESCRIPTION_SITE_NAMES,
                             description_template="{site} {nonsense}")


def test_an_unmatched_opening_square_bracket_is_refused():
    with pytest.raises(sm.TemplateError, match=r"unmatched '\['"):
        sm.build_description("BPT_T2_2025_pbl", DESCRIPTION_SITE_NAMES,
                             description_template="{site} [unterminated")


def test_an_unmatched_closing_square_bracket_is_refused():
    with pytest.raises(sm.TemplateError, match=r"unmatched '\]'"):
        sm.build_description("BPT_T2_2025_pbl", DESCRIPTION_SITE_NAMES,
                             description_template="{site} extra]")


def test_an_unmatched_opening_brace_is_refused():
    with pytest.raises(sm.TemplateError, match=r"unmatched '\{'"):
        sm.build_description("BPT_T2_2025_pbl", DESCRIPTION_SITE_NAMES,
                             description_template="{site} {unterminated")


def test_a_required_variable_with_no_value_is_refused_naming_it():
    with pytest.raises(ValueError, match=r"\{date_filmed\}"):
        sm.build_description("BPT_T2_2025_pbl", DESCRIPTION_SITE_NAMES,
                             description_template="{site} {date_filmed}", date_filmed=None)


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
