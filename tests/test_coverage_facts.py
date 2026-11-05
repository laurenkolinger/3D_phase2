"""
Module: tests/test_coverage_facts.py
Purpose: tally.py's additive coverage facts (survey-4 T20261104-170423,
    data part): coverage_length_m and coverage_width_m (the larger and
    smaller horizontal span of scan_extent), coverage_area_m2 (scan_area_m2
    under the plainer name) and vigil_default_mm_per_pixel (the same value
    as ortho_resolution_mm). No new measurement: these alias or derive from
    numbers step2_export.py already writes, so the tests check naming and
    arithmetic, not Metashape behaviour.
Inputs: literal values, plus MRS_T1_2023ann's real recorded scan_extent
    (/mnt/rip/vicarius_drive/vicarius/_METADATA/3d/row_facts.csv, read only
    as the number quoted in the brief, not read from that file by the test).
Outputs: none.
"""
from __future__ import annotations

import os
import sys

import pytest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import measures  # noqa: E402
import tally  # noqa: E402

# The real MRS_T1_2023ann scan_extent, recorded 2026-11-04 13:44 AST (survey-4 T20261104-170423):
# [min_x, min_y, min_z, max_x, max_y, max_z] in world metres.
MRS_T1_2023ANN_SCAN_EXTENT = [0.0633, 0.0747, -0.9117, 5.8164, 3.0121, 0.8151]
MRS_T1_2023ANN_SCAN_AREA_M2 = 22.055
MRS_T1_2023ANN_ORTHO_RESOLUTION_M = 0.0001719188413


def _row_facts(scan_extent=None, scan_area_m2=None, ortho_resolution_m=None, scan_scale_class=None,
               chunk_id="MRS_T1_2023ann"):
    """row_facts() over a minimal result dict carrying only the keys this module's new facts read."""
    result = {"id": chunk_id,
              "scan": {"scan_extent": scan_extent, "scan_area_m2": scan_area_m2, "scan_scale_class": scan_scale_class},
              "steps": {}}
    if ortho_resolution_m is not None:
        result["steps"]["ortho"] = {"resolution_m": ortho_resolution_m}
    facts, links, units = tally.row_facts(result, None, (None, None), {"facts": {}})
    return facts


# -- the real numbers from survey-4 T20261104-170423 ---------------------------------------------


def test_the_real_mrs_t1_2023ann_extent_gives_5_75_by_2_94_metres():
    facts = _row_facts(scan_extent=MRS_T1_2023ANN_SCAN_EXTENT, scan_area_m2=MRS_T1_2023ANN_SCAN_AREA_M2,
                       ortho_resolution_m=MRS_T1_2023ANN_ORTHO_RESOLUTION_M)
    assert facts["coverage_length_m"] == 5.75
    assert facts["coverage_width_m"] == 2.94


def test_coverage_area_m2_is_scan_area_m2_under_the_plainer_name():
    facts = _row_facts(scan_extent=MRS_T1_2023ANN_SCAN_EXTENT, scan_area_m2=MRS_T1_2023ANN_SCAN_AREA_M2)
    assert facts["coverage_area_m2"] == facts["scan_area_m2"] == MRS_T1_2023ANN_SCAN_AREA_M2


def test_vigil_default_mm_per_pixel_is_ortho_resolution_mm():
    facts = _row_facts(ortho_resolution_m=MRS_T1_2023ANN_ORTHO_RESOLUTION_M)
    assert facts["vigil_default_mm_per_pixel"] == facts["ortho_resolution_mm"] == 0.1719


# -- _coverage_dimensions directly: the pure arithmetic, every edge --------------------------


def test_the_larger_span_is_always_length_regardless_of_which_axis_it_is():
    # x span (3) smaller than y span (7): width is still the smaller number, length the larger.
    length, width = tally._coverage_dimensions([0, 0, 0, 3, 7, 1])
    assert (length, width) == (7, 3)


def test_a_square_footprint_gives_equal_length_and_width():
    length, width = tally._coverage_dimensions([0, 0, 0, 4, 4, 1])
    assert (length, width) == (4, 4)


def test_z_never_takes_part_in_either_span():
    """Only x and y are horizontal; a large z spread must not leak into length or width."""
    length, width = tally._coverage_dimensions([0, 0, -50, 2, 3, 50])
    assert (length, width) == (3, 2)


def test_rounds_to_two_decimals():
    length, width = tally._coverage_dimensions([0, 0, 0, 1.23456, 0.98765, 0])
    assert (length, width) == (1.23, 0.99)


# -- adversarial: missing, malformed, or hostile scan_extent -------------------------------------


@pytest.mark.parametrize("scan_extent", [None, [], [1, 2, 3], [1, 2, 3, 4, 5], [1, 2, 3, 4, 5, 6, 7],
                                        "not a list", 42, {"min_x": 0}])
def test_a_missing_or_malformed_extent_gives_none_not_a_crash(scan_extent):
    assert tally._coverage_dimensions(scan_extent) == (None, None)


def test_non_numeric_extent_values_give_none_not_a_crash():
    assert tally._coverage_dimensions(["a", "b", "c", "d", "e", "f"]) == (None, None)


def test_a_tuple_extent_works_the_same_as_a_list():
    assert tally._coverage_dimensions((0, 0, 0, 5.75, 2.94, 0)) == tally._coverage_dimensions([0, 0, 0, 5.75, 2.94, 0])


def test_row_facts_degrades_to_none_when_scan_extent_is_missing_never_crashes():
    facts = _row_facts(scan_extent=None, scan_area_m2=None)
    assert facts["coverage_length_m"] is None
    assert facts["coverage_width_m"] is None
    assert facts["coverage_area_m2"] is None


def test_row_facts_vigil_default_is_none_when_no_orthomosaic_was_built():
    facts = _row_facts(scan_extent=MRS_T1_2023ANN_SCAN_EXTENT, scan_area_m2=MRS_T1_2023ANN_SCAN_AREA_M2)
    assert facts["vigil_default_mm_per_pixel"] is None


# -- round 2, D5: a timepoint with no scale bars has no scale VIGIL would honour either ----------


def test_a_no_bars_timepoint_never_reports_a_scale_vigil_does_not_have():
    """Review probe E: an orthomosaic resolution exists, but with no scale bars the manifest's own
    meters_per_pixel is null (manifest_entry's `scaled` rule), so vigil_default_mm_per_pixel must
    match that null, never the raw millimetre number copied regardless of scale."""
    facts = _row_facts(ortho_resolution_m=MRS_T1_2023ANN_ORTHO_RESOLUTION_M, scan_scale_class=measures.SCALE_NO_BARS)
    assert facts["ortho_resolution_mm"] == 0.1719   # the raw build resolution is still recorded
    assert facts["vigil_default_mm_per_pixel"] is None   # but never offered as a usable scale


@pytest.mark.parametrize("scan_scale_class", [measures.SCALE_WITHIN, measures.SCALE_OVER, measures.SCALE_SINGLE_BAR])
def test_every_scaled_class_still_reports_the_default_scale(scan_scale_class):
    facts = _row_facts(ortho_resolution_m=MRS_T1_2023ANN_ORTHO_RESOLUTION_M, scan_scale_class=scan_scale_class)
    assert facts["vigil_default_mm_per_pixel"] == 0.1719
