"""
Module: tests/test_pure_modules.py
Purpose: Unit and adversarial tests of Voyager 2's pure modules: scale
    classes, alignment spread, world files and marker pixels, the markers
    CSV, the manifest merge, the event protocol and the TIFF header check.
Inputs: values and files made under pytest's tmp_path.
Outputs: none outside tmp_path.
"""
from __future__ import annotations

import csv
import json
import math
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

import events  # noqa: E402
import manifest_out  # noqa: E402
import markers_out  # noqa: E402
import measures  # noqa: E402
import tally  # noqa: E402
import tiff_check  # noqa: E402
from tiff_fixture import write_tiff  # noqa: E402


# -- scale classes and spread ------------------------------------------------------

@pytest.mark.parametrize("bars,mm,pct,expected", [
    (0, 0, 0, "no_bars"), (1, 0.1, 0.1, "single_bar"), (2, 1.0, 0.1, "within_limits"),
    (2, 5.0, 0.1, "within_limits"), (2, 1.0, 1.0, "within_limits"), (3, 5.0, 1.0, "over_limits")])
def test_scale_class_levels(bars, mm, pct, expected):
    assert measures.scale_class(bars, mm, pct, 4.94, 0.66) == expected


@pytest.mark.parametrize("bars", [-1, 1.5, True, "2"])
def test_scale_class_refuses_a_bad_bar_count(bars):
    with pytest.raises(ValueError):
        measures.scale_class(bars, 1, 1, 4.94, 0.66)


def test_alignment_spread_against_a_hand_computed_mean():
    points = {"ref": {"a": (0, 0, 0), "b": (1, 0, 0), "c": (0, 1, 0)},
              "x": {"a": (0.003, 0.004, 0), "b": (1, 0.006, 0.008), "d": (5, 5, 5)},
              "lonely": {"z": (0, 0, 0)}}
    out = measures.alignment_spread_mm(points, "ref")
    assert out["ref"] == (None, 0) and out["lonely"] == (None, 0)
    assert out["x"] == (7.5, 2)  # mean of 5 mm and 10 mm over the two shared labels


def test_alignment_spread_refuses_an_unknown_reference_and_bad_coordinates():
    with pytest.raises(KeyError):
        measures.alignment_spread_mm({"a": {}}, "b")
    with pytest.raises(ValueError):
        measures.alignment_spread_mm({"a": {"m": (0, float("nan"), 0)}}, "a")


# -- row facts' texture page count -----------------------------------------------

def test_row_facts_reads_the_texture_page_count_from_the_export_not_the_scan():
    """scan_texture_pages is the exported texture file count; a stale scan-step value is ignored."""
    result = {"scan": {"scan_texture_pages": 1}, "steps": {"model_export": {"texture_files": 3}}}
    facts, _links, units = tally.row_facts(result, "ref", (None, 0), {"facts": {}})
    assert facts["scan_texture_pages"] == 3
    assert units["scan_texture_pages"] == "count"


def test_row_facts_leaves_the_texture_page_count_null_without_a_model_export():
    result = {"scan": {}, "steps": {}}
    facts, _links, _units = tally.row_facts(result, "ref", (None, 0), {"facts": {}})
    assert facts["scan_texture_pages"] is None


# -- row facts' colour correction -------------------------------------------------

def test_row_facts_reads_the_tone_curve_and_measured_percentiles():
    """A corrected survey's exposure, contrast, held-back flag and measured percentiles become facts."""
    result = {"scan": {}, "steps": {"colour_correction": {
        "curve": {"exposure_stops": 0.3, "contrast_factor": 1.2, "bounds_reached": [], "limited_by": []},
        "held_back": False, "before": {"low": 0.05, "median": 0.3, "high": 0.8}}}}
    facts, _links, units = tally.row_facts(result, "ref", (None, 0), {"facts": {}})
    assert facts["tone_exposure_stops"] == 0.3 and facts["tone_contrast_factor"] == 1.2
    assert facts["tone_held_back"] == "false"  # the registry stores text or numbers, never a bool
    assert (facts["tone_low"], facts["tone_median"], facts["tone_high"]) == (0.05, 0.3, 0.8)
    # no unit entry: the registry's FACT_UNITS is a fixed set ("", "s", "GB", "count") and "stops" is
    # none of them, the same reason dem_resolution_mm carries no unit either.
    assert "tone_exposure_stops" not in units


def test_row_facts_leaves_the_tone_facts_null_without_colour_correction():
    """colour_correction switched off (or not yet run): every tone_* fact is null, not a KeyError."""
    result = {"scan": {}, "steps": {}}
    facts, _links, _units = tally.row_facts(result, "ref", (None, 0), {"facts": {}})
    assert facts["tone_exposure_stops"] is None and facts["tone_contrast_factor"] is None
    assert facts["tone_held_back"] is None
    assert (facts["tone_low"], facts["tone_median"], facts["tone_high"]) == (None, None, None)


def test_row_facts_reads_a_held_back_tone_curve():
    """A held-back survey (an identity curve) still carries its exposure/contrast (0 and 1) and the flag."""
    result = {"scan": {}, "steps": {"colour_correction": {
        "curve": {"exposure_stops": 0.0, "contrast_factor": 1.0, "bounds_reached": [], "limited_by": ["no_tonal_range"]},
        "held_back": True, "before": {"low": 0.5, "median": 0.5, "high": 0.5}}}}
    facts, _links, _units = tally.row_facts(result, "ref", (None, 0), {"facts": {}})
    assert facts["tone_exposure_stops"] == 0.0 and facts["tone_contrast_factor"] == 1.0
    assert facts["tone_held_back"] == "true"


# -- markers --------------------------------------------------------------------

def _tfw(tmp_path, text):
    path = tmp_path / "x.tfw"
    path.write_text(text)
    return path


def test_read_tfw_and_pixel_from_world(tmp_path):
    values = markers_out.read_tfw(_tfw(tmp_path, "0.1\n0\n0\n-0.1\n0.05\n-0.05\n"))
    assert markers_out.pixel_from_world(0.5, -0.5, values) == pytest.approx((5.0, 5.0))


def test_pixel_matches_the_spike_worked_example():
    tfw = (0.0003506374998, 0, 0, -0.0003506374998, -0.1458466311464733, 3.00548103282111)
    column, row = markers_out.pixel_from_world(2.943765, 1.18665, tfw)
    assert column == pytest.approx(8811.91, abs=0.01) and row == pytest.approx(5187.71, abs=0.01)


@pytest.mark.parametrize("text", ["1\n0\n0\n-1\n0\n", "1\n0\n0\n-1\n0\n0\n7\n", "a\nb\nc\nd\ne\nf\n",
                                  "0\n0\n0\n-1\n0\n0\n", "1\n0.2\n0\n-1\n0\n0\n", "1\n0\n0\n-1\nnan\n0\n"])
def test_read_tfw_refuses_five_seven_text_zero_rotated_nan(tmp_path, text):
    with pytest.raises(markers_out.MarkersError):
        markers_out.read_tfw(_tfw(tmp_path, text))


def test_read_tfw_missing_file(tmp_path):
    with pytest.raises(markers_out.MarkersError):
        markers_out.read_tfw(tmp_path / "none.tfw")


@pytest.mark.parametrize("label,kind", [("target 1000", "scale"), ("target1000", "alignment"),
                                        ("Target 1000", "alignment"), ("M1", "alignment"), ("", "alignment")])
def test_marker_kind(label, kind):
    assert markers_out.marker_kind(label) == kind


def test_markers_csv_round_trips_a_hostile_label(tmp_path):
    label = 'M1, "north"\n'
    rows = markers_out.rows_with_pixels("MRS_T1_2023ann", [
        {"label": label, "chunk": [1, 2, 3], "world": [0.5, -0.5, 0.1]},
        {"label": "far", "chunk": [1, 2, 3], "world": [99, 99, 0]},
        {"label": "none", "chunk": None, "world": None}], (0.1, 0, 0, -0.1, 0.05, -0.05), 10, 10)
    path = tmp_path / "m" / "x.csv"
    assert markers_out.write_markers_csv(path, rows) == 3
    back = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    assert back[0]["label"] == label and back[0]["in_ortho"] == "true" and back[0]["ortho_x_px"] == "5.000"
    assert back[1]["in_ortho"] == "false" and back[1]["ortho_x_px"] == ""
    assert back[2]["world_x"] == "" and back[2]["chunk_x"] == ""
    assert list(back[0]) == list(markers_out.MARKER_COLUMNS)


def test_scale_bar_ends_are_scale_markers_like_the_manual_edit_rule():
    assert markers_out.marker_kind("point 1", {"point 1", "point 2"}) == "scale"
    assert markers_out.marker_kind("megtooth", {"point 1", "point 2"}) == "alignment"
    points = markers_out.alignment_points([{"label": "point 1", "world": [0, 0, 0]},
                                           {"label": "megtooth", "world": [1, 1, 1]}], {"point 1"})
    assert points == {"megtooth": (1, 1, 1)}


def test_alignment_points_leave_out_scale_targets_and_unplaced():
    points = markers_out.alignment_points([{"label": "target 1", "world": [0, 0, 0]},
                                           {"label": "m", "world": [1, 2, 3]}, {"label": "n", "world": None}])
    assert points == {"m": (1, 2, 3)}


# -- manifest -------------------------------------------------------------------

HEADER = {"name": "MRS_T1", "site": "MRS", "transect": "T1", "written_at": "2026-09-27 02:00 AST",
          "run_id": "R", "run_kind": "test"}


def _key(label):
    return {"MRS_T1_2023ann": 0, "MRS_T1_2024_pbl": 1, "MRS_T1_2024ann": 2}[label]


def test_merge_keeps_other_timepoints_in_sort_order():
    existing = {"schema_version": "2.0.0", "run_kind": "test",
                "timepoints": [{"label": "MRS_T1_2024ann", "ortho": "o/b.tif"},
                               {"label": "MRS_T1_2023ann", "ortho": "o/old.tif"}]}
    merged = manifest_out.merge_manifest(existing, [{"label": "MRS_T1_2023ann", "ortho": "o/new.tif",
                                                     "limits": {"scale_mm": 4.94}}], HEADER, _key)
    assert [t["label"] for t in merged["timepoints"]] == ["MRS_T1_2023ann", "MRS_T1_2024ann"]
    assert merged["timepoints"][0]["ortho"] == "o/new.tif" and merged["schema_version"] == "2.0.0"
    # An entry kept from the folder is stamped with the kind it inherited, so the file says it on every entry.
    assert merged["timepoints"][1]["run_kind"] == "test"


# -- run kinds never mix (hardening finding F07) -------------------------------------------------------------

DRIVER_HEADER = dict(HEADER, run_kind="driver", run_id="TCRMP_V2_REAL")


def test_an_entry_takes_the_header_kind_and_a_headerless_manifest_is_unknown():
    assert manifest_out.entry_run_kinds({"run_kind": "driver", "timepoints": [{"label": "a"}]}) == {"a": "driver"}
    mixed = {"run_kind": "driver", "timepoints": [{"label": "a", "run_kind": "test"}]}
    assert manifest_out.entry_run_kinds(mixed) == {"a": "test"}
    assert manifest_out.entry_run_kinds({"schema_version": "1.0.0", "timepoints": [{"label": "a"}]}) \
        == {"a": manifest_out.UNKNOWN_RUN_KIND}
    assert manifest_out.entry_run_kinds(None) == {}
    assert manifest_out.entry_run_kinds({"timepoints": "junk"}) == {}


@pytest.mark.parametrize("existing", [
    {"run_kind": "test", "timepoints": [{"label": "MRS_T1_2024ann", "ortho": "o/t.tif"}]},
    {"run_kind": "driver", "timepoints": [{"label": "MRS_T1_2024ann", "ortho": "o/t.tif", "run_kind": "test"}]},
    {"schema_version": "1.0.0", "timepoints": [{"label": "MRS_T1_2024ann", "ortho": "o/t.tif"}]},
])
def test_a_real_run_refuses_a_folder_holding_test_or_unknown_timepoints(existing):
    with pytest.raises(manifest_out.ManifestError) as err:
        manifest_out.merge_manifest(existing, [{"label": "MRS_T1_2023ann", "ortho": "o/new.tif"}], DRIVER_HEADER, _key)
    assert "MRS_T1_2024ann" in str(err.value) and "driver" in str(err.value)


def test_a_test_run_refuses_a_folder_holding_real_timepoints():
    existing = {"run_kind": "driver", "timepoints": [{"label": "MRS_T1_2024ann", "ortho": "o/r.tif"}]}
    with pytest.raises(manifest_out.ManifestError):
        manifest_out.merge_manifest(existing, [{"label": "MRS_T1_2023ann", "ortho": "o/t.tif"}], HEADER, _key)


def test_an_entry_of_another_kind_than_its_header_is_refused():
    with pytest.raises(manifest_out.ManifestError):
        manifest_out.merge_manifest(None, [{"label": "MRS_T1_2023ann", "ortho": "o/t.tif", "run_kind": "test"}],
                                    DRIVER_HEADER, _key)


def test_a_rerun_of_the_same_kind_replaces_its_own_timepoint():
    existing = {"run_kind": "driver", "timepoints": [{"label": "MRS_T1_2023ann", "ortho": "o/old.tif",
                                                      "run_kind": "driver", "run_id": "OLD"}]}
    merged = manifest_out.merge_manifest(existing, [{"label": "MRS_T1_2023ann", "ortho": "o/new.tif",
                                                     "run_kind": "driver", "run_id": "NEW"}], DRIVER_HEADER, _key)
    assert merged["timepoints"] == [{"label": "MRS_T1_2023ann", "ortho": "o/new.tif", "run_kind": "driver",
                                     "run_id": "NEW"}]


def test_the_mix_check_names_the_folder_before_metashape(tmp_path):
    path = tmp_path / "vigil_manifest.json"
    path.write_text(json.dumps({"schema_version": "2.0.0", "run_kind": "test",
                                "timepoints": [{"label": "MRS_T1_2023ann", "ortho": "o/t.tif"}]}))
    assert manifest_out.run_kind_refusal(str(path), "test") is None
    sentence = manifest_out.run_kind_refusal(str(path), "driver")
    assert str(path) in sentence and "test" in sentence
    assert manifest_out.run_kind_refusal(str(tmp_path / "absent.json"), "driver") is None


@pytest.mark.parametrize("version", ["1.0.0", "1.1.0", "1.2.0"])
@pytest.mark.parametrize("kind", ["test", "driver"])
def test_a_shared_frame_manifest_is_refused_for_either_run_kind(tmp_path, version, kind):
    """A schema 1 folder's timepoints were padded to one shared frame: never merged, whatever its kind."""
    path = tmp_path / "vigil_manifest.json"
    path.write_text(json.dumps({"schema_version": version, "run_kind": kind,
                                "timepoints": [{"label": "MRS_T1_2023ann", "ortho": "o/t.tif"}]}))
    sentence = manifest_out.run_kind_refusal(str(path), kind)
    assert sentence and str(path) in sentence and version in sentence
    assert "shared frame" in sentence and "move that folder aside" in sentence


@pytest.mark.parametrize("path", ["/etc/passwd", "../../x.tif", "ortho/../../x.tif", "a\\b.tif", ""])
def test_merge_refuses_escaping_paths(path):
    with pytest.raises(manifest_out.ManifestError):
        manifest_out.merge_manifest(None, [{"label": "MRS_T1_2023ann", "ortho": path or None}], HEADER, _key)


def test_merge_refuses_a_bad_header():
    with pytest.raises(manifest_out.ManifestError):
        manifest_out.merge_manifest(None, [], dict(HEADER, run_kind="maybe"), _key)
    with pytest.raises(manifest_out.ManifestError):
        manifest_out.merge_manifest(None, [], {k: v for k, v in HEADER.items() if k != "run_id"}, _key)


def test_read_manifest_refuses_other_majors_and_junk(tmp_path):
    path = tmp_path / "m.json"
    assert manifest_out.read_manifest(str(path)) is None
    for version in ("1.2.0", "3.0.0", "", "2"):
        path.write_text(json.dumps({"schema_version": version}))
        if version == "2":
            assert manifest_out.read_manifest(str(path)) == {"schema_version": "2"}
            continue
        with pytest.raises(manifest_out.ManifestError):
            manifest_out.read_manifest(str(path))
    path.write_text("[1, 2]")
    with pytest.raises(manifest_out.ManifestError):
        manifest_out.read_manifest(str(path))
    path.write_text("{not json")
    with pytest.raises(manifest_out.ManifestError):
        manifest_out.read_manifest(str(path))


def test_processing_folder_txt_keeps_earlier_ids(tmp_path):
    path = tmp_path / "PROCESSING_FOLDER.txt"
    manifest_out.processing_folder_txt(str(path), "/a/MRS_T1_3D", ["x"])
    manifest_out.processing_folder_txt(str(path), "/b/MRS_T1_3D", ["y", "x"])
    assert path.read_text().splitlines() == ["/b/MRS_T1_3D", "x", "y"]


# -- events ---------------------------------------------------------------------

def test_event_round_trip_and_rejects():
    text = events.line("stage", id="MRS_T1_2023ann", stage="ortho")
    assert events.parse(text) == {"event": "stage", "id": "MRS_T1_2023ann", "stage": "ortho"}
    assert events.parse("ordinary log line") is None
    assert events.parse(events.PREFIX + "{broken") is None
    assert events.parse(events.PREFIX + json.dumps({"event": "rm -rf"})) is None
    with pytest.raises(ValueError):
        events.line("unknown")


# -- tiff_check -----------------------------------------------------------------

def test_a_valid_tiny_bigtiff_is_accepted(tmp_path):
    folder = tmp_path / "ortho" / "X"
    folder.mkdir(parents=True)
    write_tiff(folder / "X_ortho.tif", 100, 50)
    summary = tiff_check.check_product(folder / "X_ortho.tif", "ortho", 100, 50)
    assert summary["bigtiff"] and summary["tile_width"] == 256


def test_big_endian_bigtiff_reads(tmp_path):
    write_tiff(tmp_path / "b.tif", 7, 9, order=">")
    assert tiff_check.bigtiff_summary(tmp_path / "b.tif")["width"] == 7


@pytest.mark.parametrize("kwargs,match", [
    ({"bigtiff": False}, "classic"), ({"width": 90}, "pixels"), ({"tiled": False}, "tiled"),
    ({"samples": 3}, "samples")])
def test_broken_orthomosaics_are_refused(tmp_path, kwargs, match):
    args = {"width": 100, "height": 50}
    args.update(kwargs)
    write_tiff(tmp_path / "X_ortho.tif", **args)
    with pytest.raises(tiff_check.TiffCheckError, match=match):
        tiff_check.check_product(tmp_path / "X_ortho.tif", "ortho", 100, 50)


def test_a_dem_must_be_float(tmp_path):
    write_tiff(tmp_path / "X_dem.tif", 10, 10, samples=1, bits=32, sample_format=1)
    with pytest.raises(tiff_check.TiffCheckError, match="floating"):
        tiff_check.check_product(tmp_path / "X_dem.tif", "dem", 10, 10)


def test_a_block_sibling_or_a_second_tif_is_refused(tmp_path):
    write_tiff(tmp_path / "X_ortho.tif", 10, 10)
    write_tiff(tmp_path / "X_ortho-1-1.tif", 10, 10)
    with pytest.raises(tiff_check.TiffCheckError, match="blocks"):
        tiff_check.check_product(tmp_path / "X_ortho.tif", "ortho", 10, 10)
    os.remove(tmp_path / "X_ortho-1-1.tif")
    write_tiff(tmp_path / "other.tif", 10, 10)
    with pytest.raises(tiff_check.TiffCheckError, match="exactly one"):
        tiff_check.check_product(tmp_path / "X_ortho.tif", "ortho", 10, 10)


@pytest.mark.parametrize("content", [b"", b"II", b"II+\x00\x08\x00", b"PK\x03\x04zipzipzip", b"II\x2a\x00\xff\xff\xff\x7f"])
def test_empty_truncated_and_foreign_files_are_refused(tmp_path, content):
    path = tmp_path / "x.tif"
    path.write_bytes(content)
    with pytest.raises(tiff_check.TiffCheckError):
        tiff_check.bigtiff_summary(path)


def test_ten_megabytes_of_random_bytes_are_refused(tmp_path):
    path = tmp_path / "noise.tif"
    path.write_bytes(os.urandom(10 * 1024 * 1024))
    with pytest.raises(tiff_check.TiffCheckError):
        tiff_check.bigtiff_summary(path)


def test_unknown_kind_is_a_value_error(tmp_path):
    write_tiff(tmp_path / "x.tif", 1, 1)
    with pytest.raises(ValueError):
        tiff_check.check_product(tmp_path / "x.tif", "png", 1, 1)
