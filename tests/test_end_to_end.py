"""
Module: tests/test_end_to_end.py
Purpose: A whole Voyager 2 test run through run_phase2.main, with the fake
    Metashape executable standing in for the real one: every product of the
    output folder, the manifest VIGIL reads, the markers CSV, the run state,
    and the registry left byte-identical except for the voyager2_test facts.
Inputs: tests/fake_project.py builds the world under pytest's tmp_path.
Outputs: none outside tmp_path.
"""
from __future__ import annotations

import csv
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fake_project  # noqa: E402

sys.path.insert(0, str(fake_project.SRC))
import progress_state  # noqa: E402
import run_state  # noqa: E402
import tiff_check  # noqa: E402


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A fresh fake world per test."""
    return fake_project.make_world(tmp_path, monkeypatch)


def _registry_bytes(world) -> bytes:
    """The scratch registry CSV as bytes."""
    return (world.registry_root / "tcrmp_3d_registry.csv").read_bytes()


def test_a_test_run_writes_every_product_and_touches_no_registry_cell(world):
    before = _registry_bytes(world)
    assert fake_project.run_cli(world) == 0
    out = world.output
    for rid in fake_project.IDS:
        ortho = out / "ortho" / rid / f"{rid}_ortho.tif"
        summary = tiff_check.bigtiff_summary(ortho)
        assert summary["bigtiff"] and summary["samples_per_pixel"] == 4
        assert (out / "ortho" / rid / f"{rid}_ortho.tfw").exists()
        assert tiff_check.bigtiff_summary(out / "dems" / rid / f"{rid}_dem.tif")["sample_format"] == 3
        assert (out / "models" / rid / f"{rid}.obj").exists()
        assert (out / "models" / rid / f"{rid}.mtl").exists()
        assert (out / "markers" / f"{rid}_markers.csv").exists()
        assert (out / "reports" / f"{rid}_step2.pdf").exists()
        assert (out / "previews" / f"{rid}_preview.jpg").exists()
        assert (out / "previews" / f"{rid}_preview.jgw").exists()
    assert (out / "reports" / f"{fake_project.IDS[0]}_manual_edit.pdf").exists()
    assert not (out / "reports" / f"{fake_project.IDS[1]}_manual_edit.pdf").exists()
    assert (out / "psx" / "MRS_T1_2023_2025_voyager2.psx").exists()
    assert (out / "PROCESSING_FOLDER.txt").read_text().splitlines()[1:] == list(fake_project.IDS)
    assert "voyager2_run:" in (out / "voyager2_settings.yaml").read_text()
    assert (out / "analysis_params.yaml").read_bytes() == (world.source / "analysis_params.yaml").read_bytes()
    assert list((out / "logs").glob("step2_*.log"))
    assert _registry_bytes(world) == before


def test_the_manifest_is_schema_2_with_each_timepoint_on_its_own_extent(world):
    assert fake_project.run_cli(world) == 0
    manifest = json.loads((world.output / "vigil_manifest.json").read_text())
    assert manifest["schema_version"] == "2.0.0" and manifest["run_kind"] == "test"
    assert "grid" not in manifest and manifest["rasters"]["resolution_mode"] == "native"
    assert manifest["rasters"]["coordinate_frame"] == "chunk world frame after manual edit placement"
    for entry in manifest["timepoints"]:
        assert (entry["run_kind"], entry["run_id"]) == ("test", manifest["run_id"])
        assert entry["params_version"] and "source_psx_mtime" in entry
    assert [t["label"] for t in manifest["timepoints"]] == list(fake_project.IDS)
    first, second = manifest["timepoints"]
    assert first["date"] == "2023-12-07" and second["date"] == "2024-04-22"
    assert first["scan_scale_class"] == "single_bar" and second["scan_scale_class"] == "within_limits"
    assert len(first["ortho_sha256"]) == 64 and first["ortho_bytes"] > 0
    assert second["align_spread_mm"] is None and second["align_reference"] == fake_project.IDS[1]
    assert first["align_markers_matched"] == 2
    for t in manifest["timepoints"]:
        for key in ("ortho", "dem", "model", "markers", "preview"):
            assert (world.output / t[key]).exists(), key
    # every timepoint sits where its own world file puts it, with no frame or padding of its own
    for entry in manifest["timepoints"]:
        assert "frame" not in entry
        a, _d, _b, e, c, f = [float(v) for v in (world.output / entry["ortho_world"]).read_text().split()]
        extent = entry["ortho_extent"]
        assert (extent["left"], extent["top"]) == (c - a / 2, f - e / 2)
        assert extent["right"] == extent["left"] + entry["ortho_width_px"] * a
        assert extent["bottom"] == extent["top"] + entry["ortho_height_px"] * e
        assert entry["ortho_pixel_size"] == a == entry["meters_per_pixel"]
        assert set(entry["dem_extent"]) == {"left", "top", "right", "bottom"} and entry["dem_pixel_size"] > 0


def test_markers_csv_carries_pixels_from_the_world_file(world):
    assert fake_project.run_cli(world) == 0
    rid = fake_project.IDS[0]
    rows = list(csv.DictReader((world.output / "markers" / f"{rid}_markers.csv").open()))
    by_label = {r["label"]: r for r in rows}
    assert by_label["lost"]["in_ortho"] == "false" and by_label["lost"]["world_x"] == ""
    point = by_label["point 1"]
    tfw = [float(v) for v in (world.output / "ortho" / rid / f"{rid}_ortho.tfw").read_text().split()]
    expected_x = (0.1 - (tfw[4] - tfw[0] / 2)) / tfw[0]
    assert abs(float(point["ortho_x_px"]) - expected_x) < 1e-3 and point["kind"] == "scale"  # a scale bar end
    assert by_label["megtooth"]["kind"] == "alignment"
    raw = (world.output / "markers" / f"{rid}_markers.csv").read_text().splitlines()[1]
    assert raw.startswith('"MRS_T1_2023ann","point 1"')


def test_the_facts_are_written_as_a_test_run_and_never_reserve(world):
    assert fake_project.run_cli(world) == 0
    registry = world.registry()
    rows = list(csv.DictReader(open(registry.ROW_FACTS_CSV)))
    assert not [r for r in rows if r["section"] == "voyager2"], "a test run never writes the real voyager2 section"
    lines = [r for r in rows if r["section"] == "voyager2_test"]
    facts = {(r["readable_id"], r["key"]): r for r in lines}
    rid = fake_project.IDS[1]
    assert facts[(rid, "run_kind")]["value"] == "test"
    assert facts[(rid, "compute")]["value"] == "cpu"
    assert facts[(rid, "resolution_mode")]["value"] == "native"
    assert facts[(rid, "edit_after_step1")]["value"] == "true"
    saved = facts[(rid, "psx_saved_at")]["value"]
    assert saved.endswith("-04:00") and "T" in saved, f"psx_saved_at carries the AST offset: {saved!r}"
    assert facts[(rid, "ortho")]["link"].endswith(f"{rid}_ortho.tif")
    assert facts[(rid, "ortho_width_px")]["unit"] == "count"
    assert all(r["recorded_by"] == "3D_phase2" for r in lines)
    assert not any(k in ("reserved_by", "reserved_at", "batch_id") for _i, k in facts)


def test_run_state_ends_done_with_start_and_end_access(world):
    assert fake_project.run_cli(world) == 0
    state = json.loads((world.run_dir / "project.json").read_text())
    assert state["steps"]["3"]["status"] == "done" and state["current_step"] == 3
    assert [a["action"] for a in state["access_log"]] == ["start", "end (done)"]
    assert state["project_dir"] == str(world.source)


def test_a_second_run_reuses_verified_products(world, tmp_path, monkeypatch):
    assert fake_project.run_cli(world) == 0
    calls = tmp_path / "calls.txt"
    monkeypatch.setenv("FAKE_MS_CALLS", str(calls))
    assert fake_project.run_cli(world) == 0
    made = calls.read_text().splitlines()
    assert not any(c.startswith(("buildOrthomosaic", "exportModel", "buildDem")) for c in made), made


def test_force_rebuilds_everything(world, tmp_path, monkeypatch):
    assert fake_project.run_cli(world) == 0
    calls = tmp_path / "calls.txt"
    monkeypatch.setenv("FAKE_MS_CALLS", str(calls))
    assert fake_project.run_cli(world, "--force") == 0
    made = calls.read_text().splitlines()
    assert sum(c.startswith("buildOrthomosaic") for c in made) == 2


def test_one_failing_chunk_fails_the_run_but_keeps_the_other(world, monkeypatch):
    monkeypatch.setenv("FAKE_MS_FAIL", f"exportModel:{fake_project.IDS[0]}")
    assert fake_project.run_cli(world) == 1
    manifest = json.loads((world.output / "vigil_manifest.json").read_text())
    assert [t["label"] for t in manifest["timepoints"]] == [fake_project.IDS[1]]


def test_a_block_split_orthomosaic_is_refused(world, monkeypatch):
    monkeypatch.setenv("FAKE_MS_SPLIT_ORTHO", "1")
    assert fake_project.run_cli(world) == 1
    assert not (world.output / "vigil_manifest.json").exists() or not json.loads(
        (world.output / "vigil_manifest.json").read_text())["timepoints"]


def test_a_fixed_resolution_gives_every_timepoint_that_pixel_size_on_its_own_extent(world):
    world.params_file.write_text(fake_project.PARAMS_YAML + "  orthomosaic:\n    resolution_mm: 4\n")
    assert fake_project.run_cli(world) == 0
    manifest = json.loads((world.output / "vigil_manifest.json").read_text())
    assert manifest["rasters"]["resolution_mode"] == "fixed" and manifest["rasters"]["fixed_resolution_m"] == 0.004
    entries = manifest["timepoints"]
    assert {e["ortho_pixel_size"] for e in entries} == {0.004}
    assert len({(e["ortho_extent"]["left"], e["ortho_width_px"]) for e in entries}) == len(entries)


def test_the_pause_sentinel_stops_at_a_chunk_boundary(world):
    (world.source / ".pause_requested").write_text("")
    assert fake_project.run_cli(world) == 42
    state = json.loads((world.run_dir / "project.json").read_text())
    assert state["steps"]["3"]["status"] == "paused"


# -- verbose progress (survey-4 T20261103-212535): project.json versus the local progress file ---


def test_project_json_is_written_only_on_a_stage_or_chunk_change_not_on_a_percent_tick(world, monkeypatch):
    """The hard rule: nothing on the synced drive is written more than about once a minute.

    Two timepoints each build DEM, orthomosaic and model (3 build/export
    calls), each emitting exactly two progress ticks (0 and the guaranteed
    100): 12 ticks in total. Every one of them reaches the local progress
    file (progress_state.ProgressFile.update, asserted below and in
    test_progress_state.py) and none of them reaches project.json: its
    write count below is pinned to the exact number this run's "stage" and
    "scanned" events and the run's own start/tally/finish calls produce
    (27, measured against this fixture), not a loose upper bound, so a
    write wrongly added to the "progress" branch of on_event (which would
    add 12 more) cannot hide behind a bound wide enough to miss it. This
    fixture's module defaults leave flyover.enabled false, and the flyover
    step is skipped at its own call site while off (src/step2_export.py's
    run_chunk), never reaching run_step at all, so it adds nothing here
    (review defect 1, T20261104-171356). Sketchfab is on by default
    (flyover.SKETCHFAB_EXCLUDED_SEASONS covers both of this fixture's own
    ids, review T20261107), and its exclusion is checked inside step_sketchfab
    itself, after the "stage" event already fired, so each survey still adds
    one "sketchfab" stage here: 25 before that default changed, plus one
    per timepoint (2).
    """
    project_json_calls = []
    progress_file_calls = []
    original_update_project_json = run_state.update_project_json
    original_progress_update = progress_state.ProgressFile.update

    def spy_project_json(*args, **kwargs):
        project_json_calls.append(kwargs)
        return original_update_project_json(*args, **kwargs)

    def spy_progress_update(self, *args, **kwargs):
        progress_file_calls.append(args)
        return original_progress_update(self, *args, **kwargs)

    monkeypatch.setattr(run_state, "update_project_json", spy_project_json)
    monkeypatch.setattr(progress_state.ProgressFile, "update", spy_progress_update)
    assert fake_project.run_cli(world) == 0
    assert len(project_json_calls) == 27
    assert all(set(kwargs.get("steps") or {}).issubset({1, 2, 3, "3"}) for kwargs in project_json_calls)
    assert len(progress_file_calls) == 12
    assert {call[3] for call in progress_file_calls} == {"elevation model", "orthomosaic", "model export"}
    assert {call[4] for call in progress_file_calls} == {0, 100}


def test_the_local_progress_file_carries_live_percents_off_the_synced_drive(world, tmp_path, monkeypatch):
    """The file project.json's monitor would read instead for a live percentage during a turn."""
    state_dir = tmp_path / "progress_state"
    monkeypatch.setenv(progress_state.STATE_DIR_ENV, str(state_dir))
    assert fake_project.run_cli(world) == 0
    # project.json's own "id" is the run FOLDER's name; the progress file is named for the run's
    # own --run-id (Run.run_id), which the manifest also carries under the same key, plus this
    # turn's own transect (round 2, D3: the run id alone does not identify one turn of a batch).
    run_id = json.loads((world.output / "vigil_manifest.json").read_text())["run_id"]
    transect = f"{fake_project.SITE}_{fake_project.TRANSECT}"
    body = json.loads(progress_state.path_for(run_id, transect,
                                              environ={progress_state.STATE_DIR_ENV: str(state_dir)})
                      .read_text())
    assert set(body["chunks"]) == set(fake_project.IDS)
    for rid, entry in body["chunks"].items():
        assert entry["pct"] == 100   # the guaranteed final tick of the last build/export call for that chunk
        assert entry["stage"] == "model export"   # the last build/export stage each chunk goes through
    assert body["chunks"][fake_project.IDS[0]]["index"] == 1 and body["chunks"][fake_project.IDS[0]]["count"] == 2
    assert body["chunks"][fake_project.IDS[1]]["index"] == 2
