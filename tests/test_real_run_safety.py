"""
Module: tests/test_real_run_safety.py
Purpose: The guards a real (driver) Voyager 2 run needs beyond the happy
    path, each against the fake Metashape and a scratch registry: a crash or
    a disk stop never reads as complete in the atlas; a real run never opens
    an Edit bench folder or anything outside a driver turn copy; a lock left
    by an ended Metashape session is cleared while a live one refuses; a real
    run blanks the legacy test values and refuses a folder holding test timepoints; the Shelf path reaches the
    manifest; and the adversarial inputs of spec 9.2 (missing frames, a chunk
    with no model, a missing or duplicated chunk label).
Inputs: tests/fake_project.py worlds under pytest's tmp_path.
Outputs: none outside tmp_path.
"""
from __future__ import annotations

import csv
import json
import os
import shutil
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fake_project  # noqa: E402

sys.path.insert(0, str(fake_project.SRC))
import metashape_procs  # noqa: E402
import run_phase2  # noqa: E402

FIRST, SECOND = fake_project.IDS
LOCK_REL = ("MRS_T1_2023_2025.files", "lock")


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A test-run world (test_<stamp>/ copy)."""
    return fake_project.make_world(tmp_path, monkeypatch)


@pytest.fixture
def real(tmp_path, monkeypatch):
    """A real-run world (batch_v2_<stamp>/turn001/ copy)."""
    return fake_project.make_world(tmp_path, monkeypatch, real=True)


def _row(world, rid):
    return world.registry().get(rid)


def _snapshot_exists(world, rid):
    return (world.registry_root / "snapshots" / rid / "step2" / "snapshot.yaml").exists()


def _facts(world, rid, section="voyager2"):
    return {r["key"]: r["value"] for r in csv.DictReader(open(world.registry_root / "row_facts.csv"))
            if r["readable_id"] == rid and r["section"] == section}


def _run_notes(world, rid, section="voyager2"):
    """The run's notes for a row: its run_notes fact (the notes cell stays a person's)."""
    return _facts(world, rid, section).get("run_notes", "")


def _edit_psx(world, change):
    data = json.loads(world.psx.read_text())
    change(data["chunks"])
    world.psx.write_text(json.dumps(data))


# -- a crash or a disk stop never reads as complete -----------------------------------------------


def test_a_kill_before_any_chunk_finishes_fails_every_row(real, monkeypatch):
    monkeypatch.setenv("FAKE_MS_KILL_AFTER", "buildOrthomosaic:1")
    assert fake_project.run_real(real) == 1
    for rid in fake_project.IDS:
        row = _row(real, rid)
        assert row["step2_status"] == "failed" and row["stage"] == "failed", rid
        assert f"Metashape ended with exit code 137 before {rid} finished" in _run_notes(real, rid)
        assert row["notes"] == ""
        assert row["output_size_gb"] == "" and row["sizes_verified"] == ""
        assert not _snapshot_exists(real, rid)
    manifest = json.loads((real.output / "vigil_manifest.json").read_text())
    assert manifest["timepoints"] == []


def test_a_kill_after_the_first_chunk_keeps_only_it_complete(real, monkeypatch):
    monkeypatch.setenv("FAKE_MS_KILL_AFTER", "buildOrthomosaic:2")
    assert fake_project.run_real(real) == 1
    assert _row(real, FIRST)["step2_status"] == "complete" and _snapshot_exists(real, FIRST)
    second = _row(real, SECOND)
    assert second["step2_status"] == "failed" and "exit code 137" in _run_notes(real, SECOND)
    assert not _snapshot_exists(real, SECOND)


def test_a_disk_stop_mid_run_fails_the_unfinished_row_with_the_space_sentence(real, monkeypatch):
    monkeypatch.setenv("FAKE_MS_DISK_SHORT", "exportModel:1")
    assert fake_project.run_real(real) == 1
    assert _row(real, FIRST)["step2_status"] == "complete"
    second = _row(real, SECOND)
    assert second["step2_status"] == "failed" and not _snapshot_exists(real, SECOND)
    assert f"Voyager 2 stopped before the DEM of {SECOND}" in _run_notes(real, SECOND)


def test_a_stale_complete_record_from_an_earlier_run_is_not_trusted(real, monkeypatch):
    assert fake_project.run_real(real) == 0
    monkeypatch.setenv("FAKE_MS_KILL_AFTER", "buildDem:1")
    assert fake_project.run_real(real, "--force") == 1
    for rid in fake_project.IDS:
        assert _row(real, rid)["step2_status"] == "failed", rid
        result = json.loads((real.output / "logs" / "step2_results" / f"{rid}.json").read_text())
        assert result["complete"] is False


# -- a real run works only on a driver turn copy -------------------------------------------------------


def _point_rows(world, folder):
    registry = world.registry()
    for rid in fake_project.IDS:
        registry.upsert(rid, {"processing_location": str(folder), "psx_file": str(folder / fake_project.PSX_NAME)},
                        actor="test")


def _files(folder):
    return {str(p.relative_to(folder)): p.read_bytes() for p in folder.rglob("*") if p.is_file()}


def test_a_real_run_refuses_an_edit_bench_folder(real, capsys):
    bench = real.tmp / "editbench" / "MRS_T1_3D"
    shutil.copytree(real.source, bench)
    settings = real.registry_root / "manual_edit" / "settings.json"
    settings.parent.mkdir()
    settings.write_text(json.dumps({"edit_bench_default": str(bench.parent)}))
    _point_rows(real, bench)
    before = _files(bench.parent)
    assert fake_project.run_real(real) == 3
    assert "Edit bench" in capsys.readouterr().err
    assert _files(bench.parent) == before
    assert not (bench.parent / "MRS_T1_3doutput").exists() and not (bench / "console").exists()


@pytest.mark.parametrize("layout", [("MRS_T1_3D",), ("batch_v2_20260927-010000", "MRS_T1_3D"),
                                    ("batch_20260927-010000", "turn001", "MRS_T1_3D"),
                                    ("batch_v2_20260927-010000", "turn1", "MRS_T1_3D")])
def test_a_real_run_refuses_a_folder_that_is_not_a_turn_copy(real, capsys, layout):
    folder = real.stage.joinpath(*layout)
    shutil.copytree(real.source, folder)
    _point_rows(real, folder)
    assert fake_project.run_real(real) == 3
    assert "batch_v2_" in capsys.readouterr().err
    assert not (folder.parent / "MRS_T1_3doutput").exists()


def test_a_real_run_refuses_a_turn_reached_through_a_symlink(real, capsys):
    link = real.stage / "batch_v2_20260927-020000"
    link.symlink_to(real.source.parent.parent)
    _point_rows(real, link / "turn001" / "MRS_T1_3D")
    assert fake_project.run_real(real) == 3
    assert "link" in capsys.readouterr().err


# -- Metashape's own lock --------------------------------------------------------------------------------


def test_a_lock_no_running_metashape_accounts_for_is_removed(world):
    lock = world.source.joinpath(*LOCK_REL)
    lock.write_text("vicar-mainframe/bizon\n")
    world.add_process(501, ["/opt/metashape/metashape", "-r", "/x/other_step.py", "/x/plan.json"],
                      open_paths=[str(world.tmp)])
    assert fake_project.run_cli(world) == 0
    assert not lock.exists()
    log = next((world.source / "console").glob("step2_*.log")).read_text()
    assert run_phase2.STALE_LOCK_NOTE in log


@pytest.mark.parametrize("argv,readable", [
    (["/opt/metashape/metashape"], True),                                  # a desktop session, project from the dialog
    (["/opt/metashape/metashape", "-r", "/x/s.py", "/x/p.json"], False),   # another account: open files unreadable
])
def test_a_lock_a_running_metashape_may_hold_refuses(world, capsys, argv, readable):
    lock = world.source.joinpath(*LOCK_REL)
    lock.write_text("vicar-mainframe/bizon\n")
    world.add_process(502, argv, readable=readable)
    assert run_phase2.main(world.argv()) == 3
    assert "process 502" in capsys.readouterr().err and lock.exists()


def test_a_metashape_holding_a_file_in_the_folder_refuses(world, capsys):
    world.source.joinpath(*LOCK_REL).write_text("x")
    world.add_process(503, ["/opt/metashape/metashape", "-r", "/x/s.py"],
                      open_paths=[str(world.source / "MRS_T1_2023_2025.files" / "project.zip")])
    assert run_phase2.main(world.argv()) == 3
    assert "process 503" in capsys.readouterr().err


def test_a_killed_real_run_resumes_past_the_lock_it_left(real, monkeypatch):
    monkeypatch.setenv("FAKE_MS_KILL_AFTER", "buildOrthomosaic:2")
    assert fake_project.run_real(real) == 1
    assert real.source.joinpath(*LOCK_REL).exists()  # the fake leaves it, as a crashed Metashape does
    monkeypatch.delenv("FAKE_MS_KILL_AFTER")
    assert fake_project.run_real(real) == 0
    for rid in fake_project.IDS:
        row = _row(real, rid)
        assert row["step2_status"] == "complete", rid
        assert run_phase2.STALE_LOCK_NOTE in _run_notes(real, rid)
    assert not real.source.joinpath(*LOCK_REL).exists()


def test_a_ten_thousand_character_human_note_survives_every_run_note(real, monkeypatch):
    """The registry's own notes cell, filled to the platform's text limit, outlives a run that
    crashes, resumes and writes several run notes of its own along the way (plan W1 item 4)."""
    registry = real.registry()
    human_note = "H" * registry.MAX_TEXT_LENGTH
    for rid in fake_project.IDS:
        registry.upsert(rid, {"notes": human_note}, actor="test")
    monkeypatch.setenv("FAKE_MS_KILL_AFTER", "buildOrthomosaic:2")
    assert fake_project.run_real(real) == 1
    monkeypatch.delenv("FAKE_MS_KILL_AFTER")
    assert fake_project.run_real(real) == 0
    for rid in fake_project.IDS:
        row = _row(real, rid)
        assert row["notes"] == human_note, f"{rid}: the person's note was touched"
        assert run_phase2.STALE_LOCK_NOTE in _run_notes(real, rid)


def test_lock_holder_refuses_a_path_that_is_not_a_project_lock(tmp_path):
    with pytest.raises(ValueError):
        metashape_procs.lock_holder(tmp_path / "lock")


def test_sessions_on_a_missing_process_table_is_empty(tmp_path):
    assert metashape_procs.sessions(str(tmp_path / "absent")) == []


def test_a_process_that_only_names_metashape_is_not_a_session(world):
    world.add_process(504, ["/bin/bash", "-c", "metashape -r x.py"])
    assert metashape_procs.sessions() == []


# -- test values never outlive a real run ------------------------------------------------------------------


def test_a_real_run_blanks_legacy_test_values_and_never_touches_the_test_section(real):
    test_copy = real.stage / fake_project.STAMP_FOLDER / "MRS_T1_3D"
    shutil.copytree(real.source, test_copy)
    argv = [a if a != str(real.source) else str(test_copy) for a in real.argv("--test-source", "/bench/MRS_T1_3D")]
    assert run_phase2.main(argv) == 0
    registry = real.registry()
    for rid in fake_project.IDS:
        # The test run wrote only its own section (registry decision record 0011).
        assert _facts(real, rid, "voyager2_test")["test_source"] == "/bench/MRS_T1_3D"
        assert _facts(real, rid) == {}
        # A line a test run wrote into voyager2 before that record, as MRS T1 carries.
        registry.set_facts(rid, "voyager2", {"output_shelf": "146.226.147.140:/volume6/x/MRS_T1_3doutput",
                                             "test_source": "/bench/MRS_T1_3D"}, actor="carousel")
    test_facts = {rid: _facts(real, rid, "voyager2_test") for rid in fake_project.IDS}
    assert fake_project.run_real(real) == 0
    for rid in fake_project.IDS:
        facts = _facts(real, rid)
        assert facts["run_kind"] == "driver" and facts["test_source"] == "" and facts["output_shelf"] == ""
        assert _facts(real, rid, "voyager2_test") == test_facts[rid]


def test_a_real_run_refuses_an_output_folder_holding_a_test_manifest_before_metashape(real):
    real.output.mkdir(parents=True, exist_ok=True)
    (real.output / "vigil_manifest.json").write_text(json.dumps({
        "schema_version": "2.0.0", "name": "MRS_T1", "site": "MRS", "transect": "T1", "run_kind": "test",
        "run_id": "TCRMP_V2TEST_X", "timepoints": [{"label": SECOND, "ortho": f"ortho/{SECOND}/{SECOND}_ortho.tif"}]}))
    before = (real.registry_root / "tcrmp_3d_registry.csv").read_bytes()
    assert fake_project.run_real(real) == run_phase2.EXIT_REFUSED
    assert (real.registry_root / "tcrmp_3d_registry.csv").read_bytes() == before
    for rid in fake_project.IDS:
        assert _row(real, rid)["step2_status"] == ""
    assert not (real.registry_root / "row_facts.csv").exists()


def test_every_real_manifest_entry_names_its_run(real):
    assert fake_project.run_real(real) == 0
    manifest = json.loads((real.output / "vigil_manifest.json").read_text())
    assert manifest["schema_version"] == "2.0.0"
    for entry in manifest["timepoints"]:
        assert entry["run_kind"] == "driver" and entry["run_id"] == manifest["run_id"]
        assert entry["params_version"]
        assert entry["source_psx_mtime"] is None or entry["source_psx_mtime"].endswith("-04:00")


# -- the Shelf path of the processing folder ------------------------------------------------------------------


def test_a_real_run_records_the_shelf_path_as_its_processing_folder(real):
    assert fake_project.run_real(real) == 0
    manifest = json.loads((real.output / "vigil_manifest.json").read_text())
    assert manifest["processing_folder"] == fake_project.SHELF_SOURCE
    assert manifest["source_folder"] == str(real.source)
    lines = (real.output / "PROCESSING_FOLDER.txt").read_text().splitlines()
    assert lines[0] == fake_project.SHELF_SOURCE and lines[1:] == list(fake_project.IDS)


@pytest.mark.parametrize("value,needle", [(None, "--shelf-source"), ("", "--shelf-source"),
                                          ("/local/MRS_T1_3D", "--shelf-source"),
                                          ("146.226.147.140:/volume6/x/MRS_T2_3D", "MRS_T2_3D")])
def test_a_real_run_refuses_a_missing_or_wrong_shelf_source(real, capsys, value, needle):
    argv = real.real_argv()
    index = argv.index("--shelf-source")
    if value is None:
        del argv[index:index + 2]
    else:
        argv[index + 1] = value
    before = (real.registry_root / "tcrmp_3d_registry.csv").read_bytes()
    assert run_phase2.main(argv) == 3
    assert needle in capsys.readouterr().err
    assert (real.registry_root / "tcrmp_3d_registry.csv").read_bytes() == before


def test_a_test_run_refuses_a_shelf_source(world, capsys):
    assert run_phase2.main(world.argv("--shelf-source", fake_project.SHELF_SOURCE)) == 3
    assert "driver run" in capsys.readouterr().err


# -- adversarial inputs of spec 9.2 ---------------------------------------------------------------------------


def test_missing_frames_fail_only_their_row_and_keep_its_other_products(real):
    (real.source / "frames" / SECOND / "f0.tiff").unlink()
    assert fake_project.run_real(real) == 1
    assert _row(real, FIRST)["step2_status"] == "complete"
    second = _row(real, SECOND)
    assert second["step2_status"] == "failed"
    assert _run_notes(real, SECOND).count("photos are missing") == 1
    assert (real.output / "dems" / SECOND / f"{SECOND}_dem.tif").exists()
    assert (real.output / "models" / SECOND / f"{SECOND}.obj").exists()
    assert not (real.output / "ortho" / SECOND).exists()
    labels = [t["label"] for t in json.loads((real.output / "vigil_manifest.json").read_text())["timepoints"]]
    assert labels == [FIRST]


def test_a_chunk_with_no_texture_fails_only_its_row(real):
    _edit_psx(real, lambda chunks: chunks[1].update(textures=0))
    assert fake_project.run_real(real) == 1
    assert _row(real, FIRST)["step2_status"] == "complete"
    second = _row(real, SECOND)
    assert second["step2_status"] == "failed" and "no model or texture" in _run_notes(real, SECOND)


def test_a_psx_missing_a_planned_chunk_is_refused_and_every_row_says_why(real):
    _edit_psx(real, lambda chunks: chunks.pop(1))
    assert fake_project.run_real(real) == 3
    for rid in fake_project.IDS:
        row = _row(real, rid)
        assert row["step2_status"] == "failed" and f"no chunk labelled {SECOND}" in _run_notes(real, rid), rid


def test_a_psx_with_two_chunks_of_one_label_is_refused(real):
    _edit_psx(real, lambda chunks: chunks[1].update(label=FIRST))
    assert fake_project.run_real(real) == 3
    assert f"two chunks labelled {FIRST}" in _run_notes(real, FIRST)


# -- a failure or a refusal never leaves a run-state step running -----------------------------------------


def _steps(world) -> dict:
    """The run folder's project.json "steps" object, {step number: {"name", "status"}}."""
    return json.loads((world.run_dir / "project.json").read_text())["steps"]


def test_a_refusal_before_scanning_fails_the_step_that_was_running_not_a_fabricated_one(real):
    """A psx refused before any chunk is scanned fails step 1, the one actually running; step 3,
    never reached, is left alone instead of fabricated as the failure (plan W1 item 5)."""
    _edit_psx(real, lambda chunks: chunks[1].update(label=FIRST))
    assert fake_project.run_real(real) == 3
    steps = _steps(real)
    assert steps["1"]["status"] == "failed"
    assert "3" not in steps


def test_an_exception_raised_before_tally_fails_the_step_that_was_running(real, monkeypatch):
    """An exception out of the orchestrator's own event handling, raised while step 1 reads
    running and before tally() ever sets step 3 running, fails step 1, not a fabricated step 3."""
    original_stage = run_phase2.registry_client.stage

    def _boom(rid, stage):
        if stage == "scanning":
            raise RuntimeError("registry unreachable")
        return original_stage(rid, stage)

    monkeypatch.setattr(run_phase2.registry_client, "stage", _boom)
    assert fake_project.run_real(real) == 1
    steps = _steps(real)
    assert steps["1"]["status"] == "failed"
    assert "3" not in steps


def test_a_subset_run_measures_the_spread_against_the_last_chunk_of_the_psx(world):
    assert fake_project.run_cli(world) == 0
    argv = world.argv()
    argv[argv.index("--ids") + 1] = FIRST
    assert run_phase2.main(argv) == 0
    entry = json.loads((world.output / "vigil_manifest.json").read_text())["timepoints"][0]
    assert entry["label"] == FIRST and entry["align_reference"] == SECOND
    assert entry["align_spread_mm"] is not None
    assert set(entry["ortho_extent"]) == {"left", "bottom", "right", "top"} and "frame" not in entry
