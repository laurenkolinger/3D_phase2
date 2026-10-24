"""
Module: tests/test_spot_redo_rebuild.py
Purpose: A Voyager 2 spot redo turn, as the driver runs it: the processing
    folder is pulled back from the Shelf with its modification times kept
    (rsync -a), and the Shelf output folder is pulled into the turn with the
    earlier run's resume record logs/step2_results/_run_state.json. Without
    --force Voyager 2 reads that record as the same edit and reuses every
    verified product; with --force, which the Voyager 2 setup window sets on
    a turn a spot redo put back in its list, every product is rebuilt. The
    driver relaunches an interrupted turn, and Resume relaunches a paused
    one, in the same run folder with --force still set: that relaunch keeps
    the products the turn itself already rebuilt, because --force keeps an
    unfinished resume record its own run folder wrote and discards any other.
Inputs: tests/fake_project.py worlds under pytest's tmp_path.
Outputs: none outside tmp_path.
"""
from __future__ import annotations

import json
import os
import shutil
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fake_project  # noqa: E402

# The fake Metashape's calls that make a product: the orthomosaic and every export.
PRODUCT_CALLS = ("buildOrthomosaic", "exportRaster", "exportModel", "exportReport")
# Rasters one chunk exports: its DEM, its orthomosaic and its preview.
RASTERS_PER_CHUNK = 3
RUN_STATE = ("logs", "step2_results", "_run_state.json")
FIRST, SECOND = fake_project.IDS
# The fake Metashape exits 137 after this call: the second chunk's orthomosaic,
# so the first chunk is finished and saved when the run dies.
KILL_IN_SECOND_CHUNK = "buildOrthomosaic:2"
REDO_RUN_ID = "TCRMP_V2_28sep26_LO_MRS1_23ann-24pbl"


def _run_folder(world, name):
    """A driver-minted run folder beside the world's own, with its project.json; returns its path."""
    folder = world.run_dir.parent / name
    folder.mkdir()
    (folder / "project.json").write_text(json.dumps({"id": name, "steps": {}, "access_log": []}),
                                         encoding="utf-8")
    return folder


def _redo(world, folder, *extra):
    """Run the world as a redo turn in `folder` under its own run id; returns the exit code."""
    return fake_project.run_real(world, "--run-dir", str(folder), "--run-id", REDO_RUN_ID, *extra)


@pytest.fixture
def pulled(tmp_path, monkeypatch):
    """A real-run world after one complete run, then set up as a redo turn's pull left it."""
    world = fake_project.make_world(tmp_path, monkeypatch, real=True)
    shelf_psx = tmp_path / "shelf_psx"
    shutil.copy2(world.psx, shelf_psx)
    assert fake_project.run_real(world) == 0
    shelf_output = tmp_path / "shelf_output"
    shutil.copytree(world.output, shelf_output, copy_function=shutil.copy2)
    shutil.rmtree(world.output)
    shutil.copytree(shelf_output, world.output, copy_function=shutil.copy2)
    shutil.copy2(shelf_psx, world.psx)
    assert world.output.joinpath(*RUN_STATE).is_file()
    calls = tmp_path / "calls.txt"
    monkeypatch.setenv("FAKE_MS_CALLS", str(calls))
    return world, calls


def _products(calls):
    """The product calls the fake Metashape recorded, as "<call>:<readable id>" lines."""
    lines = calls.read_text().splitlines() if calls.exists() else []
    return [line for line in lines if line.split(":", 1)[0] in PRODUCT_CALLS]


def _assert_rebuilt(made, rid):
    """Every product of `rid` was made exactly once in the calls `made`."""
    for call in ("buildOrthomosaic", "exportModel", "exportReport"):
        assert made.count(f"{call}:{rid}") == 1, (call, rid, made)
    assert made.count(f"exportRaster:{rid}") == RASTERS_PER_CHUNK, (rid, made)


def test_a_redo_turn_without_force_reuses_the_pulled_products(pulled):
    world, calls = pulled
    assert _redo(world, _run_folder(world, "run_20260928-010000_redo")) == 0
    assert _products(calls) == []


def test_a_redo_turn_with_force_rebuilds_every_product(pulled):
    world, calls = pulled
    assert _redo(world, _run_folder(world, "run_20260928-010000_redo"), "--force") == 0
    made = _products(calls)
    for rid in fake_project.IDS:
        _assert_rebuilt(made, rid)


def _interrupted_redo(world, calls, monkeypatch):
    """A forced redo turn killed in its second chunk; returns its run folder, the calls log cleared."""
    folder = _run_folder(world, "run_20260928-010000_redo")
    monkeypatch.setenv("FAKE_MS_KILL_AFTER", KILL_IN_SECOND_CHUNK)
    assert _redo(world, folder, "--force") == 1
    monkeypatch.delenv("FAKE_MS_KILL_AFTER")
    calls.unlink()
    return folder


def test_a_relaunch_of_the_same_forced_turn_keeps_the_chunks_it_rebuilt(pulled, monkeypatch):
    world, calls = pulled
    folder = _interrupted_redo(world, calls, monkeypatch)
    assert _redo(world, folder, "--force") == 0
    made = _products(calls)
    assert not [c for c in made if c.endswith(f":{FIRST}")], made
    for call in ("buildOrthomosaic", "exportModel", "exportReport"):
        assert made.count(f"{call}:{SECOND}") == 1, (call, made)
    # The second chunk's DEM export finished before the kill and is kept: its orthomosaic and preview remain.
    assert made.count(f"exportRaster:{SECOND}") == RASTERS_PER_CHUNK - 1, made
    manifest = json.loads((world.output / "vigil_manifest.json").read_text())
    assert [t["label"] for t in manifest["timepoints"]] == [FIRST, SECOND]


def test_a_forced_rerun_after_the_same_turn_finished_rebuilds_every_product(pulled, monkeypatch):
    world, calls = pulled
    folder = _interrupted_redo(world, calls, monkeypatch)
    assert _redo(world, folder, "--force") == 0
    calls.unlink()
    assert _redo(world, folder, "--force") == 0
    made = _products(calls)
    for rid in fake_project.IDS:
        _assert_rebuilt(made, rid)


def test_a_forced_run_in_another_run_folder_rebuilds_a_forced_turns_chunks(pulled, monkeypatch):
    world, calls = pulled
    _interrupted_redo(world, calls, monkeypatch)
    assert _redo(world, _run_folder(world, "run_20260929-010000_redo"), "--force") == 0
    made = _products(calls)
    for rid in fake_project.IDS:
        _assert_rebuilt(made, rid)
