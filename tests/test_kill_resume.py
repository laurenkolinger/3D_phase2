"""
Module: tests/test_kill_resume.py
Purpose: Metashape killed in the middle of a run (the fake exits 137 after a
    chosen call), then the run relaunched without --force: finished products
    are not rebuilt, the interrupted chunk is, and the output is whole. Also
    a psx changed between runs (a new edit) rebuilds everything.
Inputs: tests/fake_project.py worlds under pytest's tmp_path.
Outputs: none outside tmp_path.
"""
from __future__ import annotations

import json
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fake_project  # noqa: E402

FIRST, SECOND = fake_project.IDS


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A fresh fake world per test."""
    return fake_project.make_world(tmp_path, monkeypatch)


def _calls(path):
    return path.read_text().splitlines() if path.exists() else []


def test_a_kill_during_the_second_orthomosaic_resumes_without_redoing_the_first(world, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MS_KILL_AFTER", "buildOrthomosaic:2")
    assert fake_project.run_cli(world) == 1
    manifest = json.loads((world.output / "vigil_manifest.json").read_text())
    assert [t["label"] for t in manifest["timepoints"]] == [FIRST]
    monkeypatch.delenv("FAKE_MS_KILL_AFTER")
    calls = tmp_path / "calls.txt"
    monkeypatch.setenv("FAKE_MS_CALLS", str(calls))
    assert fake_project.run_cli(world) == 0
    made = _calls(calls)
    assert f"buildOrthomosaic:{SECOND}" in made
    assert f"buildOrthomosaic:{FIRST}" not in made and f"exportModel:{FIRST}" not in made
    assert not any(c.startswith("buildDem") for c in made)
    manifest = json.loads((world.output / "vigil_manifest.json").read_text())
    assert [t["label"] for t in manifest["timepoints"]] == [FIRST, SECOND]


def test_a_kill_during_a_dem_export_resumes(world, tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_MS_KILL_AFTER", "exportRaster:1")
    assert fake_project.run_cli(world) == 1
    monkeypatch.delenv("FAKE_MS_KILL_AFTER")
    assert fake_project.run_cli(world) == 0
    for rid in fake_project.IDS:
        assert (world.output / "dems" / rid / f"{rid}_dem.tif").exists()


def test_a_new_edit_between_runs_rebuilds_every_product(world, tmp_path, monkeypatch):
    assert fake_project.run_cli(world) == 0
    time.sleep(0.01)
    data = json.loads(world.psx.read_text())
    world.psx.write_text(json.dumps(data))  # a new save: the modification time changes
    calls = tmp_path / "calls.txt"
    monkeypatch.setenv("FAKE_MS_CALLS", str(calls))
    assert fake_project.run_cli(world) == 0
    made = _calls(calls)
    assert sum(c.startswith("buildOrthomosaic") for c in made) == 2
    assert sum(c.startswith("buildDem") for c in made) == 2


def test_a_deleted_product_is_rebuilt_on_the_next_run(world, tmp_path, monkeypatch):
    assert fake_project.run_cli(world) == 0
    (world.output / "models" / FIRST / f"{FIRST}.obj").unlink()
    calls = tmp_path / "calls.txt"
    monkeypatch.setenv("FAKE_MS_CALLS", str(calls))
    assert fake_project.run_cli(world) == 0
    made = _calls(calls)
    assert f"exportModel:{FIRST}" in made and f"exportModel:{SECOND}" not in made
