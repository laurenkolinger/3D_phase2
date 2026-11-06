"""
Module: tests/test_psx_cap.py
Purpose: The removal of the orthomosaic and DEM assets before the Voyager 2
    psx save, through whole runs on the fake Metashape: a removal that
    raises or removes nothing is a note and the saved psx keeps the assets;
    the free space is read again after the removal, for the whole bundle,
    and a stop there fails every timepoint; a real turn's saved psx over
    REAL_TURN_PSX_CAP_GB fails every timepoint, so the driver uploads
    nothing; a test run and a real run that keeps the assets on purpose are
    not held to the cap.
Inputs: tests/fake_project.py worlds under pytest's tmp_path.
Outputs: none outside tmp_path.
"""
from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fake_project  # noqa: E402

sys.path.insert(0, str(fake_project.SRC))
import run_phase2  # noqa: E402

PSX_OUT = "MRS_T1_2023_2025_voyager2.psx"
# A cap of one byte: every psx the fake saves is over it.
TINY_CAP_GB = 1e-9


@pytest.fixture
def real(tmp_path, monkeypatch):
    """A real-run world."""
    return fake_project.make_world(tmp_path, monkeypatch, real=True)


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A test-run world."""
    return fake_project.make_world(tmp_path, monkeypatch)


def _saved_chunks(world):
    """The chunks of the saved Voyager 2 psx (the fake stores a project as JSON)."""
    return json.loads((world.output / "psx" / PSX_OUT).read_text())["chunks"]


def _log(world) -> str:
    """Every console log of the run, joined."""
    return "\n".join(p.read_text() for p in sorted((world.source / "console").glob("step2_*.log")))


@pytest.mark.parametrize("mode,needle", [("raise", "could not be removed"), ("ignore", "still there after")])
def test_a_failed_removal_is_a_note_and_the_psx_keeps_the_assets(world, monkeypatch, mode, needle):
    monkeypatch.setenv("FAKE_MS_REMOVE", mode)
    assert fake_project.run_cli(world) == 0
    assert all("orthomosaic" in c and "elevation" in c for c in _saved_chunks(world))
    log = _log(world)
    assert needle in log and "the psx keeps them" in log


def test_the_space_check_runs_again_after_a_failed_removal(real, monkeypatch):
    monkeypatch.setenv("FAKE_MS_REMOVE", "raise")
    # Each of the two surveys first tries to shed its internal orthomosaic (remove calls 1 and 2, both
    # refused here); the psx save's removal is the third call, from which the disk reads full.
    monkeypatch.setenv("FAKE_MS_DISK_SHORT", "remove:3")
    assert fake_project.run_real(real) == 1
    assert not (real.output / "psx" / PSX_OUT).exists()
    registry = real.registry()
    for rid in fake_project.IDS:
        row = registry.get(rid)
        assert row["step2_status"] == "failed", rid
    assert "Voyager 2 stopped before the Voyager 2 psx with the orthomosaic and DEM assets it could not shed" \
        in _log(real)


def test_a_real_turns_psx_over_the_cap_fails_every_row_before_the_upload(real, monkeypatch):
    monkeypatch.setenv("FAKE_MS_REMOVE", "raise")
    monkeypatch.setattr(run_phase2, "REAL_TURN_PSX_CAP_GB", TINY_CAP_GB)
    assert fake_project.run_real(real) == 1
    registry = real.registry()
    for rid in fake_project.IDS:
        row = registry.get(rid)
        assert row["step2_status"] == "failed" and row["output_size_gb"] == "", rid
        assert not (real.registry_root / "snapshots" / rid / "step2").exists()
    log = _log(real)
    assert "a real turn may upload (REAL_TURN_PSX_CAP_GB)" in log and "uploads nothing" in log
    assert (real.output / "ortho" / fake_project.IDS[0]).is_dir(), "the products stay"


def test_a_real_turns_psx_within_the_cap_passes(real):
    assert fake_project.run_real(real) == 0
    assert all(real.registry().get(rid)["step2_status"] == "complete" for rid in fake_project.IDS)


def test_a_real_turn_that_keeps_the_assets_on_purpose_is_not_held_to_the_cap(real, monkeypatch):
    real.params_file.write_text(fake_project.PARAMS_YAML + "  psx:\n    keep_ortho_and_dem: true\n")
    monkeypatch.setattr(run_phase2, "REAL_TURN_PSX_CAP_GB", TINY_CAP_GB)
    assert fake_project.run_real(real) == 0


def test_a_test_runs_psx_is_not_held_to_the_real_turn_cap(world, monkeypatch):
    monkeypatch.setenv("FAKE_MS_REMOVE", "raise")
    monkeypatch.setattr(run_phase2, "REAL_TURN_PSX_CAP_GB", TINY_CAP_GB)
    assert fake_project.run_cli(world) == 0


def test_the_saved_psx_size_is_the_fact_and_the_cap_is_fifty_gb(real):
    assert run_phase2.REAL_TURN_PSX_CAP_GB == 50
    assert fake_project.run_real(real) == 0
    lines = [line for line in open(real.registry_root / "row_facts.csv", encoding="utf-8")
             if ",psx_gb," in line and ",voyager2," in line]
    assert len(lines) == len(fake_project.IDS) and all(",0.0,GB," in line for line in lines)
