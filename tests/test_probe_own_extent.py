"""
Module: tests/test_probe_own_extent.py
Purpose: Unit and adversarial tests of tools/probe_own_extent.py: the dry
    plan prints and touches nothing, every refusal (missing flags, a path
    outside SCRATCH_ROOT, a psx that is not a file), and --run against
    the fake Metashape, which proves the tool's own launch, report and
    independent-measurement logic without a real Metashape (that behaviour
    is for a person to run by hand, never from this suite).
Inputs: tests/fake_project.py worlds under pytest's tmp_path.
Outputs: none outside tmp_path.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fake_project  # noqa: E402

sys.path.insert(0, str(fake_project.SRC))
sys.path.insert(0, str(fake_project.CLONE / "tools"))
import probe_own_extent  # noqa: E402


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A fresh test-run world (its psx is a small, disposable copy, as the probe requires)."""
    return fake_project.make_world(tmp_path, monkeypatch)


def _out(tmp_path: Path) -> Path:
    return tmp_path / "probe_out"


def test_dry_run_prints_the_plan_and_writes_nothing(world, monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(probe_own_extent, "SCRATCH_ROOT", tmp_path)
    out = _out(tmp_path)
    code = probe_own_extent.main(["--psx", str(world.psx), "--chunk-label", fake_project.IDS[0], "--out", str(out)])
    text = capsys.readouterr().out.lower()
    assert code == 0
    assert "dry run" in text and str(world.psx).lower() in text
    assert not out.exists()


def test_missing_required_flags_is_refused(capsys):
    assert probe_own_extent.main(["--psx", str(probe_own_extent.SCRATCH_ROOT / "x.psx")]) == 3
    assert "required" in capsys.readouterr().err


def test_a_psx_outside_the_scratch_folder_is_refused(tmp_path, capsys):
    outside = tmp_path / "x.psx"
    outside.write_bytes(b"")
    code = probe_own_extent.main(
        ["--psx", str(outside), "--chunk-label", "x", "--out", str(tmp_path / "out")])
    err = capsys.readouterr().err
    assert code == 3
    assert f"is not under {probe_own_extent.SCRATCH_ROOT}" in err


def test_an_out_folder_outside_the_scratch_folder_is_refused(world, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(probe_own_extent, "SCRATCH_ROOT", tmp_path / "scratch")
    code = probe_own_extent.main(
        ["--psx", str(world.psx), "--chunk-label", fake_project.IDS[0], "--out", str(tmp_path / "elsewhere")])
    assert code == 3
    assert "is not under" in capsys.readouterr().err


def test_a_missing_psx_is_refused(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(probe_own_extent, "SCRATCH_ROOT", tmp_path)
    code = probe_own_extent.main(
        ["--psx", str(tmp_path / "nope.psx"), "--chunk-label", "x", "--out", str(tmp_path / "out")])
    assert code == 3
    assert "is not a file" in capsys.readouterr().err


# -- against the fake Metashape (never the real one) ------------------------------------------------

def test_run_against_the_fake_metashape_probes_both_items(world, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(probe_own_extent, "SCRATCH_ROOT", tmp_path)
    out = _out(tmp_path)
    label = fake_project.IDS[0]
    # The world's own parameter file (min_free_disk_gb 0), as every end-to-end test uses: the
    # module default keeps 200 GB free, so without it the result follows the free space of
    # whatever disk pytest's temporary folder happens to sit on.
    code = probe_own_extent.main(
        ["--psx", str(world.psx), "--chunk-label", label, "--out", str(out), "--run",
         "--params-file", str(world.params_file)])
    assert code == 0, capsys.readouterr()

    report = json.loads((out / probe_own_extent.REPORT_JSON).read_text())
    assert report["chunk_label"] == label
    plan = json.loads((out / probe_own_extent.PLAN_NAME).read_text())
    assert {"repository", "branch", "commit", "dirty", "module_version"} <= set(plan["code"])
    checks = {c["name"]: c for c in report["checks"]}
    for name in ("item1_dem_no_resample", "item1_ortho_no_resample", "item3_assets_removed"):
        assert checks[name]["ok"], (name, checks[name]["detail"])
    assert report["bundle_bytes_before_removal"] >= 0 and report["delivered_psx_bytes"] > 0

    text = (out / probe_own_extent.REPORT_TXT).read_text()
    assert text.startswith("VOYAGER 2 own-extent probe") and "PASS item1_dem_no_resample" in text
    assert "bundle_bytes_before_removal:" in text and "delivered_psx_bytes:" in text

    probe_psx = out / "psx" / (world.psx.stem + "_probe.psx")
    assert probe_psx.is_file()
    assert world.psx.is_file()  # mutated in place, never removed


def test_a_chunk_with_no_model_fails_the_scan_check_only(world, monkeypatch, tmp_path):
    """A chunk scan() refuses (no model) stops there; the removal check never runs on a half-scanned chunk."""
    monkeypatch.setattr(probe_own_extent, "SCRATCH_ROOT", tmp_path)
    data = json.loads(world.psx.read_text())
    data["chunks"][0]["textures"] = 0
    world.psx.write_text(json.dumps(data))
    out = _out(tmp_path)
    code = probe_own_extent.main(
        ["--psx", str(world.psx), "--chunk-label", fake_project.IDS[0], "--out", str(out), "--run"])
    assert code == 1
    report = json.loads((out / probe_own_extent.REPORT_JSON).read_text())
    assert [c["name"] for c in report["checks"]] == ["scan"]
    assert report["checks"][0]["ok"] is False
