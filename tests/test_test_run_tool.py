"""
Module: tests/test_test_run_tool.py
Purpose: tools/voyager2_test_run.py end to end against the fake Metashape:
    a copy made from a stand-in Edit bench folder (frames hard-linked and
    proven untouched, the original never written), an adopted copy, and the
    refusals (settings missing a limit, with nothing copied or minted; a
    Metashape holding the bench; a source outside the stage; a real Voyager
    2 turn reserving the transect or running step 2 on it), the copy
    whitelist, a lock left on the bench by an ended session, and the frame
    comparison that ignores a link count change alone.
Inputs: tests/fake_project.py worlds under pytest's tmp_path.
Outputs: none outside tmp_path.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fake_project  # noqa: E402

sys.path.insert(0, str(fake_project.CLONE / "tools"))
import voyager2_test_run as tool  # noqa: E402

SETTINGS = {"scale_error_max_mm": 4.94, "scale_error_max_percent": 0.66, "align_spread_max_mm": 8.65,
            "saved_at": "2026-09-26T21:54:25-04:00", "saved_by": "LO"}


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A fake world plus a stand-in Edit bench folder and a recorded settings file."""
    w = fake_project.make_world(tmp_path, monkeypatch)
    bench = tmp_path / "editbench" / "MRS_T1_3D"
    shutil.copytree(w.source, bench)
    shutil.rmtree(w.source.parent)
    (tmp_path / "settings.json").write_text(json.dumps(SETTINGS))
    for rid in fake_project.IDS:
        w.registry().upsert(rid, {"processing_location": str(bench)}, actor="test")
    w.bench = bench
    return w


def _snapshot(folder: Path) -> dict:
    """{relative path: (size, mtime_ns)} of every file under a folder."""
    return {str(p.relative_to(folder)): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in folder.rglob("*") if p.is_file()}


def _base(world):
    return ["--settings-file", str(world.tmp / "settings.json"), "--params-file", str(world.params_file)]


def test_copy_run_and_prove_the_bench_untouched(world):
    before = _snapshot(world.bench)
    assert tool.main(["--copy-from", str(world.bench), *_base(world)]) == 0
    assert _snapshot(world.bench) == before
    copies = list(world.stage.glob("test_*/MRS_T1_3D"))
    assert len(copies) == 1
    copy = copies[0]
    frame = next((copy / "frames").rglob("*.tiff"))
    original = world.bench / frame.relative_to(copy)
    assert os.stat(frame).st_ino == os.stat(original).st_ino  # hard link, no new bytes
    assert json.loads((copy.parent / "copy_record.json").read_text())["source"] == str(world.bench)
    manifest = json.loads((copy.parent / "MRS_T1_3doutput" / "vigil_manifest.json").read_text())
    assert manifest["run_kind"] == "test" and manifest["processing_folder"] == str(world.bench)
    assert manifest["run_id"].startswith("TCRMP_V2TEST_") and manifest["run_id"].endswith("_MRS1_23ann-24pbl")
    runs = list(fake_project.Path(world.root / "modules" / "3D_phase2" / "inprocess").glob("run_*_test"))
    assert any(r.name.endswith(manifest["run_id"] + "_test") for r in runs)


def test_the_tool_names_the_test_shelf_name_never_the_real_one(world, capsys):
    assert tool.main(["--copy-from", str(world.bench), *_base(world)]) == 0
    stamp = next(world.stage.glob("test_*/MRS_T1_3D")).parent.name[len("test_"):]
    out = capsys.readouterr().out
    assert f"MRS_T1_3doutput_test_{stamp}" in out
    assert tool.deposit_line(world.stage / f"test_{stamp}" / "MRS_T1_3D").endswith(
        f"MRS_T1_3doutput_test_{stamp} beside MRS_T1_3D on the Shelf.")


def test_adopt_moves_a_top_level_copy_into_a_test_folder(world):
    top = world.stage / "MRS_T1_3D"
    shutil.copytree(world.bench, top)
    assert tool.main(["--adopt", str(top), *_base(world)]) == 0
    assert not top.exists() and len(list(world.stage.glob("test_*/MRS_T1_3D"))) == 1


def _runs(world):
    """Run folders the tool minted (the world's own run folder excluded)."""
    return [r for r in (world.root / "modules" / "3D_phase2" / "inprocess").glob("run_*_test") if r != world.run_dir]


def test_settings_missing_a_limit_are_refused_before_anything_is_made(world, capsys):
    (world.tmp / "settings.json").write_text(json.dumps({k: v for k, v in SETTINGS.items() if k != "saved_at"}))
    assert tool.main(["--copy-from", str(world.bench), *_base(world)]) == 3
    assert "saved_at" in capsys.readouterr().err
    assert not list(world.stage.glob("test_*")) and not _runs(world)


def test_settings_missing_a_limit_leave_an_adopt_candidate_where_it_is(world):
    top = world.stage / "MRS_T1_3D"
    shutil.copytree(world.bench, top)
    (world.tmp / "settings.json").write_text("{}")
    assert tool.main(["--adopt", str(top), *_base(world)]) == 3
    assert top.is_dir() and not list(world.stage.glob("test_*")) and not _runs(world)


def test_a_metashape_holding_the_bench_is_refused(world, capsys):
    (world.bench / "MRS_T1_2023_2025.files" / "lock").write_text("gui")
    world.add_process(601, ["/opt/metashape/metashape", str(world.bench / "MRS_T1_2023_2025.psx")])
    assert tool.main(["--copy-from", str(world.bench), *_base(world)]) == 3
    assert "process 601" in capsys.readouterr().err
    assert not list(world.stage.glob("test_*"))


def test_a_lock_left_on_the_bench_does_not_stop_the_copy_and_stays_there(world):
    lock = world.bench / "MRS_T1_2023_2025.files" / "lock"
    lock.write_text("vicar-mainframe/bizon\n")
    assert tool.main(["--copy-from", str(world.bench), *_base(world)]) == 0
    assert lock.read_text() == "vicar-mainframe/bizon\n"  # the bench is never written
    copy = next(world.stage.glob("test_*/MRS_T1_3D"))
    assert not (copy / "MRS_T1_2023_2025.files" / "lock").exists()


def test_the_copy_takes_only_the_psx_bundle_frames_and_small_files(world):
    (world.bench / ".venv" / "lib").mkdir(parents=True)
    (world.bench / ".venv" / "lib" / "big.so").write_bytes(b"x" * 10)
    (world.bench / "scratch_notes.txt").write_text("not for the copy")
    (world.bench / "console").mkdir()
    assert tool.main(["--copy-from", str(world.bench), *_base(world)]) == 0
    copy = next(world.stage.glob("test_*/MRS_T1_3D"))
    top = {p.name for p in copy.iterdir()} - {"console", ".processing.lock"}
    assert top == {"MRS_T1_2023_2025.psx", "MRS_T1_2023_2025.files", "reports", "status.csv",
                   "analysis_params.yaml", "frames"}


def test_frame_changes_ignore_a_link_count_change_alone():
    before = ["11 2 5 100 /c/frames/a.tiff", "12 2 5 100 /c/frames/b.tiff"]
    after = ["11 3 5 100 /c/frames/a.tiff", "12 2 6 100 /c/frames/b.tiff"]
    changed, relinked = tool.frame_changes(before, after)
    assert changed == ["/c/frames/b.tiff"] and relinked == ["/c/frames/a.tiff"]
    assert tool.frame_changes(before, before[:1]) == (["/c/frames/b.tiff"], [])


def test_adopt_refuses_a_folder_outside_the_stage(world, capsys):
    assert tool.main(["--adopt", str(world.bench), *_base(world)]) == 3
    assert world.bench.exists()


def test_the_test_section_names_the_registry_library_section(world):
    """registry_client's test section is the registry library's own name for it (decision record 0011)."""
    import registry_client
    registry_client.configure(test_run=True)
    reg = registry_client._lib()
    assert registry_client.TEST_SECTION == reg.VOYAGER2_TEST_FACT_SECTION
    assert registry_client.SECTION == reg.VOYAGER2_FACT_SECTION


@pytest.mark.parametrize("hold", ["reserved", "running"])
def test_a_real_turn_holding_the_transect_refuses_the_test_run_before_anything_is_made(world, capsys, hold):
    rid = fake_project.IDS[0]
    if hold == "reserved":
        world.registry().set_facts(rid, "voyager2", {"reserved_by": "batch_v2_20261001-090000/turn004"},
                                   actor="voyager2:CC")
    else:
        world.registry().upsert(rid, {"step2_status": "running"}, actor="3D_phase2")
    assert tool.main(["--copy-from", str(world.bench), *_base(world)]) == 3
    err = capsys.readouterr().err
    assert ("batch_v2_20261001-090000/turn004" if hold == "reserved" else "step 2 running") in err, err
    assert "waits" in err and not list(world.stage.glob("test_*")) and not _runs(world)


def test_a_real_turn_holding_the_transect_leaves_an_adopt_candidate_where_it_is(world):
    top = world.stage / "MRS_T1_3D"
    shutil.copytree(world.bench, top)
    world.registry().set_facts(fake_project.IDS[1], "voyager2", {"reserved_by": "batch_v2_20261001-090000/turn004"},
                               actor="voyager2:CC")
    assert tool.main(["--adopt", str(top), *_base(world)]) == 3
    assert top.is_dir() and not list(world.stage.glob("test_*")) and not _runs(world)
