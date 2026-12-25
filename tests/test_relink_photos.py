"""
Module: tests/test_relink_photos.py
Purpose: The relink tool (tools/relink_photos.py) points a project's photo
    paths at its frames folder through the shared helper
    psx_seasons.relink_chunk: a dry run by default that writes nothing,
    --apply only on a project under the local analysis place, the untouched
    files kept as <name>.pre-relink.psx and <name>.pre-relink.files/ before
    anything is written, a second --apply refused while they exist, a frame
    matched only by the same file name, and nothing written when one frame is
    missing or anything else refuses.
Inputs: tiny made-up projects (test_project_open_check.write_project) and
    made-up places settings (fake_places) under pytest's tmp_path.
Outputs: none outside tmp_path.
"""
from __future__ import annotations

import os
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

TESTS = Path(__file__).resolve().parent
TOOLS = TESTS.parent / "tools"
sys.path.insert(0, str(TESTS))
sys.path.insert(0, str(TOOLS))
import fake_places  # noqa: E402
import project_open_check as poc  # noqa: E402
import relink_photos as rp  # noqa: E402
from test_project_open_check import (NAME, OWN_A, OWN_B, REFERENCE, ZIP_DAMAGES, bomb_zip,  # noqa: E402
                                     damage_zip, frame_names, make_frames,
                                     run_check, snapshot, stored_paths, write_project)

PROJECT_REL = ("projects", "TCRMP", "20261225-1200_MRS_T1_2023ann+2024_pbl_LO_metashape", "MRS_T1_3D")
OLD_PLACE = "../../../../../old_place"     # from <name>.files/<key>/0/, two folders above the project folder


@pytest.fixture
def analysis(tmp_path, monkeypatch):
    """The local analysis place of made-up places settings, made empty under tmp_path."""
    fake_places.write_places(tmp_path / "places", monkeypatch)
    root = tmp_path / "places" / "tear" / "3d" / "analysis"
    root.mkdir(parents=True)
    return root


def moved_project(folder: Path, labels=(OWN_A, OWN_B), names_of=None, extra=()) -> Path:
    """A project whose photo paths still name an old place, its frames beside it under the same names."""
    specs = []
    for label in labels:
        names = (names_of or {}).get(label) or frame_names(label)
        make_frames(folder, label, names)
        specs.append({"label": label, "photos": [f"{OLD_PLACE}/{label}/{name}" for name in names]})
    return write_project(folder, specs + list(extra))


def frame_zip(psx: Path, key: int) -> Path:
    """<name>.files/<key>/0/frame.zip of a project."""
    return psx.parent / (psx.stem + ".files") / str(key) / "0" / "frame.zip"


def relink(capsys, psx: Path, frames: Path, apply: bool = False) -> tuple:
    """(exit code, stdout, stderr) of the tool run through its own main()."""
    code = rp.main(["--psx", str(psx), "--frames", str(frames)] + (["--apply"] if apply else []))
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def kept_paths(psx: Path) -> tuple:
    """The two kept names beside a project: <name>.pre-relink.psx and <name>.pre-relink.files."""
    return (psx.with_name(psx.stem + ".pre-relink.psx"), psx.with_name(psx.stem + ".pre-relink.files"))


# -- the plan's tests ---------------------------------------------------------------------------

@pytest.mark.parametrize("where", ["another folder", "a link from the analysis place to another folder"])
def test_relink_refused_outside_analysis(tmp_path, analysis, capsys, where):
    real = tmp_path / "elsewhere" / "MRS_T1_3D"
    psx = moved_project(real)
    if where != "another folder":
        link = analysis / "projects" / "linked"
        link.parent.mkdir(parents=True)
        link.symlink_to(real.parent)
        psx = link / "MRS_T1_3D" / psx.name
    before = snapshot(tmp_path / "elsewhere")
    code, out, err = relink(capsys, psx, psx.parent / "frames", apply=True)
    assert code == rp.EXIT_REFUSED and "analysis" in err and str(analysis) in err
    assert snapshot(tmp_path / "elsewhere") == before
    assert not any(p.exists() for p in kept_paths(psx))


def test_relink_only_same_file_name(analysis, capsys):
    folder = analysis.joinpath(*PROJECT_REL)
    names = frame_names(OWN_A)
    psx = moved_project(folder, labels=(OWN_A,))
    renamed = folder / "frames" / OWN_A / names[1]
    renamed.rename(renamed.with_suffix(".tif"))     # the same picture under another name is not matched
    before = snapshot(folder)
    code, _out, err = relink(capsys, psx, folder / "frames", apply=True)
    assert code == rp.EXIT_REFUSED and names[1] in err and "same file name" in err
    assert snapshot(folder) == before


def test_relink_dry_run_changes_nothing(analysis, capsys):
    folder = analysis.joinpath(*PROJECT_REL)
    psx = moved_project(folder)
    before = snapshot(folder)
    code, out, _err = relink(capsys, psx, folder / "frames")
    assert code == rp.EXIT_OK
    assert "Dry run" in out and f"chunk {OWN_A}: 3 cameras, 3 to relink" in out
    assert f"{OLD_PLACE}/{OWN_A}/{frame_names(OWN_A)[0]} -> ../../../frames/{OWN_A}/{frame_names(OWN_A)[0]}" in out
    assert snapshot(folder) == before


def test_relink_dry_run_allowed_outside_analysis(tmp_path, analysis, capsys):
    folder = tmp_path / "elsewhere" / "MRS_T1_3D"
    psx = moved_project(folder)
    before = snapshot(folder)
    code, out, _err = relink(capsys, psx, folder / "frames")
    assert code == rp.EXIT_OK and "Dry run" in out
    assert snapshot(folder) == before


# -- apply ---------------------------------------------------------------------------------------

def test_apply_makes_the_project_open(analysis, capsys):
    folder = analysis.joinpath(*PROJECT_REL)
    psx = moved_project(folder)
    assert run_check(capsys, psx)[0] == poc.EXIT_NOT_FOUND
    originals = {key: frame_zip(psx, key).read_bytes() for key in (0, 1)}
    psx_bytes = psx.read_bytes()
    untouched = {rel: data for rel, data in snapshot(folder).items() if not rel.endswith("frame.zip")}
    code, out, _err = relink(capsys, psx, folder / "frames", apply=True)
    assert code == rp.EXIT_OK and "Rewrote 6 photo paths in 2 frame files" in out
    kept_psx, kept_files = kept_paths(psx)
    assert kept_psx.read_bytes() == psx_bytes
    for key in (0, 1):
        assert (kept_files / str(key) / "0" / "frame.zip").read_bytes() == originals[key]
    after = snapshot(folder)
    assert {rel: after[rel] for rel in untouched} == untouched
    code, report = run_check(capsys, psx)
    assert code == poc.EXIT_OPENS and report["totals"]["found"] == 6
    project = poc.read_project(psx)
    assert [c.stored for c in project.chunks[0].cameras] == stored_paths(OWN_A, frame_names(OWN_A))
    with zipfile.ZipFile(frame_zip(psx, 0)) as archive:
        assert archive.read("thumbs.bin") == b"t" * 64


def test_second_apply_refused_while_kept_file_exists(analysis, capsys):
    folder = analysis.joinpath(*PROJECT_REL)
    psx = moved_project(folder)
    assert relink(capsys, psx, folder / "frames", apply=True)[0] == rp.EXIT_OK
    before = snapshot(folder)
    code, _out, err = relink(capsys, psx, folder / "frames", apply=True)
    assert code == rp.EXIT_REFUSED and "pre-relink" in err
    assert snapshot(folder) == before


def test_missing_one_frame_refused_nothing_written(analysis, capsys):
    folder = analysis.joinpath(*PROJECT_REL)
    psx = moved_project(folder)
    (folder / "frames" / OWN_B / frame_names(OWN_B)[2]).unlink()
    before = snapshot(folder)
    code, _out, err = relink(capsys, psx, folder / "frames", apply=True)
    assert code == rp.EXIT_REFUSED and frame_names(OWN_B)[2] in err and "nothing is written" in err
    assert snapshot(folder) == before
    assert not any(p.exists() for p in kept_paths(psx))


def test_reference_chunk_left_alone(analysis, capsys):
    folder = analysis.joinpath(*PROJECT_REL)
    reference = {"label": REFERENCE, "photos": ["/finished/store/frames/a.tiff"], "model": False,
                 "meta": {"vicarius_role": "reference", "vicarius_reference_of": "copy-7"}}
    psx = moved_project(folder, labels=(OWN_A,), extra=[reference])
    reference_zip = frame_zip(psx, 1).read_bytes()
    code, out, _err = relink(capsys, psx, folder / "frames", apply=True)
    assert code == rp.EXIT_OK and f"chunk {REFERENCE}: a reference chunk, left as it is" in out
    assert frame_zip(psx, 1).read_bytes() == reference_zip
    assert run_check(capsys, psx)[0] == poc.EXIT_OPENS


def test_already_linked_writes_nothing(analysis, capsys):
    folder = analysis.joinpath(*PROJECT_REL)
    names = frame_names(OWN_A)
    make_frames(folder, OWN_A, names)
    psx = write_project(folder, [{"label": OWN_A, "photos": stored_paths(OWN_A, names)}])
    before = snapshot(folder)
    code, out, _err = relink(capsys, psx, folder / "frames", apply=True)
    assert code == rp.EXIT_OK and "nothing to change" in out
    assert snapshot(folder) == before and not any(p.exists() for p in kept_paths(psx))


def test_uses_the_shared_relink_chunk(analysis, capsys, monkeypatch):
    folder = analysis.joinpath(*PROJECT_REL)
    psx = moved_project(folder)
    calls, real = [], rp.psx_seasons.relink_chunk

    def spy(chunk, project_dir, short_id):
        calls.append((short_id, project_dir))
        return real(chunk, project_dir, short_id)

    monkeypatch.setattr(rp.psx_seasons, "relink_chunk", spy)
    assert relink(capsys, psx, folder / "frames")[0] == rp.EXIT_OK
    assert calls == [(OWN_A, str(folder)), (OWN_B, str(folder))]


# -- adversarial ---------------------------------------------------------------------------------

def test_lock_refuses_apply(analysis, capsys):
    folder = analysis.joinpath(*PROJECT_REL)
    psx = moved_project(folder)
    (folder / (NAME + ".files") / "lock").write_text("held", encoding="utf-8")
    before = snapshot(folder)
    code, _out, err = relink(capsys, psx, folder / "frames", apply=True)
    assert code == rp.EXIT_REFUSED and "lock" in err
    assert snapshot(folder) == before


@pytest.mark.parametrize("which", ["a season folder", "a frames folder outside the project", "no such folder",
                                   "inside the bundle"])
def test_frames_must_be_the_frames_folder_of_the_project(tmp_path, analysis, capsys, which):
    folder = analysis.joinpath(*PROJECT_REL)
    psx = moved_project(folder)
    outside = tmp_path / "other" / "frames"
    outside.mkdir(parents=True)
    frames = {"a season folder": folder / "frames" / OWN_A, "a frames folder outside the project": outside,
              "no such folder": folder / "gone" / "frames",
              "inside the bundle": folder / (NAME + ".files") / "frames"}[which]
    before = snapshot(folder)
    code, _out, err = relink(capsys, psx, frames, apply=True)
    assert code == rp.EXIT_REFUSED and str(frames) in err
    assert snapshot(folder) == before


def test_chunk_label_not_a_short_id_refused(analysis, capsys):
    folder = analysis.joinpath(*PROJECT_REL)
    make_frames(folder, "Chunk 1", ["a.tiff"])
    psx = write_project(folder, [{"label": "Chunk 1", "photos": [f"{OLD_PLACE}/a.tiff"]}])
    before = snapshot(folder)
    code, _out, err = relink(capsys, psx, folder / "frames", apply=True)
    assert code == rp.EXIT_REFUSED and "short id" in err
    assert snapshot(folder) == before


def test_spaces_and_non_ascii_names_relinked(analysis, capsys):
    folder = analysis / "projects" / "Bahía de los Corales" / "MRS_T1_3D"
    names = ["frame one ñandú.tiff", "Ålesund & co 002.tiff", "コーラル 003.tiff"]
    psx = moved_project(folder, labels=(OWN_A,), names_of={OWN_A: names})
    assert relink(capsys, psx, folder / "frames", apply=True)[0] == rp.EXIT_OK
    code, report = run_check(capsys, psx)
    assert code == poc.EXIT_OPENS and report["totals"]["found"] == 3


def test_unreadable_project_refused(analysis, capsys):
    folder = analysis.joinpath(*PROJECT_REL)
    psx = moved_project(folder)
    damaged = frame_zip(psx, 1)
    damaged.write_bytes(damaged.read_bytes()[:40])
    before = snapshot(folder)
    code, _out, err = relink(capsys, psx, folder / "frames", apply=True)
    assert code == rp.EXIT_REFUSED and str(damaged) in err
    assert snapshot(folder) == before


def test_failed_write_removes_its_own_files(analysis, capsys, monkeypatch):
    folder = analysis.joinpath(*PROJECT_REL)
    psx = moved_project(folder)
    before = snapshot(folder)
    real, made = rp.write_temp, []

    def fail_second(change):
        if made:
            raise OSError(28, "No space left on device")
        made.append(real(change))
        return made[-1]

    monkeypatch.setattr(rp, "write_temp", fail_second)
    code, _out, err = relink(capsys, psx, folder / "frames", apply=True)
    assert code == rp.EXIT_REFUSED and "No space left" in err and "unchanged" in err
    assert snapshot(folder) == before
    assert not any(p.exists() for p in kept_paths(psx)) and not made[0].exists()


def test_a_stop_during_the_writes_removes_its_own_files(analysis, monkeypatch):
    folder = analysis.joinpath(*PROJECT_REL)
    psx = moved_project(folder)
    before = snapshot(folder)
    real, made = rp.write_temp, []

    def stopped_at_second(change):
        if made:
            raise KeyboardInterrupt
        made.append(real(change))
        return made[-1]

    monkeypatch.setattr(rp, "write_temp", stopped_at_second)
    with pytest.raises(KeyboardInterrupt):
        rp.apply_relink(rp.plan_relink(psx, folder / "frames"))
    assert snapshot(folder) == before and not made[0].exists()


@pytest.mark.parametrize("taken", ["kept folder", "kept psx"])
def test_a_relink_racing_another_never_removes_the_others_files(analysis, capsys, monkeypatch, taken):
    folder = analysis.joinpath(*PROJECT_REL)
    psx = moved_project(folder)
    kept_psx, kept_files = kept_paths(psx)
    real_check = rp.check_apply_place
    before = snapshot(folder)

    def another_relink_keeps_first(psx_path, root):
        real_check(psx_path, root)
        if taken == "kept folder":
            kept_files.mkdir()
            (kept_files / "theirs.txt").write_text("the other relink's", encoding="utf-8")
        else:
            kept_psx.write_text("the other relink's", encoding="utf-8")

    monkeypatch.setattr(rp, "check_apply_place", another_relink_keeps_first)
    code, _out, err = relink(capsys, psx, folder / "frames", apply=True)
    assert code == rp.EXIT_REFUSED and "not made by this relink" in err and "unchanged" in err
    theirs = kept_files / "theirs.txt" if taken == "kept folder" else kept_psx
    assert theirs.read_text(encoding="utf-8") == "the other relink's"
    after = snapshot(folder)
    assert {k: v for k, v in after.items() if ".pre-relink" not in k} == before
    assert (kept_files.exists(), kept_psx.exists()) == ((True, False) if taken == "kept folder" else (False, True))


DEAD_PID = 4_000_000     # above any process number in use here (the kernel's limit is 4,194,304)


def test_a_leftover_of_a_stopped_relink_is_reported_then_removed(analysis, capsys):
    folder = analysis.joinpath(*PROJECT_REL)
    psx = moved_project(folder)
    leftover = frame_zip(psx, 1).with_name(f"frame.zip{rp.TEMP_MARK}{DEAD_PID}")
    leftover.write_bytes(b"left by a stopped run")
    code, out, _err = relink(capsys, psx, folder / "frames")
    assert code == rp.EXIT_OK and f"Leftover of a stopped relink: {leftover}" in out and leftover.exists()
    code, out, _err = relink(capsys, psx, folder / "frames", apply=True)
    assert code == rp.EXIT_OK and f"Removed the leftover of a stopped relink: {leftover}" in out
    assert not leftover.exists() and run_check(capsys, psx)[0] == poc.EXIT_OPENS


def test_a_temporary_file_of_a_running_relink_refuses_and_stays(analysis, capsys):
    folder = analysis.joinpath(*PROJECT_REL)
    psx = moved_project(folder)
    theirs = frame_zip(psx, 0).with_name(f"frame.zip{rp.TEMP_MARK}1")    # process 1 is always running
    theirs.write_bytes(b"being written by another relink")
    before = snapshot(folder)
    code, _out, err = relink(capsys, psx, folder / "frames", apply=True)
    assert code == rp.EXIT_REFUSED and "process 1" in err and str(theirs) in err
    assert snapshot(folder) == before


def test_a_replace_failing_part_way_names_both_sides_and_leaves_no_temporary_file(analysis, capsys, monkeypatch):
    folder = analysis.joinpath(*PROJECT_REL)
    psx = moved_project(folder)
    real_replace, calls = os.replace, []

    def fail_second(src, dst):
        calls.append(dst)
        if len(calls) == 2:
            raise OSError(28, "No space left on device")
        real_replace(src, dst)

    monkeypatch.setattr(rp.os, "replace", fail_second)
    code, _out, err = relink(capsys, psx, folder / "frames", apply=True)
    monkeypatch.setattr(rp.os, "replace", real_replace)
    assert code == rp.EXIT_REFUSED
    assert f"rewritten: {frame_zip(psx, 0)}" in err and f"not rewritten: {frame_zip(psx, 1)}" in err
    assert "pre-relink.files" in err and "copy" in err
    leftovers = [p for p in (folder / (NAME + ".files")).rglob(f"*{rp.TEMP_MARK}*")]
    assert leftovers == []


def test_the_readme_undo_steps_give_back_every_byte(analysis, capsys):
    folder = analysis.joinpath(*PROJECT_REL)
    psx = moved_project(folder)
    before = snapshot(folder)
    assert relink(capsys, psx, folder / "frames", apply=True)[0] == rp.EXIT_OK
    kept_psx, kept_files = kept_paths(psx)
    for kept in (p for p in kept_files.rglob("*") if p.is_file()):
        (psx.parent / (psx.stem + ".files") / kept.relative_to(kept_files)).write_bytes(kept.read_bytes())
    psx.write_bytes(kept_psx.read_bytes())
    after = snapshot(folder)
    assert {k: v[0] for k, v in after.items() if ".pre-relink" not in k} == {k: v[0] for k, v in before.items()}
    assert run_check(capsys, psx)[0] == poc.EXIT_NOT_FOUND


@pytest.mark.parametrize("linked", ["the bundle, to a folder outside", "a chunk folder, to a folder inside"])
def test_apply_refused_when_a_folder_it_writes_through_is_a_link(tmp_path, analysis, capsys, linked):
    folder = analysis.joinpath(*PROJECT_REL)
    psx = moved_project(folder)
    bundle = folder / (NAME + ".files")
    if linked.startswith("the bundle"):
        real = tmp_path / "outside_bundle"
        target = bundle
    else:
        real = analysis / "chunk_one_elsewhere"
        target = bundle / "1"
    target.rename(real)
    target.symlink_to(real)
    watched = real.parent
    before = snapshot(watched)
    code, _out, err = relink(capsys, psx, folder / "frames", apply=True)
    assert code == rp.EXIT_REFUSED and "link" in err and str(target) in err
    assert snapshot(watched) == before


@pytest.mark.parametrize("damage", ZIP_DAMAGES + ["a zip bomb member"])
def test_the_dry_run_refuses_a_damaged_frame_zip_by_name(analysis, capsys, monkeypatch, damage):
    folder = analysis.joinpath(*PROJECT_REL)
    psx = moved_project(folder)
    damaged = frame_zip(psx, 1)
    if damage == "a zip bomb member":
        bomb_zip(damaged)
        monkeypatch.setattr(poc, "MAX_DOC_BYTES", 100_000)
    else:
        damage_zip(damaged, damage)
    before = snapshot(folder)
    code, out, err = relink(capsys, psx, folder / "frames")
    assert code == rp.EXIT_REFUSED and err.startswith("Refused: ") and str(damaged) in err and out == ""
    assert snapshot(folder) == before


def test_apply_relink_called_from_code_checks_the_place_itself(tmp_path, analysis):
    folder = tmp_path / "elsewhere" / "MRS_T1_3D"
    psx = moved_project(folder)
    before = snapshot(folder)
    plan = rp.plan_relink(psx, folder / "frames")
    with pytest.raises(rp.RelinkError, match="local analysis place"):
        rp.apply_relink(plan)
    assert snapshot(folder) == before


def test_command_line_dry_run_then_apply(analysis, capsys):
    folder = analysis.joinpath(*PROJECT_REL)
    psx = moved_project(folder)
    command = [sys.executable, "-B", str(TOOLS / "relink_photos.py"), "--psx", str(psx), "--frames",
               str(folder / "frames")]
    env = dict(os.environ)
    dry = subprocess.run(command, capture_output=True, text=True, timeout=60, check=False, env=env)
    assert dry.returncode == rp.EXIT_OK and "Dry run" in dry.stdout, dry.stderr
    applied = subprocess.run(command + ["--apply"], capture_output=True, text=True, timeout=60, check=False, env=env)
    assert applied.returncode == rp.EXIT_OK, applied.stderr
    assert run_check(capsys, psx)[0] == poc.EXIT_OPENS
