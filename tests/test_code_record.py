"""
Module: tests/test_code_record.py
Purpose: Every Voyager 2 run record names the code that made it. Covers
    src/code_record.py (the reading), run_state.merge_code (how the block
    joins what the launcher wrote into project.json) and the three records a
    run start writes: project.json, voyager2_plan.json and, at the tally,
    the voyager2_run block of voyager2_settings.yaml.
Inputs: a throwaway git repository, a stand-in for the desktop's
    code_state.py, and tests/fake_project.py's world.
Outputs: none outside pytest's tmp_path.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fake_project  # noqa: E402

sys.path.insert(0, str(fake_project.SRC))
import code_record  # noqa: E402
import run_phase2  # noqa: E402
import run_state  # noqa: E402

FULL_ID = "0123456789abcdef0123456789abcdef01234567"
OTHER_ID = "89abcdef0123456789abcdef0123456789abcdef"


def git(repo: Path, *args: str) -> str:
    """Run git in the throwaway repository with a test identity; returns trimmed stdout."""
    done = subprocess.run(["git", "-C", str(repo), "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                           "-c", "commit.gpgsign=false", *args], check=True, capture_output=True, text=True,
                          stdin=subprocess.DEVNULL)
    return done.stdout.strip()


@pytest.fixture
def repo(tmp_path) -> Path:
    """A one-commit repository holding a module.yaml at version 9.8.7 and a remote that carries a credential."""
    folder = tmp_path / "module_repo"
    folder.mkdir()
    git(folder, "init", "-q")
    (folder / "module.yaml").write_text('name: "x"\nversion: "9.8.7"  # the only place\n', encoding="utf-8")
    git(folder, "add", "module.yaml")
    git(folder, "commit", "-q", "-m", "first")
    git(folder, "remote", "add", "origin", "https://someone:made-up-not-real@example.invalid/owner/repo.git")
    return folder


# -- the reading ---------------------------------------------------------------------------------------

def test_block_names_repository_branch_full_commit_dirty_and_version(repo):
    block = code_record.block(repo, environ={})
    assert block["commit"] == git(repo, "rev-parse", "HEAD") and len(block["commit"]) == 40
    assert block["branch"] == git(repo, "symbolic-ref", "--short", "HEAD")
    assert block["repository"] == "https://example.invalid/owner/repo.git"   # the credential is dropped
    assert block["dirty"] is False and block["module_version"] == "9.8.7"
    assert "error" not in block and block["desktop_commit"] == ""
    assert block["read_at"].endswith("-04:00")


def test_an_unsaved_change_to_a_tracked_file_reads_as_dirty(repo):
    (repo / "module.yaml").write_text('name: "x"\nversion: "9.8.8"\n', encoding="utf-8")
    assert code_record.block(repo, environ={})["dirty"] is True


@pytest.mark.parametrize("make", ["plain", "missing"])
def test_a_folder_git_cannot_read_gives_an_error_and_never_raises(tmp_path, make, monkeypatch):
    folder = tmp_path / make
    if make == "plain":
        folder.mkdir()
    monkeypatch.setenv("GIT_CEILING_DIRECTORIES", str(tmp_path))
    block = code_record.block(folder, environ={})
    assert block["commit"] is None and block["dirty"] is None
    assert block["error"].startswith("the code state could not be read")


def test_a_missing_git_program_gives_an_error_and_never_raises(repo, monkeypatch):
    monkeypatch.setattr(code_record.shutil, "which", lambda _name: None)
    assert "git is not on PATH" in code_record.block(repo, environ={})["error"]


@pytest.mark.parametrize("value,kept", [(FULL_ID, True), (FULL_ID.upper(), True), ("  " + FULL_ID + "\n", True),
                                        ("6adc401", False), ("", False), ("$(rm -rf /)", False),
                                        ("g" * 40, False)])
def test_desktop_commit_is_recorded_only_when_the_desktop_passed_a_full_id(repo, value, kept):
    block = code_record.block(repo, environ={code_record.DESKTOP_COMMIT_ENV: value})
    assert block["desktop_commit"] == (FULL_ID if kept else "")


def test_the_desktop_reader_is_used_when_its_file_exists(repo, tmp_path):
    reader = tmp_path / "drive" / "vicarius_ui_os" / "code_state.py"
    reader.parent.mkdir(parents=True)
    reader.write_text("def code_state(folder):\n    return {'repository': 'from-the-desktop-reader', 'branch': 'main', "
                      f"'commit': '{OTHER_ID}', 'dirty': False, 'module_version': '1.2.3', 'error': None, "
                      "'describe': 'ignored'}\n", encoding="utf-8")
    block = code_record.block(repo, drive_root=tmp_path / "drive", environ={})
    assert block["repository"] == "from-the-desktop-reader" and block["commit"] == OTHER_ID
    assert "describe" not in block and "error" not in block


def test_a_broken_desktop_reader_falls_back_to_reading_git_directly(repo, tmp_path):
    reader = tmp_path / "drive" / "vicarius_ui_os" / "code_state.py"
    reader.parent.mkdir(parents=True)
    reader.write_text("raise RuntimeError('broken on import')\n", encoding="utf-8")
    block = code_record.block(repo, drive_root=tmp_path / "drive", environ={})
    assert block["commit"] == git(repo, "rev-parse", "HEAD") and "error" not in block


def test_sentence_names_the_code_and_any_reading_error():
    line = code_record.sentence({"repository": "r", "branch": "main", "commit": FULL_ID, "dirty": False,
                                 "module_version": "1.1.0"})
    assert line == f"code: r main {FULL_ID}, unsaved changes False, module version 1.1.0"
    assert code_record.sentence({"error": "git is broken"}).endswith("; not fully read: git is broken")


# -- joining the launcher's block ------------------------------------------------------------------------

def own_reading(commit: str = FULL_ID, branch: str = "main", dirty: bool = False) -> dict:
    """A reading as code_record.block returns it."""
    return {"repository": "r", "branch": branch, "commit": commit, "dirty": dirty, "module_version": "1.1.0",
            "read_at": "2026-12-24T16:20:05-04:00"}


def launcher_block(commit: str = FULL_ID, branch: str = "main", dirty: bool = False) -> dict:
    """The flat block the desktop's launcher writes: six keys and its own siblings."""
    return {"repository": "r", "branch": branch, "commit": commit, "dirty": dirty, "module_version": "1.1.0",
            "desktop_commit": OTHER_ID, "desktop_dirty": False, "desktop_read_at": "2026-12-24T16:20:00-04:00",
            "error": None, "on_main_line": True, "read_at": "2026-12-24T16:20:01-04:00",
            "commit_short": commit[:7], "describe": "v1.1.0", "dirty_counts": {"modified": 0}, "folder": "/x"}


def test_merge_into_an_absent_block_writes_the_modules_own_reading():
    assert run_state.merge_code(None, own_reading()) == own_reading()


def test_merge_never_removes_or_overwrites_a_key_the_launcher_wrote():
    before = launcher_block()
    merged = run_state.merge_code(dict(before), own_reading())
    assert {key: merged[key] for key in before} == before       # every key and value the launcher wrote
    assert merged["desktop_commit"] == OTHER_ID and merged["read_at"] == before["read_at"]
    assert set(merged) == set(before)                            # the same code: nothing to add


def test_merge_adds_only_the_keys_that_are_missing():
    before = {"commit": FULL_ID, "desktop_commit": OTHER_ID}
    merged = run_state.merge_code(dict(before), own_reading())
    assert merged["commit"] == FULL_ID and merged["desktop_commit"] == OTHER_ID
    assert merged["repository"] == "r" and merged["module_version"] == "1.1.0" and merged["dirty"] is False


@pytest.mark.parametrize("changed", [{"commit": OTHER_ID}, {"branch": "work/x"}, {"dirty": True},
                                     {"commit": OTHER_ID, "branch": "work/x", "dirty": True}])
def test_a_differing_reading_keeps_the_launchers_values_and_is_recorded_beside_them_with_both_times(changed):
    """The folder moved between the launcher's reading and the module's own."""
    before = launcher_block()
    merged = run_state.merge_code(dict(before), own_reading(**changed))
    assert {key: merged[key] for key in before} == before
    (reading,) = merged[run_state.CODE_MODULE_READINGS_KEY]
    assert reading["differs_in"] == sorted(changed)
    assert {key: reading[key] for key in changed} == changed
    assert reading["launcher_read_at"] == before["read_at"]
    assert reading["module_read_at"] == "2026-12-24T16:20:05-04:00"


def test_a_second_differing_start_is_added_and_the_first_is_kept():
    once = run_state.merge_code(launcher_block(), own_reading(commit=OTHER_ID))
    twice = run_state.merge_code(once, own_reading(branch="work/y"))
    readings = twice[run_state.CODE_MODULE_READINGS_KEY]
    assert [reading["differs_in"] for reading in readings] == [["commit"], ["branch"]]
    assert twice["commit"] == FULL_ID and twice["branch"] == "main"


def test_merge_keeps_the_old_nested_blocks_and_compares_with_them():
    old = {"module": {"commit": OTHER_ID, "branch": "main", "dirty": False, "read_at": "2026-12-19T09:00:00-04:00"},
           "platform": {"commit": FULL_ID}}
    merged = run_state.merge_code(json.loads(json.dumps(old)), own_reading())
    assert merged["module"] == old["module"] and merged["platform"] == old["platform"]
    assert merged["desktop_commit"] == FULL_ID                   # taken from the old platform block
    assert merged["commit"] == FULL_ID                           # the flat keys were missing, so they are added
    (reading,) = merged[run_state.CODE_MODULE_READINGS_KEY]
    assert reading["differs_in"] == ["commit"] and reading["launcher_read_at"] == "2026-12-19T09:00:00-04:00"


@pytest.mark.parametrize("existing", ["a string", 7, ["a", "list"], True, 0.5])
def test_a_code_value_that_is_not_a_block_is_kept_and_never_crashes_a_start(existing):
    merged = run_state.merge_code(existing, own_reading())
    assert merged[run_state.CODE_FOREIGN_VALUE_KEY] == existing
    assert merged["commit"] == FULL_ID


@pytest.mark.parametrize("reading", [None, "not a reading", {}, {"error": "git is broken"}])
def test_a_reading_that_is_empty_or_broken_changes_nothing_the_launcher_wrote(reading):
    before = launcher_block()
    merged = run_state.merge_code(dict(before), reading)
    assert {key: merged[key] for key in before} == before


def test_a_run_start_keeps_every_key_the_launcher_wrote_into_project_json(tmp_path, monkeypatch):
    """The whole path: the launcher's flat block is in the run folder's record before the module starts."""
    world = fake_project.make_world(tmp_path, monkeypatch)
    record = world.run_dir / "project.json"
    stub = json.loads(record.read_text(encoding="utf-8")) if record.is_file() else {}
    stub["code"] = launcher_block(commit=OTHER_ID, branch="some/other-branch")
    record.write_text(json.dumps(stub), encoding="utf-8")

    assert fake_project.run_cli(world) == run_phase2.EXIT_OK

    code = json.loads(record.read_text(encoding="utf-8"))["code"]
    assert {key: code[key] for key in stub["code"]} == stub["code"]
    (reading,) = code[run_state.CODE_MODULE_READINGS_KEY]
    assert "commit" in reading["differs_in"] and len(reading["commit"]) == 40
    plan = json.loads((world.run_dir / run_phase2.PLAN_NAME).read_text(encoding="utf-8"))
    assert plan["code"]["commit"] == reading["commit"]           # the plan names the code that is running
    assert plan["code"]["desktop_commit"] == OTHER_ID


# -- the records a run start writes ---------------------------------------------------------------------

def test_a_run_start_writes_the_code_block_into_every_run_record(tmp_path, monkeypatch, capsys):
    world = fake_project.make_world(tmp_path, monkeypatch)
    monkeypatch.setenv(code_record.DESKTOP_COMMIT_ENV, OTHER_ID)
    assert run_phase2.main(world.argv()) == 0
    project = json.loads((world.run_dir / "project.json").read_text())
    code = project["code"]
    assert set(code_record.KEYS) <= set(code)
    assert len(code["commit"]) == 40 and isinstance(code["dirty"], bool)
    assert code["module_version"] == code_record.module_version(fake_project.CLONE)
    assert code["desktop_commit"] == OTHER_ID
    plan = json.loads((world.run_dir / run_phase2.PLAN_NAME).read_text())
    assert plan["code"] == code
    settings = yaml.safe_load((world.output / "voyager2_settings.yaml").read_text())
    assert settings["voyager2_run"]["code"] == code
    assert f"VOYAGER 2 code: {code['repository']} {code['branch']} {code['commit']}" in capsys.readouterr().out


def test_a_failure_to_read_git_never_stops_a_run(tmp_path, monkeypatch):
    world = fake_project.make_world(tmp_path, monkeypatch)

    def broken(_folder):
        raise OSError("git is broken")
    monkeypatch.setattr(code_record, "own_reading", broken)
    assert run_phase2.main(world.argv()) == 0
    code = json.loads((world.run_dir / "project.json").read_text())["code"]
    assert code["commit"] is None and "git is broken" in code["error"]


def test_an_empty_desktop_commit_in_the_block_is_filled_by_this_starts_reading():
    before = launcher_block()
    before["desktop_commit"] = ""
    reading = dict(own_reading(), desktop_commit=OTHER_ID)
    assert run_state.merge_code(dict(before), reading)["desktop_commit"] == OTHER_ID
    assert run_state.merge_code(dict(before), dict(own_reading(), desktop_commit=""))["desktop_commit"] == ""
