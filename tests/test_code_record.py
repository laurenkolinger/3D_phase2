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
    assert "error" not in block and "desktop_commit" not in block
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
    assert (block.get("desktop_commit") == FULL_ID) is kept
    assert ("desktop_commit" in block) is kept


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

def test_merge_keeps_the_launchers_blocks_and_takes_the_desktop_commit_from_them():
    launcher = {"module": {"commit": FULL_ID}, "platform": {"commit": OTHER_ID}}
    merged = run_state.merge_code(launcher, {"commit": FULL_ID, "dirty": False})
    assert merged["module"] == {"commit": FULL_ID} and merged["platform"] == {"commit": OTHER_ID}
    assert merged["desktop_commit"] == OTHER_ID and merged["commit"] == FULL_ID
    assert run_state.flat_code(merged) == {"commit": FULL_ID, "dirty": False, "desktop_commit": OTHER_ID}


def test_merge_keeps_an_earlier_start_on_other_code():
    first = run_state.merge_code(None, {"commit": FULL_ID, "branch": "main"})
    again = run_state.merge_code(first, {"commit": FULL_ID, "branch": "main"})
    assert "earlier" not in again
    second = run_state.merge_code(again, {"commit": OTHER_ID, "branch": "main"})
    assert second["commit"] == OTHER_ID and second["earlier"] == [{"commit": FULL_ID, "branch": "main"}]


@pytest.mark.parametrize("existing", ["a string", 7, ["list"], None])
def test_merge_replaces_a_code_value_that_is_not_a_block(existing):
    assert run_state.merge_code(existing, {"commit": FULL_ID}) == {"commit": FULL_ID}
    assert run_state.flat_code(existing) == {}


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
