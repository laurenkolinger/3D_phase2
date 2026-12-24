"""
Module: tests/test_sketchfab_key.py
Purpose: A run publishes to Sketchfab only when it is told on, and a run told
    on stops before anything starts when no usable key is saved: no key in the
    keyring, or a key equal to a value readable in the repository's own git
    history. Covers src/sketchfab_key.py and its call sites in run_phase2.py.
Inputs: a throwaway git repository with a made-up value in its history, a
    stand-in keyring reader holding made-up values, and tests/fake_project.py's
    driver-run world. No real key, keyring or Sketchfab request is involved.
Outputs: none outside pytest's tmp_path.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import types
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fake_project  # noqa: E402

sys.path.insert(0, str(fake_project.SRC))
import run_phase2  # noqa: E402
import sketchfab_key  # noqa: E402

# Made-up values that say so themselves; neither is or ever was a real key.
OLD_VALUE = "made-up-old-key-not-real-000111"
FRESH_VALUE = "made-up-fresh-key-not-real-222333"
ENTRY = "sketchfab_token"


def git(repo: Path, *args: str) -> str:
    """Run git in the throwaway repository with a test identity; returns stdout."""
    done = subprocess.run(["git", "-C", str(repo), "-c", "user.name=Test", "-c", "user.email=test@example.invalid",
                           "-c", "commit.gpgsign=false", *args], check=True, capture_output=True, text=True,
                          stdin=subprocess.DEVNULL)
    return done.stdout


@pytest.fixture
def history_repo(tmp_path) -> Path:
    """A repository whose parameter file held OLD_VALUE in one commit and lost the file in the next."""
    repo = tmp_path / "throwaway_repo"
    repo.mkdir()
    git(repo, "init", "-q")
    params = repo / "analysis_params.yaml"
    params.write_text(f'processing:\n  sketchfab:\n    token: "{OLD_VALUE}"  # Sketchfab API token\n', encoding="utf-8")
    git(repo, "add", "analysis_params.yaml")
    git(repo, "commit", "-q", "-m", "add the parameter file")
    git(repo, "rm", "-q", "analysis_params.yaml")
    git(repo, "commit", "-q", "-m", "remove the parameter file")
    return repo


def stand_in_keyring(monkeypatch, entries: dict, forbid: bool = False):
    """Put a stand-in keyring reader where run_phase2 imports the platform's; returns it (asked lists the names read)."""
    module = types.ModuleType("vicarius_keyring")

    class KeyringError(Exception):
        """The stand-in's own error, as the platform reader names its error."""

    def secret(name, path=None):
        if forbid:
            raise AssertionError("the keyring must not be read by a run that was not told to publish")
        module.asked.append(name)
        if not entries.get(name):
            raise KeyringError(f"no entry {name}")
        return entries[name]

    module.KeyringError, module.secret, module.asked = KeyringError, secret, []
    monkeypatch.setitem(sys.modules, "vicarius_keyring", module)
    return module


@pytest.fixture
def real(tmp_path, monkeypatch):
    """A driver-run world; any terminal prompt fails the test."""
    def no_prompt(*_args, **_kwargs):
        raise AssertionError("Voyager 2 must never prompt on the terminal")
    monkeypatch.setattr("builtins.input", no_prompt)
    return fake_project.make_world(tmp_path, monkeypatch, real=True)


# -- the sentences and the patch reader -------------------------------------------------------------

def test_the_sentence_for_an_unread_history_says_what_happened_and_what_to_do():
    assert sketchfab_key.UNREAD_SENTENCE == (
        "VOYAGER 2 could not read this repository's history to make sure the saved Sketchfab key is not "
        "public, so nothing was published. Run VOYAGER 2 from its folder in VICARIUS Drive, which holds the "
        "full history, then start again.")


def test_the_two_sentences_are_the_ones_a_person_is_shown():
    assert sketchfab_key.MISSING_SENTENCE == ("No Sketchfab key is saved. Open the Keyring window, import the "
                                              "key, then start again.")
    assert sketchfab_key.EXPOSED_SENTENCE == ("The saved Sketchfab key is readable in this repository's public "
                                              "history. Make a new key on Sketchfab, import it in the Keyring "
                                              "window, then start again.")
    assert sketchfab_key.KEYRING_ENTRY == ENTRY
    assert run_phase2.EXIT_SKETCHFAB_KEY not in (run_phase2.EXIT_OK, run_phase2.EXIT_FAILED, 2,
                                                 run_phase2.EXIT_REFUSED, run_phase2.PAUSE_EXIT_CODE)


def test_values_in_patch_reads_quoted_bare_and_commented_values():
    patch = "\n".join(["--- a/analysis_params.yaml", "+++ b/analysis_params.yaml",
                       '+      token: "quoted-value"  # Sketchfab API token',
                       "-      api_key: bare-value # old", "+    sketchfab_secret: 'single'",
                       "+    max_faces: 1000000", " token: context-line-unchanged", "+    sketchfab:"])
    assert sketchfab_key.values_in_patch(patch) == {"quoted-value", "bare-value", "single"}


@pytest.mark.parametrize("text", ["", "\x00\x01 not a patch", "+token:", "+: : :", "+token: \"unclosed", "é" * 5000])
def test_values_in_patch_survives_hostile_text(text):
    assert isinstance(sketchfab_key.values_in_patch(text), set)


# -- the history comparison --------------------------------------------------------------------------

def test_history_values_finds_a_value_a_later_commit_removed(history_repo):
    assert OLD_VALUE in sketchfab_key.history_values(history_repo)


def test_a_key_readable_in_the_history_is_not_usable(history_repo):
    with pytest.raises(sketchfab_key.KeyStop) as stop:
        sketchfab_key.usable(OLD_VALUE, history_repo)
    assert str(stop.value) == sketchfab_key.EXPOSED_SENTENCE


def test_a_key_the_history_never_held_is_usable(history_repo):
    assert sketchfab_key.usable(FRESH_VALUE, history_repo) == FRESH_VALUE


@pytest.mark.parametrize("blank", ["", "   ", None, 7])
def test_a_blank_key_is_a_missing_key(history_repo, blank):
    with pytest.raises(sketchfab_key.KeyStop) as stop:
        sketchfab_key.usable(blank, history_repo)
    assert str(stop.value) == sketchfab_key.MISSING_SENTENCE


def refused_unread(key, repo) -> None:
    """The key is refused with the sentence for a history that could not be read."""
    with pytest.raises(sketchfab_key.KeyStop) as stop:
        sketchfab_key.usable(key, repo)
    assert str(stop.value) == sketchfab_key.UNREAD_SENTENCE


def test_a_folder_with_no_git_history_refuses_the_key(tmp_path, capfd):
    """A frozen copy of the code, a missing folder: nothing proves the key is not public."""
    plain = tmp_path / "frozen_copy"
    plain.mkdir()
    for folder in (plain, tmp_path / "missing"):
        with pytest.raises(sketchfab_key.HistoryUnread):
            sketchfab_key.history_values(folder)
        refused_unread(OLD_VALUE, folder)
        refused_unread(FRESH_VALUE, folder)
    out, err = capfd.readouterr()
    assert out == "" and err == ""


def test_a_missing_git_program_refuses_the_key(history_repo, monkeypatch):
    monkeypatch.setattr(sketchfab_key.shutil, "which", lambda _name: None)
    refused_unread(OLD_VALUE, history_repo)
    refused_unread(FRESH_VALUE, history_repo)


def test_a_repository_with_no_commit_refuses_the_key(tmp_path):
    empty = tmp_path / "empty_repo"
    empty.mkdir()
    git(empty, "init", "-q")
    refused_unread(FRESH_VALUE, empty)


def test_a_shallow_copy_refuses_the_key(history_repo, tmp_path):
    """A clone cut to its newest commit no longer holds the commit that showed the key."""
    shallow = tmp_path / "shallow"
    subprocess.run(["git", "clone", "-q", "--depth", "1", history_repo.as_uri(), str(shallow)], check=True,
                   stdin=subprocess.DEVNULL, capture_output=True)
    assert git(shallow, "rev-parse", "--is-shallow-repository").strip() == "true"
    refused_unread(OLD_VALUE, shallow)
    refused_unread(FRESH_VALUE, shallow)


@pytest.mark.parametrize("failure", [subprocess.TimeoutExpired("git", 20), OSError("git cannot start")])
def test_git_running_past_its_limit_or_failing_to_start_refuses_the_key(history_repo, monkeypatch, failure):
    def fail(*_args, **_kwargs):
        raise failure
    monkeypatch.setattr(sketchfab_key.subprocess, "run", fail)
    refused_unread(FRESH_VALUE, history_repo)


def test_git_exiting_with_an_error_refuses_the_key(history_repo, monkeypatch):
    monkeypatch.setattr(sketchfab_key.subprocess, "run",
                        lambda command, **_kwargs: subprocess.CompletedProcess(command, 128, b"", b"fatal"))
    refused_unread(FRESH_VALUE, history_repo)


def test_a_readable_history_with_no_key_line_lets_a_key_through(tmp_path):
    """Refusing is for a history that cannot be read, never for one that was read and holds no key."""
    clean = tmp_path / "clean_repo"
    clean.mkdir()
    git(clean, "init", "-q")
    (clean / "settings.yaml").write_text("max_faces: 1000000\n", encoding="utf-8")
    git(clean, "add", "settings.yaml")
    git(clean, "-c", "user.name=test", "-c", "user.email=test@example.invalid", "commit", "-q", "-m", "settings")
    assert sketchfab_key.history_values(clean) == set()
    assert sketchfab_key.usable(FRESH_VALUE, clean) == FRESH_VALUE


def test_a_run_told_on_stops_before_the_lock_when_the_history_cannot_be_read(real, monkeypatch, tmp_path, capsys):
    """Exit 6 and the one sentence, with a fresh key saved: nothing proves it is not public."""
    frozen = tmp_path / "frozen_copy"
    frozen.mkdir()
    monkeypatch.setattr(sketchfab_key, "MODULE_ROOT", frozen)
    stand_in_keyring(monkeypatch, {ENTRY: FRESH_VALUE})

    code = fake_project.run_real(real, "--sketchfab", "on")

    out, err = capsys.readouterr()
    assert code == run_phase2.EXIT_SKETCHFAB_KEY == 6
    assert out.strip().splitlines()[-1] == sketchfab_key.UNREAD_SENTENCE == err.strip().splitlines()[-1]
    assert not list(real.source.parent.rglob(".processing.lock")) and not real.output.exists()
    assert not (real.run_dir / run_phase2.PLAN_NAME).exists()
    assert FRESH_VALUE not in out + err


def test_the_comparison_stores_nothing(history_repo):
    before = sorted(p.name for p in history_repo.iterdir())
    with pytest.raises(sketchfab_key.KeyStop):
        sketchfab_key.usable(OLD_VALUE, history_repo)
    assert sorted(p.name for p in history_repo.iterdir()) == before
    assert git(history_repo, "status", "--porcelain") == ""


# -- run_phase2: told on, no usable key --------------------------------------------------------------

def test_a_driver_run_told_on_with_no_key_stops_with_its_own_code_before_anything_starts(real, monkeypatch, capsys):
    keyring = stand_in_keyring(monkeypatch, {})
    assert fake_project.run_real(real, "--sketchfab", "on") == run_phase2.EXIT_SKETCHFAB_KEY == 6
    out, err = capsys.readouterr()
    assert err == sketchfab_key.MISSING_SENTENCE + "\n"
    assert out == sketchfab_key.MISSING_SENTENCE + "\n"
    assert keyring.asked == [ENTRY]
    assert not (real.run_dir / run_phase2.PLAN_NAME).exists()      # Metashape was never given a plan
    assert not (real.source / run_phase2.CONSOLE_DIR).exists()     # the run never started
    assert not real.output.exists()                                # nothing was built, so nothing to upload
    project = json.loads((real.run_dir / "project.json").read_text())
    assert project["stopped_reason"] == sketchfab_key.MISSING_SENTENCE
    assert project["access_log"][-1]["action"] == "stopped (Sketchfab key)"


def test_a_driver_run_told_on_with_a_key_readable_in_history_stops(real, monkeypatch, capsys, history_repo):
    stand_in_keyring(monkeypatch, {ENTRY: OLD_VALUE})
    monkeypatch.setattr(sketchfab_key, "MODULE_ROOT", history_repo)
    assert fake_project.run_real(real, "--sketchfab", "on") == 6
    out, err = capsys.readouterr()
    assert err == sketchfab_key.EXPOSED_SENTENCE + "\n"
    assert OLD_VALUE not in out + err
    assert not (real.run_dir / run_phase2.PLAN_NAME).exists()
    assert OLD_VALUE not in (real.run_dir / "project.json").read_text()


def test_a_fresh_key_passes_the_check_a_told_on_run_makes(monkeypatch, history_repo):
    keyring = stand_in_keyring(monkeypatch, {ENTRY: FRESH_VALUE})
    monkeypatch.setattr(sketchfab_key, "MODULE_ROOT", history_repo)
    assert run_phase2.usable_sketchfab_token(ENTRY) == FRESH_VALUE
    assert keyring.asked == [ENTRY]


def test_a_keyring_reader_that_cannot_be_loaded_reads_as_no_key(tmp_path, monkeypatch):
    """No reader, no key: the missing-key sentence, and the history is never consulted.

    The reader is made unloadable for real. VICARIUS_ROOT names a platform folder that does not
    exist, and every folder on the import path that holds a vicarius_keyring.py comes off it for
    this test: an earlier test that reads a keyring leaves the real platform folder there, and
    the real reader found through it once read this machine's keyring and compared the saved key
    with this repository's real history. The keyring variable and the history folder point into
    tmp_path too, so a reader that loaded anyway could reach neither.
    """
    monkeypatch.setenv("VICARIUS_ROOT", str(tmp_path / "no_platform_here"))
    monkeypatch.setenv("VICARIUS_KEYRING", str(tmp_path / "no_keyring_here.yaml"))
    monkeypatch.setattr(sketchfab_key, "MODULE_ROOT", tmp_path / "no_history_here")
    monkeypatch.setattr(sys, "path", [entry for entry in sys.path
                                      if not (Path(entry or ".") / "vicarius_keyring.py").exists()])
    monkeypatch.delitem(sys.modules, "vicarius_keyring", raising=False)
    with pytest.raises(sketchfab_key.KeyStop) as stop:
        run_phase2.usable_sketchfab_token(ENTRY)
    assert str(stop.value) == sketchfab_key.MISSING_SENTENCE
    assert "vicarius_keyring" not in sys.modules     # the sentence came from the failed load


def test_no_saved_key_is_said_before_the_history_is_read(monkeypatch):
    """The history guard judges a key that was read; with no key it never runs."""
    stand_in_keyring(monkeypatch, {})

    def must_not_read(*_args, **_kwargs):
        raise AssertionError("the history was read for a run with no saved key")
    monkeypatch.setattr(sketchfab_key, "history_values", must_not_read)
    with pytest.raises(sketchfab_key.KeyStop) as stop:
        run_phase2.usable_sketchfab_token(ENTRY)
    assert str(stop.value) == sketchfab_key.MISSING_SENTENCE


# -- run_phase2: sent nothing, publishes nothing ------------------------------------------------------

@pytest.mark.parametrize("extra", [(), ("--sketchfab", "off")])
def test_a_driver_run_not_told_on_never_reads_the_key_and_publishes_nothing(real, monkeypatch, extra):
    """Even when the parameter file says sketchfab.enabled true, as a version file could."""
    stand_in_keyring(monkeypatch, {ENTRY: FRESH_VALUE}, forbid=True)
    real.params_file.write_text(fake_project.PARAMS_YAML + "  sketchfab:\n    enabled: true\n")
    assert fake_project.run_real(real, *extra) == 0
    plan = json.loads((real.run_dir / run_phase2.PLAN_NAME).read_text())
    assert plan["params"]["sketchfab"]["enabled"] is False
    assert not (real.output / "sketchfab").exists()


def test_a_test_run_told_on_needs_no_key_because_it_never_uploads(tmp_path, monkeypatch):
    world = fake_project.make_world(tmp_path, monkeypatch)
    stand_in_keyring(monkeypatch, {})
    assert run_phase2.main(world.argv("--sketchfab", "on")) == 0
