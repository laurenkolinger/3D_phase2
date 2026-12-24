"""
Module: tests/test_sketchfab_token_env.py
Purpose: run_phase2.py's own half of Lauren's token rule: the Sketchfab
    API token is read from the keyring only when sketchfab.enabled is
    true, and reaches the Metashape child solely through its environment
    (never a command line, a log line, or the plan JSON). Covers
    Run._sketchfab_env and its use inside Run.run_child. The pipeline that
    actually reads the environment variable inside Metashape is tested in
    tests/test_sketchfab_copy_pipeline.py and
    tests/test_sketchfab_publish_tool.py.
Inputs: a minimal stand-in for run_phase2.Run (these two methods need
    only self.params and self.say; building a full Run needs a real
    processing folder, which is unrelated to what this file checks).
Outputs: none outside tmp_path.
Environment: runs under the default test Python
    (/mnt/rip/vicarius_drive/vicarius_ui_os/.venv/bin/python).
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import pytest

CLONE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CLONE / "src"))

import run_phase2  # noqa: E402
import sketchfab_copy  # noqa: E402


@pytest.fixture(autouse=True)
def _no_history_comparison(monkeypatch):
    """These tests replace subprocess.Popen wholesale, which the key check's own git call would
    also reach; the comparison with the repository's history is tests/test_sketchfab_key.py's
    concern, so here it reads as a folder with no history."""
    monkeypatch.setattr(run_phase2.sketchfab_key, "history_values", lambda repo=None, timeout=0: set())


class StandInRun:
    """Enough of a run_phase2.Run for _sketchfab_env and run_child to run against."""

    def __init__(self, params: dict):
        self.params = params
        self.said: list = []
        self._sketchfab_env = types.MethodType(run_phase2.Run._sketchfab_env, self)
        self.sketchfab_token = types.MethodType(run_phase2.Run.sketchfab_token, self)

    def say(self, text: str) -> None:
        """Mirrors run_phase2.Run.say's own print, so a test can check nothing reaches stdout."""
        self.said.append(text)
        print(text, flush=True)


class FakeProc:
    """A Popen stand-in with no output lines, so run_child never reaches events.parse."""

    stdout = iter(())

    def wait(self):
        return 0


class FakeProcWithOutput:
    """A Popen stand-in whose stdout yields pre-set lines, standing in for Metashape's own
    per-call echo (review D6's reproduction: a real dry run's log read "ImportModel: path = ...,
    format = ModelFormatOBJ, replace_asset = on")."""

    def __init__(self, lines):
        self.stdout = iter(lines)

    def wait(self):
        return 0


def params_with(enabled: bool, keyring_entry: str = "sketchfab_api_key") -> dict:
    return {"sketchfab": {"enabled": enabled, "keyring_entry": keyring_entry}}


def write_keyring(tmp_path: Path, entries: dict) -> Path:
    path = tmp_path / "keyring.yaml"
    body = "secrets:\n" + "".join(f"  {k}: {v}\n" for k, v in entries.items()) if entries else "secrets: {}\n"
    path.write_text(body, encoding="utf-8")
    return path


# -- Run._sketchfab_env --------------------------------------------------------------------------

def test_disabled_never_touches_the_keyring(monkeypatch):
    monkeypatch.delenv("VICARIUS_KEYRING", raising=False)
    run = StandInRun(params_with(enabled=False))
    assert run._sketchfab_env() == {}
    assert run.said == []


def test_enabled_with_a_working_keyring_returns_the_token(tmp_path, monkeypatch):
    monkeypatch.setenv("VICARIUS_KEYRING", str(write_keyring(tmp_path, {"sketchfab_api_key": "tok-xyz-789"})))
    run = StandInRun(params_with(enabled=True))
    assert run._sketchfab_env() == {sketchfab_copy.SKETCHFAB_TOKEN_ENV: "tok-xyz-789"}
    assert run.said == []  # a working read never prints anything


def test_enabled_with_no_keyring_entry_says_so_and_returns_empty(tmp_path, monkeypatch):
    monkeypatch.setenv("VICARIUS_KEYRING", str(write_keyring(tmp_path, {})))
    run = StandInRun(params_with(enabled=True))
    env = run._sketchfab_env()
    assert env == {}
    assert len(run.said) == 1
    assert "No Sketchfab key is saved." in run.said[0]
    assert "build and check but not publish" in run.said[0]


def test_enabled_with_a_different_keyring_entry_name_is_honoured(tmp_path, monkeypatch):
    monkeypatch.setenv("VICARIUS_KEYRING", str(write_keyring(tmp_path, {"my_custom_entry": "tok-123"})))
    run = StandInRun(params_with(enabled=True, keyring_entry="my_custom_entry"))
    assert run._sketchfab_env() == {sketchfab_copy.SKETCHFAB_TOKEN_ENV: "tok-123"}


# -- Run.run_child: the token reaches the Metashape child's environment, never its command line ----

def test_run_child_passes_the_token_into_the_subprocess_environment(tmp_path, monkeypatch):
    monkeypatch.setenv("VICARIUS_KEYRING", str(write_keyring(tmp_path, {"sketchfab_api_key": "tok-secret-456"})))
    captured = {}

    def fake_popen(cmd, **kwargs):
        captured["cmd"], captured["env"] = cmd, kwargs.get("env")
        return FakeProc()

    monkeypatch.setattr(run_phase2.subprocess, "Popen", fake_popen)
    run = StandInRun(params_with(enabled=True))

    code = run_phase2.Run.run_child(run, "metashape-bin", tmp_path / "plan.json")

    assert code == 0
    assert captured["env"][sketchfab_copy.SKETCHFAB_TOKEN_ENV] == "tok-secret-456"
    assert "tok-secret-456" not in " ".join(captured["cmd"])  # never on the command line


def test_run_child_with_sketchfab_disabled_sets_no_token_variable(tmp_path, monkeypatch):
    captured = {}

    def fake_popen(cmd, **kwargs):
        captured["env"] = kwargs.get("env")
        return FakeProc()

    monkeypatch.setattr(run_phase2.subprocess, "Popen", fake_popen)
    run = StandInRun(params_with(enabled=False))

    run_phase2.Run.run_child(run, "metashape-bin", tmp_path / "plan.json")

    assert sketchfab_copy.SKETCHFAB_TOKEN_ENV not in captured["env"]


def test_run_child_never_prints_the_token(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("VICARIUS_KEYRING", str(write_keyring(tmp_path, {"sketchfab_api_key": "tok-print-check"})))
    monkeypatch.setattr(run_phase2.subprocess, "Popen", lambda cmd, **kwargs: FakeProc())
    run = StandInRun(params_with(enabled=True))

    run_phase2.Run.run_child(run, "metashape-bin", tmp_path / "plan.json")

    assert "tok-print-check" not in " ".join(run.said)
    assert "tok-print-check" not in capsys.readouterr().out


def test_run_child_redacts_the_token_from_a_line_metashape_itself_echoes(tmp_path, monkeypatch, capsys):
    """Review D6: Metashape prints one line per call naming its own arguments, and publishData's
    own arguments include the token; a line that echoes it, the way a real dry run's log echoed
    ImportModel's path, must never reach say() (the console print, and the console log that
    finish() copies into the output folder and, from there, the driver deposits on the Shelf)."""
    monkeypatch.setenv("VICARIUS_KEYRING", str(write_keyring(tmp_path, {"sketchfab_api_key": "tok-echo-999"})))
    echoed = "PublishData: service = ServiceSketchfab, token = tok-echo-999, is_private = True"
    monkeypatch.setattr(run_phase2.subprocess, "Popen",
                        lambda cmd, **kwargs: FakeProcWithOutput([echoed]))
    run = StandInRun(params_with(enabled=True))

    run_phase2.Run.run_child(run, "metashape-bin", tmp_path / "plan.json")

    said = " ".join(run.said)
    assert "tok-echo-999" not in said
    assert "tok-echo-999" not in capsys.readouterr().out
    assert sketchfab_copy.SKETCHFAB_TOKEN_REDACTED in said
