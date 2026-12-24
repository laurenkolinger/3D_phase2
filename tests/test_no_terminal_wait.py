"""
Module: tests/test_no_terminal_wait.py
Purpose: A turn the driver starts has no terminal, so nothing Voyager 2 runs
    may wait on one. Three proofs: the code holds no prompt and no call of the
    platform's old event logger (<VICARIUS_ROOT>/_logging/src/vicarius_cli.py,
    which asks on the terminal); every child process is started with standard
    input set (closed, or a pipe the module itself writes); and a driver turn
    started as its own process, with VICARIUS_ROOT pointing at a tree that
    holds a stand-in logger which blocks on standard input, and with a
    standard input that never closes, finishes within the limit.
Inputs: the module's own src/ and tools/ files; tests/fake_project.py's
    driver-run world and the fake Metashape.
Outputs: none outside pytest's tmp_path.
"""
from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fake_project  # noqa: E402

sys.path.insert(0, str(fake_project.SRC))
import run_phase2  # noqa: E402

CODE_FILES = sorted((fake_project.CLONE / "src").glob("*.py")) + sorted((fake_project.CLONE / "tools").glob("*.py"))
PROMPT_NAMES = {"input", "raw_input", "getpass"}
STARTERS = {"run", "Popen", "call", "check_call", "check_output"}
OLD_LOGGER_WORDS = ("vicarius_cli", "_logging")
# Seconds a whole fake driver turn may take; an ordinary one takes a few.
TURN_LIMIT_S = 120
BLOCKING_LOGGER = '''"""Stand-in for the platform's old event logger: it waits on the terminal, as the real one can."""
import sys
from pathlib import Path
Path(__file__).with_name("logger_was_reached").write_text("reached")
sys.stdin.read()
'''


def _calls(path: Path):
    """Every call expression in a Python file."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return [node for node in ast.walk(tree) if isinstance(node, ast.Call)]


def _name(call: ast.Call) -> str:
    """The called name: `input` for input(...), `run` for subprocess.run(...) and for run(...)."""
    func = call.func
    return func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")


def test_the_scan_sees_the_code():
    assert len(CODE_FILES) > 30 and any(p.name == "run_phase2.py" for p in CODE_FILES)


@pytest.mark.parametrize("path", CODE_FILES, ids=lambda p: p.name)
def test_no_prompt_and_no_old_logger(path):
    prompts = [call.lineno for call in _calls(path) if _name(call) in PROMPT_NAMES]
    assert not prompts, f"{path} prompts on the terminal at line(s) {prompts}"
    text = path.read_text(encoding="utf-8")
    assert not [word for word in OLD_LOGGER_WORDS if word in text], f"{path} names the old event logger"


@pytest.mark.parametrize("path", CODE_FILES, ids=lambda p: p.name)
def test_every_child_process_is_started_with_standard_input_set(path):
    """subprocess.run, Popen and friends, and every runner call that captures output (the
    injectable `run` the tools and steps take), must pass stdin: a child that inherits the
    terminal can wait on it."""
    missing = []
    for call in _calls(path):
        keywords = {k.arg for k in call.keywords}
        func = call.func
        direct = (isinstance(func, ast.Attribute) and func.attr in STARTERS
                  and isinstance(func.value, ast.Name) and func.value.id == "subprocess")
        runner = _name(call) == "run" and "capture_output" in keywords
        if (direct or runner) and "stdin" not in keywords:
            missing.append(call.lineno)
    assert not missing, f"{path} starts a child process without stdin= at line(s) {missing}"


def test_the_metashape_child_is_started_with_standard_input_closed(tmp_path, monkeypatch):
    captured = {}

    class NoOutput:
        stdout = iter(())

        def wait(self):
            return 0

    def fake_popen(cmd, **kwargs):
        captured.update(kwargs)
        return NoOutput()

    class StandIn:
        params = {"sketchfab": {"enabled": False, "keyring_entry": "sketchfab_token"}}

        def say(self, _text):
            pass

        def _sketchfab_env(self):
            return {}

    monkeypatch.setattr(run_phase2.subprocess, "Popen", fake_popen)
    assert run_phase2.Run.run_child(StandIn(), "metashape-bin", tmp_path / "plan.json") == 0
    assert captured["stdin"] is subprocess.DEVNULL


def test_a_driver_turn_with_a_blocking_logger_under_vicarius_root_does_not_wait_on_the_terminal(tmp_path, monkeypatch):
    world = fake_project.make_world(tmp_path, monkeypatch, real=True)
    logger_dir = world.root / "_logging" / "src"
    logger_dir.mkdir(parents=True)
    for name in ("vicarius_cli.py", "vicarius_log.py"):
        (logger_dir / name).write_text(BLOCKING_LOGGER, encoding="utf-8")
    assert os.environ["VICARIUS_ROOT"] == str(world.root)
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    command = [sys.executable, "-B", str(fake_project.SRC / "run_phase2.py"), *world.real_argv()]
    # Standard input is a pipe nobody writes or closes: anything that reads it waits forever.
    # Output goes to a file, so a full pipe can never be what the turn waits on.
    console = tmp_path / "turn_console.txt"
    with open(console, "w", encoding="utf-8") as sink:
        turn = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=sink, stderr=subprocess.STDOUT, env=env)
        try:
            code = turn.wait(timeout=TURN_LIMIT_S)
        except subprocess.TimeoutExpired:
            turn.kill()
            turn.wait()
            pytest.fail(f"the turn was still waiting after {TURN_LIMIT_S} s: something reads the terminal")
        finally:
            turn.stdin.close()
    output = console.read_text(encoding="utf-8")
    assert code == 0, output
    assert not (logger_dir / "logger_was_reached").exists()
    assert (world.output / "vigil_manifest.json").is_file()
