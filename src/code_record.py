"""
Module: code_record.py
Purpose: The `code` block every Voyager 2 run record carries, so a run can be
    traced to the exact code that made it: the repository, the branch, the
    full commit, whether the folder had unsaved changes, the module version,
    and the desktop's commit when the desktop passed one.
Inputs: the module folder (its git checkout and module.yaml); the desktop's
    reader <drive>/vicarius_ui_os/code_state.py when that file exists (loaded
    by path, it imports nothing from the desktop); the environment variable
    VICARIUS_DESKTOP_COMMIT.
Outputs: one plain dict. Nothing is written and nothing raises: a failure to
    read git becomes an `error` sentence in the block and never stops a run.
"""
from __future__ import annotations

import importlib.util
import os
import re
import shutil
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[1]
KEYS = ("repository", "branch", "commit", "dirty", "module_version")
DESKTOP_COMMIT_KEY = "desktop_commit"
DESKTOP_COMMIT_ENV = "VICARIUS_DESKTOP_COMMIT"
CODE_STATE_REL = ("vicarius_ui_os", "code_state.py")
MODULE_YAML = "module.yaml"
GIT_TIMEOUT_S = 5.0
AST = timezone(timedelta(hours=-4))
# A full commit id: 40 hexadecimal characters (SHA-1) or 64 (SHA-256).
COMMIT_ID = re.compile(r"^[0-9a-f]{40}(?:[0-9a-f]{24})?\Z")
VERSION_LINE = re.compile(r"""^version:\s*["']?([^"'#\s]+)""", re.MULTILINE)
URL_CREDENTIALS = re.compile(r"^([A-Za-z][A-Za-z0-9+.-]*://)[^/@]*@")


def _git(folder: Path, *args: str) -> str:
    """The trimmed output of one read-only git command in `folder`.

    Raises:
        OSError: when git is not installed or the command fails.
        subprocess.TimeoutExpired: when git runs past GIT_TIMEOUT_S.
    """
    git = shutil.which("git")
    if not git:
        raise OSError("git is not on PATH")
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0", GIT_TERMINAL_PROMPT="0", LC_ALL="C")
    done = subprocess.run([git, "-C", str(folder), "--no-optional-locks", *args], capture_output=True, text=True,
                          timeout=GIT_TIMEOUT_S, env=env, stdin=subprocess.DEVNULL)
    if done.returncode != 0:
        first = (done.stderr.strip().splitlines() or ["no message"])[0]
        raise OSError(f"git {args[0]} failed in {folder}: {first}")
    return done.stdout.strip()


def module_version(folder: Path):
    """The top-level `version:` of <folder>/module.yaml, or None when it cannot be read."""
    try:
        match = VERSION_LINE.search((Path(folder) / MODULE_YAML).read_text(encoding="utf-8"))
    except OSError:
        return None
    return match.group(1) if match else None


def own_reading(folder: Path) -> dict:
    """The code state of `folder` read with git directly, for a machine without the desktop's reader.

    Raises:
        OSError, subprocess.TimeoutExpired: when git cannot answer.
    """
    commit = _git(folder, "rev-parse", "--verify", "HEAD^{commit}")
    try:
        branch = _git(folder, "symbolic-ref", "--quiet", "--short", "HEAD") or None
    except OSError:
        branch = None  # a detached HEAD has no branch
    try:
        url = URL_CREDENTIALS.sub(r"\1", _git(folder, "config", "--get", "remote.origin.url")) or None
    except OSError:
        url = None  # a checkout with no remote named origin
    dirty = bool(_git(folder, "status", "--porcelain", "--untracked-files=no"))
    return {"repository": url, "branch": branch, "commit": commit, "dirty": dirty,
            "module_version": module_version(folder)}


def desktop_reader(drive_root):
    """The desktop's `code_state` function loaded by path, or None when the file is not there.

    Raises:
        Exception: whatever loading the file raises; block() falls back to own_reading.
    """
    if not drive_root:
        return None
    path = Path(drive_root).joinpath(*CODE_STATE_REL)
    if not path.is_file():
        return None
    spec = importlib.util.spec_from_file_location("vicarius_desktop_code_state", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.code_state


def sentence(record: dict) -> str:
    """One log line naming the code of a run record's `code` block."""
    text = (f"code: {record.get('repository')} {record.get('branch')} {record.get('commit')}, "
            f"unsaved changes {record.get('dirty')}, module version {record.get('module_version')}")
    return text + (f"; not fully read: {record['error']}" if record.get("error") else "")


def block(folder: Path = MODULE_ROOT, drive_root=None, environ=None) -> dict:
    """The `code` block of a run record, read when the run starts.

    Parameters:
        folder: the module folder the run's code is in.
        drive_root: the VICARIUS Drive folder (the parent of VICARIUS_ROOT),
            where the desktop's reader lives; None reads git directly.
        environ: the environment to read VICARIUS_DESKTOP_COMMIT from
            (os.environ when None).

    Returns:
        {"repository", "branch", "commit" (the full id), "dirty",
        "module_version", "desktop_commit" (the full id the desktop passed in
        VICARIUS_DESKTOP_COMMIT, else ""), "read_at"}, plus "error" when something could
        not be read (the unread keys are None). Never raises.

    Example:
        block()["commit"]   # "6adc4011be19ed7cc77330e287924ce76431c78f"
    """
    environ = os.environ if environ is None else environ
    record = {key: None for key in KEYS}
    record["read_at"] = datetime.now(AST).isoformat(timespec="seconds")
    try:
        try:
            reader = desktop_reader(drive_root)
            state = reader(str(folder)) if reader else own_reading(Path(folder))
        except Exception:  # the desktop's reader is broken or missing a piece: read git directly
            state = own_reading(Path(folder))
        record.update({key: state.get(key) for key in KEYS})
        if state.get("error"):
            record["error"] = str(state["error"])
    except Exception as exc:  # a run is never stopped for want of a commit
        record["error"] = f"the code state could not be read: {type(exc).__name__}: {exc}"
    desktop = str(environ.get(DESKTOP_COMMIT_ENV) or "").strip().lower()
    record[DESKTOP_COMMIT_KEY] = desktop if COMMIT_ID.match(desktop) else ""
    return record
