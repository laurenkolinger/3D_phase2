"""
Module: run_state.py
Purpose: The run folder's project.json, the record the desktop, Vesper.llm's
    digests and the live snapshot read: current step, each step's status and
    the access log. One writer, under an exclusive lock beside the file.
Inputs: the run folder minted by the launcher (the driver or
    tools/voyager2_test_run.py), which holds a project.json stub.
Outputs: project.json rewritten atomically after each change.
"""
from __future__ import annotations

import fcntl
import json
import os
import sys
from datetime import datetime, timedelta, timezone

from fileio import atomic_write_text

PROJECT_JSON = "project.json"
LOCK_NAME = ".project.json.lock"
AST = timezone(timedelta(hours=-4))
STAMP_FORMAT = "%Y-%m-%d %H:%M AST"
STEPS = {"1": "scan", "2": "export", "3": "tally"}
STEP_STATUSES = ("pending", "running", "done", "failed", "paused")


def ast_stamp() -> str:
    """Now in Atlantic Standard Time, "YYYY-MM-DD HH:MM AST"."""
    return datetime.now(AST).strftime(STAMP_FORMAT)


def stub(run_dir: str, name: str, project_dir: str) -> dict:
    """A fresh project.json body with every step pending.

    Parameters:
        run_dir: the run folder; its basename is the id.
        name: the human title, for example "MRS_T1 Voyager 2".
        project_dir: the processing folder the run works on.
    """
    now = ast_stamp()
    return {"id": os.path.basename(os.path.normpath(run_dir)), "name": name,
            "created_at": now, "updated_at": now, "project_dir": project_dir,
            "current_step": 1, "steps": {k: {"name": v, "status": "pending"} for k, v in STEPS.items()},
            "access_log": []}


def _read(path: str, run_dir: str) -> dict:
    """The parsed project.json, or a stub (with a log line) when it is missing or not JSON."""
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        if isinstance(data, dict):
            return data
        reason = "is not a JSON object"
    except FileNotFoundError:
        reason = "is missing"
    except (OSError, ValueError) as exc:
        reason = f"cannot be read ({exc})"
    print(f"VOYAGER 2: {path} {reason}; rewriting it from the stub", file=sys.stderr)
    return stub(run_dir, os.path.basename(run_dir), "")


def running_step(run_dir: str) -> str | None:
    """The key of the one step project.json marks "running", or None when none is.

    Read without the lock: a caller uses this right before its own locked
    write (run_phase2.py's finish(), to close out whichever step a failure
    or a refusal left running instead of always assuming the last one), so
    a stale read only risks naming the step the very next stage event would
    have picked anyway.

    Parameters:
        run_dir: the run folder holding project.json.
    """
    path = os.path.join(run_dir, PROJECT_JSON)
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError):
        return None
    for key, info in (data.get("steps") or {}).items():
        if isinstance(info, dict) and info.get("status") == "running":
            return key
    return None


# Keys of the `code` block that the launcher writes as blocks of their own (the module's and the
# desktop repository's full code state) and the list of earlier starts; flat_code leaves them out.
CODE_NESTED_KEYS = ("module", "platform", "earlier")
CODE_DESKTOP_KEY = "desktop_commit"


def flat_code(block) -> dict:
    """The flat keys of a project.json `code` block (repository, branch, commit, dirty, ...), without the nested ones."""
    if not isinstance(block, dict):
        return {}
    return {key: value for key, value in block.items() if key not in CODE_NESTED_KEYS}


def merge_code(existing, code: dict) -> dict:
    """The `code` block of project.json after a start: this start's reading over what was there.

    Parameters:
        existing: the block already in project.json (the launcher may have
            written `module` and `platform` blocks into it), or anything else.
        code: this start's flat reading (code_record.block).

    Returns:
        The merged block. The launcher's nested blocks are kept. An earlier
        start's flat reading with another commit is appended to `earlier`,
        so a run relaunched on newer code names both. `desktop_commit` is
        taken from the launcher's `platform.commit` when this start carries
        none.
    """
    block = dict(existing) if isinstance(existing, dict) else {}
    before = flat_code(block)
    if before.get("commit") and before.get("commit") != code.get("commit"):
        block["earlier"] = list(block.get("earlier") or []) + [before]
    for key in before:
        del block[key]
    block.update(code)
    platform = block.get("platform")
    if CODE_DESKTOP_KEY not in block and isinstance(platform, dict) and platform.get("commit"):
        block[CODE_DESKTOP_KEY] = platform["commit"]
    return block


def update_project_json(run_dir: str, steps=None, access=None, code=None, **changes) -> dict:
    """Apply changes to project.json under its lock and stamp updated_at.

    Parameters:
        run_dir: the run folder.
        steps: {step number (str or int): status} to set, or None.
        access: {"initials", "action", "purpose"} to append to access_log,
            or None.
        code: this start's code reading (code_record.block) to merge into
            the `code` block, or None.
        changes: top-level keys to set (for example current_step=2).

    Returns:
        The project.json body as written.

    Raises:
        ValueError: for an unknown step number or status.
        OSError: when the lock or the file cannot be written.
    """
    path = os.path.join(run_dir, PROJECT_JSON)
    with open(os.path.join(run_dir, LOCK_NAME), "a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        try:
            data = _read(path, run_dir)
            data.update(changes)
            if code is not None:
                data["code"] = merge_code(data.get("code"), code)
            all_steps = data.setdefault("steps", {})
            for number, status in (steps or {}).items():
                key = str(number)
                if key not in STEPS or status not in STEP_STATUSES:
                    raise ValueError(f"unknown step {number!r} or status {status!r}")
                all_steps[key] = {"name": STEPS[key], "status": status}
            if access:
                entry = {"ts": ast_stamp(), "initials": access["initials"],
                         "action": access["action"], "purpose": access.get("purpose", "")}
                data.setdefault("access_log", []).append(entry)
            data["updated_at"] = ast_stamp()
            atomic_write_text(path, json.dumps(data, indent=2) + "\n")
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    return data
