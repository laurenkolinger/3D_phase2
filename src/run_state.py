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


# The `code` block of project.json is shared with the desktop's launcher, which writes it first:
# repository, branch, commit, dirty, module_version, desktop_commit and siblings of its own. The
# module adds what is missing and never removes or overwrites a key it did not write.
CODE_COMPARED_KEYS = ("branch", "commit", "dirty")
CODE_DESKTOP_KEY = "desktop_commit"
# The module's own readings at a run start that differed from the values the block already held
# (the folder moved between the launcher's reading and the module's): a list, one entry per start.
CODE_MODULE_READINGS_KEY = "module_readings_that_differ"
# A `code` value that was not a block when the module found it, kept as it was.
CODE_FOREIGN_VALUE_KEY = "value_found_that_is_not_a_block"
CODE_READ_AT_KEY = "read_at"


def _values_to_compare(block: dict) -> dict:
    """The values a start's reading is compared with: the block's flat keys, else its old nested `module` block."""
    if any(key in block for key in CODE_COMPARED_KEYS):
        return block
    nested = block.get("module")
    return nested if isinstance(nested, dict) else {}


def merge_code(existing, code) -> dict:
    """The `code` block of project.json after a start: what was there, plus what this start adds.

    Parameters:
        existing: the block already in project.json (the launcher's flat
            block, the older shape with nested `module` and `platform`
            blocks, nothing, or anything else).
        code: this start's own reading (code_record.block).

    Returns:
        The block to write. Every key already there keeps its value. Keys
        of this start's reading that were missing are added, and
        `desktop_commit` is taken from an old nested `platform.commit` when
        nothing else gives it. When this start read another branch, commit
        or unsaved state than the block holds, the block's values stay and
        the reading is appended to CODE_MODULE_READINGS_KEY with
        `differs_in`, `launcher_read_at` (when the block's values were
        read) and `module_read_at` (when this start read). A value that is
        not a block is kept under CODE_FOREIGN_VALUE_KEY. Never raises.
    """
    code = dict(code) if isinstance(code, dict) else {}
    if isinstance(existing, dict):
        block = dict(existing)
    else:
        block = {} if existing is None else {CODE_FOREIGN_VALUE_KEY: existing}
    held = _values_to_compare(block)
    differs_in = [key for key in CODE_COMPARED_KEYS if key in held and key in code and held[key] != code[key]]
    for key, value in code.items():
        block.setdefault(key, value)
    if not block.get(CODE_DESKTOP_KEY) and code.get(CODE_DESKTOP_KEY):
        block[CODE_DESKTOP_KEY] = code[CODE_DESKTOP_KEY]   # an empty id the launcher wrote is filled, a real one never replaced
    platform = block.get("platform")
    if not block.get(CODE_DESKTOP_KEY) and isinstance(platform, dict) and platform.get("commit"):
        block[CODE_DESKTOP_KEY] = platform["commit"]
    if differs_in:
        reading = {key: value for key, value in code.items() if key != CODE_READ_AT_KEY}
        reading.update(differs_in=differs_in, launcher_read_at=held.get(CODE_READ_AT_KEY),
                       module_read_at=code.get(CODE_READ_AT_KEY))
        earlier = block.get(CODE_MODULE_READINGS_KEY)
        block[CODE_MODULE_READINGS_KEY] = (list(earlier) if isinstance(earlier, list) else []) + [reading]
    return block


def running_code(reading, merged) -> dict:
    """This start's own reading, for the records only the module writes (the plan, the settings file).

    Parameters:
        reading: this start's own reading (code_record.block).
        merged: the `code` block of project.json after merge_code.

    Returns:
        The reading, with `desktop_commit` taken from the merged block when
        the reading carries none. These records name the code that is
        running, whatever an earlier reading in project.json says.
    """
    own = dict(reading) if isinstance(reading, dict) else {}
    if not own.get(CODE_DESKTOP_KEY) and isinstance(merged, dict) and merged.get(CODE_DESKTOP_KEY):
        own[CODE_DESKTOP_KEY] = merged[CODE_DESKTOP_KEY]
    return own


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
