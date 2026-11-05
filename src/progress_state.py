"""
Module: progress_state.py
Purpose: The per-turn progress file Voyager 2 keeps off the synced drive
    while a chunk's long Metashape build or export runs: the latest stage
    and percent for every chunk the turn has touched so far, for the
    desktop's monitor and Vesper.llm's status digest to read. Kept under
    ~/.local/state/vicarius/voyager2 (ADR-0014: a file a timer or a percent
    tick changes belongs in a local state folder, never on the synced
    drive), so it can be written far more often than project.json, which
    lives on /mnt/rip/vicarius_drive and is written only on a stage or
    chunk change (the platform's "nothing frequent on the synced drive"
    hard rule).
Inputs: progress events (chunk id, index, count, stage, pct) from
    run_phase2.py's on_event.
Outputs: <state dir>/<run id>__<transect>.progress.json, written
    atomically. The run id alone is not enough to key this file: the
    driver gives every turn of one batch the same --run-id (survey-4
    round 2, D3), so the file also carries the "<SITE>_<T#>" of the one
    transect the turn works on, which is unique per turn even when the
    run id is not. A write failure is printed once, to stderr, and never
    raised: this file is a convenience for a live monitor, never a record
    a run's correctness depends on.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

from fileio import atomic_write_text
from run_state import ast_stamp

STATE_DIR_ENV = "VOYAGER2_PROGRESS_STATE_DIR"
STATE_DIR_DEFAULT = Path.home() / ".local" / "state" / "vicarius" / "voyager2"
FILE_SUFFIX = ".progress.json"
MIN_WRITE_INTERVAL_S = 30


def state_dir(environ=os.environ) -> Path:
    """Where progress files live: STATE_DIR_ENV when set (tests move it under a temp folder), else the default."""
    override = environ.get(STATE_DIR_ENV)
    return Path(override) if override else STATE_DIR_DEFAULT


def path_for(run_id: str, transect: str, environ=os.environ) -> Path:
    """The progress file of one turn: <state_dir>/<run id>__<transect>.progress.json.

    Keyed by run id AND transect, never run id alone: a driver batch
    gives every turn the same --run-id, so the run id by itself cannot
    tell two turns of one batch apart (survey-4 round 2, D3). `transect`
    is expected as "<SITE>_<T#>", which is unique per turn even when
    several turns share a run id.

    Raises:
        ValueError: run_id or transect is empty or holds a path separator
            (each names part of a file directly under state_dir, never a
            nested or escaping path).
    """
    for value, label in ((run_id, "run id"), (transect, "transect")):
        if not value or "/" in value or os.sep in value or (os.altsep and os.altsep in value):
            raise ValueError(f"not a usable {label} for a progress file: {value!r}")
    return state_dir(environ) / f"{run_id}__{transect}{FILE_SUFFIX}"


class ProgressFile:
    """One turn's local progress file: the latest stage and percent per chunk.

    Written at most once every min_interval_s, except a chunk's guaranteed
    100 percent tick (force=True), which writes at once so the file never
    shows a stale in-progress percent after a chunk finishes.
    """

    def __init__(self, run_id: str, transect: str, min_interval_s: float = MIN_WRITE_INTERVAL_S,
                environ=os.environ):
        """Parameters: run_id, this run's id; transect, "<SITE>_<T#>" of the turn's own transect
        (the run id alone does not identify one turn of a driver batch); min_interval_s, the write
        throttle; environ, read for STATE_DIR_ENV."""
        self.run_id = run_id
        self.transect = transect
        self.min_interval_s = min_interval_s
        self.path = path_for(run_id, transect, environ)
        self.chunks = self._load_existing()
        self._last_write = None
        self._warned = False

    def _load_existing(self) -> dict:
        """The chunks dict already on disk, or {} when the file is missing, corrupt, or not shaped as expected."""
        try:
            with open(self.path, encoding="utf-8") as handle:
                data = json.load(handle)
        except FileNotFoundError:
            return {}
        except (OSError, ValueError):
            return {}
        chunks = data.get("chunks") if isinstance(data, dict) else None
        return dict(chunks) if isinstance(chunks, dict) else {}

    def update(self, chunk_id: str, index: int, count: int, stage: str, pct, force: bool = False) -> None:
        """Record one chunk's latest progress and write the file unless the last write was too recent.

        Parameters:
            chunk_id: the readable id the progress event names.
            index, count: the chunk's 1-based position among the run's planned ids, and how many there are.
            stage: the plain-word operation name ("elevation model", "orthomosaic", "model export").
            pct: 0 to 100.
            force: write at once regardless of the throttle (every call at pct 100).
        """
        self.chunks[chunk_id] = {"index": index, "count": count, "stage": stage, "pct": pct}
        now = time.monotonic()
        if not force and self._last_write is not None and (now - self._last_write) < self.min_interval_s:
            return
        self._write(now)

    def _write(self, now: float) -> None:
        """Write the file; a failure is printed once and swallowed, never raised into the run it describes."""
        body = {"run_id": self.run_id, "transect": self.transect, "updated_at": ast_stamp(), "chunks": self.chunks}
        try:
            atomic_write_text(str(self.path), json.dumps(body, indent=2, sort_keys=True) + "\n")
        except OSError as exc:
            if not self._warned:
                print(f"VOYAGER 2: the local progress file {self.path} could not be written ({exc}); "
                      f"continuing without it", file=sys.stderr)
                self._warned = True
            return
        self._last_write = now
