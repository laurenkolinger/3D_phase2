"""
Module: events.py
Purpose: The one-line event protocol between step2_export.py (inside
    Metashape) and run_phase2.py (the parent that owns every registry write):
    the child prints one prefixed JSON line per event on stdout, the parent
    reads its child's output line by line, copies every line to the console
    log, and acts on the events. Pure Python 3.9.
Inputs: event fields (child side) or output lines (parent side).
Outputs: printed lines, or parsed dicts.
"""
from __future__ import annotations

import json

PREFIX = "VOYAGER2_EVENT "
# "scanned" ends the scan of every chunk (the psx's chunk labels, for the alignment reference);
# "stopped" carries the sentence of a stop that ends the whole run early (the disk ran short);
# "progress" is a throttled in-between tick of one chunk's long Metashape build or export call
# (id, index, count, stage in plain words, pct 0 to 100): far more frequent than "stage", so the
# parent routes it to the local progress file, never to project.json on the synced drive.
KINDS = ("stage", "chunk_done", "chunk_failed", "note", "scanned", "psx_saved", "refused", "stopped", "progress")


def line(kind: str, **fields) -> str:
    """The event line for `kind` with `fields`, no newline.

    Raises:
        ValueError: for an unknown kind.
        TypeError: when a field cannot be written as JSON.
    """
    if kind not in KINDS:
        raise ValueError(f"unknown event kind {kind!r}")
    body = {"event": kind}
    body.update(fields)
    return PREFIX + json.dumps(body, sort_keys=True)


def emit(kind: str, **fields) -> None:
    """Print one event line and flush, so the parent sees it at once."""
    print(line(kind, **fields), flush=True)


def parse(text: str):
    """The event dict in an output line, or None for an ordinary line or a malformed event."""
    if not text.startswith(PREFIX):
        return None
    try:
        body = json.loads(text[len(PREFIX):])
    except ValueError:
        return None
    if not isinstance(body, dict) or body.get("event") not in KINDS:
        return None
    return body
