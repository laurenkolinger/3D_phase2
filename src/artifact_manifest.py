"""
Module: artifact_manifest.py
Purpose: The module-central artifact log of Voyager 2: one append-only CSV at
    the module folder (the parent of this clone), one row per product made,
    where it lives and when. A copy of 3D_phase_1's src/manifest.py with this
    module's version; written best effort so a logging failure never costs a
    product, and a failure is always printed.
Inputs: one event per product.
Outputs: <VICARIUS_ROOT>/modules/3D_phase2/manifest.csv (the module folder
    under VICARIUS_ROOT, so a test run under a scratch root never writes the
    real module's log).
"""
from __future__ import annotations

import csv
import fcntl
import logging
import os
from datetime import datetime, timedelta, timezone

import locations

MODULE_VERSION = "1.0.0"
AST = timezone(timedelta(hours=-4))
MANIFEST_NAME = "manifest.csv"
HEADERS = ["timestamp", "module_version", "project", "model_id", "artifact", "action", "path", "details"]


def default_manifest_path() -> str:
    """manifest.csv in <VICARIUS_ROOT>/modules/3D_phase2, the module folder."""
    return str(locations.vicarius_root() / "modules" / locations.MODULE_NAME / MANIFEST_NAME)


def append_event(project: str, model_id: str, artifact: str, action: str, path: str,
                 details: str = "", manifest_path: str | None = None) -> bool:
    """Append one artifact event; returns False (after a logged warning) when the file cannot be written."""
    target = manifest_path or default_manifest_path()
    try:
        write_header = not os.path.exists(target)
        with open(target, "a", newline="", encoding="utf-8") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            writer = csv.writer(handle)
            if write_header:
                writer.writerow(HEADERS)
            writer.writerow([datetime.now(AST).strftime("%Y-%m-%d %H:%M:%S"), MODULE_VERSION, project,
                             model_id, artifact, action, path, details])
    except OSError as exc:
        logging.warning("the artifact log %s could not be written: %s", target, exc)
        return False
    return True
