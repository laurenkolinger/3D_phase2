"""
Module: manifest_out.py
Purpose: vigil_manifest.json (schema 2.0.0), the file VIGIL builds a study
    from, and PROCESSING_FOLDER.txt, the link from an output folder back to
    the processing folder it came from.
Inputs: the manifest already in the output folder (if any), one entry per
    timepoint this run produced, and the run's header facts.
Outputs: both files written atomically in the output folder.

Schema 2.0.0 exports every timepoint on its own extent at its own pixel
size: there is no shared frame, so the header's grid and each timepoint's
frame of schema 1 are gone, and each timepoint carries its own ortho_extent
and ortho_pixel_size (and dem_extent, dem_pixel_size), read from the world
files its exports wrote, all in the one chunk world frame the manual edit
placed every chunk in. Where the surveys overlap is decided in VIGIL. A
schema 1 manifest is never merged: its timepoints were padded to the shared
frame, so a run refuses an output folder holding one before Metashape
starts. Every path is relative to the output folder.

Every timepoint names the run that built it (run_id, run_kind,
params_version, source_psx_mtime), and a manifest never mixes run kinds: a
test run's timepoints never survive into a real run's manifest, nor a real
run's into a test's (hardening finding F07). A timepoint without its own
run_kind carries the kind of its manifest's header.
"""
from __future__ import annotations

import json
import os
import posixpath

from fileio import atomic_write_text

SCHEMA_VERSION = "2.0.0"
SCHEMA_MAJOR = "2"
PIXEL_ORIGIN = "top-left corner of the top-left pixel"
REQUIRED_HEADER = ("name", "site", "transect", "written_at", "run_id", "run_kind")
REQUIRED_ENTRY = ("label", "ortho")
RUN_KINDS = ("driver", "test")
UNKNOWN_RUN_KIND = "unknown"
RUN_KIND_KEY = "run_kind"
MIXED_LABELS_SHOWN = 5
PATH_KEYS = ("ortho", "ortho_world", "dem", "model", "markers", "preview", "report",
             "manual_edit_report", "psx")


class ManifestError(ValueError):
    """A manifest header or entry that cannot be written, with the reason."""


def _safe_relative(value, what: str) -> None:
    """Refuse a manifest path that is absolute or climbs out of the output folder."""
    if value is None:
        return
    if not isinstance(value, str) or not value:
        raise ManifestError(f"{what} must be a non-empty relative path or null")
    normal = posixpath.normpath(value)
    if value.startswith("/") or normal.startswith("..") or "\\" in value:
        raise ManifestError(f"{what} leaves the manifest folder: {value!r}")


def entry_run_kinds(manifest) -> dict:
    """{label: run kind} of every timepoint of a parsed manifest; {} for None or a manifest without a list.

    A timepoint's own run_kind wins; without one it takes the header's; with
    neither it is UNKNOWN_RUN_KIND.
    """
    if not isinstance(manifest, dict) or not isinstance(manifest.get("timepoints"), list):
        return {}
    header = manifest.get(RUN_KIND_KEY) or UNKNOWN_RUN_KIND
    return {entry["label"]: entry.get(RUN_KIND_KEY) or header
            for entry in manifest["timepoints"] if isinstance(entry, dict) and entry.get("label")}


def _foreign_labels(kinds: dict, run_kind: str) -> list:
    """The labels of `kinds` whose run kind is not `run_kind`, sorted."""
    return sorted(label for label, kind in kinds.items() if kind != run_kind)


def _mix_sentence(folder_or_file: str, foreign: list, kinds: dict, run_kind: str) -> str:
    """One sentence naming the timepoints of another run kind a run of `run_kind` would carry forward."""
    shown = ", ".join(f"{label} ({kinds[label]})" for label in foreign[:MIXED_LABELS_SHOWN])
    more = f" and {len(foreign) - MIXED_LABELS_SHOWN} more" if len(foreign) > MIXED_LABELS_SHOWN else ""
    return (f"{folder_or_file} holds timepoints of another run kind ({shown}{more}); a {run_kind} run never "
            f"carries them into its manifest, so move that folder aside first")


def run_kind_refusal(path, run_kind: str, leave_out_fn=None):
    """The sentence when the manifest at `path` holds a timepoint whose run kind is not `run_kind`, else None.

    A run asks this before Metashape starts, so a mixed folder is refused
    before hours of work rather than at the tally. An absent manifest is
    None; an unreadable one is a sentence, because its kinds are unknown.
    `leave_out_fn(existing)` may name labels a merge will drop (set-aside
    timepoints); they do not count as a mix.
    """
    try:
        existing = read_manifest(path)
    except ManifestError as exc:
        return f"{exc}; move that folder aside first"
    dropped = frozenset(leave_out_fn(existing)) if leave_out_fn else frozenset()
    kinds = {label: kind for label, kind in entry_run_kinds(existing).items() if label not in dropped}
    foreign = _foreign_labels(kinds, run_kind)
    return _mix_sentence(str(path), foreign, kinds, run_kind) if foreign else None


def merge_manifest(existing, entries, header: dict, sort_key, leave_out=()) -> dict:
    """Merge this run's timepoints into the manifest already in the folder.

    Parameters:
        existing: the parsed manifest in the folder, or None. Timepoints it
            holds that this run did not produce are kept (a later run
            replaces a timepoint's products and leaves the others).
        entries: one dict per timepoint this run produced; each needs
            "label" and "ortho" and may carry any schema key.
        header: the top-level keys (REQUIRED_HEADER plus optional
            processing_folder, source_folder, psx, rasters).
        sort_key: callable giving the chronological key of a label
            (naming3d.sort_key).
        leave_out: labels of timepoints an admin set aside; neither a kept
            nor a new entry of these appears in the result, and a kept one of
            another run kind does not count as a mix.

    Returns:
        The merged manifest dict, timepoints in sort_key order.

    Raises:
        ManifestError: for a missing header key, an unknown run kind, an
            entry without label or ortho, an entry or a kept timepoint of
            another run kind than the header's, or a path leaving the folder.
    """
    missing = [k for k in REQUIRED_HEADER if not header.get(k)]
    if missing:
        raise ManifestError(f"the manifest header is missing {', '.join(missing)}")
    run_kind = header[RUN_KIND_KEY]
    if run_kind not in RUN_KINDS:
        raise ManifestError(f"run_kind must be one of {RUN_KINDS}, got {run_kind!r}")
    _safe_relative(header.get("psx"), "psx")
    left_out = frozenset(leave_out)
    entries = [entry for entry in entries if entry.get("label") not in left_out]
    kinds = {label: kind for label, kind in entry_run_kinds(existing).items() if label not in left_out}
    produced = {entry.get("label") for entry in entries}
    foreign = [label for label in _foreign_labels(kinds, run_kind) if label not in produced]
    if foreign:
        raise ManifestError(_mix_sentence("the output folder's manifest", foreign, kinds, run_kind))
    by_label = {}
    if existing and isinstance(existing.get("timepoints"), list):
        for old in existing["timepoints"]:
            if isinstance(old, dict) and old.get("label") and old["label"] not in left_out:
                by_label[old["label"]] = dict(old, **{RUN_KIND_KEY: kinds[old["label"]]})
    for entry in entries:
        absent = [k for k in REQUIRED_ENTRY if not entry.get(k)]
        if absent:
            raise ManifestError(f"a timepoint entry is missing {', '.join(absent)}: {entry!r}")
        if entry.get(RUN_KIND_KEY, run_kind) != run_kind:
            raise ManifestError(f"timepoint {entry['label']} records run_kind {entry.get(RUN_KIND_KEY)!r} in a "
                                f"{run_kind} manifest")
        for key in PATH_KEYS:
            _safe_relative(entry.get(key), f"timepoints[{entry['label']}].{key}")
        by_label[entry["label"]] = dict(entry, **{RUN_KIND_KEY: run_kind})
    manifest = {"schema_version": SCHEMA_VERSION, "pixel_origin": PIXEL_ORIGIN, "markers_pixels": True}
    manifest.update(header)
    manifest["timepoints"] = [by_label[k] for k in sorted(by_label, key=sort_key)]
    return manifest


def read_manifest(path):
    """The manifest at `path` as a dict, or None when there is none.

    Raises:
        ManifestError: when the file exists but is not JSON, not an object,
            or carries a schema major other than 2 (a schema 1 manifest's
            timepoints were padded to one shared frame).
    """
    if not os.path.exists(path):
        return None
    try:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError) as exc:
        raise ManifestError(f"the manifest at {path} cannot be read: {exc}") from exc
    if not isinstance(data, dict):
        raise ManifestError(f"the manifest at {path} is not a JSON object")
    version = str(data.get("schema_version", ""))
    if version.split(".")[0] != SCHEMA_MAJOR:
        raise ManifestError(f"the manifest at {path} has schema {version!r}; this Voyager 2 writes schema "
                            f"{SCHEMA_MAJOR}, each survey on its own extent, and never merges it with a manifest "
                            f"whose surveys were padded to one shared frame")
    return data


def write_manifest(path, manifest: dict) -> None:
    """Write the manifest atomically, two-space indented, UTF-8.

    Raises:
        ManifestError: when the file cannot be written.
    """
    try:
        atomic_write_text(path, json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    except OSError as exc:
        raise ManifestError(f"could not write the manifest {path}: {exc}") from exc


def processing_folder_txt(path, processing_path: str, ids) -> None:
    """Write PROCESSING_FOLDER.txt: the processing folder, then one readable id per line.

    Ids already listed in the file are kept, so a later run over other
    timepoints extends the list; the first line is always this run's
    processing folder.

    Raises:
        OSError: when the file cannot be read or written.
    """
    known = []
    if os.path.exists(path):
        with open(path, encoding="utf-8") as handle:
            known = [line.strip() for line in handle.read().splitlines()[1:] if line.strip()]
    merged = known + [i for i in ids if i not in known]
    atomic_write_text(path, "\n".join([processing_path] + merged) + "\n")
