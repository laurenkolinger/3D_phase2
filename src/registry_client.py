"""
Module: registry_client.py
Purpose: Voyager 2's only door to the TCRMP 3D registry
    (vicarius/_METADATA/3d/registry.py), signed with actor 3D_phase2. A real
    run writes the step 2 cells, the `voyager2` row facts and the step 2
    snapshot; a test run writes its facts to their own `voyager2_test`
    section and nothing else, which this client enforces rather than
    trusting its callers (registry decision record 0011). Voyager 2 never
    writes the notes cell, which holds a person's words: a run's notes are
    its `run_notes` fact, and every change to it is a registry event.
Inputs: VICARIUS_ROOT (where the shared library lives) and
    VICARIUS_3D_REGISTRY_ROOT (where registry.py reads and writes; tests point
    it at a scratch copy).
Outputs: registry cells, row facts and snapshots/<id>/step2/, each change
    logged by registry.py in events.csv.
"""
from __future__ import annotations

import importlib
import os
import shutil
import sys

import yaml

ACTOR = "3D_phase2"
SECTION = "voyager2"
TEST_SECTION = "voyager2_test"      # registry.VOYAGER2_TEST_FACT_SECTION (tests pin the two equal)
STEP2_RUNNING = "running"
STEP2_COMPLETE = "complete"         # run_phase2.py's own finish(): step2_status written on a real run
RUN_NOTES_KEY = "run_notes"
RUN_NOTE_SEPARATOR = " | "
# Put in front of a run's notes when the oldest had to go to fit the registry's text limit.
RUN_NOTES_CLIP_MARKER = "(earlier notes of this run are in its console log) "
SNAPSHOT_SUBDIR = "step2"
SNAPSHOT_FILE = "snapshot.yaml"
DEFAULT_VICARIUS_ROOT = "/mnt/rip/vicarius_drive/vicarius"
# registry.left_out_ids answers these two states (an admin's set-aside mark, and a lifted mark that
# Mark done has not checked yet); the phrase is how a sentence names the state.
LEFT_OUT_PHRASES = {"set_aside": "set aside",
                    "lifted": "left out until Mark done has checked it after its set-aside mark was lifted"}

_registry = None
_naming3d = None
_test_run = False


class RegistryUnavailable(RuntimeError):
    """The shared library could not be imported; the message names the folder and the error."""


def library_dir() -> str:
    """The shared registry library folder, <VICARIUS_ROOT>/_METADATA/3d."""
    return os.path.join(os.environ.get("VICARIUS_ROOT") or DEFAULT_VICARIUS_ROOT, "_METADATA", "3d")


def configure(test_run: bool) -> None:
    """Import (or re-import) registry.py and naming3d.py and set the run kind.

    Reloads registry.py so a VICARIUS_3D_REGISTRY_ROOT set just before takes
    effect.

    Raises:
        RegistryUnavailable: when the library cannot be imported.
    """
    global _registry, _naming3d, _test_run
    lib = library_dir()
    if lib not in sys.path:
        sys.path.insert(0, lib)
    try:
        import naming3d
        import registry
        _registry = importlib.reload(registry)
        _naming3d = naming3d
    except Exception as exc:  # any import failure is reported, never hidden
        raise RegistryUnavailable(f"the TCRMP 3D registry library at {lib} could not be imported: "
                                  f"{type(exc).__name__}: {exc}") from exc
    _test_run = bool(test_run)


def _lib():
    """The imported registry module, or RegistryUnavailable when configure() has not run."""
    if _registry is None:
        raise RegistryUnavailable("registry_client.configure() has not been called")
    return _registry


def naming():
    """The imported naming3d module."""
    _lib()
    return _naming3d


def _real_run_only(what: str) -> None:
    """Refuse a registry column or snapshot write during a test run."""
    if _test_run:
        raise RuntimeError(f"a Voyager 2 test run never writes {what}; only the {TEST_SECTION} facts")


def row(readable_id: str):
    """One registry row as a dict, or None."""
    return _lib().get(readable_id)


def rows_for(ids=None, site=None, transect=None) -> list:
    """Rows by id (in the given order) or by site and transect (in sort order).

    Raises:
        KeyError: naming every id the registry does not hold.
    """
    reg = _lib()
    if ids:
        found = {i: reg.get(i) for i in ids}
        missing = [i for i, r in found.items() if r is None]
        if missing:
            raise KeyError(f"the registry has no row {', '.join(missing)}")
        return [found[i] for i in ids]
    rows = [r for r in reg.load() if r.get("site") == site and r.get("transect") == transect]
    return sorted(rows, key=lambda r: _naming3d.sort_key(r["readable_id"]))


def left_out_ids(ids) -> dict:
    """{readable_id: "set_aside" | "lifted"} for the named rows no later step may use.

    Asks the shared registry library's one filter, registry.left_out_ids; an
    id with no mark or no row is absent from the answer.

    Raises:
        RegistryUnavailable: when the library is older than the set-aside mark
            (it has no left_out_ids), so a run never reads "none left out"
            from a library that cannot say.
    """
    reg = _lib()
    ask = getattr(reg, "left_out_ids", None)
    if ask is None:
        raise RegistryUnavailable(f"the TCRMP 3D registry library at {library_dir()} has no left_out_ids, so "
                                  f"Voyager 2 cannot tell which timepoints an admin set aside; update the "
                                  f"VICARIUS harness first")
    return dict(ask(list(ids)))


def left_out_phrase(state: str) -> str:
    """The words for a left_out_ids state: "set aside", or the lifted-mark phrase."""
    return LEFT_OUT_PHRASES.get(state, state)


def drop_left_out(rows: list) -> tuple:
    """Split registry rows into (the rows to use, {readable_id: state} of the rows left out), order kept."""
    left = left_out_ids([r["readable_id"] for r in rows])
    return [r for r in rows if r["readable_id"] not in left], left


def left_out_refusal(ids) -> str:
    """One sentence naming every id of `ids` that is left out, or "" when none is."""
    left = left_out_ids(ids)
    if not left:
        return ""
    named = "; ".join(f"{rid} is {left_out_phrase(state)}" for rid, state in sorted(left.items()))
    return f"{named}, and no step of Voyager 2 uses a left-out timepoint"


def stage(readable_id: str, name: str) -> None:
    """Write step 2 and the stage name (with its start time) on a row."""
    _real_run_only("the stage cells")
    _lib().set_stage(readable_id, 2, name, actor=ACTOR)


def update(readable_id: str, protect_operator: bool = False, **fields) -> None:
    """Write registry cells through the shared upsert; output_location always keeps an operator's value.

    Raises:
        KeyError: for a column the registry does not have.
    """
    _real_run_only("registry cells")
    protect = protect_operator or "output_location" in fields
    _lib().upsert(readable_id, fields, actor=ACTOR, protect_operator=protect)


def run_notes_text(notes, limit: int) -> str:
    """This run's notes joined oldest first, within `limit` characters.

    When they do not fit, the oldest notes are dropped whole and
    RUN_NOTES_CLIP_MARKER says so; a single note longer than the limit
    keeps its last characters. The console log always holds every note.

    Raises:
        ValueError: for a limit too small to hold the marker.
    """
    if limit <= len(RUN_NOTES_CLIP_MARKER):
        raise ValueError(f"a run notes limit of {limit} characters cannot hold the clip marker")
    kept = [str(note) for note in notes]
    text = RUN_NOTE_SEPARATOR.join(kept)
    if len(text) <= limit:
        return text
    room = limit - len(RUN_NOTES_CLIP_MARKER)
    while len(kept) > 1 and len(RUN_NOTE_SEPARATOR.join(kept)) > room:
        kept.pop(0)
    return RUN_NOTES_CLIP_MARKER + RUN_NOTE_SEPARATOR.join(kept)[-room:]


def record_run_notes(readable_id: str, notes) -> bool:
    """Record this run's notes for one row as its `run_notes` fact, in facts_section().

    The notes cell is never read or written. A real run writes the
    `voyager2` section and a test run its `voyager2_test` section; the
    registry logs the old and new text of every change in events.csv.

    Returns:
        True when the fact changed.
    """
    text = run_notes_text(notes, _lib().MAX_TEXT_LENGTH)
    return facts(readable_id, {RUN_NOTES_KEY: text})


def facts_section() -> str:
    """The facts section this run writes: `voyager2_test` for a test run, `voyager2` for a real one."""
    return TEST_SECTION if _test_run else SECTION


def fact_value(readable_id: str, key: str):
    """The current value of one fact of facts_section() for a row, or None when it has none yet.

    Read only: used by tools/sketchfab_publish.py to decide whether a
    survey already carries a sketchfab_url fact before publishing it
    again (skipped unless --force), without needing the facts() setter's
    own write path.

    Returns:
        The value as the registry stores it (text or a number), or None
        when the row carries no such fact in this section.
    """
    for line in _lib().facts(readable_id=readable_id, section=facts_section()):
        if line.get("key") == key:
            value = line.get("value")
            return value if value not in (None, "") else None
    return None


def finished_voyager2_rows() -> list:
    """Every registry row whose Voyager 2 step finished (step2_status "complete"), site order,
    without a timepoint an admin set aside or whose lifted mark no Mark done has checked yet.

    Read only: tools/sketchfab_publish.py's no-argument mode lists every
    survey eligible for a Sketchfab copy this way, the same column
    run_phase2.py's own finish() writes on a real run.
    """
    reg = _lib()
    rows = [r for r in reg.load() if (r.get("step2_status") or "") == STEP2_COMPLETE]
    rows, _left_out = drop_left_out(rows)
    return sorted(rows, key=lambda r: _naming3d.sort_key(r["readable_id"]))


def pending_sketchfab_links() -> list:
    """Every finished Voyager 2 survey with a recorded sketchfab_uploaded_at but no sketchfab_url
    yet, site order: an upload Sketchfab confirmed but whose link this account never resolved
    (review: the lookup runs after Metashape now, since Metashape's own embedded Python has no
    ssl module for an https:// call). tools/sketchfab_publish.py's --resolve-links, with no
    --readable-id, sweeps this list.

    Read only: sketchfab_url and sketchfab_uploaded_at are facts (facts_section()), not registry
    COLUMNS, so each candidate row needs its own fact_value read; finished_voyager2_rows()'s own
    step2_status filter keeps that to the surveys that could ever have been published at all,
    not every row in the registry.
    """
    candidates = finished_voyager2_rows()
    return [r for r in candidates if fact_value(r["readable_id"], "sketchfab_uploaded_at")
           and not fact_value(r["readable_id"], "sketchfab_url")]


def published_sketchfab_rows() -> list:
    """Every finished Voyager 2 survey with a recorded sketchfab_uploaded_at, site order,
    whether or not its own link ever resolved: tools/sketchfab_publish.py's --update-metadata,
    with no --readable-id, PATCHes this whole list (its own title, description, tags, shading and
    background always; orientation only where one is computed), since every one of them is
    already a real model on the account regardless of how its own row facts read.
    """
    candidates = finished_voyager2_rows()
    return [r for r in candidates if fact_value(r["readable_id"], "sketchfab_uploaded_at")]


def facts(readable_id: str, values: dict, links=None, units=None) -> bool:
    """Record this run's facts for one row, in facts_section() (the only write a test run makes).

    Returns:
        True when the sidecar changed.

    Raises:
        TypeError, ValueError, KeyError: from the shared validation.
    """
    return _lib().set_facts(readable_id, facts_section(), values, actor=ACTOR, links=links, units=units)


def snapshot_step2(readable_id: str, output_folder: str, extra: dict, report_pdf=None,
                   params_yaml=None, manifest=None, settings_yaml=None) -> str:
    """Write snapshots/<id>/step2/ (report, both parameter files, manifest copy, snapshot.yaml with an inventory).

    params_yaml is Voyager 1's analysis_params.yaml as copied into the
    output folder, settings_yaml the voyager2_settings.yaml of the run.

    Never touches step 1's snapshot.yaml or the snapshot_dir cell.

    Returns:
        The step 2 snapshot folder.

    Raises:
        OSError: when a file cannot be copied or written, naming it.
    """
    _real_run_only("a snapshot")
    folder = os.path.join(_lib().SNAPSHOT_ROOT, readable_id, SNAPSHOT_SUBDIR)
    os.makedirs(folder, exist_ok=True)
    for source in (report_pdf, params_yaml, manifest, settings_yaml):
        if source and os.path.isfile(source):
            shutil.copy2(source, os.path.join(folder, os.path.basename(source)))
    inventory = []
    for root, _dirs, files in os.walk(output_folder):
        for name in files:
            path = os.path.join(root, name)
            if not os.path.islink(path):
                inventory.append({"path": os.path.relpath(path, output_folder), "bytes": os.path.getsize(path)})
    data = {"captured_at": _lib().now(), "readable_id": readable_id, "folder": output_folder}
    data.update(extra)
    data["file_inventory"] = sorted(inventory, key=lambda item: item["path"])
    with open(os.path.join(folder, SNAPSHOT_FILE), "w", encoding="utf-8") as handle:
        yaml.safe_dump(data, handle, sort_keys=False, allow_unicode=True)
    return folder


def real_turn_holding(ids) -> str | None:
    """The sentence naming a real Voyager 2 turn that holds any of `ids`, else None. Read only.

    A real turn holds a row while it carries a voyager2 reservation or reads
    step 2 running; a test run waits for it, so a test never interleaves with
    the real record (registry decision record 0011).
    """
    reg = _lib()
    wanted = set(ids or ())
    for line in reg.facts(section=reg.VOYAGER2_FACT_SECTION):
        holder = (line.get("value") or "").strip()
        if line.get("readable_id") in wanted and line.get("key") == reg.RESERVED_BY_KEY and holder:
            return f"{line['readable_id']} is reserved by Voyager 2 turn {holder}"
    for rid in ids or ():
        if ((reg.get(rid) or {}).get("step2_status") or "") == STEP2_RUNNING:
            return f"{rid} reads step 2 running"
    return None


def tally_size_gb(path: str) -> float:
    """GB (two decimals) of every regular file under `path`, through the shared tally."""
    return _lib().tally_size_gb(path)


def run_is_live(readable_id: str) -> bool:
    """True when a live process holds the row's processing lock."""
    current = row(readable_id)
    return bool(current) and _lib().run_is_live(current)
