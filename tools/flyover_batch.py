#!/usr/bin/env python3
"""
Module: tools/flyover_batch.py
Purpose: The retroactive flyover-video batch tool, for a survey Voyager 2 already finished before
    flyover.enabled existed (the automatic per-survey step stays off until Lauren approves the
    trial look, docs/adr/0009). For each survey it finds the delivered model folder the same way
    tools/sketchfab_publish.py does (resolve_model_folder, reused directly, never reimplemented:
    local staging first, then a verified batch_v2_*/turn*/.../models/<id>/ on the Voyager 2 stage,
    then a read-only Shelf fetch into sketchfab_publish's own fetch root, reused across tools
    rather than fetched twice), the survey's own vigil_manifest.json beside that output folder
    when the model folder is not only a bare fetched copy, and the survey's own real diver
    altitude from its step2 Metashape report (vicarius/_METADATA/3d/snapshots/<id>/step2/
    <id>_step2.pdf, the "Flying altitude" line, read with pdftotext; cm or m, both seen in real
    reports), falling back to flyover3d_path.DEFAULT_DIVER_ALTITUDE_M with a logged note when the
    report, the line, or pdftotext itself is missing. A survey of the new places
    (sketchfab_publish.is_product_survey) is rendered only once a person approved it in ATLAS, from
    the high model of its sealed product folder, which is only read (design R6). Each survey then
    launches src/flyover.py
    exactly once, its own Blender subprocess (nice 19, CUDA_VISIBLE_DEVICES empty, both already
    flyover.py's own defaults; --threads cores / --parallel / 2, floored at 1, so --parallel
    concurrent renders never oversubscribe this box's own cores), at 1920 by 1080, 30 fps (the
    module's own fixed frame rate, flyover3d_path.FPS, not a flag). Runs under an ordinary Python,
    never Metashape's or Blender's own.
Inputs: --readable-id (repeatable, or comma separated; required, this tool never sweeps every
    finished survey on its own, since a retroactive batch across all of them is an expensive,
    long-running operation an operator should always name explicitly), --parallel (how many
    surveys render at once, default 4), --force (render again even if <id>_flyover.mp4 already
    exists).
Outputs: <workbench>/flyover/<readable_id>/<readable_id>_flyover.mp4 (the folder beside the Voyager 2
    stage, locations.stage_root()'s parent, so it follows the driver's config/nas.yaml), a result JSON
    (<readable_id>_flyover_result.json, flyover.py's own --result-json output), flyover.py's own
    raw stdout and stderr (flyover_subprocess.log) and this tool's own log (flyover_batch.log),
    every line signed LO: an operator tool, run by Lauren or on her behalf, never silently. Never
    writes the NAS and never writes into a sealed folder: every output sits in the local Workbench,
    the same root the Voyager 2 and Sketchfab stages are siblings of. Exit 0 when every survey rendered or was skipped; 1 when any
    survey failed or was refused; 3 when the whole run is refused before anything started (no
    --readable-id, a bad voyagerparams default, or the registry rows cannot be read).
Environment: needs flyover.interpreter (the vicarius-tagfab conda environment by default) and
    flyover.blender (/snap/bin/blender by default) from config/voyager2_defaults.yaml, and
    pdftotext (poppler-utils) for the diver-altitude lookup; a survey whose step2 report or
    pdftotext itself is missing still renders, at the module's own default altitude, with a note.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

SRC = Path(__file__).resolve().parents[1] / "src"
TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(TOOLS))

import code_record  # noqa: E402
import flyover  # noqa: E402
import flyover3d_path  # noqa: E402
import locations  # noqa: E402
import params as params_mod  # noqa: E402
import registry_client  # noqa: E402
import sketchfab_publish  # noqa: E402 (resolve_model_folder, reused, never reimplemented)

AST = timezone(timedelta(hours=-4))
EXIT_OK = 0
EXIT_FAILED = 1
EXIT_REFUSED = 3

OUTPUT_WIDTH_PX = 1920
OUTPUT_HEIGHT_PX = 1080
DEFAULT_PARALLEL = 4
# The local Workbench, never the NAS (CLAUDE.md: "Nothing frequent on the synced drive"; this is a
# one-shot batch tool, not a frequent writer, but its own output is still real data, which lives
# on the NAS only once Lauren deposits it there herself, "Make the tools, not the product"). The
# folder is derived from the driver's settings, as tools/sketchfab_publish.py derives its own.
OUTPUT_ENV = "FLYOVER_BATCH_OUTPUT_ROOT"
OUTPUT_SUBFOLDER = "flyover"
RESULT_NAME_SUFFIX = "_flyover_result.json"
SUBPROCESS_LOG_NAME = "flyover_subprocess.log"
LOG_NAME = "flyover_batch.log"
VIGIL_MANIFEST_NAME = "vigil_manifest.json"
SNAPSHOTS_SUBDIR = "snapshots"          # under the TCRMP 3D registry folder, where registry.py writes them
PDFTOTEXT_BIN_DEFAULT = "/usr/bin/pdftotext"
PDFTOTEXT_TIMEOUT_S = 30.0
# Seen in real step2 reports both ways: "68.5 cm" and "1.07 m". The unit is matched, never
# assumed, and converted to metres before use.
FLYING_ALTITUDE_RE = re.compile(r"Flying altitude:\s*([\d.]+)\s*(cm|m)\b", re.IGNORECASE)
# How much longer than flyover.py's own --timeout-s this tool waits for it to exit: flyover.py
# self-cleans on its own inner timeout (killing Blender, then ffmpeg) and returns; this margin is
# only for that return trip, never meant to be the thing that actually bounds a hung render.
OUTER_TIMEOUT_MARGIN_S = 60.0


class ToolRefusal(RuntimeError):
    """One survey cannot be rendered; the message says why. Caught per survey, never fatal to the batch."""


def now_ast() -> str:
    """The current time as YYYY-MM-DD HH:MM AST, for this tool's own console and log lines."""
    return datetime.now(AST).strftime("%Y-%m-%d %H:%M AST")


def output_root() -> Path:
    """<workbench>/flyover: a sibling of the Voyager 2 and Sketchfab stages (locations.stage_root()
    names the Voyager 2 stage directly inside the Workbench, from the driver's config/nas.yaml).
    FLYOVER_BATCH_OUTPUT_ROOT overrides it, for tests.

    Raises:
        locations.LocationError: the driver configuration cannot be read.
    """
    override = os.environ.get(OUTPUT_ENV)
    if override:
        return Path(override)
    return locations.stage_root().parent / OUTPUT_SUBFOLDER


def default_snapshots_root() -> Path:
    """The registry's snapshots folder: <VICARIUS_3D_REGISTRY_ROOT>/snapshots, else
    <VICARIUS_ROOT>/_METADATA/3d/snapshots, the same folder registry.py writes the step2 reports to."""
    registry_root = os.environ.get(locations.REGISTRY_ROOT_ENV)
    base = Path(registry_root) if registry_root else locations.vicarius_root().joinpath(*locations.REGISTRY_REL)
    return base / SNAPSHOTS_SUBDIR


def diver_altitude_from_step2_report(readable_id: str, snapshots_root: Optional[Path] = None,
                                     pdftotext: str = PDFTOTEXT_BIN_DEFAULT, run=None) -> tuple:
    """(diver_altitude_m, note): the survey's own real diver altitude, read from its step2
    Metashape report's own "Flying altitude" line, in whichever unit that report happens to carry
    (cm or m, both seen in real reports); or (flyover3d_path.DEFAULT_DIVER_ALTITUDE_M, a note
    saying why) when the report file is missing, pdftotext cannot be run or exits non-zero, or no
    "Flying altitude" line is found in its text. `note` is empty on success.

    Parameters:
        snapshots_root: the registry's snapshots folder; None means default_snapshots_root().
        run: the command runner; None means subprocess.run (tests pass a stand-in).
    """
    run = run or subprocess.run
    snapshots_root = snapshots_root or default_snapshots_root()
    pdf_path = snapshots_root / readable_id / "step2" / f"{readable_id}_step2.pdf"
    default_note_suffix = f"using the default diver altitude {flyover3d_path.DEFAULT_DIVER_ALTITUDE_M} m"
    if not pdf_path.is_file():
        return flyover3d_path.DEFAULT_DIVER_ALTITUDE_M, f"no step2 report at {pdf_path}; {default_note_suffix}"
    try:
        done = run([pdftotext, "-layout", str(pdf_path), "-"], capture_output=True, text=True, stdin=subprocess.DEVNULL,
                  timeout=PDFTOTEXT_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as exc:
        return (flyover3d_path.DEFAULT_DIVER_ALTITUDE_M,
                f"pdftotext on {pdf_path} could not be run ({exc}); {default_note_suffix}")
    if done.returncode != 0:
        stderr_tail = (done.stderr or "").strip()[-300:]
        return (flyover3d_path.DEFAULT_DIVER_ALTITUDE_M,
                f"pdftotext on {pdf_path} exited {done.returncode} ({stderr_tail}); {default_note_suffix}")
    match = FLYING_ALTITUDE_RE.search(done.stdout or "")
    if not match:
        return (flyover3d_path.DEFAULT_DIVER_ALTITUDE_M,
                f'no "Flying altitude" line found in {pdf_path}; {default_note_suffix}')
    value, unit = float(match.group(1)), match.group(2).lower()
    metres = value / 100.0 if unit == "cm" else value
    return metres, ""


def find_vigil_manifest(model_folder: Path) -> Optional[Path]:
    """vigil_manifest.json beside `model_folder`'s own output folder (models/<id>'s own
    grandparent: ".../turn001/<SITE>_<T#>_3doutput/models/<id>" sits two levels under
    ".../turn001/<SITE>_<T#>_3doutput", where vigil_manifest.json lives), or None when
    `model_folder` is only a Shelf-fetched copy (sketchfab_publish.FETCHED_MODEL_DIRNAME, which
    carries no sibling manifest: fetch_model_folder_from_shelf pulls only the model folder itself)
    or the file is not there (the coordinator's own "when it can be found")."""
    if model_folder.name == sketchfab_publish.FETCHED_MODEL_DIRNAME:
        return None
    candidate = model_folder.parent.parent / VIGIL_MANIFEST_NAME
    return candidate if candidate.is_file() else None


def _model_and_manifest(row: dict, readable_id: str, fetch_root: Path, ssh_run, stage_root) -> tuple:
    """(the OBJ to render, the vigil manifest or None) of one survey.

    A survey of the new places renders the high model of its approved, sealed product folder (read
    only; no manifest is passed, since the sealed folder carries none beside its model); any other
    survey renders the delivered model resolve_model_folder finds, with its manifest when found.

    Raises:
        ToolRefusal: the survey is not approved, its sealed folder fails its manifest, or no model
            is found.
    """
    try:
        lay, places = sketchfab_publish._layout()
        if sketchfab_publish.is_product_survey(row, lay, places):
            folder = sketchfab_publish.approved_product_folder(readable_id, lay, places)
            return (sketchfab_publish.product_model_file(folder, readable_id, sketchfab_publish.HIGH_MODEL_WORD),
                    None)
        model_folder = sketchfab_publish.resolve_model_folder(row, readable_id, fetch_root,
                                                               ssh_run=ssh_run, stage_root=stage_root)
    except sketchfab_publish.ToolRefusal as exc:
        raise ToolRefusal(str(exc)) from exc
    obj_path = model_folder / f"{readable_id}.obj"
    if not obj_path.is_file():
        raise ToolRefusal(f"{readable_id}: no {obj_path}")
    return obj_path, find_vigil_manifest(model_folder)


def render_threads(parallel: int, cpu_count: Optional[int] = None) -> int:
    """cores / `parallel` / 2, floored at 1 (coordinator: "threads = cores / N / 2"): a share of
    this box's own cores that still leaves headroom when `parallel` renders run at once, each its
    own Blender process.

    Parameters:
        cpu_count: this box's own core count; os.cpu_count() by default (tests pass a stand-in; 1
            when the real count cannot be read, so this never divides by an unknown).
    """
    cores = cpu_count if cpu_count is not None else (os.cpu_count() or 1)
    return max(1, cores // parallel // 2)


def process_survey(row: dict, output_root_path: Path, blender: str, interpreter: str, timeout_s: float,
                   threads: int, force: bool, fetch_root: Path, run=None, ssh_run=None,
                   stage_root: Optional[Path] = None, altitude_run=None) -> dict:
    """Render one survey's flyover; never raises, so a bug in one survey can never stop the batch.

    Parameters:
        run: flyover.py's own subprocess runner; None means subprocess.run (tests pass a stand-in).
        ssh_run, stage_root: passed straight through to resolve_model_folder (tests pass stand-ins).
        altitude_run: passed straight through to diver_altitude_from_step2_report (tests pass a
            stand-in).

    Returns:
        {"readable_id", "status" ("rendered", "skipped", "refused", "failed"), "reason", "path"}.
    """
    run = run or subprocess.run
    readable_id = row["readable_id"]
    record = {"readable_id": readable_id, "status": None, "reason": "", "path": None}
    out = output_root_path / readable_id
    try:
        sketchfab_publish.refuse_sealed_output(out, readable_id, "flyover")
    except sketchfab_publish.ToolRefusal as exc:
        record.update(status="refused", reason=str(exc))
        print(f"{now_ast()} LO: refused: {exc}", flush=True)
        return record
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / LOG_NAME
    mp4_path = out / f"{readable_id}_flyover.mp4"
    result_path = out / f"{readable_id}{RESULT_NAME_SUFFIX}"

    def log(message: str) -> None:
        """Print and append one line, signed LO (this tool always acts for Lauren)."""
        line = f"{now_ast()} LO: {message}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    log(code_record.sentence(code_record.block(drive_root=locations.vicarius_root().parent)))
    try:
        if mp4_path.is_file() and mp4_path.stat().st_size > 0 and not force:
            record.update(status="skipped", path=str(mp4_path),
                          reason=f"{mp4_path} already exists; rerun with --force to rebuild it")
            log(f"skipped: {mp4_path} already exists")
            return record
        log("resolving the delivered model folder")
        obj_path, manifest_path = _model_and_manifest(row, readable_id, fetch_root, ssh_run, stage_root)
        log(f"model is {obj_path}")
        log(f"vigil manifest {'found at ' + str(manifest_path) if manifest_path else 'not found'}")
        diver_altitude_m, altitude_note = diver_altitude_from_step2_report(readable_id, run=altitude_run)
        log(altitude_note if altitude_note else f"diver altitude {diver_altitude_m} m, from the step2 report")
        # Review (D3's own pattern in tools/sketchfab_publish.py): an earlier run's result file
        # must never be mistaken for this one's, or a flyover.py crash that writes nothing would
        # leave the previous outcome in place, reported here as though it were this run's own.
        if result_path.exists():
            result_path.unlink()
        command = [interpreter, str(SRC / "flyover.py"), "--out", str(mp4_path), "--readable-id", readable_id,
                  "--result-json", str(result_path), "--blender", blender, "--width", str(OUTPUT_WIDTH_PX),
                  "--height", str(OUTPUT_HEIGHT_PX), "--threads", str(threads),
                  "--nice", str(flyover.BLENDER_NICE_DEFAULT), "--diver-altitude-m", str(diver_altitude_m),
                  "--model", str(obj_path), "--timeout-s", str(timeout_s)]
        if manifest_path:
            command += ["--manifest", str(manifest_path)]
        log(f"running flyover.py (nice {flyover.BLENDER_NICE_DEFAULT}, CUDA_VISIBLE_DEVICES empty "
           f"-- both flyover.py's own defaults, {threads} Blender threads) on {readable_id}")
        env = dict(os.environ)
        outer_timeout = timeout_s + OUTER_TIMEOUT_MARGIN_S
        try:
            done = run(command, capture_output=True, text=True, env=env, timeout=outer_timeout,
                       stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired as exc:
            raise ToolRefusal(f"{readable_id}: flyover.py did not finish within {outer_timeout:.0f} "
                              f"seconds") from exc
        (out / SUBPROCESS_LOG_NAME).write_text((done.stdout or "") + (done.stderr or ""), encoding="utf-8")
        if result_path.is_file():
            outcome = json.loads(result_path.read_text(encoding="utf-8"))
        else:
            tail = (done.stderr or "")[-2000:] or "(no output on stderr)"
            raise ToolRefusal(f"{readable_id}: flyover.py exited {done.returncode} without writing a "
                              f"result: {tail}")
        if outcome.get("error"):
            raise ToolRefusal(f"{readable_id}: {outcome['error']}")
        if not mp4_path.is_file() or mp4_path.stat().st_size == 0:
            raise ToolRefusal(f"{readable_id}: flyover.py reported success but {mp4_path} is missing or empty")
        record.update(status="rendered", path=str(mp4_path), reason=outcome.get("note") or "")
        log(f"rendered: {mp4_path} ({outcome.get('frames')} frames, {outcome.get('seconds')}s, "
           f"source={outcome.get('source')})")
        return record
    except ToolRefusal as exc:
        record.update(status="refused", reason=str(exc))
        log(f"refused: {exc}")
        return record
    except Exception as exc:  # one survey's bug must never stop the batch
        record.update(status="failed", reason=f"unexpected {type(exc).__name__}: {exc}")
        log(f"failed unexpectedly: {exc}")
        return record


def build_parser() -> argparse.ArgumentParser:
    """The command line."""
    parser = argparse.ArgumentParser(description="Retroactively render the looping 3D flyover video for "
                                                 "one or more surveys Voyager 2 already finished.")
    parser.add_argument("--readable-id", action="append", dest="readable_ids", default=[], required=True,
                        help="one survey (repeatable, or comma separated); required, since a retroactive "
                             "batch across every finished survey is an expensive, long-running operation "
                             "this tool never starts on its own")
    parser.add_argument("--parallel", type=int, default=DEFAULT_PARALLEL,
                        help=f"how many surveys render at once, each its own flyover.py and Blender "
                             f"subprocess (default {DEFAULT_PARALLEL}); each gets cores / this / 2 Blender "
                             "threads, floored at 1, so the whole batch stays inside this box's own cores")
    parser.add_argument("--force", action="store_true",
                        help="render again even if <readable_id>_flyover.mp4 already exists")
    return parser


def requested_ids(raw: list) -> list:
    """--readable-id values flattened: each may itself be comma separated."""
    return [piece.strip() for value in raw for piece in value.split(",") if piece.strip()]


def _report(records: list) -> None:
    """Print one line per record: readable_id: status (reason)."""
    print("")
    for record in records:
        suffix = f" ({record['reason']})" if record["reason"] else ""
        print(f"{record['readable_id']}: {record['status']}{suffix}")


def main(argv: Optional[list] = None) -> int:
    """Parse the command line, resolve the rows, render each survey (up to --parallel at once),
    and report; never raises."""
    args = build_parser().parse_args(argv)
    ids = requested_ids(args.readable_ids)
    if not ids:
        print("flyover_batch refused: at least one --readable-id is required", file=sys.stderr)
        return EXIT_REFUSED
    if args.parallel < 1:
        print("flyover_batch refused: --parallel must be 1 or more", file=sys.stderr)
        return EXIT_REFUSED
    try:
        values, _version = params_mod.load(None)
    except params_mod.ParamsError as exc:
        print(f"flyover_batch refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    settings = values["flyover"]
    registry_client.configure(test_run=False)
    try:
        refusal = registry_client.left_out_refusal(ids)
        if refusal:
            print(f"flyover_batch refused: {refusal}", file=sys.stderr)
            return EXIT_REFUSED
        rows = registry_client.rows_for(ids=ids)
    except (KeyError, registry_client.RegistryUnavailable) as exc:
        print(f"flyover_batch refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    out_root = output_root()
    threads = render_threads(args.parallel)
    fetch_root = sketchfab_publish.sketchfab_output_root()

    def _run_one(row: dict) -> dict:
        return process_survey(row, out_root, settings["blender"], settings["interpreter"],
                              settings["timeout_s"], threads, args.force, fetch_root)

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.parallel) as pool:
        records = list(pool.map(_run_one, rows))
    _report(records)
    failed = [r for r in records if r["status"] in ("failed", "refused")]
    return EXIT_FAILED if failed else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
