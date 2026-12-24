#!/usr/bin/env python3
"""
Module: tools/probe_own_extent.py
Purpose: Prove, against a real Metashape (never the fake the test suite
    uses), the two claims of plan W1 items 1 and 3 that only real Metashape
    can confirm: (1) a DEM or orthomosaic exported with no region and no
    resolution argument comes out at exactly the resolution and pixel
    count chunk.elevation / chunk.orthomosaic themselves report, so nothing
    was padded, cropped or resampled; (2) once drop_rasters() has removed a
    chunk's orthomosaic and DEM assets, the psx Voyager 2 saves is
    measurably smaller than the working copy was before the removal. It
    runs step2_export.py's own Exporter (scan, build_dem, step_dem,
    step_ortho, drop_rasters, save_psx) on one chunk of a small psx copy,
    the exact methods a real Voyager 2 run uses; this tool adds only the
    independent reading of chunk.elevation / chunk.orthomosaic and the
    before and after bundle sizes, never a second implementation of the
    export calls themselves.
Inputs: --psx (a small copy under SCRATCH_ROOT; this tool mutates its
    working copy in place exactly as a Voyager 2 run does, so it must never
    be pointed at a processing folder on the Shelf, the Edit bench, or
    anything that is not a disposable copy), --chunk-label (the chunk to
    probe), --out (a scratch folder under SCRATCH_ROOT), --params-file
    (a voyagerparams version file; the module defaults when absent).
Outputs: under --out: probe_plan.json (what --run launches Metashape
    with), probe_report.json and probe_report.txt (one line per check,
    pass or fail, with the numbers measured), the DEM and orthomosaic
    export this chunk produces, and psx/<stem>_probe.psx (a new file; the
    input psx's bundle is never the one this tool uploads or ships).

Dry by default: without --run this prints the plan and exits 0, importing
neither Metashape nor step2_export.Exporter. --run checks the GPU right of
way unconditionally (run_phase2.py checks it only for a GPU run; every
Metashape launch competes with VOYAGER and VEGA for this machine's CPU and
memory too, so this probe checks it regardless of --cpu-only), then
launches itself under Metashape exactly as run_phase2.py launches
step2_export.py (-r, -platform offscreen). This tool is for a person to
run by hand after that check and Lauren's own order; no other VICARIUS
code calls it (plan W1, "Then").
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import code_record  # noqa: E402
import locations  # noqa: E402
import params as params_mod  # noqa: E402
import run_phase2  # noqa: E402
import step2_export  # noqa: E402

# The only place this tool works: the module's scratch folder (locations.scratch_root()).
SCRATCH_ROOT = locations.scratch_root()
SCALE_UTILS_REL = ("modules", "3D_phase_1", "github_repo", "src")
PROBE_RUN_ID_PREFIX = "probe_own_extent"
STAMP = "%Y%m%d-%H%M%S"
AST = timezone(timedelta(hours=-4))
PLAN_NAME = "probe_plan.json"
REPORT_JSON = "probe_report.json"
REPORT_TXT = "probe_report.txt"
NEVER_PAUSES = ".never_pauses"
# This tool does not judge scale accuracy (no scale bar need be within any
# limit for the export and removal checks it runs), so these are wide
# enough that _scale_numbers() never reports a class it has to explain.
PLACEHOLDER_LIMITS = {"scale_mm": 1_000.0, "scale_pct": 1_000.0, "spread_mm": 1_000.0,
                      "settings_saved_at": None, "settings_saved_by": None}


class ProbeRefusal(RuntimeError):
    """A probe run this tool will not start; the message is the sentence a person reads."""


def now_ast_stamp() -> str:
    """Now in Atlantic Standard Time, compact (STAMP)."""
    return datetime.now(AST).strftime(STAMP)


def _under_scratch(path: Path, flag: str) -> Path:
    """`path` resolved, refused unless it sits under SCRATCH_ROOT.

    Raises:
        ProbeRefusal: for a path outside SCRATCH_ROOT.
    """
    resolved = path.resolve()
    try:
        resolved.relative_to(SCRATCH_ROOT)
    except ValueError:
        raise ProbeRefusal(f"{flag} {resolved} is not under {SCRATCH_ROOT}; this tool only ever "
                           f"runs on a small disposable copy there, never on a processing folder, the "
                           f"Shelf or the Edit bench") from None
    return resolved


def build_parser() -> argparse.ArgumentParser:
    """The command line: the outer launcher's flags, plus --metashape-plan for the inner, Metashape-side call."""
    p = argparse.ArgumentParser(
        description="Probe real Metashape for Voyager 2's own-extent export and raster-removal claims.")
    p.add_argument("--psx", help="a small psx copy under " + str(SCRATCH_ROOT))
    p.add_argument("--chunk-label", help="the chunk (readable id) to probe")
    p.add_argument("--out", help="a scratch folder under " + str(SCRATCH_ROOT) + " for the report and exports")
    p.add_argument("--params-file", default="", help="a voyagerparams version file; the module defaults when absent")
    p.add_argument("--run", action="store_true",
                   help="actually launch Metashape, after the GPU right-of-way check; without it, only the "
                        "plan is printed")
    p.add_argument("--metashape-plan", default="",
                   help=argparse.SUPPRESS)  # internal: this tool relaunching itself under Metashape
    return p


def plan_for(psx: Path, chunk_label: str, out: Path, params_file: str) -> dict:
    """The step2_export.Exporter plan this probe runs: one chunk, the module's real export parameters.

    Raises:
        ProbeRefusal: when the parameter file is invalid.
    """
    root = run_phase2.locations.vicarius_root()
    scale_utils_dir = root.joinpath(*SCALE_UTILS_REL)
    try:
        params, _version = params_mod.load(params_file or None)
    except params_mod.ParamsError as exc:
        raise ProbeRefusal(str(exc)) from exc
    return {"psx": str(psx), "processing_folder": str(psx.parent), "output_folder": str(out),
            "ids": [chunk_label], "params": params, "limits": dict(PLACEHOLDER_LIMITS),
            "run_id": f"{PROBE_RUN_ID_PREFIX}_{now_ast_stamp()}", "run_folder": str(out), "run_kind": "test",
            "scale_utils_dir": str(scale_utils_dir), "force": True,
            "pause_sentinel": str(out / NEVER_PAUSES), "gpu_mask": 0,
            "psx_out": str(out / "psx" / (psx.stem + "_probe.psx"))}


def write_report(out: Path, findings: dict) -> None:
    """probe_report.json (the findings dict) and probe_report.txt (one pass or fail line per check,
    then the informative numbers (bundle_bytes_before_removal, delivered_psx_bytes) for a person to
    read: whether the delivered psx is actually smaller is conclusive only against real Metashape,
    which does not fake-simulate a bundle folder's byte size, so it is reported, not gated on)."""
    (out / REPORT_JSON).write_text(json.dumps(findings, indent=2) + "\n", encoding="utf-8")
    lines = [f"VOYAGER 2 own-extent probe: chunk {findings['chunk_label']}"]
    for check in findings["checks"]:
        lines.append(f"{'PASS' if check['ok'] else 'FAIL'} {check['name']}: {check['detail']}")
    for key in ("bundle_bytes_before_removal", "delivered_psx_bytes"):
        if key in findings:
            lines.append(f"{key}: {findings[key]:,}")
    (out / REPORT_TXT).write_text("\n".join(lines) + "\n", encoding="utf-8")


def run_inside_metashape(plan_path: str) -> int:
    """Run the probe's checks against the real Metashape module; write the report; return the exit code.

    Returns:
        0 when every check passed, 1 when any failed or raised.
    """
    with open(plan_path, encoding="utf-8") as handle:
        plan = json.load(handle)
    out = Path(plan["output_folder"])
    out.mkdir(parents=True, exist_ok=True)
    ms = importlib.import_module("Metashape")
    findings = probe_checks(ms, plan)
    write_report(out, findings)
    ok = all(check["ok"] for check in findings["checks"])
    print(f"VOYAGER 2 probe: {sum(1 for c in findings['checks'] if c['ok'])}/{len(findings['checks'])} "
          f"checks passed; report in {out}")
    return 0 if ok else 1


def probe_checks(ms, plan: dict) -> dict:
    """Scan, build and export the DEM and orthomosaic, then drop and save; the findings of every check.

    Mutates the working copy at plan["psx"] in place (build_dem and
    build_ortho checkpoint it, exactly as a real run does); saves the
    delivered psx to plan["psx_out"], a new file, never back over
    plan["psx"].
    """
    exporter = step2_export.Exporter(ms, plan)
    label = plan["ids"][0]
    findings = {"chunk_label": label, "checks": []}

    def record(name: str, ok: bool, detail: str) -> None:
        findings["checks"].append({"name": name, "ok": bool(ok), "detail": detail})

    mode = exporter.resume_mode()
    exporter.mark_unfinished(mode)
    exporter.open_document()
    chunks = exporter.chunks_by_id()
    chunk = chunks[label]
    scale_utils_dir = plan["scale_utils_dir"]
    if scale_utils_dir not in sys.path:
        sys.path.insert(0, scale_utils_dir)
    scale_utils = importlib.import_module("scale_utils")
    findings["region_extent"] = exporter._region_extent(chunk)

    try:
        exporter.scan(label, chunk, scale_utils)
    except step2_export.ChunkFailed as exc:
        record("scan", False, f"the chunk could not be scanned: {exc}")
        return findings

    _probe_dem(exporter, chunk, label, mode, record)
    _probe_ortho(exporter, chunk, label, mode, findings, record)
    _probe_removal(exporter, plan, findings, record)
    return findings


def _probe_dem(exporter, chunk, label: str, mode: str, record) -> None:
    """Item 1 for the DEM: build and export it, then compare the export against chunk.elevation directly."""
    try:
        exporter.build_dem(label, chunk, mode)
        dem = exporter.step_dem(label, chunk)
    except (step2_export.ChunkFailed, OSError, ValueError) as exc:
        record("item1_dem_no_resample", False, f"the DEM build or export raised {type(exc).__name__}: {exc}")
        return
    live = (chunk.elevation.resolution, int(chunk.elevation.width), int(chunk.elevation.height))
    exported = (dem["resolution_m"], dem["width_px"], dem["height_px"])
    record("item1_dem_no_resample", exported == live,
          f"exported {exported[0]} m/px, {exported[1]}x{exported[2]} px; chunk.elevation reads "
          f"{live[0]} m/px, {live[1]}x{live[2]} px")


def _probe_ortho(exporter, chunk, label: str, mode: str, findings: dict, record) -> None:
    """Item 1 for the orthomosaic: build and export it, then compare the export against chunk.orthomosaic directly."""
    try:
        ortho = exporter.step_ortho(label, chunk, mode)
    except (step2_export.ChunkFailed, OSError, ValueError) as exc:
        record("item1_ortho_no_resample", False, f"the orthomosaic build or export raised {type(exc).__name__}: {exc}")
        return
    live = (chunk.orthomosaic.resolution, int(chunk.orthomosaic.width), int(chunk.orthomosaic.height))
    exported = (ortho["resolution_m"], ortho["width_px"], ortho["height_px"])
    record("item1_ortho_no_resample", exported == live,
          f"exported {exported[0]} m/px, {exported[1]}x{exported[2]} px; chunk.orthomosaic reads "
          f"{live[0]} m/px, {live[1]}x{live[2]} px")
    findings["exported_ortho_extent"] = ortho["extent"]


def _probe_removal(exporter, plan: dict, findings: dict, record) -> None:
    """Item 3: drop_rasters() genuinely clears the chunk's assets; the before and after bundle sizes.

    The pass or fail gate is the logical signal save_psx() already computes
    (holds_rasters, and drop_rasters()'s own note when it could not
    remove); whether the delivered psx is actually smaller in bytes is
    recorded in findings for a person to read, never gated on here, since
    the fake Metashape this tool's own tests run against does not model a
    bundle folder's byte size at all, only real Metashape does.
    """
    bundle = os.path.splitext(plan["psx"])[0] + ".files"
    findings["bundle_bytes_before_removal"] = step2_export.bundle_bytes(bundle, skip_rasters=False)
    drop_note = exporter.drop_rasters()
    saved = exporter.save_psx()
    findings["delivered_psx_bytes"] = saved["bytes"]
    removed = not saved["holds_rasters"] and not drop_note
    record("item3_assets_removed", removed,
          f"holds_rasters={saved['holds_rasters']}"
          + (f"; drop_rasters reported: {drop_note}" if drop_note else "; drop_rasters removed them cleanly"))


def launch_under_metashape(plan: dict, out: Path) -> int:
    """Write the plan, check the GPU right of way, then launch this file under Metashape exactly as run_phase2.py does.

    Raises:
        ProbeRefusal: when Metashape cannot be found.
    """
    plan_path = out / PLAN_NAME
    out.mkdir(parents=True, exist_ok=True)
    plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    run_phase2._check_gpu_right_of_way()
    try:
        metashape = run_phase2.detect_metashape()
    except run_phase2.Refusal as exc:
        raise ProbeRefusal(str(exc)) from exc
    env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
    cmd = [metashape, "-r", str(Path(__file__).resolve()), "-platform", "offscreen",
          "--metashape-plan", str(plan_path)]
    print("Running: " + " ".join(cmd))
    completed = subprocess.run(cmd, env=env, cwd=str(SRC_DIR), stdin=subprocess.DEVNULL)
    return completed.returncode


def cli_entry(args) -> int:
    """Validate, print the dry plan, or (with --run) launch Metashape; return the exit code.

    Raises:
        ProbeRefusal: for a missing flag or a path outside SCRATCH_ROOT.
    """
    if not (args.psx and args.chunk_label and args.out):
        raise ProbeRefusal("--psx, --chunk-label and --out are all required")
    psx = _under_scratch(Path(args.psx), "--psx")
    out = _under_scratch(Path(args.out), "--out")
    if not psx.is_file():
        raise ProbeRefusal(f"--psx {psx} is not a file")
    plan = plan_for(psx, args.chunk_label, out, args.params_file)
    plan["code"] = code_record.block(drive_root=locations.vicarius_root().parent)   # which code probed
    if not args.run:
        print(f"PROBE (dry run): would open {psx}, probe chunk {args.chunk_label}, write the report under {out}.")
        print("Pass --run to launch Metashape for real, after the GPU right-of-way check.")
        print(f"{psx} is mutated in place (its working copy is checkpointed exactly as a Voyager 2 run "
             f"would); never point --psx at anything but a disposable copy under {SCRATCH_ROOT}.")
        return 0
    return launch_under_metashape(plan, out)


def main(argv=None) -> int:
    """Parse the command line and dispatch to the inner (Metashape-side) or outer (launcher) entry.

    Returns:
        0 when every probed check passed (or a dry run printed its plan),
        1 when a probed check failed, 3 when this tool refuses to start.
    """
    args = build_parser().parse_args(argv)
    try:
        if args.metashape_plan:
            return run_inside_metashape(args.metashape_plan)
        return cli_entry(args)
    except ProbeRefusal as exc:
        print(f"PROBE refused: {exc}", file=sys.stderr)
        return 3


# Metashape's -r runner executes this file with the plan path in sys.argv; the
# script-name test covers a runner that does not set __name__ to "__main__".
if __name__ == "__main__" or os.path.basename(sys.argv[0] if sys.argv else "") == "probe_own_extent.py":
    sys.exit(main())
