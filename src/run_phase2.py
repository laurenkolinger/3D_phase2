#!/usr/bin/env python3
"""
run_phase2.py - Interactive CLI runner for 3D Phase 2 processing.

Handles automatic scaling (step2) and dual model export with
orthomosaic generation (step3). Designed to be re-run safely after
manual scaling interventions.

Usage:
    python src/run_phase2.py
    python src/run_phase2.py --project /path/to/project_dir
"""

import argparse
import csv
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

# ---------------------------------------------------------------------------
# VICARIUS logging integration
# ---------------------------------------------------------------------------
VICARIUS_ROOT = os.environ.get("VICARIUS_ROOT", "/mnt/vicarius_drive/vicarius")
sys.path.insert(0, os.path.join(VICARIUS_ROOT, "_logging", "src"))
try:
    from vicarius_log import get_log

    VICARIUS_LOGGING = True
except ImportError:
    VICARIUS_LOGGING = False

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
SRC_DIR = Path(__file__).resolve().parent  # github_repo/src/
GITHUB_REPO_DIR = SRC_DIR.parent  # github_repo/
MODULE_DIR = GITHUB_REPO_DIR.parent  # modules/3D_phase2/

# Metashape detection paths (ordered)
METASHAPE_SEARCH_PATHS = [
    "/home/bizon/applications/metashape-pro_2_2_2_amd64/metashape-pro/metashape",
]

# Cooperative-pause contract. A step (step2/step3) that sees the pause sentinel
# exits with this code; we translate that into a PipelinePaused so main() can
# stop the pipeline gracefully and propagate PAUSE_EXIT_CODE to the VICARIUS
# runner (which records the run as "paused", not "failed"). Re-running resumes.
PAUSE_EXIT_CODE = 42


class PipelinePaused(Exception):
    """Raised when a step exits because a pause was requested."""

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def banner(text: str) -> None:
    """Print a section banner."""
    print()
    print("=" * 60)
    print(f"  {text}")
    print("=" * 60)


def detect_metashape() -> str:
    """Find the Metashape executable. Returns path or raises RuntimeError."""
    env_path = os.environ.get("METASHAPE_PATH")
    if env_path and os.path.isfile(env_path) and os.access(env_path, os.X_OK):
        return env_path

    for path in METASHAPE_SEARCH_PATHS:
        if os.path.isfile(path) and os.access(path, os.X_OK):
            return path

    found = shutil.which("metashape")
    if found:
        return found

    print("\nMetashape Pro executable not found automatically.")
    print("Set $METASHAPE_PATH or provide the path below.")
    user_path = input("Metashape executable path: ").strip().strip("'\"")
    if user_path and os.path.isfile(user_path):
        return user_path

    raise RuntimeError(
        "Metashape Pro not found. Install it or set $METASHAPE_PATH."
    )


def validate_project_dir(project_dir: Path) -> dict:
    """Validate that PROJECT_DIR has the required structure from Phase 1.

    Returns dict with paths to key files/dirs, or raises ValueError.
    """
    errors = []

    psxraw_dir = project_dir / "processing" / "psxraw"
    if not psxraw_dir.exists():
        errors.append(f"Missing: {psxraw_dir}")

    params_file = project_dir / "analysis_params.yaml"
    if not params_file.exists():
        errors.append(f"Missing: {params_file}")

    # Find tracking CSV
    csv_files = list(project_dir.glob("status_*.csv"))
    if not csv_files:
        errors.append(f"No status_*.csv tracking file found in {project_dir}")

    # Check for PSX files
    if psxraw_dir.exists():
        psx_files = list(psxraw_dir.glob("*.psx"))
        if not psx_files:
            errors.append(f"No .psx files found in {psxraw_dir}")

    if errors:
        raise ValueError(
            "PROJECT_DIR validation failed:\n  " + "\n  ".join(errors)
            + "\n\nMake sure Phase 1 has been run on this project first."
        )

    return {
        "psxraw_dir": psxraw_dir,
        "params_file": params_file,
        "csv_file": csv_files[0] if csv_files else None,
    }


def read_tracking_status(csv_file: Path) -> list:
    """Parse the tracking CSV and return a list of model status dicts."""
    models = []
    with open(csv_file, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            models.append({
                "model_id": row.get("Model ID", "").strip(),
                "step1_complete": row.get("Step 1 complete", "").strip().lower() == "true",
                "step2_complete": row.get("Step 2 complete", "").strip().lower() == "true",
                "step3_complete": row.get("Step 3 complete", "").strip().lower() == "true",
                "scale": row.get("Scale", "").strip(),
                "scale_error": row.get("Scale Error (m)", "").strip(),
            })
    return models


def print_status_summary(models: list) -> dict:
    """Print a formatted status summary and return counts."""
    total = len(models)
    step1_done = sum(1 for m in models if m["step1_complete"])
    scale_pass = sum(1 for m in models if m["scale"] == "PASS")
    scale_fail = sum(1 for m in models if m["scale"] == "FAIL")
    scale_done = sum(1 for m in models if m["scale"] == "DONE")
    scale_none = sum(1 for m in models if m["scale"] == "" and m["step1_complete"])

    print(f"  Total models:          {total}")
    print(f"  Step 1 complete:       {step1_done}")
    print(f"  Scale status:")
    if scale_none > 0:
        print(f"    Needs scaling:       {scale_none}")
    if scale_pass > 0:
        print(f"    PASS (ready for export): {scale_pass}")
    if scale_fail > 0:
        print(f"    FAIL (needs manual fix): {scale_fail}")
    if scale_done > 0:
        print(f"    DONE (already exported): {scale_done}")

    return {
        "total": total,
        "step1_done": step1_done,
        "scale_pass": scale_pass,
        "scale_fail": scale_fail,
        "scale_done": scale_done,
        "scale_none": scale_none,
    }


def print_fail_instructions(fail_models: list, project_dir: Path) -> None:
    """Print instructions for manually fixing FAIL models."""
    banner("MODELS REQUIRING MANUAL SCALING")
    print()
    print("  The following models failed automatic scaling:")
    print()
    for m in fail_models:
        error_str = f" (error: {m['scale_error']}m)" if m["scale_error"] else ""
        print(f"    - {m['model_id']}{error_str}")
    print()
    print("  To fix:")
    print(f"  1. Open the PSX file in {project_dir / 'processing' / 'psxraw'}/")
    print("  2. For each failed model chunk:")
    print("     a. Check that coded targets are detected correctly")
    print("     b. Manually position markers if needed")
    print("     c. Add/adjust scale bars with known distances")
    print("     d. Apply the scale transformation")
    print("  3. Save the PSX and close Metashape")
    print(f"  4. Edit the tracking CSV: {project_dir / 'status_*.csv'}")
    print("     Change the 'Scale' column from 'FAIL' to 'PASS' for fixed models")
    print("  5. Re-run this module (3D_phase2) on the same PROJECT_DIR")
    print()


def print_completion_summary(
    project_dir: Path,
    models_before: list,
    models_after: list,
) -> None:
    """Print final completion summary."""
    newly_done = sum(
        1 for m in models_after if m["scale"] == "DONE"
    ) - sum(
        1 for m in models_before if m["scale"] == "DONE"
    )
    remaining_fail = [m for m in models_after if m["scale"] == "FAIL"]
    remaining_pass = [m for m in models_after if m["scale"] == "PASS"]

    banner("PHASE 2 COMPLETE")
    print()
    print(f"  Project: {project_dir}")
    print()
    if newly_done > 0:
        print(f"  Models exported this run: {newly_done}")
        print(f"  Outputs in: {project_dir / 'output'}/")
        print(f"    models/       - Hi-poly and lo-poly OBJ + textures")
        print(f"    orthomosaics/ - Full and tiled orthomosaics")
        print(f"    reports/      - Processing reports (PDF)")
        print(f"    psx/          - Final PSX files (hi-poly + lo-poly)")
        print(f"    frames/       - Moved from processing/")

    if remaining_pass:
        print(f"\n  Models still at PASS (not yet exported): {len(remaining_pass)}")
        for m in remaining_pass:
            print(f"    - {m['model_id']}")

    if remaining_fail:
        print(f"\n  Models still FAIL (need manual fix): {len(remaining_fail)}")
        for m in remaining_fail:
            print(f"    - {m['model_id']} (error: {m['scale_error']}m)")
        print(f"\n  Fix these and re-run 3D_phase2 on {project_dir}")

    if not remaining_fail and not remaining_pass:
        print("\n  All models successfully processed!")

    print()
    print("=" * 60)


def run_step2(project_dir: Path, metashape_path: str) -> None:
    """Run automatic scaling (step 2) via Metashape."""
    banner("STEP 2: Automatic Scaling")
    print()

    venv_packages = project_dir / ".venv" / "lib" / "python3.9" / "site-packages"
    step2_script = SRC_DIR / "step2.py"

    env = os.environ.copy()
    env["PYTHONPATH"] = str(venv_packages)

    cmd = [metashape_path, "-r", str(step2_script), str(project_dir)]
    print(f"  Running: {' '.join(cmd)}")
    print()

    process = subprocess.run(cmd, env=env, cwd=str(GITHUB_REPO_DIR))

    if process.returncode == PAUSE_EXIT_CODE:
        raise PipelinePaused("Step 2 paused at a model boundary")
    if process.returncode != 0:
        raise RuntimeError(f"Step 2 failed with return code {process.returncode}")

    print("\n  Step 2 complete.")


def run_step3(project_dir: Path, metashape_path: str) -> None:
    """Run dual model export and orthomosaics (step 3) via Metashape."""
    banner("STEP 3: Dual Model Export & Orthomosaics")
    print()

    venv_packages = project_dir / ".venv" / "lib" / "python3.9" / "site-packages"
    step3_script = SRC_DIR / "step3.py"

    env = os.environ.copy()
    env["PYTHONPATH"] = str(venv_packages)

    cmd = [metashape_path, "-r", str(step3_script), str(project_dir)]
    print(f"  Running: {' '.join(cmd)}")
    print()

    process = subprocess.run(cmd, env=env, cwd=str(GITHUB_REPO_DIR))

    if process.returncode == PAUSE_EXIT_CODE:
        raise PipelinePaused("Step 3 paused at a model boundary")
    if process.returncode != 0:
        raise RuntimeError(f"Step 3 failed with return code {process.returncode}")

    print("\n  Step 3 complete.")


def create_vicarius_run(purpose: str, study: str) -> Path:
    """Create a VICARIUS run in inprocess/ for metadata tracking."""
    sys.path.insert(0, str(SRC_DIR))
    from init_run import init_run

    run_name = f"run_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir = init_run(
        run_name=run_name,
        module_path=MODULE_DIR,
        purpose=purpose,
        study=study,
    )
    return run_dir


def _handle_pause(exc, start_time, start_event):
    """Log a clean pause and exit with PAUSE_EXIT_CODE (not a failure)."""
    banner("PHASE 2 PAUSED")
    print()
    print(f"  {exc}")
    print(
        "  Re-run 3D_phase2 on the same project to resume "
        "(scaled / exported models are skipped)."
    )
    print()
    if VICARIUS_LOGGING and start_event:
        try:
            log = get_log()
            log.process_end(
                module="3D_phase2",
                status="paused",
                duration_sec=time.time() - start_time,
                parent_event_id=start_event,
                notes=str(exc),
            )
        except Exception:
            pass
    sys.exit(PAUSE_EXIT_CODE)


def main():
    parser = argparse.ArgumentParser(
        description="3D Phase 2: Automatic Scaling + Dual Model Export + Orthomosaics"
    )
    parser.add_argument(
        "--project", "-p", type=Path, help="Project directory path (from Phase 1)"
    )
    parser.add_argument(
        "--purpose",
        type=str,
        default=None,
        help="Run purpose (Commandment VI). When set, the interactive purpose "
        "prompt is skipped — the VICARIUS UI form provides this.",
    )
    parser.add_argument(
        "--study",
        type=str,
        default=None,
        help="Associated study tag (e.g., S2_3D_structure). When set, the "
        "interactive study prompt is skipped.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Skip remaining confirmation prompts. Used by the VICARIUS UI "
        "to run non-interactively when all inputs come from the form.",
    )
    args = parser.parse_args()

    start_time = time.time()

    # ---- Get project path ----
    if args.project:
        project_dir = args.project.expanduser().resolve()
    else:
        banner("3D Phase 2 - Scaling + Export + Orthomosaics")
        print()
        print("This tool will:")
        print("  1. Run automatic scaling on your models (step 2)")
        print("  2. Export hi-poly and lo-poly models (step 3)")
        print("  3. Generate orthomosaics")
        print()
        print("Prerequisites:")
        print("  - Phase 1 must be complete (step 0 + step 1)")
        print("  - Manual straightening step must be done")
        print()
        raw = input("Project directory path (from Phase 1): ").strip().strip("'\"")
        if not raw:
            print("Error: Project directory required.")
            sys.exit(1)
        project_dir = Path(raw).expanduser().resolve()

    # ---- Validate project ----
    print(f"\nValidating project: {project_dir}")
    try:
        project_info = validate_project_dir(project_dir)
    except ValueError as e:
        print(f"\nError: {e}")
        sys.exit(1)
    print("  Project structure valid.")

    # ---- Detect Metashape ----
    print("\nDetecting Metashape installation...")
    metashape_path = detect_metashape()
    print(f"  Found: {metashape_path}")

    # ---- Read current status ----
    banner("CURRENT PROJECT STATUS")
    models_before = read_tracking_status(project_info["csv_file"])
    counts = print_status_summary(models_before)

    if counts["step1_done"] == 0:
        print("\n  No models have completed Step 1. Run Phase 1 first.")
        sys.exit(1)

    # Determine what needs to happen
    needs_step2 = counts["scale_none"] > 0 or counts["scale_fail"] > 0
    has_pass_models = counts["scale_pass"] > 0

    if not needs_step2 and not has_pass_models:
        if counts["scale_done"] == counts["total"]:
            print("\n  All models already fully processed (Scale=DONE). Nothing to do.")
            sys.exit(0)

    # ---- Purpose and study (Commandment VI) ----
    banner("PURPOSE (Commandment VI)")
    if args.purpose:
        purpose = args.purpose.strip()
        print(f"  Purpose (from --purpose): {purpose}")
    elif args.yes:
        # Non-interactive run (UI/CLI flag_map): never prompt. Falls back to
        # the default purpose below. See feedback_no_cli_prompts_in_ui.
        purpose = ""
    else:
        purpose = input("  Why are you running this? ").strip()
    if not purpose:
        purpose = "3D Phase 2 processing"
    if args.study is not None:
        study = args.study.strip()
        if study:
            print(f"  Study (from --study): {study}")
    elif args.yes:
        # Non-interactive run: no study supplied, no prompt.
        study = ""
    else:
        study = input("  Associated study (e.g., S2_3D_structure) [blank=none]: ").strip()

    # ---- Create VICARIUS run ----
    vicarius_run_dir = None
    try:
        vicarius_run_dir = create_vicarius_run(purpose, study)
        print(f"\n  VICARIUS run created: {vicarius_run_dir.name}")
    except Exception as e:
        print(f"\n  Warning: Could not create VICARIUS run: {e}")

    # ---- Symlink project in VICARIUS run ----
    if vicarius_run_dir:
        try:
            project_link = vicarius_run_dir / "outputs" / "project"
            if not project_link.exists():
                os.symlink(str(project_dir), str(project_link))
        except Exception:
            pass

    # ---- Log process start ----
    start_event = None
    if VICARIUS_LOGGING:
        try:
            log = get_log()
            start_event = log.process_start(
                module="3D_phase2",
                purpose=purpose,
                study=study if study else None,
                inputs=[str(project_dir)],
            )
        except Exception as e:
            print(f"  Warning: VICARIUS logging failed: {e}")

    # ---- Run Step 2 (if needed) ----
    if needs_step2:
        try:
            run_step2(project_dir, metashape_path)
        except PipelinePaused as e:
            _handle_pause(e, start_time, start_event)
        except RuntimeError as e:
            print(f"\nERROR: {e}")
            if VICARIUS_LOGGING and start_event:
                try:
                    log = get_log()
                    log.process_end(
                        module="3D_phase2",
                        status="failed",
                        duration_sec=time.time() - start_time,
                        parent_event_id=start_event,
                        notes=str(e),
                    )
                except Exception:
                    pass
            sys.exit(1)

        # Re-read status after step 2
        banner("SCALING RESULTS")
        models_after_step2 = read_tracking_status(project_info["csv_file"])
        counts = print_status_summary(models_after_step2)
    else:
        print("\n  All models already scaled. Skipping Step 2.")
        models_after_step2 = models_before

    # ---- Handle FAIL models ----
    fail_models = [m for m in models_after_step2 if m["scale"] == "FAIL"]
    pass_models = [m for m in models_after_step2 if m["scale"] == "PASS"]

    if fail_models:
        print_fail_instructions(fail_models, project_dir)

    # ---- Run Step 3 (if PASS models available) ----
    if pass_models:
        if fail_models:
            print(f"  Proceeding with {len(pass_models)} PASS model(s) for export.")
            print(f"  ({len(fail_models)} FAIL model(s) will be skipped.)")
            print()

        try:
            run_step3(project_dir, metashape_path)
        except PipelinePaused as e:
            _handle_pause(e, start_time, start_event)
        except RuntimeError as e:
            print(f"\nERROR: {e}")
            if VICARIUS_LOGGING and start_event:
                try:
                    log = get_log()
                    log.process_end(
                        module="3D_phase2",
                        status="failed",
                        duration_sec=time.time() - start_time,
                        parent_event_id=start_event,
                        notes=str(e),
                    )
                except Exception:
                    pass
            sys.exit(1)
    else:
        if fail_models:
            print("  No PASS models available for Step 3.")
            print("  Fix the FAIL models above and re-run this module.")
        else:
            print("  No models ready for Step 3.")

    # ---- Read final status and print summary ----
    models_after = read_tracking_status(project_info["csv_file"])
    print_completion_summary(project_dir, models_before, models_after)

    # ---- Log completion ----
    elapsed = time.time() - start_time
    newly_done = sum(1 for m in models_after if m["scale"] == "DONE") - sum(
        1 for m in models_before if m["scale"] == "DONE"
    )
    remaining_fail = sum(1 for m in models_after if m["scale"] == "FAIL")

    status = "success" if remaining_fail == 0 else "partial"

    if VICARIUS_LOGGING and start_event:
        try:
            log = get_log()
            log.process_end(
                module="3D_phase2",
                status=status,
                duration_sec=elapsed,
                outputs=[str(project_dir / "output")],
                parent_event_id=start_event,
                notes=f"Exported {newly_done} model(s), {remaining_fail} FAIL remaining",
            )
        except Exception:
            pass

    hours = elapsed / 3600
    if hours >= 1:
        print(f"\n  Total runtime: {hours:.1f} hours")
    else:
        print(f"\n  Total runtime: {elapsed / 60:.1f} minutes")


if __name__ == "__main__":
    main()
