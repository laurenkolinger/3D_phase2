"""
Step 2: Automatic Scaling and Validation

This script automatically detects coded targets, applies scale bars, and validates
scale accuracy for models that have completed Step 1.

Works on: processing/psxraw/*.psx files
"""

import csv
import datetime
import fcntl
import logging
import os
import socket
import sys

import Metashape
import pandas as pd
from config import (
    DIRECTORIES,
    PROJECT_NAME,
    get_tracking_file,
    get_tracking_files,
    update_tracking,
    get_transect_status,
    PARAMS,
    TIMESTAMP,
)


# Cooperative-pause contract (shared across step1/step2/step3 + run_phaseN.py +
# the VICARIUS runner). The UI / queue drops a sentinel file in the project root
# to request a pause; we honor it only at safe model/PSX boundaries (after the
# tracking CSV is updated and the PSX is saved), then exit with PAUSE_EXIT_CODE
# so the orchestrator treats it as a clean pause rather than a failure.
# Re-running resumes (PASS/DONE models are skipped). Duplicated here rather than
# imported because phase2 has its own venv + src tree (same reason as the lock).
PAUSE_EXIT_CODE = 42
PAUSE_SENTINEL = ".pause_requested"


def pause_requested():
    """True when a pause sentinel file exists in the project root."""
    return os.path.exists(os.path.join(DIRECTORIES["base"], PAUSE_SENTINEL))


def checkpoint_pause(where, save_fn=None):
    """At a safe boundary: if a pause was requested, persist + exit cleanly."""
    if not pause_requested():
        return
    logging.info(f"PAUSE requested - stopping cleanly at boundary: {where}")
    if save_fn is not None:
        try:
            save_fn()
        except Exception as exc:  # pragma: no cover - best-effort flush
            logging.warning(f"pause: save before exit failed: {exc}")
    logging.info(
        "Paused. Re-run this module on the same project to resume "
        "(PASS/DONE models are skipped)."
    )
    sys.exit(PAUSE_EXIT_CODE)


def acquire_project_lock(step_name):
    """Take an exclusive flock on <project>/.processing.lock.

    Mirror of step1.acquire_project_lock. We duplicate the helper here
    rather than import across the module boundary because phase2 has its
    own venv and src tree. See _DOCS/INCIDENT_2026-05_parallel_step1_flc_t6.md.
    """
    lock_path = os.path.join(DIRECTORIES["base"], ".processing.lock")
    lock_fp = open(lock_path, "w")
    try:
        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock_fp.close()
        try:
            with open(lock_path, "r") as f:
                holder = f.read().strip() or "(unknown holder)"
        except Exception:
            holder = "(unknown holder)"
        raise RuntimeError(
            f"Another VICARIUS 3D step is already running for this project.\n"
            f"  Lock file: {lock_path}\n"
            f"  Held by:   {holder}\n"
            f"  Refusing to launch {step_name}."
        )
    stamp = (
        f"pid={os.getpid()} step={step_name} "
        f"host={socket.gethostname()} "
        f"started={datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
    )
    lock_fp.write(stamp)
    lock_fp.flush()
    logging.info(f"Acquired project lock at {lock_path} ({stamp.strip()})")
    return lock_fp


def _read_tracking_rows():
    """Return tracking CSV rows as a list of dicts (header preserved order)."""
    tracking_file = get_tracking_file()
    if not os.path.exists(tracking_file):
        return []
    with open(tracking_file, "r", newline="") as fp:
        reader = csv.DictReader(fp)
        return list(reader)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(os.path.join(DIRECTORIES["logs"], f"step2_autoscale_{PROJECT_NAME}_{TIMESTAMP}.log")),
        logging.StreamHandler()
    ]
)

def find_marker_by_label(chunk, label):
    """
    Find a marker in the chunk by its label.
    
    Args:
        chunk (Metashape.Chunk): The chunk to search in
        label (str): The marker label to find
        
    Returns:
        Metashape.Marker or None: The found marker or None if not found
    """
    for marker in chunk.markers:
        if marker.label == label:
            return marker
    return None

def remove_unlisted_markers(chunk, scale_bars_config):
    """
    Remove all markers except those listed in scale_bars configuration.
    
    Args:
        chunk (Metashape.Chunk): The chunk to clean
        scale_bars_config (list): List of scale bar definitions
        
    Returns:
        int: Number of markers removed
    """
    allowed_labels = set()
    for scale_bar in scale_bars_config:
        allowed_labels.add(scale_bar["start_marker"])
        allowed_labels.add(scale_bar["end_marker"])
    
    markers_to_remove = []
    for marker in chunk.markers:
        if marker.label not in allowed_labels:
            markers_to_remove.append(marker)
    
    if markers_to_remove:
        chunk.remove(markers_to_remove)
        logging.info(f"Removed {len(markers_to_remove)} unlisted markers")
    
    return len(markers_to_remove)

def add_scale_bars_and_calculate_error(chunk, scale_bars_config):
    """
    Add scale bars to chunk and calculate average scale error.
    
    Args:
        chunk (Metashape.Chunk): The chunk to process
        scale_bars_config (list): List of scale bar definitions
        
    Returns:
        tuple: (success: bool, avg_error: float)
    """
    errors = []
    scale_bars_added = 0
    
    for scale_bar_def in scale_bars_config:
        start_marker = find_marker_by_label(chunk, scale_bar_def["start_marker"])
        end_marker = find_marker_by_label(chunk, scale_bar_def["end_marker"])
        
        if start_marker and end_marker:
            scalebar = chunk.addScalebar(start_marker, end_marker)
            scalebar.reference.distance = scale_bar_def["distance"]
            scalebar.reference.accuracy = 0.001
            scalebar.reference.enabled = True
            
            scale_bars_added += 1
            logging.info(f"Added scale bar between {scale_bar_def['start_marker']} and {scale_bar_def['end_marker']} with distance {scale_bar_def['distance']}m")
        else:
            missing = []
            if not start_marker:
                missing.append(scale_bar_def['start_marker'])
            if not end_marker:
                missing.append(scale_bar_def['end_marker'])
            logging.warning(f"Could not find markers: {', '.join(missing)}")
    
    if scale_bars_added == 0:
        logging.error("No scale bars could be added")
        return False, 999.0
    
    logging.info("Applying scale transformation...")
    chunk.updateTransform()
    
    logging.info("Calculating scale errors...")
    for scalebar in chunk.scalebars:
        pos1 = chunk.transform.matrix.mulp(scalebar.point0.position)
        pos2 = chunk.transform.matrix.mulp(scalebar.point1.position)
        
        actual_distance = (pos2 - pos1).norm()
        reference_distance = scalebar.reference.distance
        error = abs(actual_distance - reference_distance)
        
        errors.append(error)
        logging.info(f"Scalebar {scalebar.label}: reference={reference_distance:.4f}m, actual={actual_distance:.4f}m, error={error:.4f}m")
    
    avg_error = sum(errors) / len(errors) if errors else 999.0
    logging.info(f"Average scale error: {avg_error:.6f}m")
    
    return True, avg_error

def process_chunk(chunk, doc, config):
    """
    Process a single chunk for automatic scaling.
    
    Args:
        chunk (Metashape.Chunk): The chunk to process
        doc (Metashape.Document): The document containing the chunk
        config (dict): Configuration parameters
        
    Returns:
        bool: True if successful, False otherwise
    """
    model_id = chunk.label
    
    status = get_transect_status(model_id)
    current_scale = status.get("Scale", "")
    
    if current_scale in ["PASS", "DONE"]:
        logging.info(f"Chunk {model_id} already has Scale={current_scale}, skipping...")
        return True
    
    logging.info(f"Processing chunk: {model_id}")
    
    if not chunk.model:
        logging.error(f"No model found in chunk {model_id}")
        update_tracking(model_id, {
            "Scale": "FAIL",
            "Scale Error (m)": "999.0",
            "Notes": "No model found"
        })
        return False
    
    logging.info("Removing small disconnected components...")
    chunk.model.removeComponents(99)
    
    logging.info("Detecting circular 20-bit coded targets...")
    chunk.detectMarkers(
        target_type=Metashape.TargetType.CircularTarget20bit,
        tolerance=50,
        filter_mask=False
    )
    logging.info(f"Found {len(chunk.markers)} markers after detection")
    
    if config.get("remove_unlisted_markers", True):
        remove_unlisted_markers(chunk, config["scale_bars"])
        logging.info(f"After cleanup: {len(chunk.markers)} markers remaining")
    
    success, avg_error = add_scale_bars_and_calculate_error(chunk, config["scale_bars"])
    
    if not success:
        update_tracking(model_id, {
            "Scale": "FAIL",
            "Scale Error (m)": f"{avg_error:.6f}",
            "Step 2 complete": "True"
        })
        return False
    
    threshold = config.get("scale_error_threshold", 0.009)
    
    if avg_error < threshold:
        logging.info(f"Scale validation PASSED (error {avg_error:.6f}m < threshold {threshold}m)")
        update_tracking(model_id, {
            "Scale": "PASS",
            "Scale Error (m)": f"{avg_error:.6f}",
            "Step 2 complete": "True"
        })
        return True
    else:
        logging.warning(f"Scale validation FAILED (error {avg_error:.6f}m >= threshold {threshold}m)")
        update_tracking(model_id, {
            "Scale": "FAIL",
            "Scale Error (m)": f"{avg_error:.6f}",
            "Step 2 complete": "True"
        })
        return False

def main():
    """Drive step 2 from the tracking CSV, not from os.listdir.

    The 2026-05 FLC T6 incident slipped through the old loop because that
    loop walked `for chunk in doc.chunks` and never noticed when a chunk
    referenced in the tracking CSV was simply absent from the PSX on disk.
    The new flow:
      1. Read the tracking CSV.
      2. For every row with Step 1 complete=True and Scale not in
         (PASS, DONE), look up its recorded PSX path.
      3. Open each PSX once, look up the chunk by label.
      4. If the chunk is missing, mark Scale=MISSING_CHUNK and move on
         (rather than silently doing nothing).
      5. After all PSXs are processed, run a completeness sweep that warns
         on every Step 1 complete row that still has an empty Scale.
    """
    psxraw_dir = DIRECTORIES["psxraw"]

    if not os.path.exists(psxraw_dir):
        logging.error(f"PSX raw directory not found: {psxraw_dir}")
        return

    if not get_tracking_files():
        logging.error("No tracking files found. Run step1.py first.")
        return

    config = PARAMS["processing"]["model_processing"]

    # Take the project lock so step1 and step2 cannot race.
    lock_fp = acquire_project_lock("step2")  # noqa: F841 -- holds the flock

    rows = _read_tracking_rows()
    if not rows:
        logging.error("Tracking CSV is empty; nothing to scale.")
        return

    # Group eligible models by PSX file so we open each PSX exactly once.
    psx_to_models = {}
    skipped_already_done = []
    skipped_no_psx = []
    for row in rows:
        model_id = (row.get("Model ID") or "").strip()
        if not model_id:
            continue
        if row.get("Step 1 complete", "False") != "True":
            continue
        scale = (row.get("Scale") or "").strip()
        if scale in ("PASS", "DONE"):
            skipped_already_done.append((model_id, scale))
            continue
        psx_path = (row.get("PSX file") or "").strip()
        if not psx_path:
            skipped_no_psx.append(model_id)
            logging.warning(
                f"Model {model_id} marked Step 1 complete but PSX file is empty in tracking CSV"
            )
            continue
        psx_to_models.setdefault(psx_path, []).append(model_id)

    if skipped_already_done:
        logging.info(
            f"Skipping {len(skipped_already_done)} model(s) already at Scale=PASS/DONE"
        )

    if not psx_to_models:
        logging.info("No models eligible for step 2 (all PASS/DONE or no PSX file).")
    else:
        logging.info(
            f"Found {len(psx_to_models)} PSX file(s) covering "
            f"{sum(len(v) for v in psx_to_models.values())} model(s) to process"
        )

    for psx_path, model_ids in psx_to_models.items():
        # Pause boundary: the previous PSX was saved + closed here. No open doc.
        checkpoint_pause(f"before PSX {os.path.basename(psx_path)}")

        if not os.path.exists(psx_path):
            logging.error(f"PSX file missing on disk: {psx_path}")
            for model_id in model_ids:
                update_tracking(model_id, {
                    "Scale": "MISSING_PSX",
                    "Scale Error (m)": "999.0",
                    "Notes": f"step2: recorded PSX path does not exist: {psx_path}",
                })
            continue

        logging.info("\n" + "=" * 60)
        logging.info(f"Processing PSX file: {os.path.basename(psx_path)}")
        logging.info(f"  models targeted: {', '.join(model_ids)}")
        logging.info("=" * 60)

        doc = Metashape.Document()
        try:
            doc.open(psx_path, read_only=False, ignore_lock=True)
        except Exception as e:
            logging.error(f"Could not open {psx_path}: {e}")
            for model_id in model_ids:
                update_tracking(model_id, {
                    "Scale": "FAIL",
                    "Scale Error (m)": "999.0",
                    "Notes": f"step2: failed to open PSX: {e}",
                })
            continue

        chunks_by_label = {c.label: c for c in doc.chunks}

        for model_id in model_ids:
            # Pause boundary inside a PSX: prior models in this PSX are scaled
            # in memory only (doc.save runs after the PSX), so flush first so the
            # saved PSX matches the PASS rows already written to the tracking CSV.
            checkpoint_pause(
                f"before model {model_id} in {os.path.basename(psx_path)}",
                save_fn=doc.save,
            )

            chunk = chunks_by_label.get(model_id)
            if chunk is None:
                logging.error(
                    f"No chunk labeled {model_id} in {psx_path}. "
                    f"Available chunks: {sorted(chunks_by_label.keys())}"
                )
                update_tracking(model_id, {
                    "Scale": "MISSING_CHUNK",
                    "Scale Error (m)": "999.0",
                    "Notes": (
                        f"step2: no chunk labeled {model_id} in {psx_path}; "
                        f"Step 1 must be re-run for this model."
                    ),
                })
                continue
            try:
                process_chunk(chunk, doc, config)
            except Exception as e:
                logging.error(f"Error processing chunk {model_id}: {e}")
                import traceback
                traceback.print_exc()
                update_tracking(model_id, {
                    "Scale": "FAIL",
                    "Scale Error (m)": "999.0",
                    "Notes": f"step2 error: {e}",
                })
            # Persist after EVERY model so the saved PSX always matches the
            # PASS/FAIL row process_chunk just wrote to the tracking CSV. step2
            # applies the scale transform in memory; without a save here a crash
            # (or a pause between models) could leave the CSV claiming PASS while
            # the PSX on disk is still unscaled, and step3 would then skip it.
            doc.save()

        logging.info(f"Saved {os.path.basename(psx_path)} with updated scaling")

    # Completeness sweep: every Step 1 complete row should now have a
    # non-empty Scale value. Anything still blank is a silent miss.
    logging.info("Running step 2 completeness sweep...")
    untouched = []
    for row in _read_tracking_rows():
        if row.get("Step 1 complete", "False") != "True":
            continue
        scale = (row.get("Scale") or "").strip()
        if not scale:
            untouched.append(row.get("Model ID"))
    if untouched:
        logging.error(
            f"Step 2 completeness sweep: {len(untouched)} model(s) still have empty Scale: "
            f"{untouched}"
        )
    else:
        logging.info("Step 2 completeness sweep: every Step 1 complete row has a Scale value")

    logging.info("\nStep 2 automatic scaling completed for all models.")

if __name__ == "__main__":
    main()
