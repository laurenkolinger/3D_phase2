"""
Module: artifact_manifest.py
Purpose: The module-central artifact log of Voyager 2: one append-only CSV at
    the module folder (the parent of this clone), one row per product made,
    where it lives and when. A copy of 3D_phase_1's src/manifest.py with this
    module's version; written best effort so a logging failure never costs a
    product, and a failure is always printed. Also writes the platform
    .meta.json sidecar beside a product (T20260422-204004), with the same
    generator the desktop runner's sidecar pass uses
    (vicarius_ui_os/runner.py _emit_sidecars_for_job).
Inputs: one event, or one (path, dataset, run_id) sidecar request, per product.
Outputs: <VICARIUS_ROOT>/modules/3D_phase2/manifest.csv (the module folder
    under VICARIUS_ROOT, so a test run under a scratch root never writes the
    real module's log); <path>.meta.json beside a product.
"""
from __future__ import annotations

import csv
import fcntl
import importlib.util
import logging
import os
from datetime import datetime, timedelta, timezone

import locations

# The module.yaml version, repeated here because this file also loads inside Metashape's Python;
# tests/test_cli_contract.py holds the two equal.
MODULE_VERSION = "1.1.0"
AST = timezone(timedelta(hours=-4))
MANIFEST_NAME = "manifest.csv"
HEADERS = ["timestamp", "module_version", "project", "model_id", "artifact", "action", "path", "details"]

# result["steps"] key (src/step2_export.py run_chunk's run_step calls) to the
# dataset descriptor its file binds to in module.yaml outputs:. A step name
# with no entry here (manual_edit_report) has no declared output and gets no
# sidecar.
STEP_DATASETS = {
    "dem_export": "3D_phase2_dem_rasters",
    "ortho": "3D_phase2_orthomosaics",
    "model_export": "3D_phase2_hipoly_models",
    "markers": "3D_phase2_markers",
    "report": "3D_phase2_reports",
    "preview": "3D_phase2_previews",
}
# The run-wide (not per-timepoint) declared outputs a sidecar also covers.
VIGIL_MANIFEST_DATASET = "3D_phase2_vigil_manifest"
OUTPUT_PSX_DATASET = "3D_phase2_output_psx"
# _METADATA/sidecar/generate.py under VICARIUS_ROOT, resolved the same way
# default_manifest_path() resolves this module's own folder, so a test under
# a scratch root reaches a generator a test fixture links in rather than the
# real one.
SIDECAR_GENERATOR_REL = ("_METADATA", "sidecar", "generate.py")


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


def write_sidecar(path: str, dataset: str, run_id: str) -> bool:
    """Write dataset's platform .meta.json sidecar beside path; best effort, never raises.

    Loads <VICARIUS_ROOT>/_METADATA/sidecar/generate.py by file path, the way
    manualedit.transfers.write_eml_beside loads the EML generator, so this
    module needs no import of the sidecar package and no change to sys.path.

    Per T20260422-204004, a sidecar is never load-bearing: a product file not
    yet there, a descriptor the dictionary does not know, or a generator that
    cannot be loaded or run must never cost the product it describes, so
    every failure is caught and logged here, exactly as the desktop runner's
    own sidecar pass (vicarius_ui_os/runner.py _emit_sidecars_for_job) never
    lets a sidecar failure fail the job it describes.

    Parameters:
        path: the product file the sidecar describes; must already exist.
        dataset: the dataset descriptor name (a file under
            _METADATA/dictionary/datasets/).
        run_id: the run id recorded in the sidecar as job_id.

    Returns:
        True once <path>.meta.json is written. False on any failure, after a
        warning naming the path, the dataset and the exception.
    """
    if not os.path.isfile(path):
        logging.warning("the sidecar target %s does not exist; no sidecar written", path)
        return False
    generator_path = locations.vicarius_root().joinpath(*SIDECAR_GENERATOR_REL)
    try:
        spec = importlib.util.spec_from_file_location("vicarius_sidecar_generate_voyager2", generator_path)
        if spec is None or spec.loader is None:
            raise OSError(f"the sidecar generator at {generator_path} cannot be loaded")
        generator_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(generator_module)
        generator_module.generate_sidecar(path, dataset, job_id=run_id, module=locations.MODULE_NAME)
    except Exception as exc:  # the generator's and the descriptor loader's whole raise surface; never fails the run
        logging.warning("the sidecar for %s (dataset %s) could not be written: %s", path, dataset, exc)
        return False
    return True
