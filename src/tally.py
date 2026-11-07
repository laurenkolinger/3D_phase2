"""
Module: tally.py
Purpose: Turn the per-chunk results step2_export.py wrote into what a reader
    of the output folder and the atlas needs: the alignment spread between
    timepoints, the VIGIL manifest entries, the `voyager2` row facts, and the
    output folder's text files (PROCESSING_FOLDER.txt, voyager2_settings.yaml
    with the Voyager 2 settings the run used, Voyager 1's analysis_params.yaml
    copied unchanged, status.csv with the step 2 columns).
Inputs: the output folder's logs/step2_results/<id>.json files and the run's
    header facts from run_phase2.py.
Outputs: dicts for the manifest and the facts, and the three text files.
"""
from __future__ import annotations

import csv
import io
import json
import os
import shutil

import yaml

import measures
from fileio import atomic_write_text, sha256_of

RESULTS_SUBDIR = os.path.join("logs", "step2_results")
SHA_CACHE = "_sha256_cache.json"   # {path relative to the output folder: {size, mtime_ns, sha256}}
ANALYSIS_PARAMS = "analysis_params.yaml"
SETTINGS_NAME = "voyager2_settings.yaml"
SETTINGS_BLOCK = "voyager2"          # params.BLOCK: the block a version file carries
SETTINGS_RUN_BLOCK = "voyager2_run"
SETTINGS_HEADER = ("# The Voyager 2 settings this run used, written by Voyager 2 into the output folder.\n"
                   "# voyager2_run names the run and where its parameters came from; the voyager2 block is the\n"
                   "# whole parameter set, so this file can be given back to Voyager 2 with --params-file.\n")
MM_PER_M = 1000.0
GB = 1_000_000_000
STATUS_COMPLETE = "Step 2 complete"
STATUS_FAILED = "Step 2 failed"
STATUS_COLUMNS = {  # the inherited step 2 to step 4 columns (25 to 38) this module fills
    "complete": "Step 2 complete", "site": "Step 2 site", "seconds": "Step 2 consolidation time",
    "method": "Step 3 scale method", "scale": "Step 3 scale applied", "ortho": "Step 3 ortho exported",
    "model": "Step 3 model exported", "ortho_seconds": "Step 3 processing time"}
SCALE_METHOD = "re-measured from the chunk's scale bars"
LINK_KEYS = {"ortho": ("ortho", "path"), "report": ("report", "path"),
             "markers_csv": ("markers", "path"), "preview": ("preview", "path")}


def load_results(output_folder: str, ids) -> dict:
    """{readable id: result dict} for every id whose result file exists.

    Raises:
        ValueError: when a result file exists but is not JSON, naming it.
    """
    results = {}
    for readable_id in ids:
        path = os.path.join(output_folder, RESULTS_SUBDIR, readable_id + ".json")
        if not os.path.exists(path):
            continue
        try:
            with open(path, encoding="utf-8") as handle:
                results[readable_id] = json.load(handle)
        except (OSError, ValueError) as exc:
            raise ValueError(f"the result record {path} cannot be read: {exc}") from exc
    return results


def spreads(results: dict, all_ids, sort_key) -> tuple:
    """The alignment reference and {id: (spread mm or None, matched)} for every result.

    The reference is the last timepoint in chronological order among
    `all_ids` (the chunks of the psx), the same default the manual edit's
    align_chunks.py uses.
    """
    reference = sorted(all_ids, key=sort_key)[-1]
    points = {i: r["steps"]["markers"]["alignment_points"] for i, r in results.items()
              if r.get("steps", {}).get("markers")}
    if reference not in points:
        return reference, {i: (None, 0) for i in results}
    measured = measures.alignment_spread_mm(points, reference)
    return reference, {i: measured.get(i, (None, 0)) for i in results}


def _rel(path, output_folder):
    """A product path relative to the output folder, or None."""
    return os.path.relpath(path, output_folder) if path else None


def _step(result: dict, name: str) -> dict:
    """One step record of a result, or an empty dict."""
    return result.get("steps", {}).get(name) or {}


def survey_date(row: dict, naming3d):
    """The survey date "YYYY-MM-DD" from the row's first original video name, or None."""
    names = [n for n in (row.get("original_videos") or "").split(";") if n.strip()]
    parsed = naming3d.parse_video_name(names[0].strip(), variants=naming3d.NAME_VARIANTS) if names else None
    if not parsed:
        return None
    date = parsed["date"]
    return f"{date[:4]}-{date[4:6]}-{date[6:]}"


def ortho_sha256(path: str, output_folder: str) -> str:
    """SHA-256 of an orthomosaic, reused from the cache while its size and modification time are unchanged.

    A tally runs after every resume, and hashing tens of GB of GeoTIFF each
    time is wasted reading; a changed file (any size or mtime difference)
    is hashed again by streaming.

    Raises:
        OSError: when the orthomosaic cannot be read or the cache written.
    """
    cache_path = os.path.join(output_folder, RESULTS_SUBDIR, SHA_CACHE)
    try:
        with open(cache_path, encoding="utf-8") as handle:
            cache = json.load(handle)
    except (OSError, ValueError):
        cache = {}
    if not isinstance(cache, dict):
        cache = {}
    stat = os.stat(path)
    key = os.path.relpath(path, output_folder)
    hit = cache.get(key)
    if isinstance(hit, dict) and hit.get("size") == stat.st_size and hit.get("mtime_ns") == stat.st_mtime_ns \
            and hit.get("sha256"):
        return hit["sha256"]
    digest = sha256_of(path)
    cache[key] = {"size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": digest}
    atomic_write_text(cache_path, json.dumps(cache, indent=2, sort_keys=True) + "\n")
    return digest


MANIFEST_RUN_KEYS = ("run_id", "run_kind", "params_version", "source_psx_mtime")


def _extent(step: dict):
    """The {left, top, right, bottom} a raster step recorded from its world file, or None."""
    extent = step.get("extent")
    return dict(extent) if isinstance(extent, dict) else None


def manifest_entry(result: dict, output_folder: str, date, reference: str, spread: tuple, limits: dict,
                   run=None) -> dict:
    """One timepoint of vigil_manifest.json (schema 2.0.0); streams the orthomosaic through SHA-256.

    Each timepoint carries its own extent and pixel size, read from the
    world files of its own orthomosaic and DEM (ortho_extent and
    ortho_pixel_size, dem_extent and dem_pixel_size, in the chunk world
    frame, metres when the timepoint is scaled; meters_per_pixel and
    dem_meters_per_pixel are null when it is not). `run` names the run that
    built the timepoint (MANIFEST_RUN_KEYS: run_id, run_kind,
    params_version, and source_psx_mtime, the edited psx's save time as ISO
    8601 with the AST offset); a key it lacks is written null.
    """
    run = run or {}
    scan, ortho, dem = result.get("scan", {}), _step(result, "ortho"), _step(result, "dem_export")
    scaled = scan.get("scan_scale_class") != measures.SCALE_NO_BARS
    readable_id = result["id"]
    return {
        "label": readable_id, "date": date,
        "ortho": _rel(ortho.get("path"), output_folder), "ortho_world": _rel(ortho.get("tfw"), output_folder),
        "ortho_bytes": os.path.getsize(ortho["path"]), "ortho_sha256": ortho_sha256(ortho["path"], output_folder),
        "ortho_width_px": ortho.get("width_px"), "ortho_height_px": ortho.get("height_px"),
        "ortho_bigtiff": bool(ortho.get("bigtiff")),
        "ortho_extent": _extent(ortho), "ortho_pixel_size": ortho.get("resolution_m"),
        "meters_per_pixel": ortho.get("resolution_m") if scaled else None,
        "dem": _rel(dem.get("path"), output_folder),
        "dem_width_px": dem.get("width_px"), "dem_height_px": dem.get("height_px"),
        "dem_extent": _extent(dem), "dem_pixel_size": dem.get("resolution_m"),
        "dem_meters_per_pixel": dem.get("resolution_m") if scaled else None,
        "model": _rel(_step(result, "model_export").get("path"), output_folder),
        "markers": _rel(_step(result, "markers").get("path"), output_folder),
        "preview": _rel(_step(result, "preview").get("path"), output_folder),
        "report": _rel(_step(result, "report").get("path"), output_folder),
        "manual_edit_report": _rel(_step(result, "manual_edit_report").get("path"), output_folder),
        "scaled": scaled, "scan_scale_class": scan.get("scan_scale_class"),
        "scale_error_mm": scan.get("scale_error_mm"), "scale_error_pct": scan.get("scale_error_pct"),
        "scale_bars": scan.get("scale_bars"), "align_reference": reference,
        "align_spread_mm": spread[0], "align_markers_matched": spread[1] if spread[0] is not None else None,
        "limits": {"scale_mm": limits["scale_mm"], "scale_pct": limits["scale_pct"],
                   "spread_mm": limits["spread_mm"], "settings_saved_at": limits.get("settings_saved_at")},
        **{key: run.get(key) for key in MANIFEST_RUN_KEYS},
    }


def _folder_gb(step: dict) -> float:
    """GB of the files a step recorded."""
    return round(sum((step.get("files") or {}).values()) / GB, 2)


def _extent_fact(step: dict):
    """A raster step's extent as the JSON text of a fact, or None."""
    extent = _extent(step)
    return json.dumps(extent, sort_keys=True) if extent else None


COVERAGE_DECIMALS = 2  # centimetre precision: the atlas reads this as "max length and width", not a build input


def _coverage_dimensions(scan_extent) -> tuple:
    """(length, width) of a chunk's own-extent footprint: the larger and smaller horizontal span of scan_extent.

    scan_extent is [min_x, min_y, min_z, max_x, max_y, max_z] in world
    metres (step2_export.py's _region_extent); only x and y are
    horizontal, so z (vertical) takes no part. Returns (None, None) when
    there is no extent to measure, or it is not a 6-number list or tuple.
    """
    if not isinstance(scan_extent, (list, tuple)) or len(scan_extent) != 6:
        return None, None
    try:
        min_x, min_y, _, max_x, max_y, _ = scan_extent
        spans = sorted((round(max_x - min_x, COVERAGE_DECIMALS), round(max_y - min_y, COVERAGE_DECIMALS)),
                      reverse=True)
    except TypeError:
        return None, None
    return spans[0], spans[1]


def _sketchfab_facts(result: dict) -> dict:
    """The sketchfab_* facts of one timepoint's Sketchfab copy step, null when it never ran.

    sketchfab_colour_check is "pass" or "fail" (never a bare bool: the registry stores text
    or numbers only, the same rule tone_held_back follows); the full comparison, every
    channel's mean and percentiles, stays in the colour check JSON beside the delivered
    files (src/sketchfab_copy.py's own record), not duplicated here.
    """
    step = _step(result, "sketchfab")
    check = step.get("colour_check") if isinstance(step.get("colour_check"), dict) else None
    return {"sketchfab_url": step.get("sketchfab_url"), "sketchfab_uid": step.get("sketchfab_uid"),
            "sketchfab_uploaded_at": step.get("sketchfab_uploaded_at"), "sketchfab_faces": step.get("faces"),
            "sketchfab_texture_px": step.get("texture_px"),
            "sketchfab_colour_check": ("pass" if check["passed"] else "fail") if check else None}


def row_facts(result: dict, reference: str, spread: tuple, run: dict) -> tuple:
    """(facts, links, units) of the `voyager2` section for one timepoint.

    Parameters:
        result: the chunk's result record.
        reference, spread: from spreads().
        run: run-level facts (run_kind, test_source, compute, resolution_mode, psx path and size).
    """
    scan, ortho, dem, model = (result.get("scan", {}), _step(result, "ortho"), _step(result, "dem_export"),
                               _step(result, "model_export"))
    markers, colour = _step(result, "markers"), _step(result, "colour_correction")
    curve = colour.get("curve") if isinstance(colour.get("curve"), dict) else None
    before = colour.get("before") if isinstance(colour.get("before"), dict) else None
    facts = {k: scan.get(k) for k in ("scan_scale_class", "scale_error_mm", "scale_error_pct", "scale_bars",
                                      "scale_error_ppm", "scan_area_m2", "mesh_triangles",
                                      "scan_dem_mm_per_pix")}
    facts["scan_extent"] = json.dumps(scan.get("scan_extent")) if scan.get("scan_extent") else None
    facts.update(run["facts"])
    facts.update({
        "align_reference": reference, "align_spread_mm": spread[0], "align_markers_matched": spread[1],
        "dem_source": dem.get("source"),
        "dem_resolution_mm": round(dem["resolution_m"] * MM_PER_M, 4) if dem else None,
        "ortho_resolution_mm": round(ortho["resolution_m"] * MM_PER_M, 4) if ortho else None,
        "ortho_width_px": ortho.get("width_px"), "ortho_height_px": ortho.get("height_px"),
        "ortho_extent": _extent_fact(ortho), "dem_extent": _extent_fact(dem),
        "dem_width_px": dem.get("width_px"), "dem_height_px": dem.get("height_px"),
        "dem_gb": _folder_gb(dem), "ortho_gb": _folder_gb(ortho), "models_gb": _folder_gb(model),
        "dem_export_seconds": dem.get("seconds"), "ortho_seconds": (ortho.get("build_seconds") or 0) +
        (ortho.get("seconds") or 0) if ortho else None, "model_export_seconds": model.get("seconds"),
        # The exported texture image count (one file per atlas page), counted by step_model()
        # after the export wrote them; the chunk's texture TYPE count at scan time (almost
        # always 1) is not the page count, so this is never read from the scan step.
        "scan_texture_pages": model.get("texture_files"),
        "markers_exported": markers.get("markers_exported"), "markers_in_ortho": markers.get("markers_in_ortho"),
        # The survey's one brightness and contrast correction (src/texture_tone.py, applied by
        # tools/texture_tone_apply.py): null when colour_correction is switched off. tone_held_back is
        # true when the chosen curve changes nothing (a guard would otherwise be broken, or the survey
        # has no tonal range); the full curve and measured percentiles live in tone.json beside the
        # delivered files (colour/<id>_tone.json), not fully duplicated here.
        "tone_exposure_stops": curve["exposure_stops"] if curve else None,
        "tone_contrast_factor": curve["contrast_factor"] if curve else None,
        # The registry stores text or numbers, never a bool: "true" or "false", as edit_after_step1 does.
        "tone_held_back": None if colour.get("held_back") is None else ("true" if colour["held_back"] else "false"),
        "tone_low": before.get("low") if before else None,
        "tone_median": before.get("median") if before else None,
        "tone_high": before.get("high") if before else None,
    })
    facts.update(_sketchfab_facts(result))
    # Additive coverage facts (survey-4 T20261104-170423, data part): no new measurement, only a
    # plainer name and a derived span the atlas can show without a reader having to parse
    # scan_extent or know which of its six numbers is which.
    facts["coverage_length_m"], facts["coverage_width_m"] = _coverage_dimensions(scan.get("scan_extent"))
    facts["coverage_area_m2"] = facts.get("scan_area_m2")
    # Round 2, D5: the manifest itself writes meters_per_pixel null for an unscaled timepoint
    # (manifest_entry's own `scaled`, above); vigil_default_mm_per_pixel follows the identical
    # rule, so it never claims a scale VIGIL's own ingest does not have for a no_bars row.
    scaled = scan.get("scan_scale_class") != measures.SCALE_NO_BARS
    facts["vigil_default_mm_per_pixel"] = facts.get("ortho_resolution_mm") if scaled else None
    links = {}
    for key, (step_name, field) in LINK_KEYS.items():
        facts[key] = _step(result, step_name).get(field)
        if facts[key]:
            links[key] = facts[key]
    if run["facts"].get("psx"):
        links["psx"] = run["facts"]["psx"]
    units = {k: "count" for k in ("scale_bars", "mesh_triangles", "scan_texture_pages", "align_markers_matched",
                                  "ortho_width_px", "ortho_height_px", "dem_width_px", "dem_height_px",
                                  "markers_exported", "markers_in_ortho", "sketchfab_faces",
                                  "sketchfab_texture_px")}
    units.update({k: "GB" for k in ("dem_gb", "ortho_gb", "models_gb", "psx_gb")})
    units.update({k: "s" for k in ("dem_export_seconds", "ortho_seconds", "model_export_seconds",
                                   "psx_save_seconds")})
    # tone_exposure_stops, tone_contrast_factor and the tone_* percentiles carry no entry here: the
    # registry's FACT_UNITS is the fixed set ("", "s", "GB", "count") and "stops" is none of them,
    # the same reason dem_resolution_mm and the scale_error_* facts beside them carry no unit either.
    units = {k: v for k, v in units.items() if k in facts}
    return facts, links, units


def write_settings(output_folder: str, run: dict, params: dict) -> str:
    """voyager2_settings.yaml: who ran with what (the voyager2_run block) and the whole parameter set.

    Parameters:
        output_folder: the run's output folder.
        run: run_id, run_kind, params_version ("module-defaults" without a
            version file), params_file (the file the parameters were read
            from), limits, compute and written_at.
        params: the validated parameters the run used (params.load).

    Returns:
        The path written.

    Raises:
        OSError: when the file cannot be written.
    """
    body = yaml.safe_dump({SETTINGS_RUN_BLOCK: run, SETTINGS_BLOCK: params}, sort_keys=False, allow_unicode=True)
    target = os.path.join(output_folder, SETTINGS_NAME)
    atomic_write_text(target, SETTINGS_HEADER + body)
    return target


def copy_analysis_params(processing_folder: str, output_folder: str):
    """Copy Voyager 1's analysis_params.yaml from the processing folder unchanged; None when there is none.

    The file holds the parameters the model and its texture were built with
    in Voyager 1; Voyager 2 reads nothing from it and adds nothing to it.

    Raises:
        OSError: when the source cannot be read or the copy written.
    """
    source = os.path.join(processing_folder, ANALYSIS_PARAMS)
    if not os.path.isfile(source):
        return None
    with open(source, encoding="utf-8") as handle:
        text = handle.read()
    target = os.path.join(output_folder, ANALYSIS_PARAMS)
    atomic_write_text(target, text)
    return target


def write_status_copy(processing_folder: str, output_folder: str, results: dict, failures: dict,
                      site_transect: str) -> str:
    """status.csv: the processing folder's file with the step 2 columns filled for each timepoint.

    Rows of timepoints this run did not touch are copied unchanged. Returns
    the path, or "" when the processing folder has no status.csv.
    """
    source = os.path.join(processing_folder, "status.csv")
    if not os.path.exists(source):
        return ""
    with open(source, newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        header, rows = reader.fieldnames or [], list(reader)
    for row in rows:
        readable_id = row.get("readable_id", "")
        if readable_id not in results and readable_id not in failures:
            continue
        result = results.get(readable_id, {})
        ortho, model = _step(result, "ortho"), _step(result, "model_export")
        done = bool(result.get("complete")) and readable_id not in failures
        values = {"complete": str(done), "site": site_transect,
                  "seconds": str(sum((s.get("seconds") or 0) for s in result.get("steps", {}).values())),
                  "method": SCALE_METHOD, "scale": result.get("scan", {}).get("scan_scale_class", ""),
                  "ortho": _rel(ortho.get("path"), output_folder) or "",
                  "model": _rel(model.get("path"), output_folder) or "",
                  "ortho_seconds": str((ortho.get("build_seconds") or 0) + (ortho.get("seconds") or 0))}
        for key, column in STATUS_COLUMNS.items():
            if column in header:
                row[column] = values[key]
        if "Status" in header:
            row["Status"] = STATUS_COMPLETE if done else STATUS_FAILED
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=header)
    writer.writeheader()
    writer.writerows(rows)
    target = os.path.join(output_folder, "status.csv")
    atomic_write_text(target, buffer.getvalue())
    return target


def copy_console_log(log_path: str, output_folder: str) -> str:
    """Copy the run's console log into logs/ of the output folder, so it travels with the products."""
    target = os.path.join(output_folder, "logs", os.path.basename(log_path))
    os.makedirs(os.path.dirname(target), exist_ok=True)
    shutil.copy2(log_path, target)
    return target
