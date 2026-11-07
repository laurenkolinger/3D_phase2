#!/usr/bin/env python3
"""
Module: tools/sketchfab_publish.py
Purpose: The retroactive Sketchfab copy tool, for a survey Voyager 2
    already finished before this feature existed (or any survey an
    operator wants to (re)publish by hand). For each survey it finds the
    delivered model folder models/<readable_id>/ (the OBJ, MTL and texture
    pages), on local staging when it is still there or, when it is not,
    pulled from the Shelf (only that one folder, never the whole output,
    the same read-only ssh-and-rsync technique driver/ortho_pull.py uses
    for its own partial pulls, reimplemented here at this tool's much
    smaller scope because VICARIUS modules are separate git repositories
    and 3D_phase2 does not import the driver's own internal machinery),
    then launches src/sketchfab_copy.py under headless Metashape with
    Metashape.app.gpu_mask = 0 (sketchfab_copy.py's own first action, so no
    graphics card is ever touched by this tool), reads the result back,
    resolves the Sketchfab page link with src/sketchfab_lookup.py once
    Metashape has exited (its own embedded Python has no ssl module for an
    https:// call), and, on a real publish, records the sketchfab_* facts
    through src/registry_client.py. Runs under an ordinary Python, never
    Metashape's. --resolve-links instead resolves the link alone, for a
    survey an earlier run already published but could not confirm, with no
    Metashape run at all.
Inputs: --readable-id (repeatable; without it, every Voyager 2 survey the
    registry marks step2_status complete, or, with --resolve-links, every
    survey with a pending link), --force (publish again even if already
    published), --dry-run (build and check only; never reads the keyring
    or uploads), --resolve-links (look up and record the link for a survey
    already published whose sketchfab_url is still empty; no Metashape
    run), --params-file (a voyagerparams version file for its sketchfab:
    block), --timeout-s.
Outputs: <sketchfab output root>/<readable_id>/ (sketchfab_plan.json,
    sketchfab_result.json, metashape.log, publish.log, and, on success,
    the OBJ, MTL, JPEG and zip sketchfab_copy.py writes); a real publish's
    sketchfab_* facts in the row's voyager2 registry section. Exit 0 when
    every survey published, was skipped, or was only built (--dry-run); 1
    when any survey failed or was refused; 3 when the whole run is refused
    before anything started (a bad --params-file, or the registry rows
    cannot be read). Every action is logged to the console and to
    publish.log, each line signed LO: this is an operator tool, run by
    Lauren or on her behalf, never silently.
Environment: needs Metashape Pro (detected the same way run_phase2.py
    does, skipped entirely by --resolve-links) and, when publishing or
    resolving a link, an entry in the VICARIUS keyring (sketchfab.keyring_entry,
    read only here; the token then travels to the Metashape subprocess in
    an environment variable, never a command line, a log line, or the plan
    JSON, and to the lookup only in memory).
"""
from __future__ import annotations

import argparse
import json
import os
import posixpath
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import locations  # noqa: E402
import params as params_mod  # noqa: E402
import registry_client  # noqa: E402
import run_phase2  # noqa: E402
import sketchfab_copy  # noqa: E402
import sketchfab_lookup  # noqa: E402
import tally  # noqa: E402

AST = timezone(timedelta(hours=-4))
SCRIPT = SRC / "sketchfab_copy.py"
EXIT_OK = 0
EXIT_FAILED = 1
EXIT_REFUSED = 3
# A survey's own decimation, UV rebuild and texture bake, plus an upload (Metashape's own
# publishData waits for Sketchfab's processing itself before returning) and the bounded link
# lookup after it (sketchfab_copy.SKETCHFAB_LOOKUP_TIMEOUT_S, a couple of minutes), comfortably
# inside one hour.
DEFAULT_TIMEOUT_S = 3600.0
METASHAPE_LOG_NAME = "metashape.log"
PLAN_NAME = "sketchfab_plan.json"
RESULT_NAME = "sketchfab_result.json"
LOG_NAME = "publish.log"
FETCHED_MODEL_DIRNAME = "_fetched_model"
SKETCHFAB_OUTPUT_ENV = "SKETCHFAB_OUTPUT_ROOT"
SKETCHFAB_OUTPUT_SUBFOLDER = "sketchfab"
# The driver's own service account for every read-only Shelf fetch (CLAUDE.md: "the raw video
# archive shares ... are read-only for every agent and for the driver_svc account"); the identity
# file path below is this tool's own default and is unverified against a real NAS login, since
# no survey has yet needed the Shelf-fetch path for real (this build's integration run used a
# survey still on local staging, so only find_on_voyager2_stage was exercised against real data).
# Override with the SKETCHFAB_SSH_IDENTITY environment variable if it differs; flagged as open in
# this build's report.
SSH_USER_DEFAULT = "driver_svc"
SSH_IDENTITY_ENV = "SKETCHFAB_SSH_IDENTITY"
SSH_IDENTITY_DEFAULT = str(Path.home() / ".ssh" / "driver_svc_ed25519")
SHELF_FETCH_TIMEOUT_S = 3600
# Review D8: rsync is pointed at this sibling of the real destination, renamed onto it only once
# verified complete, so an interrupted fetch is never mistaken for a finished one.
FETCH_TEMP_SUFFIX = ".fetching"


class ToolRefusal(RuntimeError):
    """One survey cannot be published; the message says why. Caught per survey, never fatal to the batch."""


def now_ast() -> str:
    """The current time as YYYY-MM-DD HH:MM AST, for this tool's own console and log lines."""
    return datetime.now(AST).strftime("%Y-%m-%d %H:%M AST")


def sketchfab_output_root() -> Path:
    """<workbench_root>/sketchfab: a sibling of the Voyager 2 and VIGIL stages, under the same
    Workbench every driver-managed stage sits in (locations.stage_root() names the Voyager 2
    stage directly inside it, so its parent is the Workbench root without this tool needing its
    own nas.yaml read). SKETCHFAB_OUTPUT_ROOT overrides it, for tests.
    """
    override = os.environ.get(SKETCHFAB_OUTPUT_ENV)
    if override:
        return Path(override)
    return locations.stage_root().parent / SKETCHFAB_OUTPUT_SUBFOLDER


def read_sketchfab_token(keyring_entry: str) -> str:
    """The Sketchfab API token from the VICARIUS keyring; read only when actually publishing.

    Reuses run_phase2.read_sketchfab_token (the live Voyager 2 step needs
    the identical read before it ever touches a Metashape child's
    environment), translating its Refusal into this tool's own
    ToolRefusal so a caller here only ever has one exception type to
    catch.

    Raises:
        ToolRefusal: naming the keyring's own message when the entry is missing, blank, or the
            keyring file itself cannot be read.
    """
    try:
        return run_phase2.read_sketchfab_token(keyring_entry)
    except run_phase2.Refusal as exc:
        raise ToolRefusal(str(exc)) from exc


def fetch_model_folder_from_shelf(host: str, remote_output: str, readable_id: str, dest: Path,
                                  ssh_user: str = SSH_USER_DEFAULT, identity: Optional[str] = None,
                                  run=None) -> None:
    """rsync only models/<readable_id>/ from a Voyager 2 Shelf output folder into `dest`, read only.

    Mirrors the driver's own Shelf-pull mechanism (driver/ortho_pull.py:
    an ssh runner for listing, rsync for the copy) at this tool's much
    smaller scope, one survey's self-contained model folder, with no
    file list needed (the whole folder is wanted).

    rsync is pointed at a temporary folder beside `dest` (dest's own name plus
    FETCH_TEMP_SUFFIX), never at `dest` itself, and that temporary folder is renamed onto `dest`
    only once rsync exits 0 and <readable_id>.obj is confirmed present inside it (review D8):
    rsync sends a folder's files in name order, and --partial keeps whatever transferred fully
    under its final name, so an interruption after the OBJ but before every texture page would
    otherwise leave `dest` itself holding the OBJ with pages missing, which
    resolve_model_folder's own "already fetched" check ((dest / f"{readable_id}.obj").is_file())
    would then trust forever, with no way for a rerun to resume. The temporary folder is reused
    across retries (never recreated fresh), so --partial can resume a later attempt rather than
    restart it, and is left exactly as rsync leaves it when this call refuses, for that reason.

    Parameters:
        run: the command runner; None means subprocess.run (tests pass a stand-in).

    Raises:
        ToolRefusal: when rsync cannot be started, exits non-zero, or (exit 0 is not on its own
            proof of a complete transfer) <readable_id>.obj is still missing afterward.
    """
    run = run or subprocess.run
    identity = identity or os.environ.get(SSH_IDENTITY_ENV) or SSH_IDENTITY_DEFAULT
    remote_path = posixpath.join(remote_output.rstrip("/"), "models", readable_id) + "/"
    temp_dest = dest.parent / (dest.name + FETCH_TEMP_SUFFIX)
    temp_dest.mkdir(parents=True, exist_ok=True)
    ssh_command = f"ssh -i {identity} -o BatchMode=yes -o ConnectTimeout=10 -o StrictHostKeyChecking=accept-new"
    command = ["rsync", "-a", "--partial", "-e", ssh_command, f"{ssh_user}@{host}:{remote_path}",
              str(temp_dest) + os.sep]
    try:
        done = run(command, capture_output=True, text=True, timeout=SHELF_FETCH_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as exc:
        raise ToolRefusal(f"{readable_id}: fetching {remote_path} from {host} could not be started: {exc}") from exc
    if done.returncode != 0:
        raise ToolRefusal(f"{readable_id}: fetching {remote_path} from {host} failed (rsync exit "
                          f"{done.returncode}): {(done.stderr or '').strip()[:400]}")
    if not (temp_dest / f"{readable_id}.obj").is_file():
        raise ToolRefusal(f"{readable_id}: fetching {remote_path} from {host} reported success but "
                          f"{readable_id}.obj is still missing from the fetch; a rerun will resume "
                          f"this same transfer rather than start over")
    if dest.exists():
        shutil.rmtree(dest)
    temp_dest.rename(dest)


def resolve_model_folder(row: dict, readable_id: str, fetch_root: Path, ssh_run=None,
                         stage_root: Optional[Path] = None) -> Path:
    """The local folder holding <readable_id>.obj, its .mtl and texture pages.

    Checked in this order (review D7: a stage copy is never trusted ahead of the registry's own
    record of the delivered copy, and is never trusted at all unless its own turn finished this
    chunk): output_location itself when it is still a local path (not yet deposited to the
    Shelf); then any batch_v2_*/turn*/<SITE>_<T#>_3doutput/models/<readable_id>/ still on the
    Voyager 2 stage (newest batch first), but only when verified complete (see
    _stage_copy_is_verified_complete) -- a newer turn that re-ran this transect and is still in
    progress, or failed after the model export, leaves this folder with a half-written or
    uncorrected OBJ, which must never be mistaken for the one output_location names; then, when
    output_location is a Shelf path (host:/...), a fetch from there into
    `fetch_root`/<readable_id>/_fetched_model/ (once; a later call with the same fetch_root reuses
    it rather than pulling again).

    Raises:
        ToolRefusal: no output_location recorded, or neither a verified local folder nor a Shelf
            path is available.
    """
    location = (row.get("output_location") or "").strip()
    if location and not run_phase2.SHELF_STRING.match(location):
        local = Path(location) / "models" / readable_id
        if local.is_dir():
            return local
    stage = find_on_voyager2_stage(readable_id, row.get("site", ""), row.get("transect", ""), stage_root)
    if stage is not None and _stage_copy_is_verified_complete(stage, readable_id):
        return stage
    if not location:
        raise ToolRefusal(f"{readable_id}: the registry records no output_location, and no verified "
                          f"local copy of it is on the Voyager 2 stage; cannot find its model folder")
    if not run_phase2.SHELF_STRING.match(location):
        raise ToolRefusal(f"{readable_id}: {Path(location) / 'models' / readable_id} is not on local "
                          f"staging, and output_location ({location}) is not a Shelf path to fetch it "
                          f"from instead")
    host, _sep, remote_output = location.partition(":")
    dest = fetch_root / readable_id / FETCHED_MODEL_DIRNAME
    if not (dest / f"{readable_id}.obj").is_file():
        fetch_model_folder_from_shelf(host, remote_output, readable_id, dest, run=ssh_run)
    return dest


def find_on_voyager2_stage(readable_id: str, site: str, transect: str,
                          stage_root: Optional[Path] = None) -> Optional[Path]:
    """The newest batch_v2_*/turn*/<SITE>_<T#>_3doutput/models/<readable_id>/ still on the Voyager 2
    stage that actually holds the delivered OBJ, or None when no site and transect are known
    (an empty glob is never attempted) or none is found there. Whether that turn actually
    finished this chunk is _stage_copy_is_verified_complete's question, not this one's.

    Parameters:
        stage_root: locations.stage_root() by default; tests pass a stand-in.
    """
    if not site or not transect:
        return None
    stage_root = stage_root or locations.stage_root()
    if not stage_root.is_dir():
        return None
    pattern = f"batch_v2_*/turn*/{site.upper()}_{transect.upper()}_3doutput/models/{readable_id}"
    candidates = [p for p in stage_root.glob(pattern) if (p / f"{readable_id}.obj").is_file()]
    if not candidates:
        return None
    return max(candidates, key=lambda p: p.relative_to(stage_root).parts[0])


def _stage_copy_is_verified_complete(model_folder: Path, readable_id: str) -> bool:
    """Whether `model_folder` (.../<SITE>_<T#>_3doutput/models/<readable_id>) is this chunk's
    delivered, corrected copy, never a half-written or uncorrected leftover of a turn still in
    progress or that failed partway through (review D7).

    The turn that built `model_folder` also wrote its own
    logs/step2_results/<readable_id>.json two levels up (tally.RESULTS_SUBDIR, beside the
    `models/` folder), with "complete": true set only once every one of this chunk's step 2
    products, including the one colour correction every survey gets, finished without a
    ChunkFailed (src/step2_export.py, Run.run_chunk's own last line); the Sketchfab copy itself
    runs only after that correction, so a complete chunk's pages are always the corrected ones.

    Returns:
        False, never an exception, for a missing, unreadable or malformed results file, or one
        that still reads complete: false.
    """
    results_path = model_folder.parent.parent / tally.RESULTS_SUBDIR / f"{readable_id}.json"
    try:
        data = json.loads(results_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(data, dict) and data.get("complete") is True


def process_survey(row: dict, settings: dict, output_root: Path, force: bool, dry_run: bool,
                   timeout_s: float, ssh_run=None, run=None, stage_root: Optional[Path] = None) -> dict:
    """Build, and (unless dry_run) publish, one survey's Sketchfab copy; never raises.

    Parameters:
        ssh_run: the Shelf-fetch command runner (tests pass a stand-in).
        run: the Metashape subprocess runner; None means subprocess.run (tests pass a stand-in).
        stage_root: the Voyager 2 stage to search for a local copy before trying the Shelf;
            locations.stage_root() by default (tests pass a stand-in).

    Returns:
        {"readable_id", "status" ("published", "built_not_published",
        "dry_run", "skipped", "refused", "failed"), "reason",
        "sketchfab_url"}.
    """
    run = run or subprocess.run
    readable_id = row["readable_id"]
    record = {"readable_id": readable_id, "status": None, "reason": "", "sketchfab_url": None}
    out = output_root / readable_id
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / LOG_NAME

    def log(message: str) -> None:
        """Print and append one line, signed LO (this tool always acts for Lauren)."""
        line = f"{now_ast()} LO: {message}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    try:
        # Review D7: --readable-id can name any row, not only one the no-argument mode would
        # have listed; refuse unless this survey's own step2_status reads complete and no real
        # Voyager 2 turn currently holds it (a turn in progress can leave models/<id>/ with an
        # uncorrected OBJ, which a stage copy found below could otherwise publish).
        if (row.get("step2_status") or "") != registry_client.STEP2_COMPLETE:
            raise ToolRefusal(f"{readable_id}: step2_status is {row.get('step2_status')!r}, not complete; "
                              f"refusing to publish from an unfinished or failed turn")
        holding = registry_client.real_turn_holding([readable_id])
        if holding:
            raise ToolRefusal(f"{readable_id}: {holding}; wait until that turn finishes")
        if not force:
            # Review D4: an upload whose link lookup never resolved still has sketchfab_uploaded_at
            # recorded, so the skip check honours that fact too, not only sketchfab_url, or a
            # rerun without --force would publish a duplicate.
            already_url = registry_client.fact_value(readable_id, "sketchfab_url")
            already_at = registry_client.fact_value(readable_id, "sketchfab_uploaded_at")
            if already_url or already_at:
                reason = already_url or f"uploaded at {already_at} (link not yet confirmed)"
                record.update(status="skipped", sketchfab_url=already_url,
                              reason=f"already published ({reason}); rerun with --force to publish again")
                log(f"skipped: already published ({reason})")
                return record
        log("resolving the delivered model folder")
        model_folder = resolve_model_folder(row, readable_id, output_root, ssh_run=ssh_run, stage_root=stage_root)
        obj_path = model_folder / f"{readable_id}.obj"
        if not obj_path.is_file():
            raise ToolRefusal(f"{readable_id}: no {obj_path}")
        log(f"model folder is {model_folder}")
        publish = not dry_run
        plan = {"readable_id": readable_id, "obj_path": str(obj_path), "output_folder": str(out),
               "settings": settings, "publish": publish, "title": readable_id,
               "description": f"A TCRMP 3D reef survey, {readable_id}, built by VICARIUS Voyager 2.",
               "tags": settings["tags"]}
        plan_path, result_path = out / PLAN_NAME, out / RESULT_NAME
        plan_path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        # Review D3: an earlier run's result file must never be mistaken for this one's; without
        # this, a Metashape crash that writes nothing would leave the previous (possibly
        # "published") result in place, and this run would report that stale outcome as its own.
        if result_path.exists():
            result_path.unlink()
        env = dict(os.environ)
        token = None
        if publish:
            log(f"reading the Sketchfab token from the keyring ({settings['keyring_entry']})")
            token = read_sketchfab_token(settings["keyring_entry"])
            env[sketchfab_copy.SKETCHFAB_TOKEN_ENV] = token
        metashape = run_phase2.detect_metashape()
        # No "--" separator: Metashape's own -r/-platform flags consume themselves and pass the
        # rest of argv straight to the script (the same shape run_phase2.py's run_child() uses).
        command = [metashape, "-r", str(SCRIPT), "-platform", "offscreen", str(plan_path),
                  "--result-json", str(result_path)]
        log(f"running Metashape (gpu_mask 0, set by sketchfab_copy.py itself) on {readable_id}")
        try:
            done = run(command, capture_output=True, text=True, env=env, timeout=timeout_s)
        except subprocess.TimeoutExpired as exc:
            raise ToolRefusal(f"{readable_id}: Metashape did not finish within {timeout_s:.0f} seconds") from exc
        # Review D6: redact the token from Metashape's own console output before any of it is
        # written to a file or quoted in a reason; Metashape prints one line per call naming its
        # arguments, and publishData's own arguments include the token.
        stdout = sketchfab_copy.redact_token(done.stdout or "", token)
        stderr = sketchfab_copy.redact_token(done.stderr or "", token)
        (out / METASHAPE_LOG_NAME).write_text(stdout + stderr, encoding="utf-8")
        if result_path.is_file():
            outcome = json.loads(result_path.read_text(encoding="utf-8"))
        else:
            tail = stderr[-2000:] or "(no output on stderr)"
            outcome = {"error": f"Metashape exited {done.returncode} without writing a result: {tail}"}
        record.update(outcome)
        if outcome.get("error"):
            record.update(status="failed", reason=outcome["error"])
            log(f"failed: {outcome['error']}")
            return record
        if outcome.get("published"):
            # Review: Metashape's own embedded Python has no ssl module, so sketchfab_copy.py
            # never resolves the link itself ("unknown url type: https", found running this
            # feature for real); this ordinary Python does it instead, right after that process
            # has exited, unless the outcome already carries one. A lookup failure is never
            # fatal to the survey (D4's own guarantee still holds: "published" and
            # sketchfab_uploaded_at are already set, so a rerun without --force still skips it
            # rather than uploading a duplicate).
            if not outcome.get("sketchfab_url"):
                try:
                    created_after = sketchfab_lookup.created_after_from_uploaded_at(
                        outcome["sketchfab_uploaded_at"])
                    found = sketchfab_lookup.find_uploaded_model(token, readable_id, created_after=created_after)
                    outcome["sketchfab_uid"] = found["uid"]
                    outcome["sketchfab_url"] = sketchfab_lookup.SKETCHFAB_PAGE_URL.format(uid=found["uid"])
                except sketchfab_copy.SketchfabCopyError as exc:
                    log(f"published, link pending: {exc}")
            registry_client.configure(test_run=False)
            registry_client.facts(readable_id, sketchfab_copy.registry_facts(outcome))
            record["status"] = "published"
            record["sketchfab_url"] = outcome.get("sketchfab_url")
            log(f"published: {outcome.get('sketchfab_url') or '(link pending)'}")
        else:
            record["status"] = "dry_run" if dry_run else "built_not_published"
            log(outcome.get("note") or "built; not published")
        return record
    except ToolRefusal as exc:
        record.update(status="refused", reason=str(exc))
        log(f"refused: {exc}")
        return record
    except Exception as exc:  # one survey's bug must never stop the batch
        record.update(status="failed", reason=f"unexpected {type(exc).__name__}: {exc}")
        log(f"failed unexpectedly: {exc}")
        return record


def resolve_pending_links(rows: list, settings: dict, output_root: Path) -> list:
    """Look up and record the Sketchfab link for each of `rows` whose sketchfab_uploaded_at is
    set and sketchfab_url is still empty, with no Metashape run at all: the upload itself
    already happened on an earlier run; only the lookup (review: moved out of sketchfab_copy.py,
    which runs inside Metashape and has no ssl module for an https:// call) was left undone.
    Logged the same way process_survey is, to <output_root>/<readable_id>/publish.log.

    Returns:
        [{"readable_id", "status" ("resolved", "pending", "refused"), "reason",
        "sketchfab_url"}, ...]. "pending" (the lookup still found nothing) is not a failure:
        the same upload stays found by a later --resolve-links, exactly as a normal publish's
        own "link pending" note already does.
    """
    registry_client.configure(test_run=False)
    token = None
    records = []
    for row in rows:
        readable_id = row["readable_id"]
        record = {"readable_id": readable_id, "status": None, "reason": "", "sketchfab_url": None}
        out = output_root / readable_id
        out.mkdir(parents=True, exist_ok=True)
        log_path = out / LOG_NAME

        def log(message: str, log_path=log_path) -> None:
            """Print and append one line, signed LO (this tool always acts for Lauren)."""
            line = f"{now_ast()} LO: {message}"
            print(line, flush=True)
            with open(log_path, "a", encoding="utf-8") as handle:
                handle.write(line + "\n")

        uploaded_at = registry_client.fact_value(readable_id, "sketchfab_uploaded_at")
        already_url = registry_client.fact_value(readable_id, "sketchfab_url")
        if not uploaded_at:
            record.update(status="refused", reason="no sketchfab_uploaded_at recorded; nothing to resolve")
            log(f"refused: {record['reason']}")
        elif already_url:
            record.update(status="resolved", sketchfab_url=already_url, reason="already resolved")
            log(f"already resolved: {already_url}")
        else:
            try:
                if token is None:
                    log(f"reading the Sketchfab token from the keyring ({settings['keyring_entry']})")
                    token = read_sketchfab_token(settings["keyring_entry"])
                created_after = sketchfab_lookup.created_after_from_uploaded_at(uploaded_at)
                found = sketchfab_lookup.find_uploaded_model(token, readable_id, created_after=created_after)
                url = sketchfab_lookup.SKETCHFAB_PAGE_URL.format(uid=found["uid"])
                registry_client.facts(readable_id, {"sketchfab_uid": found["uid"], "sketchfab_url": url})
                record.update(status="resolved", sketchfab_url=url)
                log(f"resolved: {url}")
            except (ToolRefusal, sketchfab_copy.SketchfabCopyError) as exc:
                record.update(status="pending", reason=str(exc))
                log(f"still pending: {exc}")
        records.append(record)
    return records


def build_parser() -> argparse.ArgumentParser:
    """The command line."""
    parser = argparse.ArgumentParser(description="Build, and unless told not to publish, a Sketchfab-ready "
                                                 "copy of a finished Voyager 2 survey.")
    parser.add_argument("--readable-id", action="append", dest="readable_ids", default=[],
                        help="one survey (repeatable, or comma separated); without it, every Voyager 2 "
                             "survey the registry marks step2_status complete, or, with --resolve-links, "
                             "every survey with a pending link")
    parser.add_argument("--force", action="store_true", help="publish again even if the registry already "
                                                              "records a sketchfab_url for this survey")
    parser.add_argument("--dry-run", action="store_true", help="build and run the colour check only; "
                                                                "never reads the keyring or uploads anything")
    parser.add_argument("--resolve-links", action="store_true",
                        help="look up and record the Sketchfab link for a survey already published whose "
                             "sketchfab_url is still empty; no Metashape run")
    parser.add_argument("--params-file", default="", help="a voyagerparams version file with a voyager2 "
                                                           "block, for its sketchfab: settings")
    parser.add_argument("--timeout-s", type=float, default=DEFAULT_TIMEOUT_S,
                        help="longest Metashape may run for one survey")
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
    """Parse the command line, resolve the rows, process each survey, and report; never raises."""
    args = build_parser().parse_args(argv)
    try:
        values, _version = params_mod.load(args.params_file or None)
    except params_mod.ParamsError as exc:
        print(f"sketchfab_publish refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    # This tool's own invocation is the enabling action: an operator runs it precisely to build
    # (and unless --dry-run, publish) a survey's Sketchfab copy regardless of whether the
    # automatic per-survey step (sketchfab.enabled, read by step2_export.py on every Voyager 2
    # run) happens to be on or off; every other setting (max_faces, texture_size_px, and so on)
    # still comes from the configured defaults or --params-file.
    settings = dict(values["sketchfab"], enabled=True)
    registry_client.configure(test_run=False)
    ids = requested_ids(args.readable_ids)
    output_root = sketchfab_output_root()
    if args.resolve_links:
        try:
            rows = registry_client.rows_for(ids=ids) if ids else registry_client.pending_sketchfab_links()
        except (KeyError, registry_client.RegistryUnavailable) as exc:
            print(f"sketchfab_publish refused: {exc}", file=sys.stderr)
            return EXIT_REFUSED
        if not rows:
            print("sketchfab_publish: no survey with a pending Sketchfab link to resolve")
            return EXIT_OK
        records = resolve_pending_links(rows, settings, output_root)
        _report(records)
        failed = [r for r in records if r["status"] == "refused"]
        return EXIT_FAILED if failed else EXIT_OK
    try:
        rows = registry_client.rows_for(ids=ids) if ids else registry_client.finished_voyager2_rows()
    except (KeyError, registry_client.RegistryUnavailable) as exc:
        print(f"sketchfab_publish refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    if not rows:
        print("sketchfab_publish: no finished Voyager 2 survey to publish")
        return EXIT_OK
    records = [process_survey(row, settings, output_root, args.force, args.dry_run, args.timeout_s)
              for row in rows]
    _report(records)
    failed = [r for r in records if r["status"] in ("failed", "refused")]
    return EXIT_FAILED if failed else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
