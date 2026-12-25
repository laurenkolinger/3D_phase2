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
    A survey of the new places (one with an approval, a products copies line,
    or an output folder on a place of the local group of the 3D places
    settings or inside a store tree; an old place of kind local, the old
    Workbench, does not count) leaves this machine only after a person approved it in
    ATLAS (design R6): its sealed low model is read from the approved product
    folder (layout3d.analysis_product_folder, checked against its manifest),
    zipped into this tool's own output folder, uploaded through a Sketchfab
    client in ordinary Python (no Metashape run), and recorded as a
    Sketchfab line of the copies index. Nothing is ever written into a
    sealed folder.
Inputs: --readable-id (repeatable; without it, every Voyager 2 survey the
    registry marks step2_status complete, or, with --resolve-links, every
    survey with a pending link), --force (publish again even if already
    published, and publish a survey whose season flyover.SKETCHFAB_EXCLUDED_SEASONS
    excludes), --dry-run (build and check only; never reads the keyring
    or uploads), --resolve-links (look up and record the link for a survey
    already published whose sketchfab_url is still empty; no Metashape
    run), --params-file (a voyagerparams version file for its sketchfab:
    block), --timeout-s.
Outputs: <sketchfab output root>/<readable_id>/ (sketchfab_plan.json,
    sketchfab_result.json, metashape.log, publish.log, and, on success,
    the OBJ, MTL, JPEG and zip sketchfab_copy.py writes); a real publish's
    sketchfab_* facts in the row's voyager2 registry section. A verified
    publish (the link recorded) also removes that survey's own
    _fetched_model/ under its output folder, the Shelf-fetched copy
    resolve_model_folder pulled to build from, since nothing reads it
    again; the small result and log files and the zip are never touched,
    and neither is a copy still on the Voyager 2 stage. Exit 0 when every
    survey published, was skipped, or was only built (--dry-run); 1 when
    any survey failed or was refused (including a season
    flyover.SKETCHFAB_EXCLUDED_SEASONS excludes, without --force); 3 when the whole
    run is refused before anything started (a bad --params-file, or the
    registry rows cannot be read). Every action is logged to the console
    and to publish.log, each line signed LO: this is an operator tool, run
    by Lauren or on her behalf, never silently.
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
import urllib.request
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import code_record  # noqa: E402
import flyover  # noqa: E402
import locations  # noqa: E402
import params as params_mod  # noqa: E402
import registry_client  # noqa: E402
import run_phase2  # noqa: E402
import sketchfab_copy  # noqa: E402
import sketchfab_lookup  # noqa: E402
import sketchfab_metadata  # noqa: E402
import tally  # noqa: E402

AST = timezone(timedelta(hours=-4))
SCRIPT = SRC / "sketchfab_copy.py"
REENCODE_SCRIPT = SRC / "sketchfab_reencode.py"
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
# Approve in ATLAS (design R6): the driver's shelve job (driver/shelve.py) writes these facts and the
# products copies line only once the products copy on the server is proven; this tool reads them.
APPROVAL_SECTION = "approval"
APPROVAL_KEYS = ("approved_by", "approved_at")
COPY_WHAT_PRODUCT = "product"
COPY_WHAT_SKETCHFAB = "sketchfab"
CHECK_MATCHED = "matched"
# A published model is known by its link; nobody has read it back yet (design 16.3).
CHECK_NOT_READ = "not_read"
SKETCHFAB_STORE = "sketchfab"
LOW_MODEL_WORD = "model_low"
LOW_MODEL_EXTS = (".obj", ".mtl", ".jpg")   # layout3d.PRODUCT_WORDS model_low; one JPEG page (seal_plan)
HIGH_MODEL_WORD = "model_high"
MODEL_EXT = ".obj"
UPLOAD_ZIP_SUFFIX = "_sketchfab.zip"
ZIP_TEMP_SUFFIX = ".partial"
SEAL_MANIFEST_NAME = "MANIFEST.sha256"      # layout3d.MANIFEST_NAME: the file that makes a folder sealed
SKETCHFAB_UPLOAD_URL = sketchfab_lookup.SKETCHFAB_API_BASE + "/models"   # POST: a new model from an archive


class ToolRefusal(RuntimeError):
    """One survey cannot be published; the message says why. Caught per survey, never fatal to the batch."""


def sealed_folder_holding(path: Path) -> Optional[Path]:
    """The nearest folder at or above `path` that is sealed (holds MANIFEST.sha256), or None.

    Used before this tool or the flyover tool makes an output folder, so no file is ever written into
    a sealed product folder, whatever the output root is set to.
    """
    for folder in (path, *path.parents):
        if (folder / SEAL_MANIFEST_NAME).is_file():
            return folder
    return None


def refuse_sealed_output(out: Path, readable_id: str, tool: str) -> None:
    """Refuse an output folder inside a sealed folder, before anything is made there.

    Raises:
        ToolRefusal: naming the sealed folder.
    """
    sealed = sealed_folder_holding(out)
    if sealed is not None:
        raise ToolRefusal(f"{readable_id}: the {tool} output folder {out} is inside the sealed folder {sealed}; "
                          f"a sealed folder is never written to, so nothing was made there")


def _registry():
    """The registry library registry_client imported: the approval facts and the copies index are read
    and written through it (registry_client wraps neither)."""
    return registry_client._lib()


def _layout():
    """(layout3d, its places settings), or ToolRefusal naming the settings file problem."""
    try:
        return locations.layout_library(), locations.places_settings()
    except locations.LocationError as exc:
        raise ToolRefusal(f"the 3D places settings could not be read, so no survey can be checked for "
                          f"approval: {exc}") from exc


def _season_of(readable_id: str) -> str:
    """The season token of a short id ("2025_pbl" of MRS_T1_2025_pbl)."""
    parts = registry_client.naming().id_parts(readable_id)
    return f"{parts['year']}{parts['token']}"


def approval_facts(readable_id: str) -> dict:
    """The row's approval facts as {key: value}; {} when Approve never ran for it."""
    lines = _registry().facts(readable_id=readable_id, section=APPROVAL_SECTION)
    return {line.get("key"): line.get("value") for line in lines if line.get("value") not in (None, "")}


def _under_local_place(location: str, lay, settings) -> bool:
    """True when `location` is a folder on a place of the local group of the 3D places settings.

    Only the local group counts: an old place of kind local (the old Workbench) holds old-places
    surveys whose output is not yet on the Shelf, and those keep their old path.
    """
    if not location or not os.path.isabs(location):
        return False
    clean = os.path.normpath(location)
    for place in settings.places:
        if place.group != lay.LOCAL_SECTION or not place.root:
            continue
        if clean == place.root or clean.startswith(place.root.rstrip("/") + "/"):
            return True
    return False


def is_product_survey(row: dict, lay, settings) -> bool:
    """Whether a survey belongs to the new places' approval flow (design R6), from records only.

    True when the row carries approval facts, has any products line in the copies index, or its
    output_location is on a place of the local group of the 3D places settings or inside a store
    tree. Reads no folder: a survey of the old places, with none of these (its output on the
    Shelf or still on the old Workbench), keeps its old path.
    """
    readable_id = row["readable_id"]
    if approval_facts(readable_id):
        return True
    if _registry().copies_for(short_id=readable_id, what=COPY_WHAT_PRODUCT, status=None):
        return True
    location = (row.get("output_location") or "").strip()
    if _under_local_place(location, lay, settings):
        return True
    try:
        return bool(location) and lay.parse_store_path(settings, location) is not None
    except lay.LayoutError:
        return True       # unsafe stored text is never taken as an old survey


def approved_product_folder(readable_id: str, lay, settings) -> Path:
    """The local sealed product folder of an approved survey, proven against its manifest.

    Raises:
        ToolRefusal: no approval in ATLAS, no proven products copy, no local sealed folder, or a
            folder that no longer matches its manifest.
    """
    facts = approval_facts(readable_id)
    if not all(facts.get(key) for key in APPROVAL_KEYS):
        raise ToolRefusal(f"{readable_id}: no person has approved this product in ATLAS, so nothing of it "
                          f"leaves this machine; approve it in ATLAS first")
    proven = [line for line in _registry().copies_for(short_id=readable_id, what=COPY_WHAT_PRODUCT)
              if line.get("check_state") == CHECK_MATCHED]
    if not proven:
        raise ToolRefusal(f"{readable_id}: approved by {facts['approved_by']}, but the copies index holds no "
                          f"proven products copy of it, so Approve has not finished; nothing was sent")
    try:
        folder = Path(lay.analysis_product_folder(settings, readable_id).path)
        if not folder.is_dir():
            raise ToolRefusal(f"{readable_id}: its approved product folder {folder} is not on this machine; "
                              f"fetch its products from ATLAS first")
        check = lay.check_seal(str(folder))
    except lay.LayoutError as exc:
        raise ToolRefusal(f"{readable_id}: its approved product folder could not be read: {exc}") from exc
    if not check.passed:
        raise ToolRefusal(f"{readable_id}: the product folder {folder} no longer matches its manifest "
                          f"(missing {list(check.missing)}, added {list(check.added)}, changed "
                          f"{list(check.changed)}); nothing was sent")
    return folder


def product_model_file(folder: Path, readable_id: str, word: str, ext: str = MODEL_EXT) -> Path:
    """One model file of a sealed product folder, "<short id>_<word><ext>"; ToolRefusal when absent."""
    path = folder / f"{readable_id}_{word}{ext}"
    if not path.is_file():
        raise ToolRefusal(f"{readable_id}: the sealed product folder {folder} holds no {path.name}")
    return path


def build_upload_zip(folder: Path, readable_id: str, out: Path) -> Path:
    """Zip the sealed low model (OBJ, MTL, JPEG page) of `folder` into out/<id>_sketchfab.zip; its path.

    The sealed folder is only read. The zip is written beside itself under a temporary name and
    renamed once whole, so an interrupted build never leaves a zip that looks finished.

    Raises:
        ToolRefusal: a low model file is missing or the zip cannot be written.
    """
    files = [product_model_file(folder, readable_id, LOW_MODEL_WORD, ext) for ext in LOW_MODEL_EXTS]
    target = out / f"{readable_id}{UPLOAD_ZIP_SUFFIX}"
    temp = out / (target.name + ZIP_TEMP_SUFFIX)
    try:
        with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in files:
                archive.write(path, arcname=path.name)
        os.replace(temp, target)
    except OSError as exc:
        raise ToolRefusal(f"{readable_id}: the upload archive {target} could not be written: {exc}") from exc
    return target


class SketchfabWebClient:
    """The real Sketchfab client of the approved-product path: ordinary Python, the token in memory only."""

    def __init__(self, opener=None):
        """`opener`: None sends through sketchfab_lookup's own default opener, the one network sender."""
        self.opener = opener

    def upload(self, token: str, zip_path: Path, title: str, description: str, tags: list) -> str:
        """POST /v3/models with the archive, title, description and tags; the new model's uid.

        Raises:
            sketchfab_copy.SketchfabCopyError: the archive cannot be read, the API refused, or its
                answer names no uid.
        """
        try:
            data = Path(zip_path).read_bytes()
        except OSError as exc:
            raise sketchfab_copy.SketchfabCopyError(f"{zip_path} cannot be read for upload: {exc}") from exc
        fields = {"name": title, "description": description, "tags": list(tags), "isPublished": False}
        body, content_type = sketchfab_lookup._multipart_body_with_file(fields, "modelFile", Path(zip_path).name, data)
        request = urllib.request.Request(SKETCHFAB_UPLOAD_URL, data=body, method="POST",
                                         headers={"Authorization": f"Token {token}", "Content-Type": content_type})
        answer = sketchfab_lookup._send_request(request, self.opener, f"an upload of {Path(zip_path).name}")
        try:
            uid = json.loads(answer.decode("utf-8")).get("uid")
        except (ValueError, AttributeError) as exc:
            raise sketchfab_copy.SketchfabCopyError(f"Sketchfab's answer to the upload is not JSON: {exc}") from exc
        if not uid:
            raise sketchfab_copy.SketchfabCopyError("Sketchfab's answer to the upload names no model uid")
        return uid

    def finish(self, token: str, uid: str, orientation=None) -> list:
        """Shading, a black background, the orientation when given, then public and never downloadable.

        Returns:
            Notes a person reads (a viewer or visibility call that failed, or a downloadable model).
        """
        notes = []
        try:
            sketchfab_lookup.patch_model_options(token, uid, shading=sketchfab_lookup.SHADING_SHADELESS,
                                                 background=BACKGROUND_BLACK, orientation=orientation,
                                                 opener=self.opener)
        except sketchfab_copy.SketchfabCopyError as exc:
            notes.append(f"viewer options not applied: {exc}")
        try:
            warning = sketchfab_lookup.publish_publicly(token, uid, opener=self.opener)
            if warning:
                notes.append(warning)
        except sketchfab_copy.SketchfabCopyError as exc:
            notes.append(f"visibility not confirmed: {exc}")
        return notes


def _sketchfab_place(lay, settings) -> str:
    """The name of the Sketchfab place of the places settings; ToolRefusal when none is listed."""
    try:
        places = lay.store_places(settings, SKETCHFAB_STORE)
    except lay.LayoutError as exc:
        raise ToolRefusal(f"the Sketchfab store of the 3D places settings could not be read: {exc}") from exc
    if not places:
        raise ToolRefusal("the 3D places settings list no Sketchfab place, so a publish could not be recorded "
                          "in the copies index; nothing was sent")
    return places[0].name


def record_sketchfab_copy(row: dict, place: str, url: str, product_copy: str) -> str:
    """The Sketchfab line of the copies index for one published survey (once); its copy id."""
    readable_id = row["readable_id"]
    for line in _registry().copies_for(short_id=readable_id, what=COPY_WHAT_SKETCHFAB):
        if line.get("link") == url:
            return line["copy_id"]
    parts = registry_client.naming().id_parts(readable_id)
    return _registry().record_copy({"site": parts["site"], "transect": parts["transect"],
                                    "season_set": _season_of(readable_id), "short_id": readable_id,
                                    "what": COPY_WHAT_SKETCHFAB, "place": place, "relative_path": "",
                                    "link": url, "check_state": CHECK_NOT_READ,
                                    "note": f"published from the approved product copy {product_copy}"},
                                   registry_client.ACTOR)


def _proven_product_copy(readable_id: str) -> str:
    """The copy id of the proven products line Approve recorded (approved_product_folder checked one exists)."""
    lines = [line for line in _registry().copies_for(short_id=readable_id, what=COPY_WHAT_PRODUCT)
             if line.get("check_state") == CHECK_MATCHED]
    return lines[0]["copy_id"]


def publish_product(row: dict, settings: dict, out: Path, folder: Path, place: str, dry_run: bool,
                    site_names: dict, reference_angle: Optional[tuple], client, log) -> dict:
    """Upload the sealed low model of an approved survey and record it; never writes into `folder`.

    Returns:
        process_survey's record ("published" or "dry_run"); the keyring is read only when publishing.

    Raises:
        ToolRefusal: a real publish of a timepoint of the test site TEST, refused before the key is read.
    """
    readable_id = row["readable_id"]
    record = {"readable_id": readable_id, "status": None, "reason": "", "sketchfab_url": None}
    zip_path = build_upload_zip(folder, readable_id, out)
    title, description = title_and_description(row, readable_id, settings, site_names)
    plan = {"readable_id": readable_id, "product_folder": str(folder), "zip_path": str(zip_path),
           "publish": not dry_run, "title": title, "description": description, "tags": settings["tags"],
           "code": code_record.block(drive_root=locations.vicarius_root().parent)}
    (out / PLAN_NAME).write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
    log(f"approved product folder is {folder}; upload archive {zip_path}")
    if dry_run:
        record.update(status="dry_run", reason=f"built {zip_path.name}; nothing uploaded and no key read")
        log("dry run: built the upload archive; nothing uploaded and no key read")
        return record
    log(f"reading the Sketchfab token from the keyring ({settings['keyring_entry']})")
    token = read_sketchfab_token(settings["keyring_entry"])
    uploaded_at = sketchfab_copy.now_ast_iso()
    uid = client.upload(token, zip_path, title, description, settings["tags"])
    url = sketchfab_lookup.SKETCHFAB_PAGE_URL.format(uid=uid)
    # The facts first: once sketchfab_uploaded_at is written, a rerun skips this survey rather than
    # uploading a second model, even if the copies line below fails. Only the four publish facts:
    # faces, texture size and colour check describe the low model build Voyager 2 recorded, and a
    # publish of that sealed model leaves them as they are.
    registry_client.facts(readable_id, {"sketchfab_uploaded_at": uploaded_at, "sketchfab_title": title,
                                        "sketchfab_url": url, "sketchfab_uid": uid})
    copy_id = record_sketchfab_copy(row, place, url, _proven_product_copy(readable_id))
    for note in client.finish(token, uid, _product_orientation(folder, readable_id, reference_angle, log)):
        log(note)
    record.update(status="published", sketchfab_url=url)
    log(f"published: {url} (copies line {copy_id})")
    return record


def _product_orientation(folder: Path, readable_id: str, reference_angle: Optional[tuple], log):
    """The orientation option of the sealed low model against the reference axis, or None."""
    if reference_angle is None:
        return None
    try:
        vertices = sketchfab_metadata.read_obj_vertices(str(product_model_file(folder, readable_id, LOW_MODEL_WORD)))
        angle, axis = sketchfab_metadata.long_axis_angle_degrees(vertices)
        return sketchfab_metadata.orientation_option(reference_angle[0], reference_angle[1], angle, axis)
    except (ToolRefusal, sketchfab_copy.SketchfabCopyError) as exc:
        log(f"orientation not computed for {readable_id}: {exc}")
        return None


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

    Reuses run_phase2.usable_sketchfab_token (the live Voyager 2 step makes
    the identical read and the identical check before it ever touches a
    Metashape child's environment), translating its stop into this tool's
    own ToolRefusal so a caller here only ever has one exception type to
    catch.

    Raises:
        ToolRefusal: carrying the sentence a person reads, when no key is saved (the entry is
            missing or blank, or the keyring file cannot be read) or the saved key is readable
            in this repository's git history.
    """
    try:
        return run_phase2.usable_sketchfab_token(keyring_entry)
    except run_phase2.sketchfab_key.KeyStop as stop:
        raise ToolRefusal(str(stop)) from None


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
        done = run(command, capture_output=True, text=True, timeout=SHELF_FETCH_TIMEOUT_S,
                   stdin=subprocess.DEVNULL)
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


def _fact_float(readable_id: str, key: str) -> Optional[float]:
    """registry_client.fact_value(readable_id, key) as a float, or None when absent or unparsable
    (the registry stores every fact as text; this tool never shows a bad parse as a 0 or a crash)."""
    value = registry_client.fact_value(readable_id, key)
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _coverage_facts(readable_id: str) -> tuple:
    """(area_m2, length_m, width_m) for the description, each possibly None.

    Reads the newer coverage_area_m2, coverage_length_m and coverage_width_m facts first
    (tally.row_facts's own plainer names, survey-4 T20261104-170423); a survey processed before
    those shipped and never retallied since (found true of MRS_T1_2024ann itself, built 2026-09)
    carries only the older scan_area_m2 and scan_extent they were derived from, so this falls
    back to deriving the same span from scan_extent with sketchfab_metadata.coverage_length_and_width when
    the newer facts are missing, rather than silently reporting less than the registry holds.
    """
    area = _fact_float(readable_id, "coverage_area_m2")
    length = _fact_float(readable_id, "coverage_length_m")
    width = _fact_float(readable_id, "coverage_width_m")
    if area is None:
        area = _fact_float(readable_id, "scan_area_m2")
    if length is None or width is None:
        raw_extent = registry_client.fact_value(readable_id, "scan_extent")
        if raw_extent:
            try:
                derived_length, derived_width = sketchfab_metadata.coverage_length_and_width(
                    json.loads(raw_extent))
            except (ValueError, TypeError):
                derived_length, derived_width = None, None
            length = derived_length if length is None else length
            width = derived_width if width is None else width
    return area, length, width


def title_and_description(row: dict, readable_id: str, settings: dict, site_names: dict) -> tuple:
    """(title, description) for readable_id: sketchfab_metadata.build_title and build_description,
    fed from `row` (the registry's own core columns: original_videos, for the filmed date) and
    its voyager2 facts (scale_error_pct, scale_error_mm, and _coverage_facts's own area, length
    and width). target_faces, texture_size_px and description_template come from `settings`:
    the first two are the decimation and texture target this copy was built to, not a promise
    about the exact delivered count (a zip over sketchfab.max_upload_mb can be rebuilt at a
    smaller face count, up to 3 tries, after this plan, hence this description, is already
    built; review: known, accepted; see this tool's own report for the alternative, publishing
    title and description only after the zip is final); the third is sketchfab.description_template
    (or a version file's own override, review T20261107), build_description's own template text.
    A fact this function could not find drops its own part of the template (sketchfab_metadata's
    own rule).
    """
    area_m2, length_m, width_m = _coverage_facts(readable_id)
    description = sketchfab_metadata.build_description(
        readable_id, site_names,
        date_filmed=sketchfab_metadata.filmed_date_words(row.get("original_videos")),
        coverage_area_m2=area_m2, coverage_length_m=length_m, coverage_width_m=width_m,
        scale_error_pct=_fact_float(readable_id, "scale_error_pct"),
        scale_error_mm=_fact_float(readable_id, "scale_error_mm"),
        target_faces=settings.get("max_faces"), texture_size_px=settings.get("texture_size_px"),
        description_template=settings.get("description_template"))
    return sketchfab_metadata.build_title(readable_id, site_names), description


def _remove_fetched_model_copy(model_folder: Path, out: Path, log) -> None:
    """Delete the Shelf-fetched copy at out/_fetched_model/, once a verified publish (the link
    recorded) means nothing will read it again: fetch_model_folder_from_shelf is the only writer
    of that folder, and resolve_model_folder never reuses it past this survey's own run.

    A no-op, never an error, for every other model_folder: the Voyager 2 stage copy
    (find_on_voyager2_stage, under voyager2_stage) is never touched, and neither is a plain
    local folder outside this tool's own output root; only the exact fetched-copy path this
    survey's own out/ folder owns is ever a candidate.

    Parameters:
        model_folder: resolve_model_folder's own return value for this survey.
        out: this survey's own folder under the tool's output root (output_root/readable_id);
            the small sketchfab_result.json, publish.log, metashape.log and the zip sit directly
            under it, siblings of _fetched_model/, and are never touched by this function.
        log: process_survey's own per-survey logger, signed LO.

    Raises:
        Nothing: a removal that fails (a permission error, a file still open) is logged and
        left for a later run; the survey already published, and must not be reported as failed
        over a disk-space cleanup that did not finish.
    """
    fetched_dir = out / FETCHED_MODEL_DIRNAME
    if model_folder != fetched_dir or not fetched_dir.is_dir():
        return
    try:
        shutil.rmtree(fetched_dir)
        log(f"removed the fetched model copy at {fetched_dir}: this publish was its last reader")
    except OSError as exc:
        log(f"could not remove the fetched model copy at {fetched_dir}: {exc}")


def process_survey(row: dict, settings: dict, output_root: Path, force: bool, dry_run: bool,
                   timeout_s: float, site_names: Optional[dict] = None,
                   reference_angle: Optional[tuple] = None, ssh_run=None, run=None,
                   stage_root: Optional[Path] = None, reencode_run=None, client=None) -> dict:
    """Build, and (unless dry_run) publish, one survey's Sketchfab copy; never raises.

    A survey of the new places (is_product_survey) is published only once approved in ATLAS, from
    its sealed low model, through `client`; every other survey keeps the Metashape build below.

    Parameters:
        client: the Sketchfab client of the approved-product path; None means SketchfabWebClient()
            (tests pass a stand-in, so no test ever uploads).
        site_names: the platform's own site code table (flyover.read_site_names's own shape),
            for the title and description; {} by default (every title then falls back to the
            bare site code, build_title's own rule), since a caller that does not care about the
            exact title text (most of this file's own tests) need not read that CSV at all.
        reference_angle: reference_long_axis's own return shape, for the orientation PATCH; None
            (the default) applies shading and a black background to a real publish but no
            orientation at all, which every test in this file but the ones naming it directly is
            written to expect.
        ssh_run: the Shelf-fetch command runner (tests pass a stand-in).
        run: the Metashape subprocess runner; None means subprocess.run (tests pass a stand-in).
        stage_root: the Voyager 2 stage to search for a local copy before trying the Shelf;
            locations.stage_root() by default (tests pass a stand-in).
        reencode_run: the processing-recovery re-encode subprocess runner (review T20261107),
            distinct from `run`, the Metashape one; None means subprocess.run (tests pass a
            stand-in).

    Returns:
        {"readable_id", "status" ("published", "built_not_published",
        "dry_run", "skipped", "refused", "failed"), "reason",
        "sketchfab_url"}.
    """
    run = run or subprocess.run
    site_names = site_names if site_names is not None else {}
    readable_id = row["readable_id"]
    record = {"readable_id": readable_id, "status": None, "reason": "", "sketchfab_url": None}
    out = output_root / readable_id
    try:
        refuse_sealed_output(out, readable_id, "Sketchfab")
    except ToolRefusal as exc:
        record.update(status="refused", reason=str(exc))
        print(f"{now_ast()} LO: refused: {exc}", flush=True)
        return record
    out.mkdir(parents=True, exist_ok=True)
    log_path = out / LOG_NAME

    def log(message: str) -> None:
        """Print and append one line, signed LO (this tool always acts for Lauren)."""
        line = f"{now_ast()} LO: {message}"
        print(line, flush=True)
        with open(log_path, "a", encoding="utf-8") as handle:
            handle.write(line + "\n")

    try:
        # A timepoint of the test site TEST is a test and only a test: a real run is refused here, on
        # every path and with or without --force, before any key is read or any plan is made.
        if not dry_run and _registry().is_test_row(readable_id):
            raise ToolRefusal(f"{readable_id}: a timepoint of the test site is only ever built with --dry-run; "
                              f"nothing was uploaded and no key read")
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
            # Lauren's ruling, hardcoded in flyover.SKETCHFAB_EXCLUDED_SEASONS, never a setting:
            # 2023ann and 2024_pbl never reach Sketchfab, every other season does; flyover.skip_reason
            # is the one place that token is built and checked, shared with step2_export.py's own
            # automatic step_sketchfab so the two paths never drift. --force overrides this exactly
            # like the already-published skip just below, for a deliberate one-off.
            excluded = flyover.skip_reason(readable_id)
            if excluded:
                raise ToolRefusal(f"{readable_id}: {excluded}; rerun with --force to publish it anyway")
        # Design R6: a survey of the new places leaves this machine only after Approve in ATLAS;
        # every check of that path runs here, before anything is built, read or sent.
        lay, places = _layout()
        product_folder = None
        if is_product_survey(row, lay, places):
            product_folder = approved_product_folder(readable_id, lay, places)
            sketchfab_place = _sketchfab_place(lay, places)
        if not force:
            # Review D4: an upload whose link lookup never resolved still has sketchfab_uploaded_at
            # recorded, so the skip check honours that fact too, not only sketchfab_url, or a
            # rerun without --force would publish a duplicate.
            already_url = registry_client.fact_value(readable_id, "sketchfab_url")
            already_at = registry_client.fact_value(readable_id, "sketchfab_uploaded_at")
            if already_url or already_at:
                reason = already_url or f"uploaded at {already_at} (link not yet confirmed)"
                if product_folder is not None and already_url:
                    # A publish whose copies line was not written (stopped after its facts) gets it now.
                    record_sketchfab_copy(row, sketchfab_place, already_url, _proven_product_copy(readable_id))
                record.update(status="skipped", sketchfab_url=already_url,
                              reason=f"already published ({reason}); rerun with --force to publish again")
                log(f"skipped: already published ({reason})")
                return record
        if product_folder is not None:
            return publish_product(row, settings, out, product_folder, sketchfab_place, dry_run, site_names,
                                   reference_angle, client or SketchfabWebClient(), log)
        log("resolving the delivered model folder")
        model_folder = resolve_model_folder(row, readable_id, output_root, ssh_run=ssh_run, stage_root=stage_root)
        obj_path = model_folder / f"{readable_id}.obj"
        if not obj_path.is_file():
            raise ToolRefusal(f"{readable_id}: no {obj_path}")
        log(f"model folder is {model_folder}")
        publish = not dry_run
        title, description = title_and_description(row, readable_id, settings, site_names)
        plan = {"readable_id": readable_id, "obj_path": str(obj_path), "output_folder": str(out),
               "settings": settings, "publish": publish, "title": title, "description": description,
               "tags": settings["tags"],
               "code": code_record.block(drive_root=locations.vicarius_root().parent)}
        log(code_record.sentence(plan["code"]))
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
            done = run(command, capture_output=True, text=True, env=env, timeout=timeout_s,
                       stdin=subprocess.DEVNULL)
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
                    # outcome["sketchfab_title"] is the exact title plan["title"] just published
                    # under (sketchfab_copy.py's own result, set at publish time), so there is
                    # nothing to guess here; candidate_titles still backs it with the human title
                    # and readable_id in case this run's own outcome predates that fact somehow.
                    titles = sketchfab_lookup.candidate_titles(readable_id, outcome.get("sketchfab_title"),
                                                               site_names)
                    found, matched_title = sketchfab_lookup.find_uploaded_model_trying_titles(
                        token, titles, created_after=created_after)
                    outcome["sketchfab_uid"] = found["uid"]
                    outcome["sketchfab_url"] = sketchfab_lookup.SKETCHFAB_PAGE_URL.format(uid=found["uid"])
                    outcome["sketchfab_title"] = matched_title
                except sketchfab_copy.SketchfabCopyError as exc:
                    log(f"published, link pending: {exc}")
            if outcome.get("sketchfab_uid"):
                # Shading and a black background apply to every published model regardless;
                # orientation only when reference_angle is given and this survey's own OBJ (the
                # same model_folder already resolved above) yields a long axis to compare it to.
                try:
                    apply_viewer_options(token, outcome["sketchfab_uid"], row, output_root, reference_angle,
                                         log=log, ssh_run=ssh_run, stage_root=stage_root)
                except sketchfab_copy.SketchfabCopyError as exc:
                    log(f"viewer options not applied: {exc}")
                # Lauren's own ruling, "there must be no gaps": every publish is PATCHed public,
                # never downloadable, regardless of what is_private and is_draft happened to be
                # at publish time.
                try:
                    download_warning = sketchfab_lookup.publish_publicly(token, outcome["sketchfab_uid"])
                    if download_warning:
                        log(download_warning)
                except sketchfab_copy.SketchfabCopyError as exc:
                    log(f"visibility not confirmed: {exc}")
                # Review T20261107: Metashape's own JPEG texture occasionally trips Sketchfab's
                # own processing pipeline; wait for it, and recover (re-encode and re-upload, up
                # to twice) when it failed.
                if outcome.get("zip_path"):
                    try:
                        processing_note = sketchfab_lookup.recover_failed_processing(
                            token, outcome["sketchfab_uid"], outcome["zip_path"],
                            interpreter=settings["reencode_interpreter"], script_path=str(REENCODE_SCRIPT),
                            scratch_dir=str(out), log=log, run=reencode_run)
                        if processing_note:
                            log(processing_note)
                    except sketchfab_copy.SketchfabCopyError as exc:
                        log(f"processing recovery not attempted: {exc}")
                else:
                    log(f"{readable_id}: no zip_path on the outcome; processing could not be checked")
            registry_client.configure(test_run=False)
            registry_client.facts(readable_id, sketchfab_copy.registry_facts(outcome))
            record["status"] = "published"
            record["sketchfab_url"] = outcome.get("sketchfab_url")
            log(f"published: {outcome.get('sketchfab_url') or '(link pending)'}")
            if outcome.get("sketchfab_url"):
                # A verified publish (the link recorded): this survey's only reader of the
                # fetched model copy is done with it. A link still pending keeps it, in case a
                # later --resolve-links or a retry needs the OBJ again.
                _remove_fetched_model_copy(model_folder, out, log)
        else:
            record["status"] = "dry_run" if dry_run else "built_not_published"
            log(outcome.get("note") or "built; not published")
        return record
    except ToolRefusal as exc:
        record.update(status="refused", reason=str(exc))
        log(f"refused: {exc}")
        return record
    except sketchfab_copy.SketchfabCopyError as exc:
        record.update(status="failed", reason=str(exc))
        log(f"failed: {exc}")
        return record
    except Exception as exc:  # one survey's bug must never stop the batch
        record.update(status="failed", reason=f"unexpected {type(exc).__name__}: {exc}")
        log(f"failed unexpectedly: {exc}")
        return record


def resolve_pending_links(rows: list, settings: dict, output_root: Path, site_names: Optional[dict] = None) -> list:
    """Look up and record the Sketchfab link for each of `rows` whose sketchfab_uploaded_at is
    set and sketchfab_url is still empty, with no Metashape run at all: the upload itself
    already happened on an earlier run; only the lookup (review: moved out of sketchfab_copy.py,
    which runs inside Metashape and has no ssl module for an https:// call) was left undone.
    Logged the same way process_survey is, to <output_root>/<readable_id>/publish.log.

    Parameters:
        site_names: the platform's own site code table, for candidate_titles's own human-title
            candidate; {} by default (falls back to the bare site code, build_title's own rule).

    Returns:
        [{"readable_id", "status" ("resolved", "pending", "refused"), "reason",
        "sketchfab_url"}, ...]. "pending" (the lookup still found nothing under any of
        candidate_titles's own candidates) is not a failure: the same upload stays found by a
        later --resolve-links, exactly as a normal publish's own "link pending" note already does.
    """
    registry_client.configure(test_run=False)
    site_names = site_names if site_names is not None else {}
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
                recorded_title = registry_client.fact_value(readable_id, "sketchfab_title")
                titles = sketchfab_lookup.candidate_titles(readable_id, recorded_title, site_names)
                found, matched_title = sketchfab_lookup.find_uploaded_model_trying_titles(
                    token, titles, created_after=created_after)
                url = sketchfab_lookup.SKETCHFAB_PAGE_URL.format(uid=found["uid"])
                registry_client.facts(readable_id, {"sketchfab_uid": found["uid"], "sketchfab_url": url,
                                                    "sketchfab_title": matched_title})
                record.update(status="resolved", sketchfab_url=url)
                log(f"resolved: {url}")
            except (ToolRefusal, sketchfab_copy.SketchfabCopyError) as exc:
                record.update(status="pending", reason=str(exc))
                log(f"still pending: {exc}")
        records.append(record)
    return records


REFERENCE_READABLE_ID = "MRS_T1_2024ann"  # Lauren's own screenshot: treated as its native, unrotated view
BACKGROUND_BLACK = {"color": "#000000"}


def reference_long_axis(output_root: Path, ssh_run=None, stage_root: Optional[Path] = None) -> Optional[tuple]:
    """(angle_degrees, vertical_axis_index) of REFERENCE_READABLE_ID's own delivered OBJ: every
    other model's own orientation PATCH is computed against this. None when the reference's own
    row, model folder or OBJ cannot be found or read; never fatal to a caller, since shading and
    background still apply to every model with no orientation at all in that case.
    """
    try:
        rows = registry_client.rows_for(ids=[REFERENCE_READABLE_ID])
        model_folder = resolve_model_folder(rows[0], REFERENCE_READABLE_ID, output_root, ssh_run=ssh_run,
                                            stage_root=stage_root)
        vertices = sketchfab_metadata.read_obj_vertices(str(model_folder / f"{REFERENCE_READABLE_ID}.obj"))
        return sketchfab_metadata.long_axis_angle_degrees(vertices)
    except (KeyError, ToolRefusal, sketchfab_copy.SketchfabCopyError, registry_client.RegistryUnavailable):
        return None


def apply_viewer_options(token: str, uid: str, row: dict, output_root: Path, reference_angle: Optional[tuple],
                         log=None, ssh_run=None, stage_root: Optional[Path] = None) -> None:
    """PATCH shading (shadeless) and a black background onto uid, always; an orientation that
    matches this survey's own long axis to reference_angle's, only when reference_angle is given
    and this survey's own OBJ can be found and read (see sketchfab_metadata's own module-level
    review comment on what that match does, and does not, confirm). A failure to read this
    survey's own OBJ, or to compute its angle, is logged (never raised) and simply leaves
    orientation out: shading and background still PATCH through regardless.
    """
    log = log or (lambda message: None)
    readable_id = row["readable_id"]
    orientation = None
    if reference_angle is not None:
        try:
            model_folder = resolve_model_folder(row, readable_id, output_root, ssh_run=ssh_run,
                                                stage_root=stage_root)
            vertices = sketchfab_metadata.read_obj_vertices(str(model_folder / f"{readable_id}.obj"))
            model_angle, model_axis = sketchfab_metadata.long_axis_angle_degrees(vertices)
            orientation = sketchfab_metadata.orientation_option(reference_angle[0], reference_angle[1],
                                                                 model_angle, model_axis)
        except (ToolRefusal, sketchfab_copy.SketchfabCopyError) as exc:
            log(f"orientation not computed for {readable_id}: {exc}")
    sketchfab_lookup.patch_model_options(token, uid, shading=sketchfab_lookup.SHADING_SHADELESS,
                                         background=BACKGROUND_BLACK, orientation=orientation)


def update_metadata_for_survey(row: dict, settings: dict, site_names: dict, token: str, output_root: Path,
                               reference_angle: Optional[tuple]) -> dict:
    """PATCH the current title, description, tags, viewer options and visibility onto
    readable_id's already-published Sketchfab model, with no Metashape run at all.

    Finds the model by its own recorded sketchfab_uid when the registry has one; when it does
    not, by sketchfab_lookup.candidate_titles's own order: this survey's own recorded
    sketchfab_title (known with certainty whenever it was published after this review), then the
    current human title, then its bare readable_id (every publish's title before this review).
    That lookup's own created_after floor is sketchfab_uploaded_at, the same as every other
    lookup in this file. A uid or title found only by searching is written back to the registry's
    own facts, so a later call here needs no second search for the same survey.

    Returns:
        {"readable_id", "status" ("updated", "refused"), "reason", "sketchfab_url"}.
    """
    readable_id = row["readable_id"]
    record = {"readable_id": readable_id, "status": None, "reason": "", "sketchfab_url": None}
    uploaded_at = registry_client.fact_value(readable_id, "sketchfab_uploaded_at")
    if not uploaded_at:
        record.update(status="refused", reason="no sketchfab_uploaded_at recorded; nothing to update")
        return record
    uid = registry_client.fact_value(readable_id, "sketchfab_uid")
    try:
        if not uid:
            created_after = sketchfab_lookup.created_after_from_uploaded_at(uploaded_at)
            recorded_title = registry_client.fact_value(readable_id, "sketchfab_title")
            titles = sketchfab_lookup.candidate_titles(readable_id, recorded_title, site_names)
            found, matched_title = sketchfab_lookup.find_uploaded_model_trying_titles(
                token, titles, created_after=created_after)
            uid = found["uid"]
            registry_client.facts(readable_id, {
                "sketchfab_uid": uid, "sketchfab_url": sketchfab_lookup.SKETCHFAB_PAGE_URL.format(uid=uid),
                "sketchfab_title": matched_title})
        title, description = title_and_description(row, readable_id, settings, site_names)
        sketchfab_lookup.patch_model_metadata(token, uid, title, description, settings["tags"])
        apply_viewer_options(token, uid, row, output_root, reference_angle)
        # Lauren's own ruling, "there must be no gaps": --update-metadata is what makes every
        # survey already published before this review public too, never downloadable, regardless
        # of what is_private and is_draft were set to at publish time.
        download_warning = sketchfab_lookup.publish_publicly(token, uid)
        record.update(status="updated", sketchfab_url=sketchfab_lookup.SKETCHFAB_PAGE_URL.format(uid=uid),
                      reason=download_warning or "")
    except sketchfab_copy.SketchfabCopyError as exc:
        record.update(status="refused", reason=str(exc))
    return record


def update_metadata(rows: list, settings: dict, site_names: dict, output_root: Path) -> list:
    """update_metadata_for_survey for each of `rows`, reading the Sketchfab token once and the
    reference's own long axis once (never either when `rows` is empty, so a run that finds
    nothing to update never even needs the keyring or the reference survey's own OBJ).

    Raises:
        ToolRefusal: the keyring's own message, when `rows` is non-empty and the token cannot be
            read.
    """
    if not rows:
        return []
    token = read_sketchfab_token(settings["keyring_entry"])
    reference_angle = reference_long_axis(output_root)
    return [update_metadata_for_survey(row, settings, site_names, token, output_root, reference_angle)
           for row in rows]


def build_parser() -> argparse.ArgumentParser:
    """The command line."""
    parser = argparse.ArgumentParser(description="Build, and unless told not to publish, a Sketchfab-ready "
                                                 "copy of a finished Voyager 2 survey.")
    parser.add_argument("--readable-id", action="append", dest="readable_ids", default=[],
                        help="one survey (repeatable, or comma separated); without it, every Voyager 2 "
                             "survey the registry marks step2_status complete, or, with --resolve-links, "
                             "every survey with a pending link")
    parser.add_argument("--force", action="store_true", help="publish again even if the registry already "
                                                              "records a sketchfab_url for this survey, or "
                                                              "if its season is one flyover.SKETCHFAB_EXCLUDED_SEASONS "
                                                              "excludes")
    parser.add_argument("--dry-run", action="store_true", help="build and run the colour check only; "
                                                                "never reads the keyring or uploads anything")
    parser.add_argument("--resolve-links", action="store_true",
                        help="look up and record the Sketchfab link for a survey already published whose "
                             "sketchfab_url is still empty; no Metashape run")
    parser.add_argument("--update-metadata", action="store_true",
                        help="PATCH the current title, description and tags onto every survey already "
                             "published; no Metashape run")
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
    try:
        refusal = registry_client.left_out_refusal(ids) if ids else ""
    except registry_client.RegistryUnavailable as exc:
        refusal = str(exc)
    if refusal:
        print(f"sketchfab_publish refused: {refusal}", file=sys.stderr)
        return EXIT_REFUSED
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
        site_names = flyover.read_site_names(flyover.default_site_table())
        records = resolve_pending_links(rows, settings, output_root, site_names)
        _report(records)
        failed = [r for r in records if r["status"] == "refused"]
        return EXIT_FAILED if failed else EXIT_OK
    if args.update_metadata:
        try:
            rows = registry_client.rows_for(ids=ids) if ids else registry_client.published_sketchfab_rows()
        except (KeyError, registry_client.RegistryUnavailable) as exc:
            print(f"sketchfab_publish refused: {exc}", file=sys.stderr)
            return EXIT_REFUSED
        if not rows:
            print("sketchfab_publish: no published survey to update")
            return EXIT_OK
        site_names = flyover.read_site_names(flyover.default_site_table())
        try:
            records = update_metadata(rows, settings, site_names, output_root)
        except ToolRefusal as exc:
            print(f"sketchfab_publish refused: {exc}", file=sys.stderr)
            return EXIT_REFUSED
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
    site_names = flyover.read_site_names(flyover.default_site_table())
    reference_angle = reference_long_axis(output_root)
    records = [process_survey(row, settings, output_root, args.force, args.dry_run, args.timeout_s, site_names,
                              reference_angle) for row in rows]
    _report(records)
    failed = [r for r in records if r["status"] in ("failed", "refused")]
    return EXIT_FAILED if failed else EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
