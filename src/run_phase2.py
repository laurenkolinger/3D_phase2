#!/usr/bin/env python3
"""
Module: run_phase2.py
Purpose: The command line entry of Voyager 2. Validates a run over one
    transect's processing folder, takes the processing lock, checks free
    space and memory (and the GPU right of way when a card is used), launches
    step2_export.py inside Metashape, turns its event lines into run state and
    registry writes, and tallies the output folder: manifest, markers-derived
    alignment spread, text files, row facts, and for a real run the step 2
    registry cells and snapshot.
Inputs: flags only, never a prompt (module.yaml cli.flag_map drives them from
    the desktop form or the driver). A real run takes --ids (or --site and
    --transect) of rows whose processing_location is one local processing
    folder; a test run (--test-run) takes --source-folder, a test copy on the
    Voyager 2 stage, and writes only the voyager2 facts. Both need --run-dir,
    a run folder the launcher minted. A real run also takes --shelf-source,
    the Shelf path the driver pulled the processing folder from, and works
    only on a driver copy in the Voyager 2 stage, never on the Edit bench.
Outputs: <SITE>_<T#>_3doutput beside the processing folder (see README.md),
    project.json in the run folder, <processing folder>/console/step2_<stamp>.log,
    registry writes as described above, a row per product in the module's
    manifest.csv, and a <product>.meta.json sidecar beside each declared
    output that exists (every run; a real run's per-timepoint products need a
    completed row, the manifest and the psx need only the file). Exit codes:
    0 done, 42 paused, 3 refused, 1 failed, 6 told to publish to Sketchfab
    while no usable Sketchfab key is saved (nothing was started or uploaded).

Usage:
    python3 src/run_phase2.py --test-run --source-folder <stage>/test_<stamp>/MRS_T1_3D \\
        --run-dir <VICARIUS_ROOT>/modules/3D_phase2/inprocess/run_<...> --ids MRS_T1_2023ann,... \\
        --limit-scale-mm 4.94 --limit-scale-pct 0.66 --limit-spread-mm 8.65 --cpu-only --yes
"""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import artifact_manifest  # noqa: E402
import code_record  # noqa: E402
import events  # noqa: E402
import gpu_claim  # noqa: E402
import locations  # noqa: E402
import manifest_out  # noqa: E402
import metashape_procs  # noqa: E402
import params as params_mod  # noqa: E402
import progress_state  # noqa: E402
import registry_client  # noqa: E402
import run_state  # noqa: E402
import sketchfab_copy  # noqa: E402
import sketchfab_key  # noqa: E402
import sketchfab_lookup  # noqa: E402
import sketchfab_metadata  # noqa: E402
import space_check  # noqa: E402
import tally  # noqa: E402

MODULE = "3D_phase2"
EXPORT_SCRIPT = SRC_DIR / "step2_export.py"
REENCODE_SCRIPT = SRC_DIR / "sketchfab_reencode.py"
PAUSE_EXIT_CODE = 42
EXIT_OK = 0
EXIT_FAILED = 1
EXIT_REFUSED = 3
# A run told to publish to Sketchfab while no usable key is saved: a code of its
# own, so a launcher can show "import a key" apart from every other stop.
EXIT_SKETCHFAB_KEY = sketchfab_key.EXIT_CODE
SKETCHFAB_ON = "on"
METASHAPE_SEARCH_PATHS = ("/home/bizon/applications/metashape-pro_2_2_2_amd64/metashape-pro/metashape",)
METASHAPE_ENV = "METASHAPE_PATH"
SCALE_UTILS_REL = ("modules", "3D_phase_1", "github_repo", "src")
PAUSE_SENTINEL = ".pause_requested"
LOCK_NAME = ".processing.lock"
LOCK_RETRIES = 3
LOCK_RETRY_S = 0.2
CONSOLE_DIR = "console"
PLAN_NAME = "voyager2_plan.json"
DEFAULT_INITIALS = "LO"
STAMP = "%Y%m%d-%H%M%S"
GB = 1_000_000_000
MM_PER_M = 1000.0
GPU_PROCEED = ("granted", "unregistered")
# Who a memory refusal names: a CPU run needs compute.min_available_gb, and
# beside a manual edit window at least the ladder's beside_editor_min_available_gb.
CPU_RUN_LABEL = "VOYAGER 2 on the CPU"
CPU_RUN_BESIDE_EDITOR_LABEL = "VOYAGER 2 on the CPU beside a manual edit window"
STEP_OF_STAGE = {"scanning": 1, "tallying": 3}
# finish()'s fallback step when project.json shows nothing "running" (the
# ordinary successful run, where tally() already marked step 3 running).
FINAL_STEP = "3"
RESUMED_NOTE = "resumed after interrupted run"
INACTIVE_STAGES = ("", "done", "failed")
RUN_ID_MAX = 200
AST = timezone(timedelta(hours=-4))
CELL_STAMP = "%Y-%m-%d %H:%M:%S"
# A Shelf path as the driver records it: host:/absolute/path (spec 4.13 pullbacks[].shelf).
SHELF_STRING = re.compile(r"^[^\s/:]+:/\S+\Z")
STALE_LOCK_NOTE = "removed a lock left by an ended Metashape session"
TEST_RUN_KIND, DRIVER_RUN_KIND = "test", "driver"   # manifest_out.RUN_KINDS
# The largest saved Voyager 2 psx a real turn hands the driver to upload while
# psx.keep_ortho_and_dem is false. Without its orthomosaic and DEM assets the
# MRS_T1 psx is about 6.5 GB; one that kept them is about 939 GB, which only a
# failed removal produces. Above the cap every row of the run fails, so the
# driver's turn stops at its module stage and uploads nothing.
REAL_TURN_PSX_CAP_GB = 50
MANIFEST_NAME = "vigil_manifest.json"
# The shared season library (psx_seasons.chunk_role) a run on the new places hands step2_export.py.
SEASONS_LIB_REL = ("_METADATA", "3d", "seasons")
# The manifest header's description of where every raster sits: the chunk
# world frame the manual edit placed every chunk in, seen from above.
COORDINATE_FRAME = "chunk world frame after manual edit placement"
PROJECTION = "top view, XY plane"


def ast_time(text):
    """An AST datetime from an ISO stamp with an offset or a cell stamp without one (read as AST), else None."""
    if not isinstance(text, str) or not text.strip():
        return None
    try:
        parsed = datetime.fromisoformat(text.strip())
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=AST)


def now_ast(fmt: str = CELL_STAMP) -> str:
    """Now in Atlantic Standard Time, formatted (registry cells use YYYY-MM-DD HH:MM:SS)."""
    return datetime.now(AST).strftime(fmt)


class Refusal(RuntimeError):
    """A run Voyager 2 will not start; the message is the sentence a person reads."""


def build_parser() -> argparse.ArgumentParser:
    """The command line; every flag is one module.yaml cli.flag_map names."""
    p = argparse.ArgumentParser(description="VOYAGER 2: export the delivered products of one edited transect.")
    p.add_argument("--ids", default="", help="comma-separated readable ids, all of one transect")
    p.add_argument("--site", default="", help="site code, with --transect, instead of --ids")
    p.add_argument("--transect", default="", help="transect code, with --site")
    p.add_argument("--run-id", default="", help="the run id recorded in facts, manifest and report")
    p.add_argument("--run-dir", required=True, help="the run folder the launcher minted")
    p.add_argument("--params-version", default="", help="the voyagerparams version recorded with the run")
    p.add_argument("--params-file", default="", help="a voyagerparams version file with a voyager2 block")
    p.add_argument("--limit-scale-mm", type=float, required=True, help="scale error limit in mm")
    p.add_argument("--limit-scale-pct", type=float, required=True, help="scale error limit in percent")
    p.add_argument("--limit-spread-mm", type=float, required=True, help="alignment spread limit in mm")
    p.add_argument("--settings-saved-at", default="", help="when those limits were saved")
    p.add_argument("--settings-saved-by", default="", help="who saved those limits")
    p.add_argument("--force", action="store_true",
                   help="rebuild every product even when a verified one exists; a relaunch of an "
                        "unfinished run in the same --run-dir keeps what it rebuilt")
    p.add_argument("--test-run", action="store_true", help="a test run on a copy: only the voyager2 facts are written")
    p.add_argument("--source-folder", default="", help="the test copy, with --test-run")
    p.add_argument("--test-source", default="", help="the folder the test copy was made from, recorded as a fact")
    p.add_argument("--shelf-source", default="", help="a driver run: the Shelf path host:/.../<SITE>_<T#>_3D "
                                                      "the processing folder was pulled from")
    p.add_argument("--cpu-only", action="store_true", help="never touch a card, whatever the parameters say")
    p.add_argument("--sketchfab", choices=("", "on", "off"), default="",
                   help="on publishes a Sketchfab copy of each timepoint of this run; left out or off, "
                        "this run publishes nothing, whatever a parameter file says. With on and no "
                        "usable key saved in the keyring the run stops before it starts, exit 6")
    p.add_argument("--sketchfab-description-template", default="",
                   help="a UTF-8 text file whose contents override sketchfab.description_template for "
                        "this run only; left out, the setting stands")
    p.add_argument("--initials", default=DEFAULT_INITIALS, help="initials for the run's access log")
    p.add_argument("--purpose", default="", help="purpose of the run, for the access log")
    p.add_argument("--yes", action="store_true", help="accepted for the runner; Voyager 2 never prompts")
    return p


def _positive(value: float, flag: str) -> float:
    """Refuse a limit that is not a finite number above zero."""
    if not (value > 0) or value == float("inf"):
        raise Refusal(f"{flag} must be a number above zero, got {value}")
    return value


def validate_args(args) -> None:
    """Every flag checked before anything is touched; raises Refusal with the sentence."""
    for flag in ("limit_scale_mm", "limit_scale_pct", "limit_spread_mm"):
        _positive(getattr(args, flag), "--" + flag.replace("_", "-"))
    args.id_list = [i.strip() for i in args.ids.split(",") if i.strip()]
    if not args.id_list and not (args.site and args.transect):
        raise Refusal("name the timepoints with --ids, or --site with --transect")
    if args.id_list and (args.site or args.transect):
        raise Refusal("give --ids or --site with --transect, not both")
    if args.test_run != bool(args.source_folder):
        raise Refusal("--test-run and --source-folder go together")
    if args.test_source and not args.test_run:
        raise Refusal("--test-source belongs to a test run")
    if args.test_run and args.shelf_source:
        raise Refusal("--shelf-source belongs to a driver run; a test run records --test-source")
    if not args.test_run and not SHELF_STRING.match(args.shelf_source):
        raise Refusal("a driver run needs --shelf-source, the Shelf path host:/.../<SITE>_<T#>_3D the driver "
                      f"pulled the processing folder from, got {args.shelf_source!r}")
    if len(args.run_id) > RUN_ID_MAX or any(c in args.run_id for c in "/\\\n\r\t"):
        raise Refusal("--run-id must be one line of at most 200 characters with no slash")


# GPU traffic (spec docs/superpowers/specs/2026-09-28-gpu-traffic-design.md,
# section 12): whenever the run is allowed on fewer than every card, the
# check's answer carries a human-readable "notice" string, printed in this
# one format so the call site never repeats a bare literal.
GPU_NOTICE_LINE_FORMAT = "{notice}"

# A notice comes from the GPU traffic registry, which an admin edits through
# the matrix; flatten any control character in it to a single space so it
# always prints as one stdout line no matter what the stored text contains.
_GPU_NOTICE_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")

# The environment variable a launcher (vicarius_ui_os/runner.py, the driver,
# the queue) sets before spawning this script when it has already pinned a
# card; a bare shell invocation never sets it.
CUDA_VISIBLE_DEVICES_ENV = "CUDA_VISIBLE_DEVICES"
CUDA_DEVICE_ORDER_ENV = "CUDA_DEVICE_ORDER"

# The only two variables a GPU traffic answer's "env" is ever applied for
# (spec docs/superpowers/specs/2026-09-28-gpu-traffic-design.md section 7).
# A malformed or hostile answer naming anything else (LD_PRELOAD, PATH, an
# arbitrary variable) must never reach this process's environment: every
# other key is dropped and warned about, never applied.
GPU_ENV_ALLOWED_KEYS = frozenset({CUDA_VISIBLE_DEVICES_ENV, CUDA_DEVICE_ORDER_ENV})

# Set to True the first time gpu_claim.check() rejects the pid= keyword (an
# older gpu_claim.py copy not yet redeployed on this box), so the fallback in
# _check_gpu_right_of_way() logs once per process rather than every call.
_gpu_check_pid_kwarg_unsupported_logged = False

# Set by a desktop launcher (vicarius_ui_os/runner.py, the driver) that has
# already run its own right-of-way check, been granted, and set the card
# environment, before spawning this script inside a "Run in terminal"
# window: bash inside that terminal is not the claimed pid or its child, so
# this script's own startup check would otherwise be refused by the very
# claim the launcher made for it (a second self-refusal, found 2026-09-28,
# distinct from the same-process one the pid= fix above already closes).
# Exactly this string means skip the check; any other value or unset keeps
# today's check with pid (spec docs/superpowers/specs/2026-09-28-gpu-
# traffic-design.md section 7).
VICARIUS_GPU_LAUNCHER_CLAIM_ENV = "VICARIUS_GPU_LAUNCHER_CLAIM"
VICARIUS_GPU_LAUNCHER_CLAIM_VALUE = "1"

# The notice a gated launcher already resolved, carried through the
# environment instead of a check() answer since this script never calls
# check() when VICARIUS_GPU_LAUNCHER_CLAIM_ENV is set.
VICARIUS_GPU_NOTICE_ENV = "VICARIUS_GPU_NOTICE"


def _clean_gpu_notice(notice: str) -> str:
    """Flatten a GPU traffic notice to one printable line.

    Parameters:
        notice: the raw "notice" string from a gpu_claim.check() answer.

    Returns: the notice with every control character replaced by a single
    space and outer whitespace trimmed, so a hostile or corrupted value
    still prints as exactly one stdout line.
    """
    return _GPU_NOTICE_CONTROL_CHARS_RE.sub(" ", notice).strip()


def _emit_gpu_traffic_notice(notice) -> None:
    """Print a GPU traffic notice string, if one is given.

    Parameters:
        notice: the raw notice value, from a gpu_claim.check() answer's
            "notice" field or from the VICARIUS_GPU_NOTICE_ENV environment
            variable a launcher set; anything other than a non-blank str is
            ignored.

    Returns:
        None. Prints the notice once, on its own stdout line, formatted by
        GPU_NOTICE_LINE_FORMAT (spec docs/superpowers/specs/2026-09-28-
        gpu-traffic-design.md section 12). Does nothing when `notice` is
        absent, blank, or only control characters.
    """
    if not isinstance(notice, str) or not notice.strip():
        return
    clean = _clean_gpu_notice(notice)
    if not clean:
        return
    print(GPU_NOTICE_LINE_FORMAT.format(notice=clean))


def _print_gpu_traffic_notice(answer: dict) -> None:
    """Print a GPU traffic notice, if the answer carries one.

    Parameters:
        answer: the gpu_claim.check() decision dict.

    Returns:
        None. Delegates to _emit_gpu_traffic_notice() with answer["notice"].
        Does nothing when the answer carries no "notice", which is always
        true of an "unregistered" answer under the shared GPU traffic
        contract.
    """
    _emit_gpu_traffic_notice(answer.get("notice") if isinstance(answer, dict) else None)


def _apply_gpu_env(answer: dict) -> None:
    """Apply a granted GPU traffic answer's per-card environment.

    Parameters:
        answer: the gpu_claim.check() decision dict on a "granted" decision.

    Returns:
        None. Does nothing when CUDA_VISIBLE_DEVICES is already set in
        os.environ: a launcher that spawned this script has already pinned
        a card, and this only fills the gap a bare shell leaves (spec docs/
        superpowers/specs/2026-09-28-gpu-traffic-design.md section 7).
        Otherwise merges gpu_claim.launch_env(answer) into os.environ so
        run_child()'s "env = dict(os.environ, ...)" (line ~476) and
        ffmpeg's CUDA decoding inherit it, applying only the keys in
        GPU_ENV_ALLOWED_KEYS: an answer must never be able to set an
        arbitrary variable (LD_PRELOAD, PATH, anything else) on this
        process, so any other key is dropped with one warning naming what
        was dropped. Warns on stderr and changes nothing when the answer's
        "env" is not a mapping, when launch_env() raises, or when it
        returns anything other than a dict: an optional per-card pin must
        never be the reason a multi-day reconstruction fails to start.
    """
    if CUDA_VISIBLE_DEVICES_ENV in os.environ:
        return
    raw_env = answer.get("env") if isinstance(answer, dict) else None
    if raw_env is not None and not isinstance(raw_env, dict):
        print(
            f"gpu_claim: the GPU traffic answer's env field was a "
            f"{type(raw_env).__name__}, not a mapping; ignoring it.",
            file=sys.stderr,
        )
    try:
        env = gpu_claim.launch_env(answer)
    except Exception as exc:  # noqa: BLE001 - an optional pin must not stop the run
        print(f"gpu_claim: launch_env failed ({exc}); proceeding without a per-card pin",
              file=sys.stderr)
        return
    if not isinstance(env, dict):
        print("gpu_claim: launch_env did not return a mapping; proceeding without a per-card pin",
              file=sys.stderr)
        return
    dropped = []
    for key, value in env.items():
        if not (isinstance(key, str) and isinstance(value, str)):
            continue
        if key not in GPU_ENV_ALLOWED_KEYS:
            dropped.append(key)
            continue
        os.environ[key] = value
    if dropped:
        print(
            "gpu_claim: the GPU traffic answer's env named "
            f"{', '.join(sorted(dropped))}, which this launcher never "
            f"applies (only {', '.join(sorted(GPU_ENV_ALLOWED_KEYS))} are); dropped.",
            file=sys.stderr,
        )


def _check_gpu_right_of_way() -> None:
    """Ask VICARIUS whether VOYAGER may touch a card right now, and stop unless it may.

    Returns silently on "granted" or "unregistered" (port 5090 unreachable is
    fail-open by design; gpu_claim.py has already warned once on stderr).
    Advisory only, it never claims: the desktop runner or the driver made the
    binding claim with this process's pid before spawning it. On "granted",
    also applies the answer's per-card environment (_apply_gpu_env()) and,
    whenever the answer carries a "notice" (this run is allowed on fewer
    than every card), prints it (_print_gpu_traffic_notice()); nothing
    changes on "unregistered" (spec docs/superpowers/specs/2026-09-28-gpu-
    traffic-design.md, sections 7 and 12). Sends this process's own pid so
    the server can leave out the claim start_job() made for this very run:
    a launcher that spawns run_phase2.py and claims with the child's pid
    must never have that same claim refuse the child's own check() (a
    self-refusal, "model over model", found 2026-09-28). Falls back to
    calling check() without pid=, logged once, when the copy of
    gpu_claim.py on this box predates that keyword.

    Skips the check entirely when VICARIUS_GPU_LAUNCHER_CLAIM_ENV is set to
    VICARIUS_GPU_LAUNCHER_CLAIM_VALUE: a "Run in terminal" launch runs bash
    inside the spawned terminal, which is not the claimed pid or its child,
    so this script's own check() would otherwise be refused by the very
    claim the launcher already made and was granted for it (a second,
    distinct self-refusal found 2026-09-28). The launcher has already
    checked, been granted, and set the card environment itself in that
    case, so this only prints VICARIUS_GPU_NOTICE_ENV, if set, and returns.
    Any other value or an unset variable keeps today's check with pid.

    Raises:
        SystemExit: status 1, after printing the gate's message, on any other
            decision ("refused", "needs_pin", "wait", or a value this code does
            not know), because only the two proceed values mean start.
    """
    if os.environ.get(VICARIUS_GPU_LAUNCHER_CLAIM_ENV) == VICARIUS_GPU_LAUNCHER_CLAIM_VALUE:
        _emit_gpu_traffic_notice(os.environ.get(VICARIUS_GPU_NOTICE_ENV))
        return
    # The helper is contracted never to raise; a bug that broke that contract
    # must never be the reason a long run dies, so a raise here fails open
    # with a warning (found 2026-09-17 by the gate test).
    global _gpu_check_pid_kwarg_unsupported_logged
    try:
        try:
            result = gpu_claim.check(module=MODULE, by=DEFAULT_INITIALS, pid=os.getpid())
        except TypeError:
            if not _gpu_check_pid_kwarg_unsupported_logged:
                print(
                    "gpu_claim: this gpu_claim.py copy does not accept pid=; "
                    "calling check() without it, so a self-refusal against "
                    "this run's own claim cannot be ruled out until the "
                    "copy is refreshed.",
                    file=sys.stderr,
                )
                _gpu_check_pid_kwarg_unsupported_logged = True
            result = gpu_claim.check(module=MODULE, by=DEFAULT_INITIALS)
    except Exception as exc:  # noqa: BLE001 - see the comment above
        print("gpu_claim: the GPU right-of-way check itself failed (" + str(exc) + "); proceeding unregistered",
              file=sys.stderr)
        return
    decision = result.get("decision")
    _print_gpu_traffic_notice(result)
    if decision in GPU_PROCEED:
        if decision == "granted":
            _apply_gpu_env(result)
        return
    message = result.get("message") or "GPU right of way: VOYAGER may not start right now."
    if decision == "wait":
        message += " Start it again when the manual edit window has closed or memory is free."
    print(message, file=sys.stderr)
    sys.exit(1)


def detect_metashape() -> str:
    """The Metashape executable from METASHAPE_PATH or the search list; Refusal when absent (never a prompt)."""
    candidates = [os.environ.get(METASHAPE_ENV)] + list(METASHAPE_SEARCH_PATHS) + [shutil.which("metashape")]
    for path in candidates:
        if path and os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    raise Refusal("Metashape Pro was not found; set METASHAPE_PATH to its executable")


def read_sketchfab_token(keyring_entry: str) -> str:
    """The Sketchfab API token from the VICARIUS keyring (Admin, Open the keyring on the desktop).

    Read only when sketchfab.enabled is true, and handed to the Metashape
    child only through its environment (_sketchfab_env), never a command
    line, a log line, or the plan JSON (Lauren's rule).

    Raises:
        Refusal: naming the keyring's own message, when the entry is
            missing, blank, or the keyring file itself cannot be read.
    """
    metadata_dir = str(locations.vicarius_root() / "_METADATA")
    if metadata_dir not in sys.path:
        sys.path.insert(0, metadata_dir)
    try:
        import vicarius_keyring
    except ImportError as exc:
        raise Refusal(f"the VICARIUS keyring reader could not be imported from {metadata_dir}: {exc}") from exc
    try:
        return vicarius_keyring.secret(keyring_entry)
    except vicarius_keyring.KeyringError:
        # Review D5: vicarius_keyring parses the keyring file as YAML, so a malformed file's
        # own error can carry PyYAML's snippet of the offending line, secret value included (a
        # throwaway reproduction read "sketchfab_api_key: sf-REAL:SECRET: 0002" with a caret
        # under it); this message, and every caller that says it (Voyager 2's own console and
        # console log, the retroactive tool's refusal and publish.log), stays fixed and generic,
        # and "from None" drops the original exception so it never reaches a traceback either.
        raise Refusal(f"the keyring entry {keyring_entry!r} could not be read; open the keyring "
                      f"(Admin, Open the keyring) and check it") from None


class SketchfabOff(RuntimeError):
    """A run that was not sent --sketchfab on asked for the Sketchfab key; it gets none."""


def usable_sketchfab_token(keyring_entry: str) -> str:
    """The saved Sketchfab key, when a run may publish with it.

    The key is learned only through the platform's keyring reader, by entry
    name; it is then compared in memory with the values this repository's
    own git history shows (sketchfab_key.usable).

    Raises:
        sketchfab_key.KeyStop: carrying the one sentence a person reads,
            when no key is saved, the saved key is readable in the
            repository's history, or that history cannot be read.
    """
    try:
        token = read_sketchfab_token(keyring_entry)
    except Refusal:
        raise sketchfab_key.KeyStop(sketchfab_key.MISSING_SENTENCE) from None
    return sketchfab_key.usable(token)


def acquire_project_lock(folder: Path, what: str):
    """Take the exclusive flock on <folder>/.processing.lock that step 1 takes; keep the file open.

    Raises:
        Refusal: naming the holder when another step holds it.
    """
    path = folder / LOCK_NAME
    handle = open(path, "a+")
    for attempt in range(LOCK_RETRIES):
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            if attempt == LOCK_RETRIES - 1:
                handle.seek(0)
                holder = handle.read().strip() or "(unknown holder)"
                handle.close()
                raise Refusal(f"another VICARIUS 3D step is running on {folder} ({holder}); {what} refused")
            time.sleep(LOCK_RETRY_S)
    handle.seek(0)
    handle.truncate()
    handle.write(f"pid={os.getpid()} step=voyager2 host={socket.gethostname()} "
                 f"started={now_ast()} AST\n")
    handle.flush()
    return handle


class Run:
    """One Voyager 2 run: resolution, preflight, the Metashape child, and the tally."""

    def __init__(self, args):
        """Parameters: args, the validated command line."""
        self.args = args
        self.test = args.test_run
        self.initials = args.initials
        self.rows = []
        self.ids = []
        self.left_out = {}
        self.failures = {}
        self.done = set()
        self.completed = set()
        self.run_notes = []
        self.stop_reason = ""
        self.stop_note = ""
        self.notes = {}
        self.row_notes = {}
        self.scan_event = {}
        self.psx_event = {}
        self.refused_reason = ""
        self.tallied = False
        self.code = None
        self.sketchfab_setting_ignored = False
        self.started = time.monotonic()
        self.started_at = now_ast()
        self.log = None
        # The places a real run's copy sits on: the old turn shape, or the new places of the 3D path
        # library (locations.LAYOUT_NEW), whose settings are then kept for the psx_file read.
        self.layout = locations.LAYOUT_OLD
        self.places = None
        self.low_model_only = False

    # -- resolution ---------------------------------------------------------------

    def _leave_out_set_aside_rows(self) -> None:
        """Drop the rows an admin set aside (or whose lifted mark no Mark done has checked) from this run.

        Each dropped row gets one console line; the run keeps the dropped
        ids in `self.left_out` ({id: registry state}) so the spread and the
        manifest leave them out too.

        Raises:
            Refusal: when no row is left, or the registry library cannot say.
        """
        try:
            self.rows, self.left_out = registry_client.drop_left_out(self.rows)
        except registry_client.RegistryUnavailable as exc:
            raise Refusal(str(exc)) from exc
        for rid, state in self.left_out.items():
            what = "is set aside" if state == "set_aside" else f"is {registry_client.left_out_phrase(state)}"
            print(f"{rid} {what}; Voyager 2 leaves it out", flush=True)
        if not self.rows:
            raise Refusal(f"every timepoint named is left out ({', '.join(self.left_out)}), so Voyager 2 has "
                          f"nothing to run")

    def resolve(self) -> None:
        """Rows, the processing folder, the psx, the output folder, parameters and the run folder."""
        args = self.args
        root = locations.vicarius_root()
        self.run_dir = locations.validate_run_dir(args.run_dir, root)
        registry_client.configure(test_run=self.test)
        try:
            self.rows = registry_client.rows_for(ids=args.id_list, site=args.site, transect=args.transect)
        except KeyError as exc:
            raise Refusal(str(exc.args[0])) from exc
        if not self.rows:
            raise Refusal(f"the registry has no rows for {args.site} {args.transect}")
        self._leave_out_set_aside_rows()
        self.ids = [r["readable_id"] for r in self.rows]
        if len({(r["site"], r["transect"]) for r in self.rows}) != 1:
            raise Refusal("the timepoints named belong to more than one transect")
        self.processing = self._processing_folder(root)
        if not self.test and posix_basename(self.args.shelf_source) != self.processing.name:
            raise Refusal(f"--shelf-source names {posix_basename(self.args.shelf_source)}, but the processing "
                          f"folder is {self.processing.name}")
        site, transect = locations.site_transect(self.processing)
        if (site, transect) != (self.rows[0]["site"], self.rows[0]["transect"]):
            raise Refusal(f"{self.processing.name} is not the processing folder of {self.rows[0]['site']} "
                          f"{self.rows[0]['transect']}")
        expected = None if self.test else locations.expected_psx_name(
            self.rows[0].get("psx_file") or "", f"{site}_{transect}", self.places)
        self.psx = locations.the_psx(self.processing, expected)
        self.output = locations.output_folder(self.processing)
        try:
            self.params, version = params_mod.load(args.params_file or None)
        except params_mod.ParamsError as exc:
            raise Refusal(str(exc)) from exc
        self.params_version = args.params_version or version
        # Publishing happens only when this run itself was told on (owner's order, 2026-12-24):
        # --sketchfab on is the one switch. Left out or off, nothing is published, whatever
        # config/voyager2_defaults.yaml or a version file's own voyager2.sketchfab block says;
        # a setting that said true is named on the console once the run starts.
        self.sketchfab_setting_ignored = (bool(self.params["sketchfab"]["enabled"])
                                          and args.sketchfab != SKETCHFAB_ON)
        self.params["sketchfab"]["enabled"] = args.sketchfab == SKETCHFAB_ON
        if self.layout == locations.LAYOUT_NEW:
            # A run on the new places builds the low model and never publishes (design R6: nothing
            # leaves this machine before Approve; publishing reads the approved product folder), so the
            # Sketchfab key is never read, whatever --sketchfab says; start() names this on the console.
            self.params["sketchfab"]["enabled"] = False
            self.low_model_only = True
        # --sketchfab-description-template overrides the setting for this run only, the same way
        # (review, T20261107: the Voyager 2 setup window shows the setting's own text so Lauren can
        # edit it per batch); parsed here, eagerly, so a broken template is refused before Metashape
        # ever starts, not partway through a multi-hour run.
        if args.sketchfab_description_template:
            try:
                template_text = Path(args.sketchfab_description_template).read_text(encoding="utf-8")
            except OSError as exc:
                raise Refusal(f"--sketchfab-description-template {args.sketchfab_description_template!r} "
                              f"could not be read: {exc}") from exc
            try:
                sketchfab_metadata.parse_description_template(template_text)
            except ValueError as exc:
                raise Refusal(f"--sketchfab-description-template {args.sketchfab_description_template!r}: "
                              f"{exc}") from exc
            self.params["sketchfab"]["description_template"] = template_text
        self.scale_utils_dir = root.joinpath(*SCALE_UTILS_REL)
        if not (self.scale_utils_dir / "scale_utils.py").is_file():
            raise Refusal(f"scale_utils.py of Voyager 1 is not at {self.scale_utils_dir}")
        self.gpu_mask = 0 if args.cpu_only else int(self.params["compute"]["gpu_mask"])
        self.run_id = args.run_id or self.run_dir.name
        # A driver batch gives every turn the same --run-id (survey-4 round 2, D3), so the
        # progress file is also keyed by this turn's own transect, the one thing that tells
        # two turns of a batch apart.
        progress_site, progress_transect = locations.site_transect(self.processing)
        self.progress_state = progress_state.ProgressFile(
            self.run_id, f"{progress_site.upper()}_{progress_transect.upper()}")
        # Read before this run takes the processing lock, which would make every row read as live.
        self.interrupted = {r["readable_id"] for r in self.rows
                            if (r.get("stage") or "") not in INACTIVE_STAGES
                            and not registry_client.run_is_live(r["readable_id"])}

    def _processing_folder(self, root: Path) -> Path:
        """The folder the run works on: the test copy, or the driver copy every row points at.

        A real run opens its folder writable and saves into it, so it is
        refused unless the folder is a driver turn copy inside the Voyager 2
        stage (batch_v2_<stamp>/turn<NNN>/<SITE>_<T#>_3D) and off the Edit
        bench (spec A1.15: no Voyager 2 path opens an Edit bench folder).
        """
        if self.test:
            return locations.validate_test_source(self.args.source_folder, locations.stage_root(root))
        values = {(r.get("processing_location") or "").strip() for r in self.rows}
        if len(values) != 1:
            raise Refusal("the rows do not share one processing_location: " + ", ".join(sorted(values)))
        value = values.pop()
        if not value or ":" in value.split("/")[0] or not os.path.isabs(value):
            raise Refusal(f"the processing folder is on the Shelf ({value}); Voyager 2 runs only on a local "
                          f"copy the driver pulled back")
        stage = locations.stage_root(root)
        folder = locations.validate_turn_folder(value, stage, locations.edit_bench(root))
        self.layout = locations.turn_folder_layout(folder, stage)
        if self.layout == locations.LAYOUT_NEW:
            self.places = locations.places_settings(root)
            self._check_new_places_source(folder)
        return folder

    def _check_new_places_source(self, folder: Path) -> None:
        """A run on the new places names its build: the transect's working copy, or an old Shelf folder.

        Raises:
            Refusal: a --shelf-source inside a store tree that is not the working
                copy of this transect, or text the path library refuses.
        """
        lay = locations.layout_library()
        try:
            found = lay.parse_store_path(self.places, self.args.shelf_source)
        except lay.LayoutError as exc:
            raise Refusal(f"--shelf-source {self.args.shelf_source!r} cannot be read: {exc}") from exc
        name = folder.name[:-len(locations.PROCESSING_SUFFIX)]
        if found is not None and (found.store != locations.WORKING_STORE or found.transect != name):
            raise Refusal(f"--shelf-source {self.args.shelf_source} is in the {found.store} store of "
                          f"{found.transect}, not the working copy of {name}")

    # -- preflight -------------------------------------------------------------------

    def sketchfab_token(self) -> str:
        """The one gate between this run and Sketchfab: the checked key, only for a run sent --sketchfab on.

        Every request a run can make to Sketchfab needs the key (the upload
        inside the Metashape child, the link lookup, setting a model public,
        a second upload), and this is the only place a run reads it. What an
        earlier run saved in the output folder never opens it:
        tests/test_sketchfab_gate.py fails for any call of the Sketchfab
        client that does not come through here.

        Returns:
            The saved key, checked by usable_sketchfab_token.

        Raises:
            SketchfabOff: this run was not sent --sketchfab on.
            sketchfab_key.KeyStop: the run was told on and no usable key is saved.
        """
        settings = self.params["sketchfab"]
        if not settings["enabled"]:
            raise SketchfabOff("this run was not sent --sketchfab on, so it makes no request to Sketchfab")
        return usable_sketchfab_token(settings["keyring_entry"])

    def require_sketchfab_key(self) -> None:
        """Stop a run that would publish to Sketchfab while no usable key is saved.

        Called before the processing lock, Metashape and any upload. Only a
        driver run told --sketchfab on publishes (a test run builds and
        checks the copy and never uploads), so only that run needs the key.

        Raises:
            sketchfab_key.KeyStop: carrying the sentence a person reads.
        """
        if not self.params["sketchfab"]["enabled"] or self.test:
            return
        try:
            self.sketchfab_token()
        except sketchfab_key.KeyStop as stop:
            self._record_key_stop(str(stop))
            raise

    def _record_key_stop(self, sentence: str) -> None:
        """Write the stop into the run folder's project.json, so a window can show it; never raises."""
        try:
            run_state.update_project_json(str(self.run_dir), stopped_reason=sentence,
                                          access={"initials": self.initials, "action": "stopped (Sketchfab key)",
                                                  "purpose": self.args.purpose or f"Voyager 2 {self.run_id}"})
        except (OSError, ValueError) as exc:
            print(f"VOYAGER 2: the stop could not be recorded in {self.run_dir}: {exc}", file=sys.stderr)

    def clear_stale_lock(self) -> None:
        """Refuse while a running Metashape may hold the psx; remove a lock an ended session left behind.

        This run already holds .processing.lock, so no other VICARIUS step
        can be starting Metashape on this folder meanwhile.
        """
        lock = locations.metashape_lock(self.psx)
        if not os.path.lexists(lock):
            return
        holder = metashape_procs.lock_holder(lock)
        if holder is not None:
            raise Refusal(f"{self.psx.name} is open in Metashape (process {holder} may hold {lock}); "
                          f"save and close it first")
        try:
            os.remove(lock)
        except OSError as exc:
            raise Refusal(f"the lock {lock} left by an ended Metashape session could not be removed: {exc}") from exc
        self.run_notes.append(STALE_LOCK_NOTE)

    def preflight(self) -> None:
        """Metashape's lock, unmixed run kinds, free space per timepoint, and the memory or GPU condition.

        The space need is params.run_estimate_bytes: each timepoint's products
        and psx share plus the orthomosaic asset its build adds to the
        working copy on this disk.
        """
        self.clear_stale_lock()
        mixed = self.run_kind_refusal()
        if mixed:
            raise Refusal(mixed)
        need = params_mod.run_estimate_bytes(self.params, len(self.ids))
        floor = int(self.params["min_free_disk_gb"] * GB)
        try:
            space_check.require_free(self.processing.parent, need, floor, "the run")
        except space_check.SpaceShort as exc:
            raise Refusal(str(exc)) from exc
        if self.gpu_mask:
            _check_gpu_right_of_way()
            return
        need_gb, who = self.params["compute"]["min_available_gb"], CPU_RUN_LABEL
        if locations.editor_claim_active():
            need_gb = max(need_gb, locations.ladder_min_available_gb() or 0)
            who = CPU_RUN_BESIDE_EDITOR_LABEL
        try:
            space_check.require_memory(need_gb, who)
        except space_check.MemoryShort as exc:
            raise Refusal(str(exc)) from exc

    # -- start -------------------------------------------------------------------------

    def say(self, text: str) -> None:
        """Print a line and copy it into the console log."""
        print(text, flush=True)
        if self.log:
            self.log.write(text + "\n")
            self.log.flush()

    def start(self) -> None:
        """Open the console log, stamp the run folder, and (real run) the registry's step 2 start cells."""
        console = self.processing / CONSOLE_DIR
        console.mkdir(exist_ok=True)
        self.log_path = console / f"step2_{now_ast(STAMP)}.log"
        if not self.test:
            for row in self.rows:
                registry_client.update(row["readable_id"], console_log=str(console))
        self.log = open(self.log_path, "a", encoding="utf-8")
        sketchfab_choice = self.args.sketchfab or "not set"
        template_choice = self.args.sketchfab_description_template or "not set"
        self.say(f"VOYAGER 2 {self.run_id}: {', '.join(self.ids)} in {self.processing}; output {self.output}; "
                 f"{'test run' if self.test else 'driver run'}; compute {'gpu' if self.gpu_mask else 'cpu'}; "
                 f"--sketchfab {sketchfab_choice}; --sketchfab-description-template {template_choice}")
        if self.sketchfab_setting_ignored:
            self.say("VOYAGER 2: a parameter file sets sketchfab.enabled, but this run was not told "
                     "--sketchfab on, so it publishes nothing to Sketchfab")
        if self.low_model_only:
            self.say("VOYAGER 2: this copy is on the new places, so the run builds the low model and publishes "
                     "nothing to Sketchfab; publishing reads the sealed product folder after Approve")
        reading = code_record.block(drive_root=locations.vicarius_root().parent)
        written = run_state.update_project_json(
            str(self.run_dir), steps={1: "running"}, current_step=1,
            project_dir=str(self.processing), sketchfab="off" if self.low_model_only else sketchfab_choice,
            sketchfab_description_template=template_choice, code=reading,
            access={"initials": self.initials, "action": "start",
                    "purpose": self.args.purpose or f"Voyager 2 {self.run_id}"})
        self.code = run_state.running_code(reading, written.get("code"))
        self.say(f"VOYAGER 2 {code_record.sentence(self.code)}")
        self.output.mkdir(exist_ok=True)
        for note in self.run_notes:
            self.say(f"VOYAGER 2: {note}")
            for rid in self.ids:
                self.note(rid, note)
        if self.test:
            return
        for row in self.rows:
            rid = row["readable_id"]
            if rid in self.interrupted:
                self.note(rid, RESUMED_NOTE)
            registry_client.update(rid, console_log=str(self.log_path), step2_status="running",
                                   step2_started=self.started_at, output_folder=self.output.name,
                                   output_location=str(self.output))

    def note(self, rid: str, text: str) -> None:
        """Add one note to this run's notes for a row and record them as its run_notes fact.

        The registry's notes cell, which holds a person's words, is never
        touched; the fact is replaced as notes arrive, and events.csv keeps
        each version.
        """
        self.row_notes.setdefault(rid, []).append(text)
        registry_client.record_run_notes(rid, self.row_notes[rid])

    def write_plan(self) -> Path:
        """The plan step2_export.py reads, written into the run folder."""
        psx_out = None
        if self.params["psx"]["save"]:
            psx_out = str(self.output / "psx" / (self.psx.stem + "_voyager2.psx"))
        plan = {"psx": str(self.psx), "processing_folder": str(self.processing), "output_folder": str(self.output),
                "ids": self.ids, "params": self.params, "params_version": self.params_version,
                "limits": self.limits(), "run_id": self.run_id, "run_folder": str(self.run_dir),
                "run_kind": self.run_kind(),
                "scale_utils_dir": str(self.scale_utils_dir), "force": self.args.force,
                "pause_sentinel": str(self.processing / PAUSE_SENTINEL), "gpu_mask": self.gpu_mask,
                "psx_out": psx_out, "code": self.code}
        if self.layout == locations.LAYOUT_NEW:
            # Read by step2_export.py only on the new places: the low model is built and never
            # published, and the save check reads chunk roles through the shared season library.
            plan.update({"layout_version": self.layout, "low_model_only": self.low_model_only,
                         "seasons_lib_dir": str(locations.vicarius_root().joinpath(*SEASONS_LIB_REL))})
        path = self.run_dir / PLAN_NAME
        path.write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        return path

    def settings_run(self) -> dict:
        """The voyager2_run block of voyager2_settings.yaml: the run and where its parameters came from."""
        return {"run_id": self.run_id, "run_kind": self.run_kind(), "params_version": self.params_version,
                "params_file": self.args.params_file or str(params_mod.DEFAULTS_PATH),
                "limits": self.limits(), "compute": "gpu" if self.gpu_mask else "cpu",
                "written_at": run_state.ast_stamp(), "code": self.code}

    def limits(self) -> dict:
        """The thresholds in force, as recorded with every product."""
        a = self.args
        return {"scale_mm": a.limit_scale_mm, "scale_pct": a.limit_scale_pct, "spread_mm": a.limit_spread_mm,
                "settings_saved_at": a.settings_saved_at or None, "settings_saved_by": a.settings_saved_by or None}

    # -- the Metashape child -------------------------------------------------------------

    def on_event(self, event: dict) -> None:
        """Act on one event from step2_export.py: run state, registry stage, failures, notes."""
        kind = event["event"]
        if kind == "stage":
            stage = event["stage"]
            step = STEP_OF_STAGE.get(stage, 2)
            run_state.update_project_json(str(self.run_dir), steps={step: "running"}, current_step=step)
            if not self.test:
                for rid in ([event["id"]] if event.get("id") else self.ids):
                    registry_client.stage(rid, stage)
        elif kind == "progress":
            # A throttled in-between tick of one chunk's build or export, far more frequent than
            # "stage": project.json (on the synced drive) is never touched here, only the local
            # progress file (progress_state.py, off that drive) and the console/log line.
            self.progress_state.update(event["id"], event["index"], event["count"], event["stage"], event["pct"],
                                       force=event["pct"] >= 100)
            self.say(f"{event['id']} ({event['index']} of {event['count']}): {event['stage']} {event['pct']} percent")
        elif kind == "chunk_done":
            self.done.add(event["id"])
            self.say(f"Step 2 checkpoint: {event['id']} complete")
        elif kind == "chunk_failed":
            self.failures[event["id"]] = event["reason"]
        elif kind == "note":
            self.notes.setdefault(event.get("id"), []).append(event["text"])
            rid = event.get("id")
            for target in (self.ids if rid is None else [rid] if rid in self.ids else []):
                self.note(target, event["text"])
        elif kind == "scanned":
            self.scan_event = event
            run_state.update_project_json(str(self.run_dir), steps={1: "done"})
            self.say(f"Step 1 complete: scanned {len(event.get('scanned') or [])} of {len(self.ids)} timepoints")
        elif kind == "psx_saved":
            self.psx_event = event
        elif kind == "refused":
            self.refused_reason = event["reason"]
        elif kind == "stopped":
            self.stop_reason = event["reason"]

    def _sketchfab_env(self) -> dict:
        """{SKETCHFAB_TOKEN_ENV: token} when sketchfab.enabled, else {}.

        A driver run told to publish was already stopped by
        require_sketchfab_key when no usable key is saved, so this second
        read fails only for a test run (which never uploads) or a keyring
        changed since the run started: the sentence is said once on the
        console and in the log, nothing is handed to the child, and
        step_sketchfab's own "no token" note covers the rest.
        """
        if not self.params["sketchfab"]["enabled"]:
            return {}
        try:
            return {sketchfab_copy.SKETCHFAB_TOKEN_ENV: self.sketchfab_token()}
        except sketchfab_key.KeyStop as stop:
            self.say(f"VOYAGER 2: {stop} The Sketchfab copy will build and check but not publish.")
            return {}

    def run_child(self, metashape: str, plan: Path) -> int:
        """Launch Metashape on step2_export.py, copy its output to the console log, and act on its events."""
        env = dict(os.environ, QT_QPA_PLATFORM="offscreen", **self._sketchfab_env())
        token = env.get(sketchfab_copy.SKETCHFAB_TOKEN_ENV)
        cmd = [metashape, "-r", str(EXPORT_SCRIPT), "-platform", "offscreen", str(plan)]
        self.say("Running: " + " ".join(cmd))
        # Standard input is closed to the child: a turn the driver starts has no terminal, and
        # nothing Metashape or the export script loads may ever wait on one.
        child = subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 env=env, cwd=str(SRC_DIR), text=True, bufsize=1)
        for raw in child.stdout:
            # Review D6: Metashape prints one line per call naming its own arguments, and
            # publishData's own arguments include the token; redact it before the line is said
            # (which also writes the console log that finish() copies into the output folder
            # and, from there, the driver deposits on the Shelf).
            text = sketchfab_copy.redact_token(raw.rstrip("\n"), token)
            self.say(text)
            event = events.parse(text)
            if event:
                self.on_event(event)
        return child.wait()

    # -- tally ----------------------------------------------------------------------------

    def _source_mtime(self):
        """The psx modification time before Voyager 2 first saved it (the edit's own save time)."""
        path = self.output / tally.RESULTS_SUBDIR / "_run_state.json"
        try:
            return json.loads(path.read_text(encoding="utf-8")).get("source_psx_mtime")
        except (OSError, ValueError):
            return None

    def run_facts(self) -> dict:
        """Facts shared by every timepoint of the run."""
        mtime = self._source_mtime()
        saved_at = datetime.fromtimestamp(mtime, AST).isoformat(timespec="seconds") if mtime else None
        psx_path, psx_bytes = self.psx_event.get("path"), self.psx_event.get("bytes")
        facts = {"run_kind": self.run_kind(), "compute": "gpu" if self.gpu_mask else "cpu",
                 "resolution_mode": "fixed" if self.params["orthomosaic"]["resolution_mm"] else "native",
                 "psx_saved_at": saved_at, "psx": psx_path,
                 "psx_gb": round(psx_bytes / GB, 2) if psx_path and isinstance(psx_bytes, int) else None,
                 "psx_save_seconds": self.psx_event.get("seconds")}
        if self.test:
            limits = self.limits()
            facts.update({"test_source": self.args.test_source or str(self.processing), "run_id": self.run_id,
                          "params_version": self.params_version, "limit_scale_mm": limits["scale_mm"],
                          "limit_scale_pct": limits["scale_pct"], "limit_spread_mm": limits["spread_mm"],
                          "settings_saved_at": limits["settings_saved_at"],
                          "settings_saved_by": limits["settings_saved_by"]})
        else:  # spec A1.9: no test value outlives a real run
            facts.update({"test_source": None, "output_shelf": None})
        return facts

    def _edit_after_step1(self, row: dict, saved_at) -> str | None:
        """"true" when the psx was saved after step 1 finished, "false" otherwise, None when unknown.

        psx_saved_at carries the AST offset and step1_finished is a cell
        stamp in AST without one, so both are read as AST times before the
        comparison instead of compared as text.
        """
        finished, saved = ast_time(row.get("step1_finished")), ast_time(saved_at)
        if finished is None or saved is None:
            return None
        return "true" if saved > finished else "false"

    def run_kind(self) -> str:
        """"test" for a test run, "driver" for a real one (the manifest and facts vocabulary)."""
        return TEST_RUN_KIND if self.test else DRIVER_RUN_KIND

    def manifest_run(self) -> dict:
        """The run every manifest entry this run writes names (tally.MANIFEST_RUN_KEYS)."""
        mtime = self._source_mtime()
        stamp = datetime.fromtimestamp(mtime, AST).isoformat(timespec="seconds") if mtime else None
        return {"run_id": self.run_id, "run_kind": self.run_kind(), "params_version": self.params_version,
                "source_psx_mtime": stamp}

    def run_kind_refusal(self):
        """The sentence when the output folder already holds timepoints of another run kind, else None."""
        return manifest_out.run_kind_refusal(str(self.output / MANIFEST_NAME), self.run_kind(),
                                             leave_out_fn=self.manifest_leave_out)

    def manifest_leave_out(self, existing) -> tuple:
        """Labels the manifest must not carry: this run's left-out ids and any left-out timepoint an earlier run exported."""
        earlier = [t.get("label") for t in (existing or {}).get("timepoints") or [] if isinstance(t, dict)]
        earlier = [label for label in earlier if isinstance(label, str)]
        found = registry_client.left_out_ids(earlier) if earlier else {}
        return tuple(sorted(set(self.left_out) | set(found)))

    def write_manifest(self, results: dict, reference: str, spread: dict) -> Path:
        """vigil_manifest.json: this run's complete timepoints merged into what the folder already holds.

        Every timepoint carries its own extent and pixel size (schema 2.0.0);
        the header says which frame their coordinates are in and how the
        pixel size was chosen.
        """
        naming = registry_client.naming()
        by_id = {r["readable_id"]: r for r in self.rows}
        run = self.manifest_run()
        entries = [tally.manifest_entry(results[i], str(self.output), tally.survey_date(by_id[i], naming),
                                        reference, spread[i], self.limits(), run)
                   for i in self.ids if i in self.completed]
        site, transect = locations.site_transect(self.processing)
        fixed_mm = self.params["orthomosaic"]["resolution_mm"]
        header = {"name": f"{site}_{transect}", "site": site, "transect": transect,
                  "written_at": run_state.ast_stamp(), "run_id": self.run_id,
                  "run_kind": self.run_kind(),
                  "processing_folder": self.args.test_source or self.args.shelf_source or str(self.processing),
                  "source_folder": str(self.processing),
                  "psx": os.path.relpath(self.psx_event["path"], self.output) if self.psx_event.get("path") else None,
                  "rasters": {"resolution_mode": "fixed" if fixed_mm else "native",
                              "fixed_resolution_m": fixed_mm / MM_PER_M if fixed_mm else None,
                              "coordinate_frame": COORDINATE_FRAME, "projection": PROJECTION}}
        path = self.output / MANIFEST_NAME
        existing = manifest_out.read_manifest(str(path))
        merged = manifest_out.merge_manifest(existing, entries, header, naming.sort_key,
                                             leave_out=self.manifest_leave_out(existing))
        manifest_out.write_manifest(str(path), merged)
        manifest_out.processing_folder_txt(str(self.output / "PROCESSING_FOLDER.txt"),
                                           header["processing_folder"], [e["label"] for e in entries])
        return path

    def mark_unfinished(self, code: int) -> None:
        """Fail every timepoint the Metashape child neither finished nor failed, with the reason.

        A crash (exit 137 after a kill) or a stop on disk space ends the child
        without a chunk_failed event for the chunks it never reached; those
        rows must read failed, never complete. A stop that comes after every
        timepoint ended was the Voyager 2 psx save's, so the transect's output
        is incomplete and every finished timepoint fails with that reason too.
        """
        stopped_at_psx = bool(self.stop_reason) and all(rid in self.done or rid in self.failures for rid in self.ids)
        for rid in self.ids:
            if rid in self.failures:
                continue
            if rid not in self.done:
                self.failures[rid] = self.stop_reason or f"Metashape ended with exit code {code} before {rid} finished"
            elif stopped_at_psx:
                self.failures[rid] = f"the Voyager 2 psx was not saved: {self.stop_reason}"

    def chunk_labels(self) -> list:
        """Every readable-id chunk label of the psx (from the scanned event) plus this run's ids, for the spread.

        A timepoint that is set aside or lifted and not yet checked takes no
        part, whether this run named it or only the psx holds it: it is never
        the alignment reference and never in the spread.
        """
        sort_key = registry_client.naming().sort_key
        labels = list(self.ids)
        scanned = []
        for label in self.scan_event.get("labels") or []:
            try:
                sort_key(label)
            except (ValueError, KeyError, TypeError):
                continue  # a chunk not named by a readable id takes no part in the alignment
            if label not in labels and label not in scanned:
                scanned.append(label)
        left_out = registry_client.left_out_ids(scanned) if scanned else {}
        return labels + [label for label in scanned if label not in left_out]

    def psx_over_cap(self):
        """The sentence when a real turn's saved psx is over REAL_TURN_PSX_CAP_GB, else None.

        Only a real run whose parameters drop the orthomosaic and DEM assets
        (psx.keep_ortho_and_dem false) is held to the cap: a psx over it
        kept assets it should have shed. A test run's psx is reported by
        tools/voyager2_test_run.py and refused by the driver's test deposit.
        """
        saved = self.psx_event.get("bytes")
        if self.test or self.params["psx"]["keep_ortho_and_dem"] or not self.psx_event.get("path") \
                or not isinstance(saved, int) or saved <= REAL_TURN_PSX_CAP_GB * GB:
            return None
        return (f"the saved Voyager 2 psx {self.psx_event['path']} is {saved / GB:,.1f} GB, over the "
                f"{REAL_TURN_PSX_CAP_GB} GB a real turn may upload (REAL_TURN_PSX_CAP_GB), because it kept "
                f"orthomosaic or DEM assets; every timepoint of this run fails so the driver uploads nothing, "
                f"and the products stay in {self.output}")

    def tally(self) -> None:
        """Manifest, sidecars, text files, facts, and for a real run the registry cells, snapshot and artifact log.

        A real turn's psx over the cap fails every timepoint first (psx_over_cap).
        """
        run_state.update_project_json(str(self.run_dir), steps={2: "done", 3: "running"}, current_step=3)
        over = self.psx_over_cap()
        if over:
            self.say(f"VOYAGER 2: {over}")
            for rid in self.ids:
                self.failures.setdefault(rid, over)
        results = tally.load_results(str(self.output), self.ids)
        self.completed = {i for i in self.ids if i in self.done and i not in self.failures
                          and (results.get(i) or {}).get("complete")}
        labels = self.chunk_labels()
        reference, spread = tally.spreads(tally.load_results(str(self.output), labels), labels,
                                          registry_client.naming().sort_key)
        manifest_path = self.write_manifest(results, reference, spread)
        artifact_manifest.write_sidecar(str(manifest_path), artifact_manifest.VIGIL_MANIFEST_DATASET, self.run_id)
        psx_path = self.psx_event.get("path")
        if psx_path and os.path.isfile(psx_path):
            artifact_manifest.write_sidecar(psx_path, artifact_manifest.OUTPUT_PSX_DATASET, self.run_id)
        site, transect = locations.site_transect(self.processing)
        settings = tally.write_settings(str(self.output), self.settings_run(), self.params)
        analysis = tally.copy_analysis_params(str(self.processing), str(self.output))
        tally.write_status_copy(str(self.processing), str(self.output), results, self.failures, f"{site}_{transect}")
        run = {"facts": self.run_facts()}
        by_id = {r["readable_id"]: r for r in self.rows}
        self.output_gb = None if self.test else registry_client.tally_size_gb(str(self.output))
        for rid, result in results.items():
            sketchfab_step = result.get("steps", {}).get("sketchfab")
            if sketchfab_step:
                self._resolve_sketchfab_link(rid, sketchfab_step)
            facts, links, units = tally.row_facts(result, reference, spread[rid], run)
            facts["edit_after_step1"] = self._edit_after_step1(by_id[rid], run["facts"]["psx_saved_at"])
            registry_client.facts(rid, facts, links=links, units=units)
            if not self.test and rid in self.completed:
                self._real_tally(rid, result, manifest_path, settings, analysis)
        self.tallied = True
        self.say(f"Step 3 complete: tallied {len(results)} timepoints into {self.output}")

    def _resolve_sketchfab_link(self, readable_id: str, step: dict) -> None:
        """Best-effort Sketchfab link lookup for a survey this turn published, mutating `step`
        in place with sketchfab_uid and sketchfab_url on success: tally.row_facts, called right
        after this for the same survey, reads them through the same sketchfab_copy.registry_facts
        it already uses, so no other change is needed for a resolved link to reach the registry.
        Once the link is confirmed, also PATCHes the model public and never downloadable
        (sketchfab_lookup.publish_publicly), and notes it when that PATCH's own read-back still
        shows the model downloadable; then waits for Sketchfab's own processing and, when it
        failed, recovers (sketchfab_lookup.recover_failed_processing, review T20261107:
        Metashape's own JPEG texture occasionally trips Sketchfab's own pipeline).

        A failure is a note on the step, never raised: Metashape's own embedded Python has no
        ssl module for an https:// call ("unknown url type: https", found running this feature
        for real), which is why this runs here, in the ordinary Python that launched step 2's
        Metashape child, only once that child has already exited, never holding a card for it.

        Only a run that was itself sent --sketchfab on does any of this. A result record an
        earlier run left in the output folder ("published, no link yet") changes nothing for a
        run that was not told on: no key is read and no request is made.
        """
        settings = self.params["sketchfab"]
        if not settings["enabled"]:
            return
        if not step.get("published") or step.get("sketchfab_url"):
            return
        try:
            token = self.sketchfab_token()
            created_after = sketchfab_lookup.created_after_from_uploaded_at(step["sketchfab_uploaded_at"])
            # step["sketchfab_title"] is the exact title step_sketchfab just published under
            # (sketchfab_copy.py's own result), so there is nothing to guess here; self.plan
            # carries no site code table, so the human-title fallback falls back further still,
            # to the bare site code (build_title's own rule), same as step_sketchfab's own title.
            titles = sketchfab_lookup.candidate_titles(readable_id, step.get("sketchfab_title"), {})
            found, matched_title = sketchfab_lookup.find_uploaded_model_trying_titles(
                token, titles, created_after=created_after)
            step["sketchfab_title"] = matched_title
        except (sketchfab_key.KeyStop, sketchfab_copy.SketchfabCopyError) as exc:
            step["note"] = f"published, link pending: {exc}"
            self.say(f"VOYAGER 2: the Sketchfab link for {readable_id} could not be confirmed ({exc})")
            return
        step["sketchfab_uid"] = found["uid"]
        step["sketchfab_url"] = sketchfab_lookup.SKETCHFAB_PAGE_URL.format(uid=found["uid"])
        try:
            # Lauren's own ruling, "there must be no gaps": every publish is PATCHed public, never
            # downloadable, right after its link is confirmed, not left to whatever is_private and
            # is_draft happened to be at publish time.
            download_warning = sketchfab_lookup.publish_publicly(token, found["uid"])
            if download_warning:
                step["note"] = download_warning
                self.say(f"VOYAGER 2: {download_warning}")
        except sketchfab_copy.SketchfabCopyError as exc:
            step["note"] = f"published, not yet confirmed public: {exc}"
            self.say(f"VOYAGER 2: {readable_id}'s own Sketchfab visibility could not be confirmed ({exc})")
        if not step.get("zip_path"):
            self.say(f"VOYAGER 2: {readable_id} has no zip_path on its own step; processing could not be checked")
            return
        try:
            processing_note = sketchfab_lookup.recover_failed_processing(
                token, found["uid"], step["zip_path"], interpreter=settings["reencode_interpreter"],
                script_path=str(REENCODE_SCRIPT), scratch_dir=os.path.dirname(step["zip_path"]),
                log=lambda text: self.say(f"VOYAGER 2: {text}"))
            if processing_note:
                step["note"] = processing_note
                self.say(f"VOYAGER 2: {processing_note}")
        except sketchfab_copy.SketchfabCopyError as exc:
            step["note"] = f"published, processing recovery not attempted: {exc}"
            self.say(f"VOYAGER 2: {readable_id}'s own Sketchfab processing could not be checked ({exc})")

    def _real_tally(self, rid: str, result: dict, manifest_path: Path, settings: str, analysis) -> None:
        """A real run's registry cells, step 2 snapshot, artifact log and per-product sidecars for one timepoint."""
        registry_client.update(rid, output_size_gb=str(self.output_gb),
                               sizes_verified=now_ast())
        report = (result.get("steps", {}).get("report") or {}).get("path")
        registry_client.snapshot_step2(rid, str(self.output), {"run_id": self.run_id, "scan": result.get("scan")},
                                       report_pdf=report, params_yaml=analysis, manifest=str(manifest_path),
                                       settings_yaml=settings)
        for name, step in result.get("steps", {}).items():
            dataset = artifact_manifest.STEP_DATASETS.get(name)
            for path in (step.get("files") or {}):
                artifact_manifest.append_event(self.processing.name, rid, name, "created", path)
                if dataset:
                    artifact_manifest.write_sidecar(path, dataset, self.run_id)

    # -- finish ---------------------------------------------------------------------------

    def finish(self, code: int) -> int:
        """Stamp run state and (real run) each row's step 2 status; return the exit code.

        The step marked is whichever one project.json shows "running", not
        always step 3: a refusal before scanning finishes, or an exception
        raised before tally() runs, must fail the step that was actually in
        progress instead of leaving it running forever while a step 3 it
        never reached is fabricated as the failure.
        """
        seconds = int(time.monotonic() - self.started)
        status = {EXIT_OK: "done", PAUSE_EXIT_CODE: "paused"}.get(code, "failed")
        step = run_state.running_step(str(self.run_dir)) or FINAL_STEP
        run_state.update_project_json(str(self.run_dir), steps={step: status},
                                      access={"initials": self.initials, "action": f"end ({status})",
                                              "purpose": self.args.purpose or f"Voyager 2 {self.run_id}"})
        if code != PAUSE_EXIT_CODE:
            finished = now_ast()
            for rid in self.ids:
                ok = self.tallied and code in (EXIT_OK, EXIT_FAILED) and rid in self.completed
                if not self.test:
                    registry_client.update(rid, step2_status="complete" if ok else "failed",
                                           step2_finished=finished, step2_seconds=str(seconds))
                    registry_client.stage(rid, "done" if ok else "failed")
                reason = "" if ok else self.failures.get(rid) or self.stop_note
                if reason:
                    self.note(rid, reason)
        for rid, reason in self.failures.items():
            self.say(f"{rid} failed: {reason}")
        self.say(f"VOYAGER 2 {self.run_id} finished ({status}) in {seconds} s; exit {code}")
        if self.log:
            self.log.close()
            if self.output.is_dir():
                try:
                    tally.copy_console_log(str(self.log_path), str(self.output))
                except OSError as exc:
                    print(f"VOYAGER 2: the console log could not be copied into {self.output}: {exc}",
                          file=sys.stderr)
        return code


def posix_basename(shelf: str) -> str:
    """The last folder name of a Shelf string host:/path/name (a trailing slash ignored)."""
    return shelf.rstrip("/").rsplit("/", 1)[-1]


def execute(args) -> int:
    """Resolve, lock, preflight, run the child, tally and finish; map every stop to its exit code."""
    run = Run(args)
    run.resolve()
    run.require_sketchfab_key()
    lock = acquire_project_lock(run.processing, f"Voyager 2 {run.run_id}")
    try:
        run.preflight()
        metashape = detect_metashape()
        run.start()
        try:
            code = run.run_child(metashape, run.write_plan())
            if code == PAUSE_EXIT_CODE:
                return run.finish(code)
            if code == EXIT_REFUSED:
                run.stop_note = f"Voyager 2 refused inside Metashape: {run.refused_reason or 'see the console log'}"
                run.say(run.stop_note)
                return run.finish(EXIT_REFUSED)
            run.mark_unfinished(code)
            if code not in (EXIT_OK, EXIT_FAILED):
                run.say(f"Metashape ended with exit code {code}")
                code = EXIT_FAILED
            run.tally()
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            run.stop_note = f"Voyager 2 failed after it started: {type(exc).__name__}: {exc}"
            run.say(run.stop_note)
            return run.finish(EXIT_FAILED)
        return run.finish(EXIT_FAILED if run.failures else code)
    finally:
        lock.close()


def main(argv=None) -> int:
    """Parse, validate and execute; a refusal prints its sentence and exits 3, a Sketchfab key stop exits 6."""
    args = build_parser().parse_args(argv)
    try:
        validate_args(args)
        return execute(args)
    except sketchfab_key.KeyStop as stop:
        # The sentence alone, on both streams: the driver and the setup window show it as it is.
        print(str(stop), flush=True)
        print(str(stop), file=sys.stderr, flush=True)
        return EXIT_SKETCHFAB_KEY
    except (Refusal, locations.LocationError, registry_client.RegistryUnavailable) as exc:
        print(f"VOYAGER 2 refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED


if __name__ == "__main__":
    sys.exit(main())
