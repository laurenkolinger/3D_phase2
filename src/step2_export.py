"""
Module: step2_export.py
Purpose: The Metashape half of Voyager 2. Opens a transect's edited psx
    writable, re-measures every chunk, and per chunk rebuilds the DEM from
    the edited mesh and exports, each on that survey's own native grid and
    extent with no region or resolution imposed, the DEM, the full
    resolution orthomosaic (one BigTIFF, never blocks), the textured OBJ,
    the markers CSV, the Metashape report, the survey's one brightness and
    contrast correction applied to the texture pages and the orthomosaic in
    place, a Sketchfab-ready copy of the delivered, corrected model
    (sketchfab.enabled; sketchfab_copy.py, built with Metashape's own
    Python API, never Blender), and a preview cropped to the model and
    carrying that same correction; then saves the Voyager 2 psx (the
    edited model and markers, as Metashape itself holds them, uncorrected;
    the orthomosaic and DEM assets only when psx.keep_ortho_and_dem is
    true) into the output folder. It never writes the registry: every
    number goes into a per-chunk result file and an event line that
    run_phase2.py (the parent) turns into registry writes.
Inputs: one argument, the plan JSON run_phase2.py writes (see load_plan):
    metashape -r step2_export.py -platform offscreen <plan.json>
Outputs: the output folder's dems/, ortho/, models/, markers/, reports/,
    previews/, colour/, sketchfab/ and psx/ products; logs/step2_results/
    <id>.json per chunk and _run_state.json for resume; event lines on
    stdout. Exit 0 when every chunk completed, 42 when paused at a chunk
    boundary, 3 when refused before any work, 1 when any chunk failed or
    the disk ran short.

Runs in Metashape's own Python 3.9: stdlib and this folder's pure
modules; these never import anything else at module load. sketchfab_copy
is one of them: its own colour check is pure Python with no numpy, so
importing it here never needs more than this file already carries. The
colour correction's curve and statistics (texture_tone.py's tone_lut and
apply_tone, used here only for the small preview raster) need numpy,
which Metashape's own Python carries, so _colour_backend imports numpy
and texture_tone lazily, on first use, rather than at the top of this
file: this file is also imported by the fake-Metashape test suite's own
Python, which has neither, and that suite never calls the one method
that needs them. Reading or writing a full-resolution TIFF needs
tifffile and imagecodecs too, which Metashape's own Python does not
have, so that heavier work (texture_tone_apply.py) always runs as a
subprocess under a separate interpreter (colour_correction.interpreter),
never imported here or anywhere this file runs.
"""
from __future__ import annotations

import gc
import importlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from typing import Optional

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import events  # noqa: E402
import flyover  # noqa: E402
import markers_out  # noqa: E402
import measures  # noqa: E402
import preview  # noqa: E402
import raster_extent  # noqa: E402
import sketchfab_copy  # noqa: E402
import sketchfab_metadata  # noqa: E402
import space_check  # noqa: E402
import tiff_check  # noqa: E402
from fileio import atomic_write_text  # noqa: E402

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_REFUSED = 3
EXIT_PAUSED = 42
PLAN_KEYS = ("psx", "processing_folder", "output_folder", "ids", "params", "limits", "run_id",
             "run_folder", "run_kind", "scale_utils_dir", "force", "pause_sentinel", "gpu_mask", "psx_out")
# manifest_out.RUN_KINDS ("driver", "test"); defined again here, matching run_phase2.py's own
# DRIVER_RUN_KIND and TEST_RUN_KIND, rather than imported, because this file runs inside
# Metashape's embedded Python, a separate process from run_phase2.py's (review Note F: a test
# run must never publish to the real Sketchfab account). step_sketchfab checks for
# DRIVER_RUN_KIND, not against TEST_RUN_KIND, so a plan carrying neither (missing, blank, or an
# unrecognised run_kind) fails safe toward never publishing rather than toward publishing.
DRIVER_RUN_KIND = "driver"
TEST_RUN_KIND = "test"
RUN_STATE = "_run_state.json"
RESULTS_SUBDIR = os.path.join("logs", "step2_results")
# Stamped into the resume record: products recorded under another layout (the
# shared frame every survey was once padded to) are never reused.
RESULTS_LAYOUT = "own_extent"
MM_PER_M = 1000.0
PERCENT = 100.0
GB = 1_000_000_000
# Size estimates for the free-space check before each write, measured on
# MRS_T1: 8.6 bytes per orthomosaic pixel (16-bit RGBA, LZW, overviews), a
# float DEM with overviews, 106 to 113 bytes per OBJ face, and up to 2.13 GB
# of 16-bit TIFF pages per Metashape texture (four 532 MB pages on 2023ann).
ORTHO_BYTES_PER_PIXEL = 9
DEM_BYTES_PER_PIXEL = 6
OBJ_BYTES_PER_FACE = 120
TEXTURE_BYTES_PER_TEXTURE = 2_200_000_000
PSX_SAMPLE_CAMERAS = 5
REFERENCE_ROLE = "reference"    # psx_seasons.REFERENCE_ROLE, the role of an appended reference chunk
DEM_NODATA = -32767.0
REPORT_FONT_SIZE = 12
PREVIEW_TMP_STEM = ".preview_tmp"
PREVIEW_CHANNELS = "RGB"
PREVIEW_DATA_TYPE = "U8"
WORLD_SUFFIX = ".tfw"
# The plain-word stage names a "progress" event carries (survey-4
# T20261103-212535): the console line and the desktop's monitor read these,
# never the internal "dem_build" a "stage" event carries.
STAGE_DEM_LABEL = "elevation model"
STAGE_ORTHO_LABEL = "orthomosaic"
STAGE_MODEL_EXPORT_LABEL = "model export"
PROGRESS_MIN_INTERVAL_S = 30   # ported from 3D_phase_1/github_repo/src/step1.py's _progress_logger
PROGRESS_FLOOR_PCT = 0
PROGRESS_CEILING_PCT = 99      # 100 is reserved for the guaranteed terminal event
# The colour correction step: tools/texture_tone_apply.py (sibling of this
# folder) does the measuring and the TIFF reading and writing, under the
# interpreter colour_correction.interpreter names (never this one, which
# lacks tifffile); this file only shells out to it and reads back its
# tone.json. The small preview raster is corrected here directly instead,
# through texture_tone's own pure-numpy tone_lut and apply_tone.
COLOUR_JSON_SUBDIR = "colour"
COLOUR_APPLY_SCRIPT_REL = os.path.join("tools", "texture_tone_apply.py")
COLOUR_PREVIEW_CHANNELS = "RGBA"
# numpy dtype names, not numpy objects: this file may be imported where numpy is not (see _colour_backend).
COLOUR_PREVIEW_DTYPE_NAMES = {"U8": "uint8", "U16": "uint16"}
# How much of a failed subprocess's stderr to carry into a ChunkFailed
# message; enough to show the real reason without flooding the console.
COLOUR_STDERR_TAIL_CHARS = 4000
# The flyover step: src/flyover.py (sibling of this file) renders the delivered textured model
# through a Blender subprocess it drives itself (never this one, Metashape's own Python 3.9, which
# has no bpy), draws the label bar with Pillow and encodes with ffmpeg, under the interpreter
# flyover.interpreter names; this file only shells out to it and reads back its result.json.
# Unlike colour correction, a flyover failure is never a ChunkFailed: the
# ruling (T20261104-171356) is a nice-to-have preview video, never a reason
# to fail a survey a person is waiting on.
FLYOVER_SCRIPT_NAME = "flyover.py"
FLYOVER_RESULTS_SUBDIR = os.path.join("logs", "flyover_results")
FLYOVER_STDERR_TAIL_CHARS = 4000
# flyover.py is launched in its own process group (start_new_session=True) and, because it never
# gives the ffmpeg it spawns a group of its own, ffmpeg inherits that same group: killing the group
# this step's own timeout reaches, not just the one pid subprocess.Popen hands back, so a hang never
# orphans ffmpeg (review defect 2, T20261104-171356). flyover.py's own --timeout-s is the outer
# timeout here minus this margin, clamped to at least the minimum, so its self-cleaning ffmpeg kill
# (src/flyover.py's own _run_ffmpeg_over_frames) always has time to fire and let flyover.py exit on
# its own, well before this step's outer timeout below would ever need to act.
FLYOVER_INNER_TIMEOUT_MARGIN_S = 30
MIN_FLYOVER_INNER_TIMEOUT_S = 10
# A psx bundle keeps each chunk's assets at <bundle>/<chunk>/<frame>/<asset>/
# (MRS_T1: 0/0/orthomosaic/, 0/0/elevation/, 0/0/model/). These two asset
# folders held 932.6 GB of the 939 GB psx the MRS_T1 test run saved.
RASTER_ASSET_DIRS = ("orthomosaic", "elevation")
BUNDLE_ASSET_DEPTH = 2
# (list attribute of Metashape 2, single attribute of the default asset) per raster kind.
RASTER_ATTRIBUTES = (("orthomosaics", "orthomosaic"), ("elevations", "elevation"))
# GPU traffic (TODO T20260930-132925): Metashape ignores CUDA_VISIBLE_DEVICES,
# so a GPU run keeps only the plan's mask bits on the cards a launcher pinned
# there (card UUIDs or nvidia-smi indexes), found by matching each enumerated
# device's pci_bus_id to the card's PCI bus as nvidia-smi reports it.
CUDA_VISIBLE_DEVICES_ENV = "CUDA_VISIBLE_DEVICES"
CARD_BUS_QUERY = ("nvidia-smi", "--query-gpu=index,uuid,pci.bus_id", "--format=csv,noheader")
CARD_BUS_TIMEOUT_S = 10
CARD_BUS_FIELDS = 3
# nvidia-smi's pci.bus_id, an optional hex domain then bus:device.function
# ("00000000:A1:00.0"); the bus is the captured group, read as hex.
PCI_BUS_ID_PATTERN = re.compile(r"^(?:[0-9A-Fa-f]{4,8}:)?([0-9A-Fa-f]{2}):[0-9A-Fa-f]{2}\.[0-7]$")
HEX_BASE = 16


class Refused(RuntimeError):
    """The run cannot start; nothing was built."""


class ChunkFailed(RuntimeError):
    """One chunk cannot finish; the others continue."""


class Paused(RuntimeError):
    """The pause sentinel appeared; the run stops at a chunk boundary."""


_colour_numpy = None
_colour_texture_tone = None


def _colour_backend() -> tuple:
    """Import numpy and texture_tone on first use; cached after that.

    Metashape's own Python always has numpy, so this never actually fails
    there; the import stays inside a function, rather than at the top of
    this file, only because this file is also imported by the
    fake-Metashape test suite's own Python, which has neither, and that
    suite never calls the one method (Exporter._apply_curve_to_raw) that
    needs this.

    Returns:
        (numpy module, texture_tone module).

    Raises:
        ChunkFailed: naming this interpreter, when either cannot be
            imported (this would mean Metashape's own Python has changed
            underneath Voyager 2, since it ships numpy itself).
    """
    global _colour_numpy, _colour_texture_tone
    if _colour_numpy is None:
        try:
            import numpy
            import texture_tone
        except ImportError as exc:
            raise ChunkFailed(f"the colour-corrected preview needs numpy, which this Python "
                              f"({sys.executable}) does not have: {exc}") from exc
        _colour_numpy, _colour_texture_tone = numpy, texture_tone
    return _colour_numpy, _colour_texture_tone


def load_plan(path: str) -> dict:
    """Read and check the plan JSON.

    Raises:
        Refused: when the file cannot be read or a key is missing.
    """
    try:
        with open(path, encoding="utf-8") as handle:
            plan = json.load(handle)
    except (OSError, ValueError) as exc:
        raise Refused(f"the plan {path} cannot be read: {exc}") from exc
    missing = [k for k in PLAN_KEYS if k not in plan]
    if missing:
        raise Refused(f"the plan {path} is missing {', '.join(missing)}")
    if not plan["ids"]:
        raise Refused("the plan names no timepoints")
    return plan


def bundle_bytes(bundle: str, skip_rasters: bool) -> int:
    """Bytes of a psx bundle, links never followed.

    Parameters:
        bundle: the <stem>.files folder (a missing folder counts 0).
        skip_rasters: leave out the orthomosaic and DEM asset folders
            (RASTER_ASSET_DIRS at BUNDLE_ASSET_DEPTH), which a psx saved
            without them does not carry.

    Returns:
        The byte count.
    """
    total = 0
    for root, dirs, files in os.walk(bundle):
        rel = os.path.relpath(root, bundle)
        depth = 0 if rel == os.curdir else rel.count(os.sep) + 1
        if skip_rasters and depth == BUNDLE_ASSET_DEPTH:
            dirs[:] = [d for d in dirs if d not in RASTER_ASSET_DIRS]
        total += sum(os.lstat(os.path.join(root, name)).st_size for name in files)
    return total


def _assets(chunk, attributes) -> list:
    """The chunk's assets named by (plural, single) attribute pairs: Metashape 2's lists, else the single defaults."""
    assets = []
    for plural, single in attributes:
        items = getattr(chunk, plural, None)
        if items is None:
            items = [getattr(chunk, single, None)]
        assets.extend(a for a in items if a is not None)
    return assets


def raster_assets(chunk) -> list:
    """Every orthomosaic and DEM asset of a chunk."""
    return _assets(chunk, RASTER_ATTRIBUTES)


def orthomosaic_assets(chunk) -> list:
    """Every orthomosaic asset of a chunk."""
    return _assets(chunk, RASTER_ATTRIBUTES[:1])


def progress_callback(readable_id: str, index: int, count: int, stage: str,
                      min_interval_s: float = PROGRESS_MIN_INTERVAL_S):
    """A throttled progress callback for one chunk's long Metashape build or export call.

    Ported from 3D_phase_1/github_repo/src/step1.py's _progress_logger: the
    same throttle (at most one event per min_interval_s, plus a guaranteed
    final one at 100 percent), an emitted "progress" event instead of a log
    line. The first call always emits, so a tailed console shows the chunk
    the moment it starts moving.

    Returns callback(pct): emits events.emit("progress", id=readable_id,
    index=index, count=count, stage=stage, pct=<0..100>) at most once per
    min_interval_s (time.monotonic, so a system clock change cannot mute or
    flood it). The callback runs inside Metashape's C++ task loop, where a
    raised exception can abort the whole build, so it swallows every
    exception of its own and any non-numeric or out-of-range `pct`: worst
    case one progress tick is lost, never the build it reports on.

    Parameters:
        readable_id: the chunk this build or export is working on.
        index: this chunk's 1-based position among the run's planned ids.
        count: how many ids the run planned.
        stage: the plain-word operation name (STAGE_DEM_LABEL, STAGE_ORTHO_LABEL, STAGE_MODEL_EXPORT_LABEL).
        min_interval_s: the throttle window.
    """
    state = {"last": None, "logged_done": False}

    def callback(pct) -> None:
        """Metashape's own progress call, handed one number per tick; see progress_callback above."""
        try:
            value = float(pct)
        except (TypeError, ValueError):
            return
        try:
            if value >= 100:
                if state["logged_done"]:
                    return
                state["logged_done"] = True
                state["last"] = time.monotonic()
                events.emit("progress", id=readable_id, index=index, count=count, stage=stage, pct=100)
                return
            now = time.monotonic()
            if state["last"] is not None and (now - state["last"]) < min_interval_s:
                return
            state["last"] = now
            clamped = max(PROGRESS_FLOOR_PCT, min(round(value), PROGRESS_CEILING_PCT))
            events.emit("progress", id=readable_id, index=index, count=count, stage=stage, pct=clamped)
        except Exception:  # silent-ok: progress reporting inside a Metashape callback must never interrupt the build it reports on
            pass

    return callback


def pci_bus_number(bus_id) -> int:
    """The PCI bus number of one nvidia-smi pci.bus_id ("00000000:A1:00.0" gives 161).

    Raises:
        ValueError: bus_id is not a string of that shape (the domain prefix may be absent).
    """
    parsed = PCI_BUS_ID_PATTERN.match(bus_id.strip()) if isinstance(bus_id, str) else None
    if parsed is None:
        raise ValueError(f"{bus_id!r} is not a PCI bus id such as 00000000:A1:00.0")
    return int(parsed.group(1), HEX_BASE)


def assigned_card_buses(visible: str, run=None) -> list:
    """The PCI bus number of each card a CUDA_VISIBLE_DEVICES value names, in its order.

    Parameters: visible, comma separated card UUIDs ("GPU-...") or nvidia-smi
        indexes ("1"); run, the command runner, None meaning subprocess.run
        read when called (tests pass a stand-in).
    Raises:
        Refused: nvidia-smi cannot be run or read, or lists no card an entry names.
    """
    entries = [entry.strip() for entry in visible.split(",") if entry.strip()]
    run = run if run is not None else subprocess.run
    try:
        done = run(list(CARD_BUS_QUERY), capture_output=True, text=True, timeout=CARD_BUS_TIMEOUT_S, check=False,
                   stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as exc:
        raise Refused(f"nvidia-smi could not be asked for the cards' PCI bus ({exc})") from exc
    if done.returncode != 0:
        raise Refused(f"nvidia-smi exited {done.returncode} when asked for the cards' PCI bus")
    bus_of = {}
    for line in (done.stdout or "").splitlines():
        fields = [field.strip() for field in line.split(",")]
        try:
            if len(fields) != CARD_BUS_FIELDS:
                raise ValueError("not three fields")
            bus_of[fields[0]] = bus_of[fields[1]] = pci_bus_number(fields[2])
        except ValueError as exc:
            raise Refused(f"nvidia-smi printed a card line that does not parse ({exc}): "
                          f"{line.strip()[:80]!r}") from exc
    missing = [entry for entry in entries if entry not in bus_of]
    if missing:
        raise Refused(f"{CUDA_VISIBLE_DEVICES_ENV} names {', '.join(missing)}, which nvidia-smi does not list")
    return [bus_of[entry] for entry in entries]


def metashape_gpu_mask(buses: list, devices: list) -> int:
    """The Metashape.app.gpu_mask enabling exactly the devices on `buses`.

    Parameters: buses, the PCI bus number of each pinned card; devices,
        Metashape.app.enumGPUDevices(), dicts whose "pci_bus_id" is the
        device's bus number (any other entry never matches).
    Returns: bit i set for device i when its bus is one of `buses`.
    Raises:
        Refused: a pinned bus matches no device Metashape lists.
    """
    mask = 0
    found = set()
    for position, device in enumerate(devices):
        bus = device.get("pci_bus_id") if isinstance(device, dict) else None
        if isinstance(bus, int) and not isinstance(bus, bool) and bus in buses:
            mask |= 1 << position
            found.add(bus)
    missing = sorted(set(buses) - found)
    if missing:
        raise Refused(f"Metashape lists no graphics card on PCI bus {', '.join(map(str, missing))}, "
                      f"which {CUDA_VISIBLE_DEVICES_ENV} pins")
    return mask


def now_s() -> float:
    """Monotonic seconds for timings."""
    return time.monotonic()


def _kill_flyover_group(proc) -> None:
    """Kill every process in `proc`'s own process group, not only `proc`'s own pid.

    `proc` (the flyover.py subprocess) is started with
    start_new_session=True precisely so this reaches a still-running
    ffmpeg grandchild that a bare proc.kill() would leave orphaned: ffmpeg
    inherits flyover.py's group because flyover.py never gives it a group
    of its own.

    Raises:
        Nothing: a group that is already gone (the process exited on its
            own between the timeout and this call), a pid out of the
            platform's own range, or a platform with no process groups
            all fall back to `proc.kill()` on the one pid this function
            already has.
    """
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
    except (ProcessLookupError, PermissionError, OSError, OverflowError):
        proc.kill()


class Exporter:
    """One Voyager 2 run over one psx. Holds the Metashape module, the plan and the resume state."""

    def __init__(self, ms, plan: dict):
        """Parameters: ms, the Metashape module (a fake in tests); plan, from load_plan."""
        self.ms = ms
        self.plan = plan
        self.params = plan["params"]
        self.out = plan["output_folder"]
        self.results_dir = os.path.join(self.out, RESULTS_SUBDIR)
        self.floor = int(self.params["min_free_disk_gb"] * GB)
        self.doc = None
        self.state = {}
        self.failures = {}
        self.finished = []

    # -- files ------------------------------------------------------------------

    def _write_json(self, path: str, data: dict) -> None:
        """Write a JSON record atomically."""
        atomic_write_text(path, json.dumps(data, indent=2, sort_keys=True) + "\n")

    def result_path(self, readable_id: str) -> str:
        """Where one chunk's result record lives."""
        return os.path.join(self.results_dir, readable_id + ".json")

    def load_result(self, readable_id: str) -> dict:
        """The chunk's result record, or a fresh one."""
        path = self.result_path(readable_id)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as handle:
                return json.load(handle)
        return {"id": readable_id, "complete": False, "steps": {}, "notes": []}

    def save_result(self, result: dict) -> None:
        """Persist the chunk's result record."""
        self._write_json(self.result_path(result["id"]), result)

    def save_state(self) -> None:
        """Persist the resume state."""
        self._write_json(os.path.join(self.results_dir, RUN_STATE), self.state)

    # -- setup ------------------------------------------------------------------

    def earlier_state(self) -> dict:
        """The resume record an earlier launch left, or {} when there is none or --force discards it.

        --force keeps only an unfinished record this run folder wrote: a
        relaunch after a crash or a pause then reuses the chunks this run
        already rebuilt. It discards a record another run folder wrote (the
        pulled record of the earlier turn a spot redo repeats) and a record
        of a run that finished with every chunk complete (a deliberate rerun).

        Raises:
            Refused: when the record exists but cannot be read.
        """
        path = os.path.join(self.results_dir, RUN_STATE)
        if not os.path.exists(path):
            return {}
        try:
            with open(path, encoding="utf-8") as handle:
                old = json.load(handle)
        except (OSError, ValueError) as exc:
            raise Refused(f"the resume record {path} cannot be read: {exc}") from exc
        if self.plan["force"] and (old.get("run_folder") != self.plan["run_folder"] or old.get("finished")):
            return {}
        return old

    def resume_mode(self) -> str:
        """Decide what earlier work can be reused, from the psx modification time.

        Returns "fresh" (nothing reused), "ours" (the working copy is the one
        this module saved: built DEMs, orthomosaics and verified products are
        reused) or "same_edit" (a fresh copy of the same edit: verified
        products are reused, assets are rebuilt). A record of another
        layout (products padded to the shared frame of an earlier Voyager 2)
        is never reused. The record kept names this run's id and run folder
        from then on, and says unfinished until the run ends with every
        chunk complete.
        """
        mtime = os.path.getmtime(self.plan["psx"])
        old = self.earlier_state()
        this_run = {"run_id": self.plan["run_id"], "run_folder": self.plan["run_folder"], "finished": False,
                    "layout": RESULTS_LAYOUT}
        if old and old.get("layout") != RESULTS_LAYOUT:
            events.emit("note", id=None, text="the earlier Voyager 2 run in this folder exported every survey over "
                                              "one shared frame; every product is rebuilt on its own extent")
            old = {}
        if old and old.get("saved_psx_mtime") == mtime:
            self.state = dict(old, **this_run)
            return "ours"
        if old and old.get("source_psx_mtime") == mtime:
            self.state = dict(old, dem_built={}, ortho_built={}, **this_run)
            return "same_edit"
        if old:
            events.emit("note", id=None, text="the psx changed since the earlier Voyager 2 run; "
                                              "every product is rebuilt")
        self.state = {"source_psx_mtime": mtime, "saved_psx_mtime": None, "dem_built": {}, "ortho_built": {},
                      **this_run}
        return "fresh"

    def gpu_mask(self, run=None) -> int:
        """The plan's card mask, held to the cards a launcher pinned in CUDA_VISIBLE_DEVICES.

        A CPU run (mask 0) touches no card and asks nothing; with no pin the
        plan's mask stands. Metashape ignores that variable, so a GPU run
        with a pin keeps only the plan's bits on the pinned cards' PCI buses
        (assigned_card_buses, metashape_gpu_mask).

        Parameters: run, the command runner nvidia-smi is asked through; None means subprocess.run.
        Raises:
            Refused: a pinned card is not one both nvidia-smi and Metashape
                list, or the plan's mask names none of the pinned cards.
        """
        mask = int(self.plan["gpu_mask"])
        pinned = os.environ.get(CUDA_VISIBLE_DEVICES_ENV, "").strip()
        if not mask or not pinned:
            return mask
        held = mask & metashape_gpu_mask(assigned_card_buses(pinned, run), self.ms.app.enumGPUDevices())
        if not held:
            raise Refused(f"the plan's gpu_mask {mask} names none of the cards {CUDA_VISIBLE_DEVICES_ENV} "
                          f"pins ({pinned})")
        return held

    def open_document(self) -> None:
        """Open the psx writable, once the lock and the pinned cards allow it.

        Refuses while Metashape's own lock file says a window holds the psx,
        and while a card the launcher pinned cannot be found (gpu_mask).
        """
        psx = self.plan["psx"]
        lock = os.path.join(os.path.splitext(psx)[0] + ".files", "lock")
        if os.path.exists(lock):
            raise Refused(f"{psx} is open in a Metashape window ({lock} exists); close it first")
        self.ms.app.gpu_mask = self.gpu_mask()
        self.ms.app.cpu_enable = True
        self.doc = self.ms.Document()
        self.doc.open(psx, read_only=False)
        if self.doc.read_only:
            raise Refused(f"{psx} opened read only; another process holds it")

    def chunks_by_id(self) -> dict:
        """{readable id: chunk} for every planned id; refuse a duplicate label or a missing id."""
        seen = {}
        for chunk in self.doc.chunks:
            if chunk.label in seen:
                raise Refused(f"the psx holds two chunks labelled {chunk.label}")
            seen[chunk.label] = chunk
        missing = [i for i in self.plan["ids"] if i not in seen]
        if missing:
            raise Refused(f"the psx has no chunk labelled {', '.join(missing)}")
        return {i: seen[i] for i in self.plan["ids"]}

    def mark_unfinished(self, mode: str) -> None:
        """Clear `complete` on every planned chunk's result record before any work.

        A record therefore says complete only when this run finished that
        chunk, so a run that stops early never leaves an earlier run's
        verdict standing. In "fresh" mode the steps go too (a new edit
        reuses nothing); otherwise they stay for reuse.
        """
        for readable_id in self.plan["ids"]:
            if not os.path.exists(self.result_path(readable_id)):
                continue
            result = self.load_result(readable_id)
            if mode == "fresh":
                result = {"id": readable_id, "complete": False, "steps": {}, "notes": []}
            result["complete"] = False
            self.save_result(result)

    def save_working_copy(self) -> None:
        """Save the working copy in place and record its new modification time for resume."""
        self.doc.save()
        self.state["saved_psx_mtime"] = os.path.getmtime(self.plan["psx"])
        self.save_state()

    def check_pause(self) -> None:
        """Raise Paused when the pause sentinel exists (checked at chunk boundaries only)."""
        if os.path.exists(self.plan["pause_sentinel"]):
            raise Paused(f"pause requested ({self.plan['pause_sentinel']})")

    # -- scanning ---------------------------------------------------------------

    def _scale_numbers(self, chunk, scale_utils) -> dict:
        """Bars, mean bar error (mm, percent, ppm) and the scale class of one chunk."""
        bars = len(chunk.scalebars)
        limits = self.plan["limits"]
        if bars == 0:
            return {"scale_bars": 0, "scale_error_mm": None, "scale_error_pct": None,
                    "scale_error_ppm": None, "scan_scale_class": measures.SCALE_NO_BARS}
        error_m = scale_utils.mean_scale_bar_error(chunk)
        lengths = [float(b.reference.distance) for b in chunk.scalebars
                   if b.reference is not None and b.reference.distance]
        mean_length = sum(lengths) / len(lengths) if lengths else 0.0
        error_mm = round(error_m * MM_PER_M, 3)
        error_pct = round(error_m / mean_length * PERCENT, 3) if mean_length else None
        if error_pct is None:  # no declared bar length: judge on millimetres alone
            klass = measures.SCALE_OVER if bars > 1 and error_mm > limits["scale_mm"] else measures.scale_class(
                bars, error_mm, 0.0, limits["scale_mm"], limits["scale_pct"])
        else:
            klass = measures.scale_class(bars, error_mm, error_pct, limits["scale_mm"], limits["scale_pct"])
        return {"scale_bars": bars, "scale_error_mm": error_mm, "scale_error_pct": error_pct,
                "scale_error_ppm": scale_utils.ppm(error_m, mean_length), "scan_scale_class": klass}

    def _region_extent(self, chunk):
        """The cropped region's corners in world metres as [min x, min y, min z, max x, max y, max z]."""
        region, matrix = chunk.region, chunk.transform.matrix
        corners = []
        for sx in (-0.5, 0.5):
            for sy in (-0.5, 0.5):
                for sz in (-0.5, 0.5):
                    offset = self.ms.Vector([region.size.x * sx, region.size.y * sy, region.size.z * sz])
                    corners.append(matrix.mulp(region.center + region.rot * offset))
        xs, ys, zs = [c.x for c in corners], [c.y for c in corners], [c.z for c in corners]
        return [round(v, 4) for v in (min(xs), min(ys), min(zs), max(xs), max(ys), max(zs))]

    @staticmethod
    def photo_exists(path: str, psx: str) -> bool:
        """True when a camera's photo exists; a relative path resolves against the psx's folder."""
        return os.path.exists(path if os.path.isabs(path) else os.path.join(os.path.dirname(psx), path))

    def _missing_photos(self, chunk) -> tuple:
        """(count, first missing path) over the chunk's cameras that carry a photo."""
        missing = [c.photo.path for c in chunk.cameras
                   if c.photo is not None and not self.photo_exists(c.photo.path, self.plan["psx"])]
        return len(missing), (missing[0] if missing else None)

    def scan(self, readable_id: str, chunk, scale_utils) -> dict:
        """The start-of-run measurement of one chunk; raises ChunkFailed without a model or texture."""
        model = chunk.model
        if model is None or not model.textures:
            raise ChunkFailed("no model or texture on this chunk; a Voyager 1 failure, not an edit")
        try:
            area = round(model.area(), 4)
        except (AttributeError, RuntimeError) as exc:
            area = None
            events.emit("note", id=readable_id, text=f"the model area could not be read: {exc}")
        # The texture page count is not read here: model.textures names the chunk's texture
        # TYPES (diffuse and so on), almost always 1, not the atlas pages Metashape splits the
        # export into (2 to 4 on MRS_T1); tally.row_facts() reads the real count from
        # step_model()'s exported texture files instead (survey-1 ranked item 12).
        facts = {"scan_area_m2": area, "mesh_triangles": len(model.faces)}
        facts.update(self._scale_numbers(chunk, scale_utils))
        elevation = chunk.elevation
        facts["scan_dem_mm_per_pix"] = round(elevation.resolution * MM_PER_M, 4) if elevation else None
        try:
            facts["scan_extent"] = self._region_extent(chunk)
        except (AttributeError, TypeError, RuntimeError) as exc:
            facts["scan_extent"] = None
            events.emit("note", id=readable_id, text=f"the cropped region could not be read: {exc}")
        count, first = self._missing_photos(chunk)
        facts["photos_missing"] = count
        facts["first_missing_photo"] = first
        return facts

    # -- per-chunk products -------------------------------------------------------

    def chunk_position(self, readable_id: str) -> tuple:
        """This chunk's 1-based position among the run's planned ids, and how many there are."""
        ids = self.plan["ids"]
        return ids.index(readable_id) + 1, len(ids)

    def fail(self, readable_id: str, reason: str) -> None:
        """Record a chunk failure and tell the parent."""
        self.failures[readable_id] = reason
        events.emit("chunk_failed", id=readable_id, reason=reason)

    def compression(self):
        """BigTIFF, tiled, overviews, LZW: the one-file pattern every raster uses."""
        compression = self.ms.ImageCompression()
        compression.tiff_big = True
        compression.tiff_tiled = True
        compression.tiff_overviews = True
        compression.tiff_compression = self.ms.ImageCompression.TiffCompressionLZW
        return compression

    def export_raster(self, chunk, path: str, source, save_alpha: bool, resolution=None) -> None:
        """exportRaster to one file on the source asset's own extent, never split in blocks.

        No region is ever passed, so Metashape writes the asset's own grid;
        with no resolution either it writes the asset's own pixels as built
        (the DEM and the orthomosaic). Only the preview passes a coarser
        resolution.
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        options = {"source_data": source, "image_format": self.ms.ImageFormat.ImageFormatTIFF,
                   "image_compression": self.compression(), "split_in_blocks": False, "save_world": True,
                   "save_alpha": save_alpha, "white_background": False, "nodata_value": DEM_NODATA}
        if resolution is not None:
            options["resolution"] = resolution
        chunk.exportRaster(path=path, **options)

    def exported(self, path: str, kind: str, asset, what: str) -> dict:
        """Check one exported raster against the asset it came from and read where it sits.

        The TIFF must be the one-file BigTIFF of `kind` at the asset's size
        (tiff_check), and its world file a north-up grid of square pixels at
        exactly the asset's resolution (raster_extent). The extent recorded
        is the world file's: the grid Metashape built for this survey.

        Returns:
            {path, tfw, resolution_m, width_px, height_px, extent {left, top,
            right, bottom}, bigtiff, bits_per_sample, files {tif and tfw: bytes}}.

        Raises:
            tiff_check.TiffCheckError, markers_out.MarkersError,
            raster_extent.ExtentError: naming the rule the export broke.
        """
        summary = tiff_check.check_product(path, kind, int(asset.width), int(asset.height))
        tfw = os.path.splitext(path)[0] + WORLD_SUFFIX
        extent = raster_extent.extent_from_world(markers_out.read_tfw(tfw), summary["width"], summary["height"])
        raster_extent.check_built_resolution(extent.pixel_size, asset.resolution, what)
        return {"path": path, "tfw": tfw, "resolution_m": extent.pixel_size, "width_px": extent.width_px,
                "height_px": extent.height_px, "extent": extent.as_dict(), "bigtiff": summary["bigtiff"],
                "bits_per_sample": summary["bits_per_sample"],
                "files": {path: summary["size_bytes"], tfw: os.path.getsize(tfw)}}

    def product_ok(self, step: dict) -> bool:
        """True when a recorded product's files still exist with their recorded sizes."""
        files = step.get("files") or {}
        return bool(files) and all(os.path.exists(p) and os.path.getsize(p) == size for p, size in files.items())

    def _resync_sibling_file_size(self, result: dict, step_name: str, path: str, size: int) -> None:
        """Update one path's recorded size in another step's own "files" dict, in place.

        The colour correction step rewrites files that step_model and
        step_ortho already recorded (with their pre-correction sizes) for
        product_ok's own reuse check. Re-encoding a corrected page rarely
        keeps the exact byte count, so without this, step_model's or
        step_ortho's own product_ok would see a size mismatch on every
        later "ours" or "same_edit" resume and redo the export, which would
        overwrite the correction and make colour_correction redo its work
        too. This keeps both steps' own reuse check valid for what is
        actually on disk now.
        """
        files = result.get("steps", {}).get(step_name, {}).get("files")
        if isinstance(files, dict) and path in files:
            files[path] = size

    def build_dem(self, readable_id: str, chunk, mode: str) -> dict:
        """Rebuild the chunk's DEM from its edited mesh (or take Voyager 1's), then checkpoint the working copy.

        The working copy's own DEM is reused when it is the one this run
        last saved ("ours"); a fresh copy of the same edit rebuilds it, so a
        DEM the orthomosaic is draped on is always this run's.

        Raises:
            ChunkFailed: when the chunk holds no DEM after the step.
        """
        built = self.state["dem_built"].get(readable_id)
        if mode == "ours" and built and chunk.elevation is not None:
            return built
        dem_params = self.params["dem"]
        started = now_s()
        if dem_params["source"] == "model":
            events.emit("stage", id=readable_id, stage="dem_build")
            index, count = self.chunk_position(readable_id)
            chunk.buildDem(source_data=self.ms.DataSource.ModelData,
                           interpolation=self.ms.Interpolation.EnabledInterpolation,
                           resolution=dem_params["resolution_mm"] / MM_PER_M, replace_asset=True,
                           progress=progress_callback(readable_id, index, count, STAGE_DEM_LABEL))
        if chunk.elevation is None:
            raise ChunkFailed(f"no DEM on {readable_id} after the {dem_params['source']} step")
        built = {"resolution_m": chunk.elevation.resolution, "build_seconds": round(now_s() - started, 1),
                 "source": dem_params["source"]}
        self.state["dem_built"][readable_id] = built
        self.save_working_copy()
        return built

    def step_dem(self, readable_id: str, chunk) -> dict:
        """Export the DEM on its own grid, exactly as built; check the BigTIFF and read where it sits."""
        elevation = chunk.elevation
        if elevation is None:
            raise ChunkFailed(f"no DEM on {readable_id} to export")
        what = f"the DEM of {readable_id}"
        pixels = raster_extent.check_raster_pixels(int(elevation.width), int(elevation.height), what)
        path = os.path.join(self.out, "dems", readable_id, readable_id + "_dem.tif")
        space_check.require_free(self.out, pixels * DEM_BYTES_PER_PIXEL, self.floor, what)
        started = now_s()
        self.export_raster(chunk, path, self.ms.DataSource.ElevationData, save_alpha=False)
        record = self.exported(path, tiff_check.KIND_DEM, elevation, what)
        record.update(seconds=round(now_s() - started, 1), source=self.params["dem"]["source"])
        return record

    def build_ortho(self, readable_id: str, chunk, mode: str) -> dict:
        """Build the orthomosaic (native unless a fixed resolution is set), then checkpoint the working copy."""
        built = self.state["ortho_built"].get(readable_id)
        if mode == "ours" and built and chunk.orthomosaic is not None:
            return built
        ortho = self.params["orthomosaic"]
        estimate = int(self.params["working_estimate_gb_per_timepoint"] * GB)
        space_check.require_free(self.plan["psx"], estimate, self.floor, f"the orthomosaic of {readable_id}")
        surface = self.ms.DataSource.ModelData if ortho["surface"] == "model" else self.ms.DataSource.ElevationData
        started = now_s()
        index, count = self.chunk_position(readable_id)
        chunk.buildOrthomosaic(surface_data=surface, blending_mode=getattr(self.ms.BlendingMode, ortho["blending_mode"]),
                               fill_holes=ortho["fill_holes"], ghosting_filter=ortho["ghosting_filter"],
                               cull_faces=ortho["cull_faces"], refine_seamlines=ortho["refine_seamlines"],
                               resolution=ortho["resolution_mm"] / MM_PER_M, replace_asset=True,
                               progress=progress_callback(readable_id, index, count, STAGE_ORTHO_LABEL))
        if chunk.orthomosaic is None:
            raise ChunkFailed("buildOrthomosaic produced no orthomosaic")
        built = {"resolution_m": chunk.orthomosaic.resolution, "build_seconds": round(now_s() - started, 1)}
        self.state["ortho_built"][readable_id] = built
        self.save_working_copy()
        return built

    def step_ortho(self, readable_id: str, chunk, mode: str) -> dict:
        """Build the orthomosaic and export it as one BigTIFF on its own grid, exactly as built."""
        built = self.build_ortho(readable_id, chunk, mode)
        orthomosaic = chunk.orthomosaic
        what = f"the orthomosaic of {readable_id}"
        pixels = raster_extent.check_raster_pixels(int(orthomosaic.width), int(orthomosaic.height), what)
        path = os.path.join(self.out, "ortho", readable_id, readable_id + "_ortho.tif")
        space_check.require_free(self.out, pixels * ORTHO_BYTES_PER_PIXEL, self.floor,
                                 f"the orthomosaic export of {readable_id}")
        started = now_s()
        self.export_raster(chunk, path, self.ms.DataSource.OrthomosaicData, save_alpha=True)
        record = self.exported(path, tiff_check.KIND_ORTHO, orthomosaic, what)
        record.update(build_seconds=built["build_seconds"], seconds=round(now_s() - started, 1))
        return record

    def step_model(self, readable_id: str, chunk) -> dict:
        """Export the edited mesh as OBJ with its texture pages; check the OBJ, MTL and a texture exist."""
        folder = os.path.join(self.out, "models", readable_id)
        path = os.path.join(folder, readable_id + ".obj")
        need = len(chunk.model.faces) * OBJ_BYTES_PER_FACE + len(chunk.model.textures) * TEXTURE_BYTES_PER_TEXTURE
        space_check.require_free(self.out, need, self.floor, f"the model of {readable_id}")
        os.makedirs(folder, exist_ok=True)
        export = self.params["model_export"]
        started = now_s()
        index, count = self.chunk_position(readable_id)
        chunk.exportModel(path=path, format=self.ms.ModelFormat.ModelFormatOBJ, binary=False,
                          texture_format=getattr(self.ms.ImageFormat, "ImageFormat" + export["texture_format"]),
                          save_texture=export["save_texture"], save_uv=export["save_uv"],
                          save_normals=export["save_normals"], save_colors=export["save_colors"],
                          save_cameras=False, save_markers=False,
                          progress=progress_callback(readable_id, index, count, STAGE_MODEL_EXPORT_LABEL))
        files = {os.path.join(folder, n): os.path.getsize(os.path.join(folder, n)) for n in sorted(os.listdir(folder))}
        mtl = path[:-4] + ".mtl"
        textures = [p for p in files if p != path and p != mtl]
        if not files.get(path) or (export["save_texture"] and not textures):
            raise ChunkFailed(f"the OBJ export of {readable_id} is missing its .obj or its texture")
        return {"path": path, "seconds": round(now_s() - started, 1), "files": files,
                "texture_files": len(textures)}

    def _read_tone_json(self, tone_json: str, readable_id: str, done) -> dict:
        """The colour correction subprocess's tone.json.

        Parameters:
            done: the subprocess.run result, read for its exit code and
                stderr when tone.json was never written.

        Raises:
            ChunkFailed: when the file does not exist (the subprocess
                exited before reaching its own error handling) or is not
                valid JSON.
        """
        if not os.path.exists(tone_json):
            tail = (done.stderr or "")[-COLOUR_STDERR_TAIL_CHARS:] or "(no output on stderr)"
            raise ChunkFailed(f"colour correction of {readable_id} exited {done.returncode} without writing "
                              f"{tone_json}: {tail}")
        try:
            with open(tone_json, encoding="utf-8") as handle:
                return json.load(handle)
        except (OSError, ValueError) as exc:
            raise ChunkFailed(f"colour correction of {readable_id} wrote {tone_json}, which cannot be "
                              f"read: {exc}") from exc

    def step_colour_correction(self, readable_id: str, ortho, result: dict) -> dict:
        """Measure and apply the survey's one brightness and contrast correction, as a subprocess.

        One curve is measured from this chunk's delivered texture pages
        (src/texture_tone.py, run by tools/texture_tone_apply.py) and
        applied to every page and, when `ortho` names one, to the
        delivered orthomosaic; the file Metashape exported is kept at
        _superseded/ under the output folder (images are never deleted)
        and the corrected copy takes its place. step_model's and
        step_ortho's own recorded file sizes are kept in step with what
        this rewrites (_resync_sibling_file_size), so a later resume does
        not redo either export only because this step changed their byte
        counts.

        step2_export.py runs inside Metashape's own Python 3.9, which has
        no tifffile, so the measuring and the TIFF reading and writing
        happen in a separate process under colour_correction.interpreter
        (the vicarius-vanguard conda environment by default); this method
        only builds that command, runs it, and reads back its tone.json.

        Returns:
            {"tone_json", "files" (the corrected files and their new
            sizes, read by this step's own product_ok on a later resume),
            "curve", "held_back", "before", "seconds"}, or, when
            colour_correction.enabled is false, {"enabled": False, "note",
            "files": {}} with no subprocess run.

        Raises:
            ChunkFailed: when the configured interpreter is not installed,
                the subprocess cannot be started or times out, or it exits
                reporting it could not correct the survey.
        """
        settings = self.params["colour_correction"]
        if not settings["enabled"]:
            return {"enabled": False, "files": {},
                    "note": "colour correction is switched off (colour_correction.enabled is false)"}
        interpreter = settings["interpreter"]
        if not os.path.isfile(interpreter):
            raise ChunkFailed(f"colour correction of {readable_id} needs the interpreter {interpreter}, which "
                              f"is not installed; install the vicarius-vanguard conda environment or point "
                              f"colour_correction.interpreter at one that has numpy, tifffile and imagecodecs")
        script = os.path.join(os.path.dirname(HERE), COLOUR_APPLY_SCRIPT_REL)
        mtl = os.path.join(self.out, "models", readable_id, readable_id + ".mtl")
        tone_json = os.path.join(self.out, COLOUR_JSON_SUBDIR, readable_id + "_tone.json")
        command = [interpreter, script, "--mtl", mtl, "--output-root", self.out, "--tone-json", tone_json,
                  "--threads", str(settings["threads"])]
        if ortho:
            command += ["--ortho", ortho["path"]]
        started = now_s()
        try:
            done = subprocess.run(command, capture_output=True, text=True, timeout=settings["timeout_s"],
                                  stdin=subprocess.DEVNULL)
        except subprocess.TimeoutExpired as exc:
            raise ChunkFailed(f"colour correction of {readable_id} did not finish within "
                              f"{settings['timeout_s']} seconds ({interpreter})") from exc
        except OSError as exc:
            raise ChunkFailed(f"colour correction of {readable_id} could not be started "
                              f"({interpreter}): {exc}") from exc
        record = self._read_tone_json(tone_json, readable_id, done)
        if record.get("error"):
            raise ChunkFailed(f"colour correction of {readable_id} failed: {record['error']}")
        files = {}
        for page in record.get("pages") or []:
            files[page["path"]] = page["bytes"]
            self._resync_sibling_file_size(result, "model_export", page["path"], page["bytes"])
        ortho_record = record.get("ortho_record")
        if ortho_record:
            files[ortho_record["path"]] = ortho_record["bytes"]
            self._resync_sibling_file_size(result, "ortho", ortho_record["path"], ortho_record["bytes"])
        return {"tone_json": tone_json, "files": files, "curve": record.get("curve"),
                "held_back": record.get("held_back"), "before": record.get("before"),
                "seconds": round(now_s() - started, 1)}

    def step_sketchfab(self, readable_id: str, model_export: dict, scan: Optional[dict] = None) -> dict:
        """Build and, unless told not to, publish one survey's Sketchfab-ready copy.

        Lauren's ruling: this is built with Metashape's own Python API, never Blender, and
        the colour correction (already applied in place to the delivered OBJ's texture pages
        by step_colour_correction, which always runs first) must survive the copy exactly;
        sketchfab_copy.run_sketchfab_copy's own colour check confirms that on every survey
        before anything is zipped or published. A nice-to-have, the same guarantee
        step_flyover keeps: this method never raises ChunkFailed, so a copy that is switched
        off, whose colour check fails, whose zip never fits sketchfab.max_upload_mb, or whose
        publish is refused only ever costs the survey a note, never the turn. Only a driver run
        (self.plan.get("run_kind") == DRIVER_RUN_KIND) publishes; a test run, or a plan carrying
        no recognised run_kind at all, still builds and checks but never publishes (review Note
        F): a test run is not a real survey's turn, and must never add a model to the real
        Sketchfab account.
        sketchfab_copy.py adds its own temporary chunk to this document for the work and
        removes it again before returning (its own `finally`), so nothing it does changes
        what save_working_copy() saves afterwards.

        Parameters:
            model_export: step_model's own result record, read for the delivered OBJ's path.
            scan: run_chunk's own measurement record, for the description's scale error and
                coverage lines (tally.row_facts reads the identical dict, once this turn's own
                Metashape child has exited, for the registry's own voyager2 facts). The title
                falls back to this survey's bare site code, and the description leaves out the
                filmed date: self.plan carries neither original_videos nor the platform's site
                code table (review, known and accepted; tools/sketchfab_publish.py's own
                retroactive path has both, from the registry directly).

        Returns:
            sketchfab_copy.run_sketchfab_copy's own result dict (see its docstring), or the
            identical shape from sketchfab_copy.skipped_result when readable_id's season is one
            of flyover.SKETCHFAB_EXCLUDED_SEASONS (Lauren's ruling, hardcoded, never a setting:
            excluded by year, never by season alone; see flyover.skip_reason), built and
            published without ever reaching that function.
        """
        settings = self.params["sketchfab"]
        if self.plan.get("low_model_only"):
            # A run on the new places builds and checks the low model and never publishes it.
            settings = {**settings, "enabled": True}
        excluded = flyover.skip_reason(readable_id)
        if excluded:
            return sketchfab_copy.skipped_result(
                settings, f"the Sketchfab copy of {readable_id} was skipped: {excluded}")
        scan = scan or {}
        length_m, width_m = sketchfab_metadata.coverage_length_and_width(scan.get("scan_extent"))
        title = sketchfab_metadata.build_title(readable_id, {})
        description = sketchfab_metadata.build_description(
            readable_id, {}, coverage_area_m2=scan.get("scan_area_m2"), coverage_length_m=length_m,
            coverage_width_m=width_m, scale_error_pct=scan.get("scale_error_pct"),
            scale_error_mm=scan.get("scale_error_mm"), target_faces=settings.get("max_faces"),
            texture_size_px=settings.get("texture_size_px"),
            description_template=settings.get("description_template"))
        plan = {"readable_id": readable_id, "obj_path": model_export.get("path"), "output_folder": self.out,
                "settings": settings,
                "publish": self.plan.get("run_kind") == DRIVER_RUN_KIND and not self.plan.get("low_model_only"),
                "title": title, "description": description, "tags": settings["tags"]}
        try:
            record = sketchfab_copy.run_sketchfab_copy(self.ms, self.doc, plan)
        except Exception as exc:  # silent-ok: a Sketchfab copy failure is a note, never a ChunkFailed (Lauren's ruling)
            return {"enabled": settings.get("enabled", False), "published": False, "files": {},
                    "note": f"the Sketchfab copy of {readable_id} failed unexpectedly ({type(exc).__name__}): {exc}"}
        if record.get("error") and not record.get("note"):
            # Review R1: run_sketchfab_copy's own catch-all (review D3) returns an "error" field
            # but leaves "note" untouched, and run_step (this method's own caller, by way of
            # run_chunk) reads only "note" to decide what reaches the chunk's notes, the console
            # and the atlas; without this, a refused upload, a missing page or any other
            # Metashape error run_sketchfab_copy did not foresee reached this far and then
            # vanished, with nothing said anywhere.
            record["note"] = f"the Sketchfab copy of {readable_id} failed: {record['error']}"
        return record

    def step_markers(self, readable_id: str, chunk, ortho) -> dict:
        """Write the markers CSV: chunk and world coordinates, and orthomosaic pixels from its world file."""
        matrix = chunk.transform.matrix
        markers = []
        for marker in chunk.markers:
            position = marker.position
            if position is None:
                markers.append({"label": marker.label, "chunk": None, "world": None})
                continue
            world = matrix.mulp(position)
            markers.append({"label": marker.label, "chunk": [position.x, position.y, position.z],
                            "world": [world.x, world.y, world.z]})
        bar_ends = {end.label for bar in chunk.scalebars for end in (bar.point0, bar.point1)
                    if getattr(end, "label", None)}
        tfw = markers_out.read_tfw(ortho["tfw"]) if ortho else None
        rows = markers_out.rows_with_pixels(readable_id, markers, tfw, ortho["width_px"] if ortho else 0,
                                            ortho["height_px"] if ortho else 0, bar_ends)
        path = os.path.join(self.out, "markers", readable_id + "_markers.csv")
        count = markers_out.write_markers_csv(path, rows)
        return {"path": path, "markers_exported": count,
                "markers_in_ortho": sum(1 for r in rows if r["in_ortho"] == "true"),
                "alignment_points": markers_out.alignment_points(markers, bar_ends),
                "files": {path: os.path.getsize(path)}}

    def report_settings(self, readable_id: str, ortho) -> list:
        """The run facts printed on the report's processing parameters page."""
        limits = self.plan["limits"]
        resolution = f"{ortho['resolution_m'] * MM_PER_M:.4f} mm" if ortho else "not built"
        return [("Run id", self.plan["run_id"]), ("Run kind", self.plan["run_kind"]),
                ("Parameters", str(self.plan.get("params_version", ""))),
                ("Scale limit", f"{limits['scale_mm']} mm or {limits['scale_pct']} percent"),
                ("Spread limit", f"{limits['spread_mm']} mm"),
                ("Settings saved", str(limits.get("settings_saved_at", ""))),
                ("Orthomosaic resolution", resolution)]

    def step_report(self, readable_id: str, chunk, ortho) -> dict:
        """Export the chunk's Metashape report; a failure is a note, never a failed chunk."""
        if not self.params["report"]["enabled"]:
            return {"path": None, "note": "the report is switched off in the parameters", "files": {}}
        path = os.path.join(self.out, "reports", readable_id + "_step2.pdf")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        started = now_s()
        common = {"path": path, "title": f"{readable_id} Voyager 2", "font_size": REPORT_FONT_SIZE,
                  "description": f"Voyager 2 run {self.plan['run_id']}", "page_numbers": True,
                  "include_system_info": True}
        note = None
        try:
            chunk.exportReport(user_settings=self.report_settings(readable_id, ortho), **common)
        except (TypeError, ValueError) as exc:  # the run facts page is refused: keep the report without it
            note = f"the report was written without the run facts page: {exc}"
            try:
                chunk.exportReport(**common)
            except (RuntimeError, TypeError, ValueError) as again:
                return {"path": None, "note": f"the Metashape report could not be written: {again}", "files": {}}
        except RuntimeError as exc:
            return {"path": None, "note": f"the Metashape report could not be written: {exc}", "files": {}}
        if not os.path.exists(path) or os.path.getsize(path) == 0:
            return {"path": None, "note": "the Metashape report came out empty", "files": {}}
        return {"path": path, "seconds": round(now_s() - started, 1), "note": note,
                "files": {path: os.path.getsize(path)}}

    def step_manual_edit_report(self, readable_id: str) -> dict:
        """Copy the manual edit build report unchanged from the processing folder, when it is there."""
        name = readable_id + "_manual_edit.pdf"
        source = os.path.join(self.plan["processing_folder"], "reports", name)
        if not os.path.exists(source):
            return {"path": None, "note": "no manual edit build report in the processing folder", "files": {}}
        target = os.path.join(self.out, "reports", name)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copy2(source, target)
        return {"path": target, "files": {target: os.path.getsize(target)}}

    def _apply_curve_to_raw(self, raw: bytes, width: int, height: int, channels: str, data_type: str,
                            curve: dict) -> bytes:
        """`raw` with a survey's colour curve applied to its red, green and blue samples.

        Builds the lookup table texture_tone.tone_lut uses for the
        delivered texture pages and the orthomosaic (the survey's own
        exposure_stops and contrast_factor) and applies it with
        texture_tone.apply_tone, so the preview carries the same
        correction the delivered files do. Alpha and background samples
        are unaffected. Needs only numpy, which Metashape's own Python
        carries; texture_tone's TIFF reading and writing (which need
        tifffile and imagecodecs) are never reached from here.

        Raises:
            ChunkFailed: when numpy cannot be imported here (_colour_backend).
            texture_tone.ToneError: for a channel layout other than RGBA
                (the only one Metashape's own preview export writes) or a
                data type other than U8 or U16.
        """
        np, tt = _colour_backend()
        if channels != COLOUR_PREVIEW_CHANNELS:
            raise tt.ToneError(f"the preview's channels are {channels!r}; only "
                               f"{COLOUR_PREVIEW_CHANNELS} can be colour corrected")
        dtype_name = COLOUR_PREVIEW_DTYPE_NAMES.get(data_type)
        if dtype_name is None:
            raise tt.ToneError(f"the preview's samples are {data_type!r}; only "
                               f"{', '.join(COLOUR_PREVIEW_DTYPE_NAMES)} can be colour corrected")
        array = np.frombuffer(raw, dtype=getattr(np, dtype_name)).reshape(height, width, len(channels))
        lut = tt.tone_lut(curve["exposure_stops"], curve["contrast_factor"], array.dtype)
        return tt.apply_tone(array, lut).tobytes()

    def preview_samples(self, tmp: str, readable_id: str, curve: dict = None) -> tuple:
        """Read the coarse export at `tmp` into (8-bit RGB bytes cropped to the model, the crop Box, the image).

        `curve` (a colour_correction step's "curve", or None) is applied to
        the raw samples first when given, so the preview shows the same
        correction the delivered orthomosaic carries; Metashape's own
        re-export at `tmp` comes from the chunk's live orthomosaic asset,
        which the correction never touches (only the delivered file was
        rewritten), so without this the preview would show the
        uncorrected colours.

        Raises:
            preview.PreviewError: when the export holds no valid pixel, or
                samples the conversion cannot read.
        """
        image = self.ms.Image.open(tmp)
        raw = image.tostring()
        width, height, channels, data_type = int(image.width), int(image.height), image.channels, image.data_type
        if curve:
            raw = self._apply_curve_to_raw(raw, width, height, channels, data_type, curve)
        box = preview.valid_box(raw, width, height, channels, data_type)
        if box is None:
            raise preview.PreviewError(f"the orthomosaic of {readable_id} holds no valid pixel to preview")
        return preview.rgb8_crop(raw, width, height, channels, data_type, box), box, image

    def step_preview(self, readable_id: str, chunk, ortho, colour: dict = None) -> dict:
        """An 8-bit JPEG of the orthomosaic cropped to the model, with the .jgw world file of the crop.

        The orthomosaic is exported once more on its own extent at the
        coarser of its own pixel size and the one that fits
        preview.max_side_px; the picture is cut to the bounding box of the
        pixels its alpha marks valid and converted to 8 bits by
        preview.rgb8_crop, which keeps each 16-bit sample's high byte.
        `colour` is the chunk's colour_correction step record (or None);
        when it carries a "curve", that curve is applied before the crop
        (preview_samples), so the preview matches the corrected delivered
        orthomosaic.
        """
        side = self.params["preview"]["max_side_px"]
        resolution = preview.preview_resolution(ortho["resolution_m"], ortho["width_px"], ortho["height_px"], side)
        folder = os.path.join(self.out, "previews")
        tmp = os.path.join(folder, f"{PREVIEW_TMP_STEM}_{readable_id}.tif")
        tmp_stem = os.path.splitext(tmp)[0]
        self.export_raster(chunk, tmp, self.ms.DataSource.OrthomosaicData, save_alpha=True, resolution=resolution)
        curve = colour.get("curve") if colour else None
        try:
            tfw = markers_out.read_tfw(tmp_stem + WORLD_SUFFIX)
            rgb, box, image = self.preview_samples(tmp, readable_id, curve)
        finally:
            for leftover in (tmp, tmp_stem + WORLD_SUFFIX, tmp_stem + ".prj"):
                if os.path.exists(leftover):
                    os.remove(leftover)
        jpg = os.path.join(folder, readable_id + "_preview.jpg")
        self.ms.Image.fromstring(rgb, box.width, box.height, PREVIEW_CHANNELS, PREVIEW_DATA_TYPE).save(jpg)
        jgw = os.path.splitext(jpg)[0] + ".jgw"
        atomic_write_text(jgw, preview.world_file_text(preview.cropped_world(tfw, box)))
        return {"path": jpg, "world": jgw, "width_px": box.width, "height_px": box.height,
                "resolution_m": tfw[0], "crop": [box.left, box.top, box.right, box.bottom],
                "export_width_px": int(image.width), "export_height_px": int(image.height),
                "files": {jpg: os.path.getsize(jpg), jgw: os.path.getsize(jgw)}}

    def _read_flyover_result(self, result_json: str, readable_id: str, done) -> dict:
        """flyover.py's own result record, or {"error": ...} naming why it cannot be read.

        Unlike _read_tone_json this never raises: a flyover's own failure
        is always a note on the chunk, never a ChunkFailed, so the caller
        needs a dict back in every case, not an exception to catch.

        Parameters:
            done: the subprocess.run result, read for its stderr when
                result_json was never written (a crash before the script's
                own error handling, or a kill on timeout).
        """
        if not os.path.exists(result_json):
            tail = (done.stderr or "")[-FLYOVER_STDERR_TAIL_CHARS:] or "(no output on stderr)"
            return {"error": f"exited {done.returncode} without writing {result_json}: {tail}"}
        try:
            with open(result_json, encoding="utf-8") as handle:
                return json.load(handle)
        except (OSError, ValueError) as exc:
            return {"error": f"wrote {result_json}, which cannot be read: {exc}"}

    def step_flyover(self, readable_id: str, model, dem, ortho) -> dict:
        """Render a looping 3D flyover video of the delivered textured model, as a subprocess.

        A nice-to-have preview video (Lauren's ruling of 2026-10-31,
        T20261104-171356), switched off by default
        (flyover.enabled) until she approves the trial look: this method
        never raises ChunkFailed, so a flyover that is switched off,
        whose interpreter is missing, whose subprocess fails, times out,
        or writes nothing usable, only ever costs the survey a note, never
        the turn. src/flyover.py runs under flyover.interpreter (the
        vicarius-tagfab conda environment by default), reads the textured
        model `model` step already delivered (the colour correction step,
        run earlier in run_chunk, has already rewritten its texture pages
        in place when it is enabled, so the flyover always shows the
        delivered colours) through its own Blender subprocess
        (flyover.blender), and writes flyover/<readable_id>_flyover.mp4.
        `dem` and `ortho` are passed through too, read only when the model
        cannot be (flyover.py's own DEM/orthomosaic fallback, ADR 0009);
        either may be None (ortho when the survey's photos are incomplete,
        dem when its own export failed), which only narrows what the
        fallback itself can do, never raises here.

        flyover.py is launched with start_new_session=True, its own
        process group; both the Blender subprocess and the ffmpeg it each
        spawn inherit that same group (src/flyover.py never gives either a
        group of its own). Its own --timeout-s, FLYOVER_INNER_TIMEOUT_MARGIN_S
        below this step's own timeout, lets its self-cleaning kills (first
        Blender's own, then ffmpeg's) fire first in every ordinary hang;
        this step's own timeout, on the rarer case that flyover.py itself
        does not come back in time, kills the whole group
        (_kill_flyover_group), not only flyover.py's own pid, so a hang
        never leaves Blender or ffmpeg running on their own (review defect 2).

        Returns:
            {"path", "frames", "fps", "width_px", "height_px", "seconds",
            "source", "files"} on success; {"path": None, "files": {},
            "note": "..."} when switched off or when the render could not
            be finished.
        """
        settings = self.params["flyover"]
        if not settings["enabled"]:
            return {"path": None, "files": {}, "note": "the flyover video is switched off (flyover.enabled is false)"}
        interpreter = settings["interpreter"]
        out_path = os.path.join(self.out, "flyover", readable_id + "_flyover.mp4")
        result_json = os.path.join(self.out, FLYOVER_RESULTS_SUBDIR, readable_id + ".json")
        if not os.path.isfile(interpreter):
            return {"path": None, "files": {},
                    "note": f"the flyover video of {readable_id} was skipped: the interpreter {interpreter} "
                           f"is not installed; install the vicarius-tagfab conda environment or point "
                           f"flyover.interpreter at one that has rasterio, numpy and Pillow"}
        script = os.path.join(HERE, FLYOVER_SCRIPT_NAME)
        outer_timeout = settings["timeout_s"]
        inner_timeout = max(MIN_FLYOVER_INNER_TIMEOUT_S, outer_timeout - FLYOVER_INNER_TIMEOUT_MARGIN_S)
        command = [interpreter, script, "--out", out_path, "--readable-id", readable_id,
                  "--result-json", result_json, "--manifest", os.path.join(self.out, "vigil_manifest.json"),
                  "--blender", settings["blender"], "--timeout-s", str(inner_timeout)]
        if model and model.get("path"):
            command += ["--model", model["path"]]
        if dem and dem.get("path"):
            command += ["--dem", dem["path"]]
        if ortho and ortho.get("path"):
            command += ["--ortho", ortho["path"]]
        started = now_s()
        try:
            proc = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                    stderr=subprocess.PIPE, text=True, start_new_session=True)
        except OSError as exc:
            return {"path": None, "files": {},
                    "note": f"the flyover video of {readable_id} could not be started ({interpreter}): {exc}"}
        try:
            stdout, stderr = proc.communicate(timeout=outer_timeout)
        except subprocess.TimeoutExpired:
            _kill_flyover_group(proc)
            proc.communicate()  # drains the pipes and reaps the process now that it has been killed
            return {"path": None, "files": {},
                    "note": f"the flyover video of {readable_id} did not finish within {outer_timeout} "
                           f"seconds (its own inner limit was {inner_timeout} seconds) and was skipped"}
        done = subprocess.CompletedProcess(command, proc.returncode, stdout, stderr)
        record = self._read_flyover_result(result_json, readable_id, done)
        if record.get("error"):
            return {"path": None, "files": {},
                    "note": f"the flyover video of {readable_id} was skipped: {record['error']}"}
        files = {out_path: os.path.getsize(out_path)} if os.path.exists(out_path) else {}
        if not files:
            return {"path": None, "files": {},
                    "note": f"the flyover video of {readable_id} was skipped: flyover.py reported success "
                           f"but {out_path} does not exist"}
        note = (f"the flyover video of {readable_id} " + record["note"]) if record.get("note") else None
        return {"path": out_path, "frames": record.get("frames"), "fps": record.get("fps"),
                "width_px": record.get("width_px"), "height_px": record.get("height_px"),
                "source": record.get("source"), "seconds": round(now_s() - started, 1), "files": files,
                **({"note": note} if note else {})}

    # -- one chunk ------------------------------------------------------------------

    def run_step(self, result: dict, name: str, readable_id: str, func, mode: str, stage: str = ""):
        """Run one product step unless a verified record of it can be reused; persist the record.

        `stage` is the atlas stage announced (the step name when blank).
        """
        done = result["steps"].get(name)
        if mode in ("ours", "same_edit") and done and done.get("ok") and self.product_ok(done):
            return done
        events.emit("stage", id=readable_id, stage=stage or name)
        record = func()
        record["ok"] = True
        result["steps"][name] = record
        if record.get("note"):
            result["notes"].append(record["note"])
            events.emit("note", id=readable_id, text=record["note"])
        self.save_result(result)
        return record

    def run_chunk(self, readable_id: str, chunk, scan: dict, mode: str) -> dict:
        """Every product of one chunk; the working copy saved at the end.

        The order: the DEM, then the colour products (the orthomosaic and
        the textured model), then the one colour correction every survey
        gets, then the Sketchfab copy (sketchfab.enabled), built from the
        delivered OBJ only after its texture pages carry that correction,
        then everything else that reads the colour products (the markers,
        the reports, the preview, and last the flyover video when
        flyover.enabled is true), so the correction finishes before
        anything downstream sees the files it rewrites. The flyover and
        the Sketchfab copy are each skipped entirely, not merely a no-op,
        when switched off: no run_step call, no stage event, no note.
        """
        result = self.load_result(readable_id)
        if mode == "fresh":
            result = {"id": readable_id, "complete": False, "steps": {}, "notes": []}
        result["scan"] = scan
        result["complete"] = False
        self.save_result(result)
        self.build_dem(readable_id, chunk, mode)
        dem = self.run_step(result, "dem_export", readable_id, lambda: self.step_dem(readable_id, chunk), mode)
        ortho = None
        missing = None
        if scan["photos_missing"]:  # the note reaches the atlas once, as this chunk's failure reason
            missing = (f"{scan['photos_missing']} photos are missing, first {scan['first_missing_photo']}; "
                       f"the orthomosaic was not built")
            result["notes"].append(missing)
        else:
            ortho = self.run_step(result, "ortho", readable_id, lambda: self.step_ortho(readable_id, chunk, mode), mode)
        model_export = self.run_step(result, "model_export", readable_id, lambda: self.step_model(readable_id, chunk),
                                     mode)
        colour = self.run_step(result, "colour_correction", readable_id,
                               lambda: self.step_colour_correction(readable_id, ortho, result), mode)
        if self.params["sketchfab"]["enabled"] or self.plan.get("low_model_only"):
            # Guarded here, not only inside step_sketchfab, for the same reason the flyover guard
            # below is: run_step always announces a "stage" event before calling its function, so
            # calling it at all while the setting is off would put a "sketchfab" stage on every
            # real survey's registry row forever. With the setting off a turn must be
            # indistinguishable from one that never had this step.
            self.run_step(result, "sketchfab", readable_id,
                         lambda: self.step_sketchfab(readable_id, model_export, scan), mode)
        self.run_step(result, "markers", readable_id, lambda: self.step_markers(readable_id, chunk, ortho), mode)
        self.run_step(result, "report", readable_id, lambda: self.step_report(readable_id, chunk, ortho), mode)
        self.run_step(result, "manual_edit_report", readable_id, lambda: self.step_manual_edit_report(readable_id), mode,
                      stage="report")
        if ortho:
            self.run_step(result, "preview", readable_id,
                          lambda: self.step_preview(readable_id, chunk, ortho, colour), mode)
            if self.params["flyover"]["enabled"]:
                # Guarded here, not only inside step_flyover: run_step always announces a "stage"
                # event before calling its function, so calling it at all while the setting is off
                # would put a "flyover" stage (and, once step_flyover's own disabled check runs, a
                # note) on every real survey's registry row forever, whether or not anyone wants the
                # video. With the setting off a turn must be indistinguishable from one that never
                # had this step (survey T20261104-171356, review defect 1).
                self.run_step(result, "flyover", readable_id,
                              lambda: self.step_flyover(readable_id, model_export, dem, ortho), mode)
        if ortho and not self.params["psx"]["keep_ortho_and_dem"]:
            self.drop_orthomosaic(readable_id, chunk, result)
        self.save_working_copy()
        result["complete"] = ortho is not None
        self.save_result(result)
        if ortho is None:
            raise ChunkFailed(missing or "the orthomosaic was not built")
        return result

    # -- the Voyager 2 psx ------------------------------------------------------------

    def chunk_role(self, chunk) -> str:
        """A chunk's VICARIUS role through the shared season library ("" or "reference").

        Only a run on the new places names the library (plan "seasons_lib_dir"),
        and only its projects can hold appended reference chunks; on the old
        places every chunk is the run's own, as before.

        Raises:
            RuntimeError: the library named cannot be imported, or the chunk
                carries a role VICARIUS never writes.
        """
        folder = self.plan.get("seasons_lib_dir")
        if not folder:
            return ""
        if folder not in sys.path:
            sys.path.append(folder)     # last, so no library file shadows a module of this run
        try:
            import psx_seasons
        except ImportError as exc:
            raise RuntimeError(f"the season library at {folder} could not be imported: {exc}") from exc
        try:
            return psx_seasons.chunk_role(chunk)
        except psx_seasons.PsxSeasonError as exc:
            raise RuntimeError(str(exc)) from exc

    def verify_saved_psx(self, path: str) -> int:
        """Reopen the saved psx read only and check every chunk is there and sampled photos resolve.

        A reference chunk (an earlier season appended for alignment on the new
        places) is skipped: its photos stay on the finished store.

        Returns:
            How many chunks of the saved psx still hold an orthomosaic or DEM asset.

        Raises:
            RuntimeError: a planned chunk is missing or a sampled photo does not resolve.
        """
        check = self.ms.Document()
        check.open(path, read_only=True, ignore_lock=True)
        labels = {c.label for c in check.chunks}
        missing = [i for i in self.plan["ids"] if i not in labels]
        if missing:
            raise RuntimeError(f"the saved psx lacks {', '.join(missing)}")
        for chunk in check.chunks:
            if self.chunk_role(chunk) == REFERENCE_ROLE:
                if chunk.label in self.plan["ids"]:
                    raise RuntimeError(f"the saved psx marks {chunk.label}, a season of this run, as a reference")
                continue    # an appended reference season: its photos are on the finished store, not here
            sample = [c for c in chunk.cameras if c.photo is not None][:PSX_SAMPLE_CAMERAS]
            lost = [c.photo.path for c in sample if not self.photo_exists(c.photo.path, path)]
            if lost:
                raise RuntimeError(f"the saved psx points {chunk.label} at a missing photo {lost[0]}")
        holding = sum(1 for chunk in check.chunks if raster_assets(chunk))
        del check
        gc.collect()
        return holding

    def drop_orthomosaic(self, readable_id: str, chunk, result: dict) -> None:
        """Remove a chunk's built orthomosaic once every step that reads it is done.

        Metashape's internal orthomosaic is 30 to 40 times the exported GeoTIFF (394 GB against about
        12 GB for MRS T1 2025_pbl), and by now the GeoTIFF is exported, checked and colour corrected
        and the markers, reports, preview and flyover are written, so the working copy does not keep
        it: the save that follows writes the removal into the working copy and frees the space while
        the run goes on (Lauren, 2026-11-06). A resumed run reuses this chunk's recorded products and
        never needs the asset again; a later step left unfinished rebuilds it. A removal that fails
        leaves a note and the run goes on with the asset kept.
        """
        try:
            assets = orthomosaic_assets(chunk)
            if assets:
                chunk.remove(assets)
        except (RuntimeError, TypeError, AttributeError, ValueError) as exc:
            note = f"the built orthomosaic of {readable_id} could not be removed from the working copy: {exc}"
        else:
            note = (None if not orthomosaic_assets(chunk) else
                    f"the built orthomosaic of {readable_id} was still in the working copy after its removal")
        built = self.state.get("ortho_built")
        if isinstance(built, dict):
            built.pop(readable_id, None)
        result["orthomosaic_removed"] = note is None
        if note:
            result["notes"].append(note)
            events.emit("note", id=readable_id, text=note)

    def drop_rasters(self):
        """Remove every orthomosaic and DEM asset from every chunk before the psx save.

        Each chunk's internal orthomosaic is already gone from the working
        copy (drop_orthomosaic, once its last reader finished); this removal
        takes the DEMs out of the saved psx only and is not saved into the
        working copy, so a resume still finds the DEMs there. Every chunk is
        read again afterwards, so a removal that returns without removing is
        caught as surely as one that raises.

        Returns:
            None, or the note when an asset could not be removed.
        """
        try:
            for chunk in self.doc.chunks:
                assets = raster_assets(chunk)
                if assets:
                    chunk.remove(assets)
        except (RuntimeError, TypeError, AttributeError, ValueError) as exc:
            return f"the orthomosaic and DEM assets could not be removed before the save, so the psx keeps them: {exc}"
        left = [chunk.label for chunk in self.doc.chunks if raster_assets(chunk)]
        if left:
            return (f"the orthomosaic and DEM assets of {', '.join(left)} were still there after their removal, "
                    f"so the psx keeps them")
        return None

    def save_psx(self) -> dict:
        """Save the working copy as the Voyager 2 psx in psx/ of the output folder; a failed save is a note.

        Unless psx.keep_ortho_and_dem is true, every orthomosaic and DEM asset
        is removed first, so the psx carries the edited model and markers
        (the rasters are delivered as the exported GeoTIFFs). The free space
        is read before the removal, for the bundle without those asset
        folders, and again after it, for the whole bundle when the removal
        failed; the saved psx is then measured, so the parent can hold a real
        turn's psx to its cap.

        Returns:
            {path, seconds, note, bytes (the saved psx and its bundle),
            holds_rasters (True when it was kept, or saved with rasters)}.

        Raises:
            space_check.SpaceShort: when either reading leaves too little room.
        """
        target = self.plan["psx_out"]
        if not target:
            return {"path": None, "note": "the Voyager 2 psx is switched off in the parameters"}
        events.emit("stage", id=None, stage="tallying")
        keep = self.params["psx"]["keep_ortho_and_dem"]
        bundle = os.path.splitext(self.plan["psx"])[0] + ".files"
        space_check.require_free(self.out, bundle_bytes(bundle, skip_rasters=not keep), self.floor,
                                 "the Voyager 2 psx")
        note = None if keep else self.drop_rasters()
        if note:
            space_check.require_free(self.out, bundle_bytes(bundle, skip_rasters=False), self.floor,
                                     "the Voyager 2 psx with the orthomosaic and DEM assets it could not shed")
        os.makedirs(os.path.dirname(target), exist_ok=True)
        started = now_s()
        try:
            self.doc.save(path=target)
            holding = self.verify_saved_psx(target)
        except (RuntimeError, OSError) as exc:
            return {"path": None, "note": f"the Voyager 2 psx could not be saved: {exc}"}
        if holding and not keep and note is None:
            note = f"the saved psx still holds orthomosaic or DEM assets on {holding} chunks"
        saved = os.path.getsize(target) + bundle_bytes(os.path.splitext(target)[0] + ".files", skip_rasters=False)
        return {"path": target, "seconds": round(now_s() - started, 1), "note": note, "bytes": saved,
                "holds_rasters": bool(keep or holding or note)}

    # -- the whole run ------------------------------------------------------------------

    def run(self) -> int:
        """Scan every chunk, then each chunk's products on its own extent, then the psx; return the exit code."""
        os.makedirs(self.results_dir, exist_ok=True)
        mode = self.resume_mode()
        self.mark_unfinished(mode)
        self.open_document()
        chunks = self.chunks_by_id()
        scale_utils = importlib.import_module("scale_utils")
        scans = {}
        for readable_id, chunk in chunks.items():
            events.emit("stage", id=readable_id, stage="scanning")
            try:
                scans[readable_id] = self.scan(readable_id, chunk, scale_utils)
            except ChunkFailed as exc:
                self.fail(readable_id, str(exc))
        events.emit("scanned", labels=[c.label for c in self.doc.chunks], scanned=sorted(scans))
        for readable_id, chunk in chunks.items():
            if readable_id not in scans:
                continue
            self.check_pause()
            try:
                self.run_chunk(readable_id, chunk, scans[readable_id], mode)
                self.finished.append(readable_id)
                events.emit("chunk_done", id=readable_id, result=self.result_path(readable_id))
            except space_check.SpaceShort:
                raise
            except (ChunkFailed, tiff_check.TiffCheckError, markers_out.MarkersError, raster_extent.ExtentError,
                    preview.PreviewError, RuntimeError, OSError) as exc:
                self.fail(readable_id, str(exc))
        psx = self.save_psx() if self.finished else {
            "path": None, "note": "no timepoint finished, so the Voyager 2 psx was not saved"}
        events.emit("psx_saved", **psx)
        self.state["psx"] = psx
        self.state["finished"] = not self.failures
        self.save_state()
        return EXIT_FAILED if self.failures else EXIT_OK


def main(argv) -> int:
    """Parse the one argument, run, and map every stop to its exit code."""
    if len(argv) != 1:
        print("usage: metashape -r step2_export.py -platform offscreen <plan.json>", file=sys.stderr)
        return EXIT_REFUSED
    try:
        plan = load_plan(argv[0])
        sys.path.insert(0, plan["scale_utils_dir"])
        exporter = Exporter(importlib.import_module("Metashape"), plan)
        code = exporter.run()
    except Refused as exc:
        events.emit("refused", reason=str(exc))
        print(f"VOYAGER 2 refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    except Paused as exc:
        print(f"VOYAGER 2 paused: {exc}", file=sys.stderr)
        return EXIT_PAUSED
    except space_check.SpaceShort as exc:
        events.emit("stopped", reason=str(exc))
        print(str(exc), file=sys.stderr)
        return EXIT_FAILED
    print(f"Step 2 export complete with exit code {code}", flush=True)
    return code


# Metashape's -r runner executes this file with the plan path in sys.argv; the
# script-name test covers a runner that does not set __name__ to "__main__".
if __name__ == "__main__" or os.path.basename(sys.argv[0] if sys.argv else "") == "step2_export.py":
    sys.exit(main(sys.argv[1:]))
