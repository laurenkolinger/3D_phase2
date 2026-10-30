"""
Module: step2_export.py
Purpose: The Metashape half of Voyager 2. Opens a transect's edited psx
    writable, re-measures every chunk, rebuilds each chunk's DEM from its
    edited mesh, computes the transect's shared frame, and per chunk exports
    the DEM, the full resolution orthomosaic (one BigTIFF, never blocks), the
    textured OBJ, the markers CSV, the Metashape report and a preview; then
    saves the Voyager 2 psx (the edited model and markers; the orthomosaic
    and DEM assets only when psx.keep_ortho_and_dem is true) into the output
    folder. It never writes the registry: every number goes into a per-chunk
    result file and an event line that run_phase2.py (the parent) turns into
    registry writes.
Inputs: one argument, the plan JSON run_phase2.py writes (see load_plan):
    metashape -r step2_export.py -platform offscreen <plan.json>
Outputs: the output folder's dems/, ortho/, models/, markers/, reports/,
    previews/ and psx/ products; logs/step2_results/<id>.json per chunk and
    _run_state.json for resume; event lines on stdout. Exit 0 when every
    chunk completed, 42 when paused at a chunk boundary, 3 when refused
    before any work, 1 when any chunk failed or the disk ran short.

Runs in Metashape's own Python 3.9: stdlib and this folder's pure modules only.
"""
from __future__ import annotations

import gc
import importlib
import json
import os
import re
import shutil
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import events  # noqa: E402
import grid  # noqa: E402
import markers_out  # noqa: E402
import space_check  # noqa: E402
import tiff_check  # noqa: E402
from fileio import atomic_write_text  # noqa: E402

EXIT_OK = 0
EXIT_FAILED = 1
EXIT_REFUSED = 3
EXIT_PAUSED = 42
PLAN_KEYS = ("psx", "processing_folder", "output_folder", "ids", "params", "limits", "run_id",
             "run_folder", "run_kind", "scale_utils_dir", "force", "pause_sentinel", "gpu_mask", "psx_out")
RUN_STATE = "_run_state.json"
RESULTS_SUBDIR = os.path.join("logs", "step2_results")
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
DEM_NODATA = -32767.0
REPORT_FONT_SIZE = 12
PREVIEW_TMP_STEM = ".preview_tmp"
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


def raster_assets(chunk) -> list:
    """Every orthomosaic and DEM asset of a chunk: Metashape 2's asset lists, else the single default assets."""
    assets = []
    for plural, single in RASTER_ATTRIBUTES:
        items = getattr(chunk, plural, None)
        if items is None:
            items = [getattr(chunk, single, None)]
        assets.extend(a for a in items if a is not None)
    return assets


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
        done = run(list(CARD_BUS_QUERY), capture_output=True, text=True, timeout=CARD_BUS_TIMEOUT_S, check=False)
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
        self.frame = None
        self.failures = {}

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
        products are reused, assets are rebuilt). The record kept names this
        run's id and run folder from then on, and says unfinished until the
        run ends with every chunk complete.
        """
        mtime = os.path.getmtime(self.plan["psx"])
        old = self.earlier_state()
        this_run = {"run_id": self.plan["run_id"], "run_folder": self.plan["run_folder"], "finished": False}
        if old and old.get("saved_psx_mtime") == mtime:
            self.state = dict(old, **this_run)
            return "ours"
        if old and old.get("source_psx_mtime") == mtime:
            self.state = dict(old, frame=None, footprints={}, ortho_built={}, **this_run)
            return "same_edit"
        if old:
            events.emit("note", id=None, text="the psx changed since the earlier Voyager 2 run; "
                                              "every product is rebuilt")
        self.state = {"source_psx_mtime": mtime, "saved_psx_mtime": None, "frame": None,
                      "footprints": {}, "ortho_built": {}, **this_run}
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
                    "scale_error_ppm": None, "scan_scale_class": grid.SCALE_NO_BARS}
        error_m = scale_utils.mean_scale_bar_error(chunk)
        lengths = [float(b.reference.distance) for b in chunk.scalebars
                   if b.reference is not None and b.reference.distance]
        mean_length = sum(lengths) / len(lengths) if lengths else 0.0
        error_mm = round(error_m * MM_PER_M, 3)
        error_pct = round(error_m / mean_length * PERCENT, 3) if mean_length else None
        if error_pct is None:  # no declared bar length: judge on millimetres alone
            klass = grid.SCALE_OVER if bars > 1 and error_mm > limits["scale_mm"] else grid.scale_class(
                bars, error_mm, 0.0, limits["scale_mm"], limits["scale_pct"])
        else:
            klass = grid.scale_class(bars, error_mm, error_pct, limits["scale_mm"], limits["scale_pct"])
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
        facts = {"scan_area_m2": area, "mesh_triangles": len(model.faces), "scan_texture_pages": len(model.textures)}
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

    # -- the shared frame ---------------------------------------------------------

    def build_dem(self, readable_id: str, chunk) -> list:
        """Rebuild (or, for the step 1 fallback, reuse) the chunk's DEM; return its footprint."""
        dem_params = self.params["dem"]
        if dem_params["source"] == "model":
            resolution = dem_params["resolution_mm"] / MM_PER_M
            chunk.buildDem(source_data=self.ms.DataSource.ModelData,
                           interpolation=self.ms.Interpolation.EnabledInterpolation,
                           resolution=resolution, replace_asset=True)
        elevation = chunk.elevation
        if elevation is None:
            raise ChunkFailed(f"no DEM on {readable_id} after the {dem_params['source']} step")
        return [elevation.left, elevation.bottom, elevation.right, elevation.top]

    def compute_frame(self, chunks: dict, mode: str) -> None:
        """Build every DEM (unless the working copy already holds this run's) and the shared frame."""
        footprints = self.state.get("footprints") or {}
        reuse = mode == "ours" and self.state.get("frame") and all(i in footprints for i in chunks)
        if not reuse:
            footprints = {}
            for readable_id, chunk in chunks.items():
                events.emit("stage", id=readable_id, stage="grid")
                try:
                    footprints[readable_id] = self.build_dem(readable_id, chunk)
                except (ChunkFailed, RuntimeError) as exc:
                    self.fail(readable_id, f"DEM build failed: {exc}")
            if not footprints:
                raise Refused("no chunk produced a DEM, so there is no frame to export on")
            self.state["footprints"] = footprints
            frame = grid.frame_union(list(footprints.values()))
            self.state["frame"] = [frame.left, frame.bottom, frame.right, frame.top]
            self.save_working_copy()
        self.frame = grid.Frame(*self.state["frame"])
        events.emit("grid", frame=self.state["frame"], footprints=footprints,
                    frame_width_m=round(self.frame.width_m, 4), frame_height_m=round(self.frame.height_m, 4),
                    labels=[c.label for c in self.doc.chunks])

    # -- per-chunk products -------------------------------------------------------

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

    def region(self, g):
        """A Metashape BBox for a grid's edges in the orthomosaic plane."""
        box = self.ms.BBox()
        box.min = self.ms.Vector([g.left, g.bottom])
        box.max = self.ms.Vector([g.right, g.top])
        return box

    def export_raster(self, chunk, path: str, source, g, save_alpha: bool) -> None:
        """exportRaster to one file on grid `g`, never split in blocks."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        chunk.exportRaster(path=path, source_data=source, image_format=self.ms.ImageFormat.ImageFormatTIFF,
                           image_compression=self.compression(), region=self.region(g),
                           resolution=g.resolution_m, split_in_blocks=False, save_world=True,
                           save_alpha=save_alpha, white_background=False, nodata_value=DEM_NODATA)

    def product_ok(self, step: dict) -> bool:
        """True when a recorded product's files still exist with their recorded sizes."""
        files = step.get("files") or {}
        return bool(files) and all(os.path.exists(p) and os.path.getsize(p) == size for p, size in files.items())

    def step_dem(self, readable_id: str, chunk) -> dict:
        """Export the DEM over the shared frame at its own resolution; check the BigTIFF."""
        dem_mm = self.params["dem"]["resolution_mm"]
        resolution = dem_mm / MM_PER_M if dem_mm else chunk.elevation.resolution
        g = grid.grid_on_frame(self.frame, resolution)
        path = os.path.join(self.out, "dems", readable_id, readable_id + "_dem.tif")
        space_check.require_free(self.out, g.pixels * DEM_BYTES_PER_PIXEL, self.floor, f"the DEM of {readable_id}")
        started = now_s()
        self.export_raster(chunk, path, self.ms.DataSource.ElevationData, g, save_alpha=False)
        summary = tiff_check.check_product(path, tiff_check.KIND_DEM, g.width_px, g.height_px)
        return {"path": path, "tfw": path[:-4] + ".tfw", "resolution_m": g.resolution_m,
                "width_px": g.width_px, "height_px": g.height_px, "left": g.left, "top": g.top,
                "seconds": round(now_s() - started, 1), "files": {path: summary["size_bytes"]},
                "source": self.params["dem"]["source"]}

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
        chunk.buildOrthomosaic(surface_data=surface, blending_mode=getattr(self.ms.BlendingMode, ortho["blending_mode"]),
                               fill_holes=ortho["fill_holes"], ghosting_filter=ortho["ghosting_filter"],
                               cull_faces=ortho["cull_faces"], refine_seamlines=ortho["refine_seamlines"],
                               resolution=ortho["resolution_mm"] / MM_PER_M, replace_asset=True)
        if chunk.orthomosaic is None:
            raise ChunkFailed("buildOrthomosaic produced no orthomosaic")
        built = {"resolution_m": chunk.orthomosaic.resolution, "build_seconds": round(now_s() - started, 1)}
        self.state["ortho_built"][readable_id] = built
        self.save_working_copy()
        return built

    def step_ortho(self, readable_id: str, chunk, mode: str) -> dict:
        """Build and export the orthomosaic as one BigTIFF over the shared frame at its own resolution."""
        built = self.build_ortho(readable_id, chunk, mode)
        g = grid.grid_on_frame(self.frame, built["resolution_m"])
        path = os.path.join(self.out, "ortho", readable_id, readable_id + "_ortho.tif")
        space_check.require_free(self.out, g.pixels * ORTHO_BYTES_PER_PIXEL, self.floor,
                                 f"the orthomosaic export of {readable_id}")
        started = now_s()
        self.export_raster(chunk, path, self.ms.DataSource.OrthomosaicData, g, save_alpha=True)
        summary = tiff_check.check_product(path, tiff_check.KIND_ORTHO, g.width_px, g.height_px)
        return {"path": path, "tfw": path[:-4] + ".tfw", "resolution_m": g.resolution_m,
                "width_px": g.width_px, "height_px": g.height_px, "left": g.left, "top": g.top,
                "bigtiff": summary["bigtiff"], "bits_per_sample": summary["bits_per_sample"],
                "build_seconds": built["build_seconds"], "seconds": round(now_s() - started, 1),
                "files": {path: summary["size_bytes"]}}

    def step_model(self, readable_id: str, chunk) -> dict:
        """Export the edited mesh as OBJ with its texture pages; check the OBJ, MTL and a texture exist."""
        folder = os.path.join(self.out, "models", readable_id)
        path = os.path.join(folder, readable_id + ".obj")
        need = len(chunk.model.faces) * OBJ_BYTES_PER_FACE + len(chunk.model.textures) * TEXTURE_BYTES_PER_TEXTURE
        space_check.require_free(self.out, need, self.floor, f"the model of {readable_id}")
        os.makedirs(folder, exist_ok=True)
        export = self.params["model_export"]
        started = now_s()
        chunk.exportModel(path=path, format=self.ms.ModelFormat.ModelFormatOBJ, binary=False,
                          texture_format=getattr(self.ms.ImageFormat, "ImageFormat" + export["texture_format"]),
                          save_texture=export["save_texture"], save_uv=export["save_uv"],
                          save_normals=export["save_normals"], save_colors=export["save_colors"],
                          save_cameras=False, save_markers=False)
        files = {os.path.join(folder, n): os.path.getsize(os.path.join(folder, n)) for n in sorted(os.listdir(folder))}
        mtl = path[:-4] + ".mtl"
        textures = [p for p in files if p != path and p != mtl]
        if not files.get(path) or (export["save_texture"] and not textures):
            raise ChunkFailed(f"the OBJ export of {readable_id} is missing its .obj or its texture")
        return {"path": path, "seconds": round(now_s() - started, 1), "files": files,
                "texture_files": len(textures)}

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

    def step_preview(self, readable_id: str, chunk, ortho) -> dict:
        """A coarse 8-bit JPEG of the orthomosaic over the shared frame, with its .jgw world file."""
        side = self.params["preview"]["max_side_px"]
        resolution = max(ortho["resolution_m"], max(self.frame.width_m, self.frame.height_m) / side)
        g = grid.grid_on_frame(self.frame, resolution)
        folder = os.path.join(self.out, "previews")
        tmp = os.path.join(folder, f"{PREVIEW_TMP_STEM}_{readable_id}.tif")
        self.export_raster(chunk, tmp, self.ms.DataSource.OrthomosaicData, g, save_alpha=False)
        jpg = os.path.join(folder, readable_id + "_preview.jpg")
        image = self.ms.Image.open(tmp)
        image.convert("RGB", "U8").save(jpg)
        jgw = jpg[:-4] + ".jgw"
        shutil.copyfile(tmp[:-4] + ".tfw", jgw)
        for leftover in (tmp, tmp[:-4] + ".tfw", tmp[:-4] + ".prj"):
            if os.path.exists(leftover):
                os.remove(leftover)
        return {"path": jpg, "world": jgw, "width_px": g.width_px, "height_px": g.height_px,
                "files": {jpg: os.path.getsize(jpg), jgw: os.path.getsize(jgw)}}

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
        """Every product of one chunk, in the order of the handoff; the working copy saved at the end."""
        result = self.load_result(readable_id)
        if mode == "fresh":
            result = {"id": readable_id, "complete": False, "steps": {}, "notes": []}
        result["scan"] = scan
        result["complete"] = False
        self.save_result(result)
        self.run_step(result, "dem_export", readable_id, lambda: self.step_dem(readable_id, chunk), mode)
        ortho = None
        missing = None
        if scan["photos_missing"]:  # the note reaches the atlas once, as this chunk's failure reason
            missing = (f"{scan['photos_missing']} photos are missing, first {scan['first_missing_photo']}; "
                       f"the orthomosaic was not built")
            result["notes"].append(missing)
        else:
            ortho = self.run_step(result, "ortho", readable_id, lambda: self.step_ortho(readable_id, chunk, mode), mode)
        self.run_step(result, "model_export", readable_id, lambda: self.step_model(readable_id, chunk), mode)
        self.run_step(result, "markers", readable_id, lambda: self.step_markers(readable_id, chunk, ortho), mode)
        self.run_step(result, "report", readable_id, lambda: self.step_report(readable_id, chunk, ortho), mode)
        self.run_step(result, "manual_edit_report", readable_id, lambda: self.step_manual_edit_report(readable_id), mode,
                      stage="report")
        if ortho:
            self.run_step(result, "preview", readable_id, lambda: self.step_preview(readable_id, chunk, ortho), mode)
        self.save_working_copy()
        result["complete"] = ortho is not None
        self.save_result(result)
        if ortho is None:
            raise ChunkFailed(missing or "the orthomosaic was not built")
        return result

    # -- the Voyager 2 psx ------------------------------------------------------------

    def verify_saved_psx(self, path: str) -> int:
        """Reopen the saved psx read only and check every chunk is there and sampled photos resolve.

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
            sample = [c for c in chunk.cameras if c.photo is not None][:PSX_SAMPLE_CAMERAS]
            lost = [c.photo.path for c in sample if not self.photo_exists(c.photo.path, path)]
            if lost:
                raise RuntimeError(f"the saved psx points {chunk.label} at a missing photo {lost[0]}")
        holding = sum(1 for chunk in check.chunks if raster_assets(chunk))
        del check
        gc.collect()
        return holding

    def drop_rasters(self):
        """Remove every orthomosaic and DEM asset from every chunk before the psx save.

        The removal is not saved into the working copy (the save that follows
        writes the output folder's psx), so a resume still finds the built
        assets there.

        Returns:
            None, or the note when an asset cannot be removed.
        """
        try:
            for chunk in self.doc.chunks:
                assets = raster_assets(chunk)
                if assets:
                    chunk.remove(assets)
        except (RuntimeError, TypeError, AttributeError, ValueError) as exc:
            return f"the orthomosaic and DEM assets could not be removed before the save, so the psx keeps them: {exc}"
        return None

    def save_psx(self) -> dict:
        """Save the working copy as the Voyager 2 psx in psx/ of the output folder; a failure is a note.

        Unless psx.keep_ortho_and_dem is true, every orthomosaic and DEM asset
        is removed first, so the psx carries the edited model and markers
        (the rasters are delivered as the exported GeoTIFFs), and the space
        need is the working bundle without those asset folders.
        """
        target = self.plan["psx_out"]
        if not target:
            return {"path": None, "note": "the Voyager 2 psx is switched off in the parameters"}
        events.emit("stage", id=None, stage="tallying")
        keep = self.params["psx"]["keep_ortho_and_dem"]
        bundle = os.path.splitext(self.plan["psx"])[0] + ".files"
        need = bundle_bytes(bundle, skip_rasters=not keep)
        space_check.require_free(self.out, need, self.floor, "the Voyager 2 psx")
        note = None if keep else self.drop_rasters()
        os.makedirs(os.path.dirname(target), exist_ok=True)
        started = now_s()
        try:
            self.doc.save(path=target)
            holding = self.verify_saved_psx(target)
        except (RuntimeError, OSError) as exc:
            return {"path": None, "note": f"the Voyager 2 psx could not be saved: {exc}"}
        if holding and not keep and note is None:
            note = f"the saved psx still holds orthomosaic or DEM assets on {holding} chunks"
        return {"path": target, "seconds": round(now_s() - started, 1), "note": note}

    # -- the whole run ------------------------------------------------------------------

    def run(self) -> int:
        """Scan, frame, every chunk, the psx; return the exit code."""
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
        live = {i: c for i, c in chunks.items() if i in scans}
        self.compute_frame(live, mode)
        for readable_id, chunk in live.items():
            if readable_id in self.failures:
                continue
            self.check_pause()
            try:
                self.run_chunk(readable_id, chunk, scans[readable_id], mode)
                events.emit("chunk_done", id=readable_id, result=self.result_path(readable_id))
            except space_check.SpaceShort:
                raise
            except (ChunkFailed, tiff_check.TiffCheckError, markers_out.MarkersError, RuntimeError, OSError) as exc:
                self.fail(readable_id, str(exc))
        psx = self.save_psx()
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
