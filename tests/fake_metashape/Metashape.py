"""
Module: tests/fake_metashape/Metashape.py
Purpose: A stand-in for the Metashape Python module, just deep enough for
    step2_export.py: documents stored as JSON "psx" files, chunks with a mesh,
    cameras, markers and scale bars, DEM and orthomosaic builds that record
    their extent and resolution (a grid anchored at the footprint's top-left
    corner, never snapped to a multiple of the pixel size), exports that write
    real BigTIFF headers and world files on the built grid (or on a region and
    resolution when given), OBJ files, reports, and images whose raw samples
    carry a valid area for the preview. No real Metashape runs in the tests.
Inputs: a fake psx JSON written by tests/fake_project.py (a chunk may carry
    "no_dem": true, so buildDem leaves no DEM, and "ortho_valid": [x0, y0,
    x1, y1], the fractions of the orthomosaic's width and height its alpha
    marks valid); environment variables that inject faults:
      FAKE_MS_FAIL="<call>:<label>"   raise RuntimeError in that call for that chunk
      FAKE_MS_KILL_AFTER="<call>:<n>" os._exit(137) after the n-th such call
      FAKE_MS_SPLIT_ORTHO=1           exportRaster of an orthomosaic also writes a block sibling
      FAKE_MS_CALLS=<path>            append one line per build or export call to this file
      FAKE_MS_EXPORTS=<path>          append one JSON line per exportRaster call: label, source, region, resolution
      FAKE_MS_DISK_SHORT="<call>:<n>" from the n-th such call on, space_check reads 0 bytes free
      FAKE_MS_ROTATED_WORLD=<label>   that chunk's exported world files carry rotation terms
      FAKE_MS_RESAMPLE=<label>        that chunk's native exports come out at twice the built pixel size
      FAKE_MS_WORLD_PIXEL=<label>     that chunk's native exports keep their size but their world files
                                      give a pixel size a part in a million off the built one
      FAKE_MS_REMOVE=raise|ignore     chunk.remove raises, or returns having removed nothing
      A chunk spec's "orphan_orthomosaics"/"orphan_elevations" (lists of {footprint, resolution},
      same shape as "orthomosaic"/"elevation") load as extra assets in the chunk's plural list
      only, never the default single attribute: exactly what a build killed by a previous, separate
      process leaves behind in a saved bundle Metashape never promoted. chunk.remove() removes one
      like any other asset. Lets a test prove a fix discards a pre-existing orphan before building,
      rather than letting it sit beside a fresh asset the next build makes.
      FAKE_MS_PROGRESS=<path>         append one "<call>:<label>:<pct>" line per progress() call a
                                      buildDem, buildOrthomosaic or exportModel callback receives
    A writable open writes <stem>.files/lock as Metashape does, a save to a
    new path moves it, and only a clean exit removes it, so a kill leaves it
    behind exactly as a crashed session does.
Outputs: files, as the real exports would write them (headers only).
"""
from __future__ import annotations

import array
import atexit
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from tiff_fixture import write_tiff  # noqa: E402

DEM_FACTOR = 10          # a DEM pixel is this many times the ground resolution, as on the spike chunk
LOCK_TEXT = "vicar-mainframe/bizon\n"   # what Metashape writes: host and user, never a process id
ROTATION_TERM = 1e-4     # the rotation a FAKE_MS_ROTATED_WORLD world file carries
RESAMPLE_FACTOR = 2      # how much coarser a FAKE_MS_RESAMPLE export comes out
WORLD_PIXEL_ERROR = 1e-6  # how far off a FAKE_MS_WORLD_PIXEL world file's pixel size is
FULL_VALID = (0.0, 0.0, 1.0, 1.0)
# The 16-bit samples of a valid pixel: their high bytes are 0x12, 0x80 and 0xFF.
VALID_RGBA = (0x1234, 0x80FF, 0xFFFF, 0xFFFF)
_counts = {}
_short_counts = {}
_held_locks = set()
_pictures = {}           # exported path: {"width", "height", "valid"}, what Image.open reads back


def _lock_path(psx: str) -> str:
    """<stem>.files/lock of a psx."""
    return os.path.splitext(psx)[0] + ".files" + os.sep + "lock"


def _take_lock(psx: str) -> None:
    """Write the project lock, as a writable open does."""
    path = _lock_path(psx)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="ascii") as handle:
        handle.write(LOCK_TEXT)
    _held_locks.add(path)


def _drop_lock(psx: str) -> None:
    """Remove a project lock this process wrote."""
    path = _lock_path(psx)
    if path in _held_locks:
        _held_locks.discard(path)
        if os.path.exists(path):
            os.remove(path)


@atexit.register
def _release_locks() -> None:
    """A clean exit removes every lock; os._exit (a kill) skips this, leaving them behind."""
    for path in list(_held_locks):
        if os.path.exists(path):
            os.remove(path)
    _held_locks.clear()


def _disk_short(call: str) -> None:
    """Make space_check read 0 bytes free from the n-th `call` on, when FAKE_MS_DISK_SHORT asks."""
    short = os.environ.get("FAKE_MS_DISK_SHORT", "")
    if not short.startswith(call + ":"):
        return
    _short_counts[call] = _short_counts.get(call, 0) + 1
    if _short_counts[call] >= int(short.split(":")[1]) and "space_check" in sys.modules:
        sys.modules["space_check"].free_bytes = lambda path: 0


def _record(call: str, label: str) -> None:
    """Log the call, then apply any injected failure or kill for it."""
    log = os.environ.get("FAKE_MS_CALLS")
    if log:
        with open(log, "a", encoding="utf-8") as handle:
            handle.write(f"{call}:{label}\n")
    _disk_short(call)
    if os.environ.get("FAKE_MS_FAIL") == f"{call}:{label}":
        raise RuntimeError(f"injected failure in {call} for {label}")
    kill = os.environ.get("FAKE_MS_KILL_AFTER", "")
    if kill.startswith(call + ":"):
        _counts[call] = _counts.get(call, 0) + 1
        if _counts[call] >= int(kill.split(":")[1]):
            sys.stdout.flush()
            os._exit(137)


def _report_progress(call: str, label: str, progress, pct: int) -> None:
    """Call `progress(pct)` when one was given, and log it when FAKE_MS_PROGRESS asks."""
    if progress is None:
        return
    log = os.environ.get("FAKE_MS_PROGRESS")
    if log:
        with open(log, "a", encoding="utf-8") as handle:
            handle.write(f"{call}:{label}:{pct}\n")
    progress(pct)


class _Enum:
    """Attribute bag standing in for a Metashape enum."""

    def __init__(self, *names):
        for name in names:
            setattr(self, name, name)


DataSource = _Enum("ModelData", "ElevationData", "OrthomosaicData", "TiePointsData")
Interpolation = _Enum("EnabledInterpolation", "DisabledInterpolation")
ImageFormat = _Enum("ImageFormatTIFF", "ImageFormatPNG", "ImageFormatJPEG")
ModelFormat = _Enum("ModelFormatOBJ")
BlendingMode = _Enum("MosaicBlending", "AverageBlending", "DisabledBlending")


class _App:
    """Metashape.app."""

    gpu_mask = 0
    cpu_enable = True
    version = "fake-2.2.2"


app = _App()


class Vector:
    """A 2 or 3 component vector with the operations step2_export and scale_utils use."""

    def __init__(self, values):
        self.v = [float(x) for x in values]

    x = property(lambda self: self.v[0])
    y = property(lambda self: self.v[1])
    z = property(lambda self: self.v[2] if len(self.v) > 2 else 0.0)

    def __add__(self, other):
        return Vector([a + b for a, b in zip(self.v, other.v)])

    def __sub__(self, other):
        return Vector([a - b for a, b in zip(self.v, other.v)])

    def norm(self):
        return math.sqrt(sum(a * a for a in self.v))


class Matrix:
    """A uniform scale matrix (the transform) or the identity (a region rotation)."""

    def __init__(self, scale=1.0):
        self.scale = scale

    def mulp(self, vector):
        return Vector([a * self.scale for a in vector.v])

    def __mul__(self, vector):
        return Vector([a * self.scale for a in vector.v])


class ImageCompression:
    """Export compression settings."""

    TiffCompressionLZW = "LZW"

    def __init__(self):
        self.tiff_big = False
        self.tiff_tiled = False
        self.tiff_overviews = False
        self.tiff_compression = None


class BBox:
    """A 2D box with min and max vectors."""

    def __init__(self):
        self.min = None
        self.max = None


class _Obj:
    """Plain attribute holder."""

    def __init__(self, **kw):
        self.__dict__.update(kw)


class _Raster:
    """A built DEM or orthomosaic: its own grid, anchored at the footprint's top-left corner.

    Like Metashape's own assets, left, top, width, height and resolution
    describe the grid as built; right and bottom follow from them.
    """

    def __init__(self, footprint, resolution):
        left, bottom, right, top = footprint
        self.resolution = resolution
        self.left, self.top = left, top
        self.width = int(round((right - left) / resolution))
        self.height = int(round((top - bottom) / resolution))
        self.right = self.left + self.width * resolution
        self.bottom = self.top - self.height * resolution


class _Model:
    """The chunk mesh."""

    def __init__(self, spec):
        self.faces = [0] * spec["faces"]
        self.textures = [0] * spec["textures"]
        self._area = spec.get("area", 1.0)

    def area(self):
        return self._area


class Chunk:
    """One timepoint."""

    def __init__(self, spec, doc):
        self.spec, self.doc, self.label = spec, doc, spec["label"]
        scale = spec.get("scale", 1.0)
        self.transform = _Obj(matrix=Matrix(scale))
        self.model = _Model(spec) if spec.get("faces") else None
        self.cameras = [_Obj(photo=_Obj(path=p)) for p in spec.get("cameras", [])]
        self.markers = [_Obj(label=m["label"], position=Vector(m["position"]) if m.get("position") else None)
                        for m in spec.get("markers", [])]
        by_label = {m.label: m for m in self.markers}
        self.scalebars = [_Obj(point0=by_label[b["p0"]], point1=by_label[b["p1"]],
                               reference=_Obj(distance=b["distance"])) for b in spec.get("scalebars", [])]
        self.region = _Obj(center=Vector([0, 0, 0]), size=Vector([1, 1, 1]), rot=Matrix(1.0))
        self.elevation = _Raster(**spec["elevation"]) if spec.get("elevation") else None
        self.orthomosaic = _Raster(**spec["orthomosaic"]) if spec.get("orthomosaic") else None
        # Extra assets a spec can carry beside the default one, in Metashape 2's plural list only,
        # never the chunk's own default attribute: exactly what a build a previous, separate
        # process (or an earlier test run) left running leaves behind, unpromoted, in a saved
        # bundle. Empty ([]) for every spec that carries neither key, which is every other test.
        self._orphan_orthomosaics = [_Raster(**r) for r in spec.get("orphan_orthomosaics", [])]
        self._orphan_elevations = [_Raster(**r) for r in spec.get("orphan_elevations", [])]

    def _footprint(self, region):
        """The footprint a build covers: the region's box when one is given, else the chunk's own."""
        if region is None:
            return self.spec["footprint"]
        return [region.min.x, region.min.y, region.max.x, region.max.y]

    def buildDem(self, source_data, interpolation, resolution=0, replace_asset=False, region=None, progress=None):
        _record("buildDem", self.label)
        _report_progress("buildDem", self.label, progress, 0)
        if self.spec.get("no_dem"):
            self.elevation = None
            self.spec.pop("elevation", None)
            _report_progress("buildDem", self.label, progress, 100)
            return
        res = resolution or self.spec["gsd"] * DEM_FACTOR
        footprint = self._footprint(region)
        self.elevation = _Raster(footprint, res)
        self.spec["elevation"] = {"footprint": footprint, "resolution": res}
        _report_progress("buildDem", self.label, progress, 100)

    def buildOrthomosaic(self, surface_data, blending_mode, fill_holes, ghosting_filter, cull_faces,
                         refine_seamlines, resolution=0, replace_asset=False, region=None, progress=None):
        _record("buildOrthomosaic", self.label)
        _report_progress("buildOrthomosaic", self.label, progress, 0)
        res = resolution or self.spec["gsd"]
        footprint = self._footprint(region)
        self.orthomosaic = _Raster(footprint, res)
        self.spec["orthomosaic"] = {"footprint": footprint, "resolution": res}
        _report_progress("buildOrthomosaic", self.label, progress, 100)

    def _export_grid(self, source_data, region, resolution):
        """(left, top, width, height, pixel size) an export writes: the asset's own grid unless told otherwise."""
        asset = self.elevation if source_data == DataSource.ElevationData else self.orthomosaic
        if asset is None:
            raise RuntimeError(f"{self.label} has no {source_data} to export")
        size = resolution or asset.resolution
        if not resolution and os.environ.get("FAKE_MS_RESAMPLE") == self.label:
            size = asset.resolution * RESAMPLE_FACTOR
        if region is not None:
            left, top = region.min.x, region.max.y
            right, bottom = region.max.x, region.min.y
        else:
            left, top, right, bottom = asset.left, asset.top, asset.right, asset.bottom
        width = max(1, int(round((right - left) / size)))
        height = max(1, int(round((top - bottom) / size)))
        return left, top, width, height, size

    def exportRaster(self, path, source_data, image_format, image_compression, split_in_blocks, save_world,
                     save_alpha, white_background, nodata_value, region=None, resolution=0):
        _record("exportRaster", self.label)
        log = os.environ.get("FAKE_MS_EXPORTS")
        if log:
            with open(log, "a", encoding="utf-8") as handle:
                handle.write(json.dumps({"label": self.label, "source": source_data, "region": region is not None,
                                         "resolution": resolution or None}) + "\n")
        if split_in_blocks or not image_compression.tiff_big:
            raise RuntimeError("the fake only writes one BigTIFF")
        left, top, width, height, size = self._export_grid(source_data, region, resolution)
        if source_data == DataSource.ElevationData:
            write_tiff(path, width, height, samples=1, bits=32, sample_format=3)
        else:
            write_tiff(path, width, height, samples=4 if save_alpha else 3)
            _pictures[path] = {"width": width, "height": height,
                               "valid": tuple(self.spec.get("ortho_valid") or FULL_VALID)}
            if os.environ.get("FAKE_MS_SPLIT_ORTHO") == "1":
                write_tiff(path[:-4] + "-1-1.tif", 10, 10)
        rotation = ROTATION_TERM if os.environ.get("FAKE_MS_ROTATED_WORLD") == self.label else 0
        world_size = size * (1 + WORLD_PIXEL_ERROR) if not resolution and \
            os.environ.get("FAKE_MS_WORLD_PIXEL") == self.label else size
        with open(path[:-4] + ".tfw", "w", encoding="ascii") as handle:
            handle.write("\n".join(repr(float(v)) for v in (world_size, rotation, rotation, -world_size,
                                                            left + world_size / 2, top - world_size / 2)) + "\n")

    def exportModel(self, path, format, binary, texture_format, save_texture, save_uv, save_normals,
                    save_colors, save_cameras, save_markers, progress=None):
        _record("exportModel", self.label)
        _report_progress("exportModel", self.label, progress, 0)
        stem = path[:-4]
        with open(path, "w", encoding="ascii") as handle:
            handle.write("v 0 0 0\n" * 3 + "f 1 2 3\n")
        with open(stem + ".mtl", "w", encoding="ascii") as handle:
            handle.write("newmtl m\n")
        for page in range(len(self.model.textures)):
            write_tiff(f"{stem}{page or ''}.tif", 8, 8, samples=3, tiled=False, bigtiff=False)
        _report_progress("exportModel", self.label, progress, 100)

    def exportReport(self, path, title, description, font_size, page_numbers, include_system_info,
                     user_settings=None):
        _record("exportReport", self.label)
        with open(path, "wb") as handle:
            handle.write(b"%PDF-1.4 fake " + title.encode())

    @property
    def orthomosaics(self):
        """Metashape 2's list of orthomosaic assets: any orphan the spec carried, then the default one."""
        return list(self._orphan_orthomosaics) + ([self.orthomosaic] if self.orthomosaic is not None else [])

    @property
    def elevations(self):
        """Metashape 2's list of DEM assets: any orphan the spec carried, then the default one."""
        return list(self._orphan_elevations) + ([self.elevation] if self.elevation is not None else [])

    def remove(self, items):
        """Remove the orthomosaic and DEM assets passed (the default one or an orphan); anything else is refused."""
        _record("remove", self.label)
        mode = os.environ.get("FAKE_MS_REMOVE", "")
        if mode == "raise":
            raise RuntimeError(f"injected failure removing the assets of {self.label}")
        if mode == "ignore":
            return
        for item in items:
            if item is not None and item is self.orthomosaic:
                self.orthomosaic = None
                self.spec.pop("orthomosaic", None)
            elif item is not None and item is self.elevation:
                self.elevation = None
                self.spec.pop("elevation", None)
            elif item in self._orphan_orthomosaics:
                self._orphan_orthomosaics.remove(item)
            elif item in self._orphan_elevations:
                self._orphan_elevations.remove(item)
            else:
                raise TypeError(f"the fake cannot remove {item!r}")


class Document:
    """A project stored as JSON."""

    def __init__(self):
        self.path = None
        self.read_only = True
        self.chunks = []
        self.data = {}

    def open(self, path, read_only=True, ignore_lock=False):
        if not read_only and not ignore_lock and os.path.exists(_lock_path(path)):
            raise RuntimeError(f"Can't open project: {path} is locked")
        with open(path, encoding="utf-8") as handle:
            self.data = json.load(handle)
        self.path, self.read_only = path, read_only
        if not read_only:
            _take_lock(path)
        self.chunks = [Chunk(spec, self) for spec in self.data["chunks"]]

    def save(self, path=None):
        _record("save", os.path.basename(path or self.path))
        target = path or self.path
        self.data["chunks"] = [c.spec for c in self.chunks]
        with open(target, "w", encoding="utf-8") as handle:
            json.dump(self.data, handle)
        files = os.path.splitext(target)[0] + ".files"
        os.makedirs(files, exist_ok=True)
        with open(os.path.join(files, "project.zip"), "w", encoding="ascii") as handle:
            handle.write("fake bundle\n")
        if path:
            base = os.path.dirname(os.path.abspath(target))
            for spec in self.data["chunks"]:
                spec["cameras"] = [os.path.relpath(os.path.join(os.path.dirname(self.path), p), base)
                                   if not os.path.isabs(p) else p for p in spec.get("cameras", [])]
            with open(target, "w", encoding="utf-8") as handle:
                json.dump(self.data, handle)
            if not self.read_only:
                _drop_lock(self.path)
                _take_lock(target)
            self.path = target


def _samples(width, height, valid):
    """Raw 16-bit RGBA samples in the machine's byte order: VALID_RGBA inside the valid fractions, zero outside."""
    x0, y0, x1, y1 = valid
    left, right = int(round(x0 * width)), int(round(x1 * width))
    top, bottom = int(round(y0 * height)), int(round(y1 * height))
    pixel = array.array("H", VALID_RGBA).tobytes()
    empty = bytes(len(pixel))
    valid_row = empty * left + pixel * (right - left) + empty * (width - right)
    empty_row = empty * width
    return empty_row * top + valid_row * (bottom - top) + empty_row * (height - bottom)


class _Image:
    """Metashape.Image: open an export (its raw samples), build one from bytes, save it."""

    def __init__(self, width, height, channels, data_type, data):
        self.width, self.height, self.channels, self.data_type = width, height, channels, data_type
        self.cn = len(channels)
        self._data = data

    @classmethod
    def open(cls, path):
        if not os.path.exists(path) or path not in _pictures:
            raise RuntimeError(f"cannot open {path}")
        picture = _pictures[path]
        data = _samples(picture["width"], picture["height"], picture["valid"])
        return cls(picture["width"], picture["height"], "RGBA", "U16", data)

    @classmethod
    def fromstring(cls, data, width, height, channels, datatype="U8"):
        size = {"U8": 1, "U16": 2}[datatype]
        if len(data) != width * height * len(channels) * size:
            raise RuntimeError(f"{len(data)} bytes do not make a {width} by {height} {channels} {datatype} image")
        return cls(width, height, channels, datatype, bytes(data))

    def tostring(self):
        return self._data

    def save(self, path):
        """Write a stand-in JPEG: the JPEG mark, then the picture's description as JSON."""
        body = {"width": self.width, "height": self.height, "channels": self.channels,
                "data_type": self.data_type, "first_pixel": list(self._data[:self.cn])}
        with open(path, "wb") as handle:
            handle.write(b"\xff\xd8\xff" + json.dumps(body).encode("ascii"))


Image = _Image
