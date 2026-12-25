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
      FAKE_MS_PROGRESS=<path>         append one "<call>:<label>:<pct>" line per progress() call a
                                      buildDem, buildOrthomosaic or exportModel callback receives
      FAKE_MS_MTLLIB=1                every exported OBJ names its material file on a first mtllib
                                      line, as Metashape's own export does (off by default: the
                                      space and content tests size the one-triangle OBJ without it)
      FAKE_MS_SKETCHFAB_SHIFT=<label> that chunk's exportModel brightens a transferred texture by
                                      20 percent of full scale, simulating a drifted bake the
                                      colour check must catch

    Sketchfab copy support (src/sketchfab_copy.py): a Chunk made by Document.addChunk() starts
    with no model; Chunk.importModel reads a real OBJ's own "f " line count and the texture pages
    named by the MTL beside it (no OBJ or MTL parser beyond that); Model.copy() registers the
    copy in the chunk's models list and, matching real Metashape 2.2.2 (verified by
    introspection), makes it the chunk's current model. decimateModel, buildUV and buildTexture
    are Chunk methods that act on chunk.model, exactly as the real API does; exportModel takes an
    optional model= key so a specific model can be exported regardless of chunk.model.
    register_test_image(path, width, height, fill, channels, full_scale) lets a test seed the
    pixel content a delivered texture page holds, read back later by Image.open(path); buildTexture
    and exportModel read and write that same registry, so a "transfer_texture" bake in the fake
    carries the registered colour through, the same thing the real bake does with the survey's
    actual, corrected pixels.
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
# path: {"width", "height", "channels", "full_scale", "fill"}, a test-seeded or sketchfab-exported
# texture page; checked by Image.open before _pictures (see register_test_image).
_registered_images = {}
# The kwargs of the most recent Chunk.publishData call, for a test to inspect without needing a
# live Sketchfab account; None until the first call.
LAST_PUBLISH_CALL = None
# A delivered OBJ's "f " line count and the texture pages its own MTL names: Chunk.importModel
# reads these the same way a real OBJ importer would, with no fuller OBJ or MTL parser.
SKETCHFAB_PREVIEW_SIDE_PX = 64   # a small, real texture the fake writes for an exported model
SKETCHFAB_TEXTURE_SHIFT_FRACTION = 0.2  # FAKE_MS_SKETCHFAB_SHIFT's brightening, a fraction of full scale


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


DataSource = _Enum("ModelData", "ElevationData", "OrthomosaicData", "TiePointsData", "ImagesData")
Interpolation = _Enum("EnabledInterpolation", "DisabledInterpolation")
ImageFormat = _Enum("ImageFormatTIFF", "ImageFormatPNG", "ImageFormatJPEG")
ModelFormat = _Enum("ModelFormatOBJ")
BlendingMode = _Enum("MosaicBlending", "AverageBlending", "DisabledBlending")
MappingMode = _Enum("GenericMapping", "OrthophotoMapping", "AdaptiveOrthophotoMapping", "SphericalMapping",
                    "CameraMapping")
ServiceType = _Enum("ServiceSketchfab")
TEXTURE_FORMAT_EXTENSIONS = {"ImageFormatJPEG": "jpg", "ImageFormatPNG": "png", "ImageFormatTIFF": "tif"}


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
    """A square matrix: a uniform-scale 3x3 (Matrix(scale), the transform and region-rotation
    placeholder this fake has always built) or a general list-of-rows matrix (the sketchfab
    render check's own camera transforms: Matrix([[...], [...], [...]]), Matrix.Translation,
    Matrix.Rotation, and Matrix * Matrix). mulp and __mul__ against a Vector keep the original
    uniform-scale behaviour for any caller still using that shape.
    """

    def __init__(self, rows):
        if isinstance(rows, (int, float)):
            value = float(rows)
            rows = [[value, 0.0, 0.0], [0.0, value, 0.0], [0.0, 0.0, value]]
        self.rows = [[float(x) for x in row] for row in rows]
        self.scale = self.rows[0][0]

    def mulp(self, vector):
        """vector, a point, transformed by this matrix: a 4 by 4 matrix's own last column is its
        translation (an implicit w=1), a 3 by 3 one applies no translation. A uniform-scale 3 by
        3 matrix (Matrix(scale)) reduces to the original "a * scale" shortcut automatically,
        since every off-diagonal entry is 0."""
        size = len(self.rows)
        values = list(vector.v[:3]) + ([1.0] if size == 4 else [])
        return Vector([sum(self.rows[i][k] * values[k] for k in range(size)) for i in range(3)])

    def rotation(self):
        """This matrix's own upper-left 3 by 3 block: its rotation and scale, never its own
        translation column, mirroring the real Metashape.Matrix.rotation()."""
        return Matrix([row[:3] for row in self.rows[:3]])

    def row(self, index):
        """This matrix's own row `index`, as a plain list, mirroring Metashape.Matrix.row()."""
        return self.rows[index]

    def __mul__(self, other):
        if isinstance(other, Matrix):
            size = len(self.rows)
            product = [[sum(self.rows[i][k] * other.rows[k][j] for k in range(size)) for j in range(size)]
                      for i in range(size)]
            return Matrix(product)
        return Vector([a * self.scale for a in other.v])

    @staticmethod
    def Translation(vector):
        """A 4x4 translation matrix moving the origin to `vector` (a 3-component Vector)."""
        values = list(vector.v[:3]) + [0.0] * max(0, 3 - len(vector.v))
        rows = [[1.0 if r == c else 0.0 for c in range(4)] for r in range(4)]
        for row in range(3):
            rows[row][3] = values[row]
        return Matrix(rows)

    @staticmethod
    def Rotation(matrix):
        """A 3x3 rotation matrix embedded into 4x4 (zero translation column, identity bottom row)."""
        rows = [row[:3] + [0.0] for row in matrix.rows[:3]]
        rows.append([0.0, 0.0, 0.0, 1.0])
        return Matrix(rows)


class Calibration:
    """A camera's intrinsics; this fake's own renderImage reads only width and height."""

    def __init__(self):
        self.f = 0.0
        self.cx = 0.0
        self.cy = 0.0
        self.width = 0
        self.height = 0


class _Vertex:
    """Metashape.Model.Vertex, pared down to the one attribute sketchfab_copy._model_bounds reads."""

    def __init__(self, coord):
        self.coord = coord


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


def _count_obj_faces(path: str) -> int:
    """How many "f " (face) lines a real OBJ file holds; no fuller OBJ parser is needed here."""
    count = 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip().startswith("f "):
                count += 1
    return count


def _obj_vertex_coords(path: str) -> list:
    """Every "v x y z" line of a real OBJ file, as (x, y, z) float tuples; [] if none.

    The same minimal line-prefix parsing _count_obj_faces already uses; no fuller OBJ parser is
    needed here, since this fake only needs a model's own bounding box, never its real geometry.
    """
    coords = []
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped.startswith("v "):
                continue
            parts = stripped.split()
            if len(parts) < 4:
                continue
            coords.append((float(parts[1]), float(parts[2]), float(parts[3])))
    return coords


def _mtl_texture_paths(mtl_path: str) -> list:
    """The texture pages a real MTL file names (map_Kd lines), in order, each once; [] if unreadable."""
    try:
        with open(mtl_path, encoding="utf-8") as handle:
            lines = handle.readlines()
    except OSError:
        return []
    folder = os.path.dirname(os.path.abspath(mtl_path))
    paths = []
    for line in lines:
        stripped = line.strip()
        if not stripped.lower().startswith("map_kd"):
            continue
        parts = stripped.split(None, 1)
        if len(parts) < 2:
            continue
        full = os.path.normpath(os.path.join(folder, parts[1].strip()))
        if full not in paths:
            paths.append(full)
    return paths


def _solid_raw(width: int, height: int, fill: tuple, channels: int, full_scale: int) -> bytes:
    """width by height samples, every pixel equal to `fill` (truncated or padded to `channels`)."""
    typecode = "H" if full_scale > 255 else "B"
    values = list(fill[:channels]) + [0] * max(0, channels - len(fill))
    pixel = array.array(typecode, values).tobytes()
    return pixel * (width * height)


def register_test_image(path: str, width: int, height: int, fill: tuple, channels: int = 3,
                        full_scale: int = 255) -> None:
    """Seed the pixel content Image.open(path) returns, and write a placeholder file there.

    Used directly by tests to give a delivered texture page a known colour, and internally by
    exportModel's sketchfab path to record what a bake produced; the placeholder file's own
    bytes are never read back (the fake never decodes a real image file), only its existence,
    for a caller such as texture_pages_from_mtl that checks a named page is really there.
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    _registered_images[path] = {"width": width, "height": height, "channels": channels,
                                "full_scale": full_scale, "fill": tuple(fill[:channels])}
    with open(path, "wb") as handle:
        handle.write(b"fake-registered-image")


class _Model:
    """The chunk mesh, extended with the identity and texture-source bookkeeping the Sketchfab
    copy pipeline needs.

    A model keeps a reference to its own chunk so that copy() can both register the new model in
    that chunk's models list and make it the chunk's current model: the same side effect the real
    Metashape 2.2.2 Model.copy() has, verified by introspection against the real Python API
    (scratch/p23/metashape_api_report2.txt) before this fake was extended to match it.
    """

    def __init__(self, spec, label: str = "model", chunk=None):
        self.faces = [0] * spec["faces"]
        self.textures = [0] * spec.get("textures", 1)
        self._area = spec.get("area", 1.0)
        self.label = label
        self._chunk = chunk
        self.key = chunk._next_model_key if chunk is not None else 0
        if chunk is not None:
            chunk._next_model_key += 1
        self._texture_paths = []     # A's own delivered pages, set by Chunk.importModel
        self._texture_source = None  # ("transfer", model) or ("photos", None), set by buildTexture
        self.vertices = []           # [_Vertex, ...], populated by Chunk.importModel from the real OBJ
        # Identity: this model's own vertices already sit in the world frame renderImage expects.
        # Real Metashape instead recentres a model's own storage on import (vertex 0 at the local
        # origin) and carries the correction here (review, the colour check refusing every BPT_T1
        # survey: confirmed by introspection, model.transform.mulp(vertices[0].coord) reproduces
        # that survey's own raw OBJ coordinate of its first vertex exactly). A test that sets this
        # to a real translation is how the fake reproduces that gap without a real Metashape.
        self.transform = Matrix([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0],
                                 [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])

    def area(self):
        return self._area

    def copy(self):
        """A new Model with this one's face and texture counts; registers itself on the chunk."""
        clone = _Model({"faces": len(self.faces), "textures": len(self.textures), "area": self._area},
                       label="Copy of " + self.label, chunk=self._chunk)
        clone._texture_paths = list(self._texture_paths)
        clone.vertices = list(self.vertices)
        if self._chunk is not None:
            self._chunk.models.append(clone)
            self._chunk.model = clone
        return clone

    def renderImage(self, transform, calibration, cull_faces=True, add_alpha=True, raster_transform=None,
                    matcap_image=None, smooth_normals=True, color=None):
        """A render standing in for the real Metashape.Model.renderImage: a square image whose
        centre (a fixed margin in from every edge) is filled with this model's own texture
        colour, the border transparent background (every band but the colour ones 0), the
        padding every real render of a model narrower than its own frame leaves. The camera's
        own transform is accepted (sketchfab_copy builds and passes a real one) but does not
        vary the pixels: this fake renders the same model's same colour from every view, since
        the tests built around it compare colour, never geometry.

        The colour itself: a model whose texture came from buildTexture (B, in the sketchfab
        pipeline) reads the same (fill, channels, full_scale) exportModel's own sketchfab path
        writes, by way of the owning chunk's _sketchfab_texture_fill, so a drifted bake
        (FAKE_MS_SKETCHFAB_SHIFT) changes a render exactly the way it changes an exported
        texture page; a model imported directly (A) has no _texture_source of its own (that flag
        is buildTexture's, never importModel's) and instead reads its own first delivered page
        (_texture_paths[0], as register_test_image registered it) unshifted, since A is never
        the shifted side.

        The band count: a rebaked model (B) carries one band ahead of the render's own
        add_alpha one, matching the real Metashape 2.2.2's own behaviour for a freshly built
        texture (verified against a real survey, review docs/adr/0008, where B came back
        5-band against A's 4); sketchfab_copy.paired_render_histograms must read each side's
        own last band as its own alpha, never assume both sides carry the same band count, and
        this fake's own asymmetry is what a test against it proves that with.
        """
        _record("renderImage", self.label)
        width, height = int(calibration.width), int(calibration.height)
        rebaked = self._texture_source is not None and self._chunk is not None
        if rebaked:
            fill, channels, full_scale = self._chunk._sketchfab_texture_fill(self)
        elif self._texture_paths:
            base = _registered_images.get(self._texture_paths[0])
            if base is None:
                raise RuntimeError(f"cannot render {self.label}: {self._texture_paths[0]} was never "
                                   f"registered (see register_test_image)")
            fill, channels, full_scale = base["fill"], base["channels"], base["full_scale"]
        else:
            fill, channels, full_scale = (10, 10, 10), 3, 255
        typecode = "H" if full_scale > 255 else "B"
        model_values = list(fill[:3])
        if add_alpha:
            model_values += [full_scale, full_scale] if rebaked else [full_scale]
        background_values = [0] * len(model_values)
        margin = max(1, min(width, height) // 8)
        model_pixel = array.array(typecode, model_values).tobytes()
        background_pixel = array.array(typecode, background_values).tobytes()
        background_row = background_pixel * width
        model_row = background_pixel * margin + model_pixel * (width - 2 * margin) + background_pixel * margin
        raw = (background_row * margin + model_row * max(0, height - 2 * margin) + background_row * margin)
        if not add_alpha:
            channel_layout = "RGB"
        elif rebaked:
            channel_layout = "RGBXA"  # the texture's own native alpha (X), then the render's own (A)
        else:
            channel_layout = "RGBA"
        return _Image.fromstring(raw, width, height, channel_layout, "U16" if full_scale > 255 else "U8")


class _MetaData:
    """Metashape.MetaData over a chunk's spec: keys(), item read and write; not a dict (no .get).

    A key never written reads None. A write stores text, as Metashape does, under
    the spec's "meta" mapping, so a saved document keeps it; a chunk never
    written to carries no "meta" in its spec.
    """

    def __init__(self, spec: dict):
        self._spec = spec

    def keys(self):
        return list((self._spec.get("meta") or {}).keys())

    def __getitem__(self, key):
        return (self._spec.get("meta") or {}).get(key)

    def __setitem__(self, key, value):
        self._spec.setdefault("meta", {})[key] = str(value)


class _Photo:
    """A camera's photo: its path, and copy(), the only way a changed path is saved (as in Metashape)."""

    def __init__(self, path: str):
        self.path = path

    def copy(self):
        return _Photo(self.path)


class Chunk:
    """One timepoint."""

    def __init__(self, spec, doc):
        self.spec, self.doc, self.label = spec, doc, spec.get("label", "Chunk")
        scale = spec.get("scale", 1.0)
        self.transform = _Obj(matrix=Matrix(scale))
        self.models = []
        self._next_model_key = 0
        self.model = None
        if spec.get("faces"):
            self.model = _Model(spec, label=self.label, chunk=self)
            self.models.append(self.model)
        self.cameras = [_Obj(photo=_Photo(p)) for p in spec.get("cameras", [])]
        self.meta = _MetaData(spec)
        self.markers = [_Obj(label=m["label"], position=Vector(m["position"]) if m.get("position") else None)
                        for m in spec.get("markers", [])]
        by_label = {m.label: m for m in self.markers}
        self.scalebars = [_Obj(point0=by_label[b["p0"]], point1=by_label[b["p1"]],
                               reference=_Obj(distance=b["distance"])) for b in spec.get("scalebars", [])]
        self.region = _Obj(center=Vector([0, 0, 0]), size=Vector([1, 1, 1]), rot=Matrix(1.0))
        self.elevation = _Raster(**spec["elevation"]) if spec.get("elevation") else None
        self.orthomosaic = _Raster(**spec["orthomosaic"]) if spec.get("orthomosaic") else None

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

    def _model_by_key(self, key):
        """The chunk's own model of integer key `key`.

        Raises:
            RuntimeError: when no model of this chunk carries that key.
        """
        for model in self.models:
            if model.key == key:
                return model
        raise RuntimeError(f"{self.label} has no model with key {key}")

    def importModel(self, path, format=None, crs=None, shift=None, decode_udim=True, replace_asset=False,
                    frame_paths=None, progress=None):
        """Read a real OBJ's face count, vertex coordinates and the texture pages its own MTL
        names (see module docstring)."""
        _record("importModel", self.label)
        face_count = max(1, _count_obj_faces(path))
        mtl_path = os.path.splitext(path)[0] + ".mtl"
        texture_paths = _mtl_texture_paths(mtl_path)
        label = os.path.splitext(os.path.basename(path))[0]
        model = _Model({"faces": face_count, "textures": max(1, len(texture_paths))}, label=label, chunk=self)
        model._texture_paths = texture_paths
        model.vertices = [_Vertex(Vector(list(coord))) for coord in _obj_vertex_coords(path)]
        self.models.append(model)
        if replace_asset or self.model is None:
            self.model = model
        return True

    def decimateModel(self, face_count=200000, model=None, apply_to_selection=False, replace_asset=False,
                      frames=None, progress=None):
        """Shrink a model's face list to min(its own count, face_count); a no-op above that count."""
        _record("decimateModel", self.label)
        target = self._model_by_key(model) if model is not None else self.model
        new_count = min(len(target.faces), face_count)
        if replace_asset:
            target.faces = [0] * new_count
        else:
            clone = _Model({"faces": new_count, "textures": len(target.textures)}, label="Decimated", chunk=self)
            clone._texture_paths = list(target._texture_paths)
            self.models.append(clone)

    def buildUV(self, mapping_mode=None, page_count=1, texture_size=8192, pixel_size=0, camera=None,
               progress=None):
        """Record the UV request on chunk.model; the fake needs no real unwrap to serve exportModel."""
        _record("buildUV", self.label)
        if self.model is None:
            raise RuntimeError(f"{self.label} has no model to build UV for")
        self.model._uv_page_count, self.model._uv_texture_size = page_count, texture_size

    def buildTexture(self, blending_mode=None, texture_size=8192, fill_holes=True, ghosting_filter=True,
                     cameras=None, texture_type=None, source_data=None, source_asset=None,
                     transfer_texture=True, workitem_size_cameras=20, max_workgroup_size=100,
                     anti_aliasing=1, progress=None):
        """Record where chunk.model's texture comes from, read by exportModel to build real pixels."""
        _record("buildTexture", self.label)
        if self.model is None:
            raise RuntimeError(f"{self.label} has no model to texture")
        if source_data == DataSource.ModelData and transfer_texture and source_asset is not None:
            self.model._texture_source = ("transfer", self._model_by_key(source_asset))
        else:
            self.model._texture_source = ("photos", None)

    def publishData(self, service=None, source_data=None, title="", description="", tags="", token="",
                    is_private=False, is_draft=False, **_ignored):
        """Record the call for a test to inspect (module-level LAST_PUBLISH_CALL); no live upload."""
        _record("publishData", self.label)
        global LAST_PUBLISH_CALL
        LAST_PUBLISH_CALL = {"service": service, "source_data": source_data, "title": title,
                             "description": description, "tags": tags, "token": token,
                             "is_private": is_private, "is_draft": is_draft,
                             "model_key": self.model.key if self.model else None}

    def _sketchfab_texture_fill(self, target):
        """(fill, channels, full_scale) exportModel writes for `target`'s texture page.

        A "transfer" source copies the registered colour of the source model's own first
        delivered page (optionally brightened by FAKE_MS_SKETCHFAB_SHIFT, simulating a drifted
        bake); any other source (including "photos", the path the real Sketchfab copy must
        never take) writes a fixed, obviously different fill, so a test that mistakenly built
        from photos is caught by the same colour check that would catch it against real data.
        """
        kind, source = target._texture_source
        if kind == "transfer" and source is not None and source._texture_paths:
            base = _registered_images.get(source._texture_paths[0])
            if base is None:
                raise RuntimeError(f"cannot transfer texture: {source._texture_paths[0]} was never "
                                   f"registered (see register_test_image)")
            fill, channels, full_scale = base["fill"], base["channels"], base["full_scale"]
            shift_label = os.environ.get("FAKE_MS_SKETCHFAB_SHIFT")
            if shift_label == self.label:
                bump = int(round(full_scale * SKETCHFAB_TEXTURE_SHIFT_FRACTION))
                fill = tuple(min(full_scale, v + bump) for v in fill)
            return fill, channels, full_scale
        return (10, 10, 10), 3, 255

    def exportModel(self, path, format=None, binary=True, texture_format=None, save_texture=True,
                    save_uv=True, save_normals=True, save_colors=True, save_cameras=True,
                    save_markers=True, model=None, progress=None):
        _record("exportModel", self.label)
        _report_progress("exportModel", self.label, progress, 0)
        target = self._model_by_key(model) if model is not None else self.model
        stem = path[:-4]
        with open(path, "w", encoding="ascii") as handle:
            if os.environ.get("FAKE_MS_MTLLIB") == "1":
                handle.write(f"mtllib {os.path.basename(stem)}.mtl\n")
            if target._texture_source is not None:
                # The sketchfab path only: a face count's worth of distinct, poorly-compressible
                # lines, so a zip-size retry test can calibrate a real threshold between two face
                # counts instead of guessing a compression ratio. Every other caller (unaffected:
                # target._texture_source is None there) keeps the fixed one-triangle OBJ below,
                # which existing space and content tests size against.
                for index in range(max(1, len(target.faces))):
                    handle.write(f"f {index} {(index * 2654435761) % 999999}\n")
            else:
                handle.write("v 0 0 0\n" * 3 + "f 1 2 3\n")
        extension = TEXTURE_FORMAT_EXTENSIONS.get(texture_format, "tif")
        names = [f"{os.path.basename(stem)}{page or ''}.{extension}" for page in range(len(target.textures))]
        with open(stem + ".mtl", "w", encoding="ascii") as handle:
            handle.write("newmtl m\n")
            for name in names:
                handle.write(f"map_Kd {name}\n")
        for name in names:
            texture_path = os.path.join(os.path.dirname(os.path.abspath(path)), name)
            if target._texture_source is not None:
                fill, channels, full_scale = self._sketchfab_texture_fill(target)
                size = min(SKETCHFAB_PREVIEW_SIDE_PX, getattr(target, "_uv_texture_size", None) or
                          SKETCHFAB_PREVIEW_SIDE_PX)
                register_test_image(texture_path, size, size, fill, channels, full_scale)
            else:
                write_tiff(texture_path, 8, 8, samples=3, tiled=False, bigtiff=False)
        _report_progress("exportModel", self.label, progress, 100)

    def exportReport(self, path, title, description, font_size, page_numbers, include_system_info,
                     user_settings=None):
        _record("exportReport", self.label)
        with open(path, "wb") as handle:
            handle.write(b"%PDF-1.4 fake " + title.encode())

    @property
    def orthomosaics(self):
        """Metashape 2's list of orthomosaic assets (the fake holds at most the default one)."""
        return [self.orthomosaic] if self.orthomosaic is not None else []

    @property
    def elevations(self):
        """Metashape 2's list of DEM assets (the fake holds at most the default one)."""
        return [self.elevation] if self.elevation is not None else []

    def remove(self, items):
        """Remove the orthomosaic and DEM assets passed; anything else passed is refused like an unknown item."""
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
            else:
                raise TypeError(f"the fake cannot remove {item!r}")


class Document:
    """A project stored as JSON."""

    def __init__(self):
        self.path = None
        self.read_only = True
        self.chunks = []
        self.data = {}

    def addChunk(self):
        """A new, empty chunk (no model until importModel), appended to this document."""
        chunk = Chunk({"label": f"Chunk {len(self.chunks) + 1}"}, self)
        self.chunks.append(chunk)
        return chunk

    def remove(self, items):
        """Remove chunks (or anything else already in self.chunks) from this document."""
        for item in items:
            if item in self.chunks:
                self.chunks.remove(item)

    def open(self, path, read_only=True, ignore_lock=False):
        if not read_only and not ignore_lock and os.path.exists(_lock_path(path)):
            raise RuntimeError(f"Can't open project: {path} is locked")
        with open(path, encoding="utf-8") as handle:
            self.data = json.load(handle)
        self.path, self.read_only = path, read_only
        if not read_only:
            _take_lock(path)
        self.chunks = [Chunk(spec, self) for spec in self.data["chunks"]]

    def append(self, document, chunks=None):
        """Append copies of another document's chunks (all, or those given) to this one."""
        for chunk in (chunks if chunks is not None else document.chunks):
            spec = json.loads(json.dumps(chunk.spec))
            self.chunks.append(Chunk(spec, self))

    def save(self, path=None, chunks=None):
        """Save the document (or, with `chunks`, only those chunks) to its path or to `path`."""
        _record("save", os.path.basename(path or self.path))
        target = path or self.path
        self.data["chunks"] = [c.spec for c in (chunks if chunks is not None else self.chunks)]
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
        registered = _registered_images.get(path)
        if registered is not None:
            raw = _solid_raw(registered["width"], registered["height"], registered["fill"],
                             registered["channels"], registered["full_scale"])
            channels = "RGBA" if registered["channels"] == 4 else "RGB"
            data_type = "U8" if registered["full_scale"] == 255 else "U16"
            return cls(registered["width"], registered["height"], channels, data_type, raw)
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
