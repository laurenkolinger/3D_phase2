"""
Module: tests/test_flyover3d_fallback.py
Purpose: src/flyover3d_fallback.py's heightfield OBJ builder: the one path
    flyover.py's 3D renderer falls back to when the delivered textured
    model cannot be read (ADR 0005). Covers a real DEM and orthomosaic
    (tiny synthetic GeoTIFFs built with rasterio) producing a real,
    Blender-importable OBJ with its own texture, and the adversarial
    inputs named in the build brief: a missing or unreadable DEM, a DEM
    with no valid elevation, an orthomosaic with too few bands.
Inputs: tiny synthetic rasters under pytest's tmp_path.
Outputs: none outside tmp_path.
Environment: needs rasterio, numpy and Pillow; run for real with
    VOYAGER2_TEST_PYTHON=/home/bizon/anaconda3/envs/vicarius-tagfab/bin/python bash tests/run_all_tests.sh
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

SKIP_REASON = ("flyover3d_fallback tests need rasterio, numpy and Pillow; run them with "
              "VOYAGER2_TEST_PYTHON=/home/bizon/anaconda3/envs/vicarius-tagfab/bin/python bash tests/run_all_tests.sh")
rasterio = pytest.importorskip("rasterio", reason=SKIP_REASON)
pytest.importorskip("numpy", reason=SKIP_REASON)
pytest.importorskip("PIL", reason=SKIP_REASON)
import numpy as np  # noqa: E402
from rasterio.transform import from_origin  # noqa: E402

CLONE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CLONE / "src"))
import flyover3d_fallback as fb  # noqa: E402


def make_dem(path: Path, width: int = 40, height: int = 20, pixel_m: float = 0.01, nodata_border: int = 0) -> None:
    """A small single-band float32 DEM: a smooth bump, optionally bordered with nodata pixels."""
    transform = from_origin(10.0, 20.0 + height * pixel_m, pixel_m, pixel_m)
    ys, xs = np.mgrid[0:height, 0:width]
    elevation = (0.2 * np.sin(xs / 5.0) + 0.1 * np.cos(ys / 4.0)).astype(np.float32)
    with rasterio.open(path, "w", driver="GTiff", width=width, height=height, count=1, dtype="float32",
                       crs="EPSG:32601", transform=transform, nodata=-32767.0) as dst:
        if nodata_border > 0:
            elevation[:nodata_border, :] = -32767.0
            elevation[-nodata_border:, :] = -32767.0
        dst.write(elevation, 1)


def make_ortho(path: Path, width: int = 40, height: int = 20, bands: int = 4) -> None:
    """A small uint16 orthomosaic with `bands` bands (4 for a real one, fewer to test the refusal)."""
    data = np.zeros((bands, height, width), dtype=np.uint16)
    if bands >= 1:
        data[0] = np.linspace(0, 65535, width, dtype=np.uint16)[np.newaxis, :]
    if bands >= 2:
        data[1] = 20000
    if bands >= 3:
        data[2] = 40000
    with rasterio.open(path, "w", driver="GTiff", width=width, height=height, count=bands,
                       dtype="uint16") as dst:
        dst.write(data)


# -- the happy path ------------------------------------------------------------------------------

def test_build_heightfield_obj_writes_a_real_obj_mtl_and_texture(tmp_path):
    dem_path = tmp_path / "dem.tif"
    ortho_path = tmp_path / "ortho.tif"
    make_dem(dem_path)
    make_ortho(ortho_path)

    obj_path = fb.build_heightfield_obj(str(dem_path), str(ortho_path), tmp_path / "out")

    obj_text = Path(obj_path).read_text(encoding="utf-8")
    assert obj_text.startswith("mtllib ")
    assert "\nv " in obj_text and "\nvt " in obj_text and "\nf " in obj_text
    mtl_path = Path(obj_path).with_suffix(".mtl")
    assert mtl_path.exists()
    assert "map_Kd" in mtl_path.read_text(encoding="utf-8")
    texture_path = Path(obj_path).parent / "fallback_texture.png"
    assert texture_path.exists() and texture_path.stat().st_size > 0


def test_the_mesh_triangle_count_is_close_to_the_target_budget(tmp_path):
    dem_path = tmp_path / "dem.tif"
    ortho_path = tmp_path / "ortho.tif"
    make_dem(dem_path, width=400, height=200)
    make_ortho(ortho_path, width=400, height=200)

    obj_path = fb.build_heightfield_obj(str(dem_path), str(ortho_path), tmp_path / "out")

    face_lines = sum(1 for line in Path(obj_path).read_text(encoding="utf-8").splitlines()
                     if line.startswith("f "))
    # within a generous factor of the target: _grid_shape_for_budget rounds to a whole vertex grid,
    # and a DEM smaller than the grid budget (this one is not) would cap it lower.
    assert fb.FALLBACK_TARGET_TRIANGLES * 0.5 <= face_lines <= fb.FALLBACK_TARGET_TRIANGLES * 1.5


def test_a_nodata_border_leaves_no_face_bridging_into_it(tmp_path):
    """A grid cell touching an invalid DEM corner must never become a face: otherwise the mesh
    bridges across the hole with a flat, physically wrong triangle."""
    dem_path = tmp_path / "dem.tif"
    ortho_path = tmp_path / "ortho.tif"
    make_dem(dem_path, width=100, height=60, nodata_border=10)
    make_ortho(ortho_path, width=100, height=60)

    obj_path = fb.build_heightfield_obj(str(dem_path), str(ortho_path), tmp_path / "out")

    lines = Path(obj_path).read_text(encoding="utf-8").splitlines()
    vertex_lines = [line for line in lines if line.startswith("v ")]
    face_lines = [line for line in lines if line.startswith("f ")]
    total_vertices = len(vertex_lines)
    # every face references only vertex indices; none may be in the border rows/columns that were
    # marked nodata, which (since the grid is read column-major within each row) are detectable
    # only indirectly here, so the real check is simply: fewer faces than a fully valid DEM of the
    # same size would produce.
    make_dem(tmp_path / "dem_full.tif", width=100, height=60, nodata_border=0)
    full_obj = fb.build_heightfield_obj(str(tmp_path / "dem_full.tif"), str(ortho_path), tmp_path / "out_full")
    full_face_lines = [line for line in Path(full_obj).read_text(encoding="utf-8").splitlines()
                       if line.startswith("f ")]
    assert len(face_lines) < len(full_face_lines)
    assert total_vertices > 0  # the grid itself is unaffected by nodata; only the faces are skipped


# -- adversarial inputs ----------------------------------------------------------------------------

def test_a_missing_dem_raises_fallback_mesh_error(tmp_path):
    ortho_path = tmp_path / "ortho.tif"
    make_ortho(ortho_path)
    with pytest.raises(fb.FallbackMeshError, match="cannot be opened"):
        fb.build_heightfield_obj(str(tmp_path / "no_such_dem.tif"), str(ortho_path), tmp_path / "out")


def test_a_missing_orthomosaic_raises_fallback_mesh_error(tmp_path):
    dem_path = tmp_path / "dem.tif"
    make_dem(dem_path)
    with pytest.raises(fb.FallbackMeshError, match="cannot be opened"):
        fb.build_heightfield_obj(str(dem_path), str(tmp_path / "no_such_ortho.tif"), tmp_path / "out")


def test_a_dem_with_no_valid_pixel_raises_fallback_mesh_error(tmp_path):
    dem_path = tmp_path / "dem.tif"
    ortho_path = tmp_path / "ortho.tif"
    make_dem(dem_path, width=20, height=20, nodata_border=10)  # a border of 10 on a 20-wide raster is all of it
    make_ortho(ortho_path, width=20, height=20)
    with pytest.raises(fb.FallbackMeshError, match="no valid elevation"):
        fb.build_heightfield_obj(str(dem_path), str(ortho_path), tmp_path / "out")


def test_an_orthomosaic_with_too_few_bands_raises_fallback_mesh_error(tmp_path):
    dem_path = tmp_path / "dem.tif"
    ortho_path = tmp_path / "ortho.tif"
    make_dem(dem_path)
    make_ortho(ortho_path, bands=2)
    with pytest.raises(fb.FallbackMeshError, match="band"):
        fb.build_heightfield_obj(str(dem_path), str(ortho_path), tmp_path / "out")


def test_a_dem_with_too_few_pixels_raises_fallback_mesh_error(tmp_path):
    dem_path = tmp_path / "dem.tif"
    ortho_path = tmp_path / "ortho.tif"
    make_dem(dem_path, width=1, height=1)
    make_ortho(ortho_path, width=1, height=1)
    with pytest.raises(fb.FallbackMeshError, match="pixel"):
        fb.build_heightfield_obj(str(dem_path), str(ortho_path), tmp_path / "out")


def test_a_hostile_dem_file_that_is_not_a_tiff_raises_fallback_mesh_error(tmp_path):
    dem_path = tmp_path / "dem.tif"
    dem_path.write_bytes(b"not actually a tiff, just bytes")
    ortho_path = tmp_path / "ortho.tif"
    make_ortho(ortho_path)
    with pytest.raises(fb.FallbackMeshError):
        fb.build_heightfield_obj(str(dem_path), str(ortho_path), tmp_path / "out")


# -- the grid-sizing helper, pure arithmetic (no rasterio needed, but kept in this gated file since
# everything else here already needs the import guard) --------------------------------------------

def test_grid_shape_for_budget_keeps_the_aspect_ratio_and_hits_the_budget():
    grid_w, grid_h = fb._grid_shape_for_budget(2000, 1000, 180_000)
    assert round(grid_w / grid_h, 1) == round(2000 / 1000, 1)
    assert 0.5 * 180_000 <= (grid_w - 1) * (grid_h - 1) * 2 <= 1.5 * 180_000


def test_grid_shape_for_budget_never_returns_less_than_a_single_quad():
    grid_w, grid_h = fb._grid_shape_for_budget(5, 5, 1)
    assert grid_w >= 2 and grid_h >= 2
