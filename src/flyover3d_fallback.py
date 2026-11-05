"""
Module: src/flyover3d_fallback.py
Purpose: Build a stand-in textured OBJ from a survey's DEM and orthomosaic,
    for the one case flyover.py's 3D renderer falls back to: the delivered
    textured model cannot be read (missing, zero-byte, no faces, or
    unreadable by Blender). The result is an ordinary Wavefront OBJ with
    one material, so src/blender_flyover_render.py renders it exactly the
    way it renders a real Voyager 2 model, through the same --obj argument,
    with no fallback-specific code on the Blender side.
Inputs: a DEM GeoTIFF (single-band elevation, metres, the kind
    step_dem.py writes) and an orthomosaic GeoTIFF (the same 4-band
    uint16 RGBA every Voyager 2 orthomosaic is, ADR 0002; only its first
    three bands are read here, for the texture).
Outputs: <out_dir>/fallback.obj, <out_dir>/fallback.mtl, and
    <out_dir>/fallback_texture.png (an 8-bit RGB copy of the orthomosaic,
    downsampled), returning the .obj path. Every array this module reads
    is decimated through rasterio's own out_shape (_read_dem_decimated,
    _read_texture_decimated), so neither the DEM nor the orthomosaic is
    ever read at native resolution.
"""
from __future__ import annotations

import math
from pathlib import Path


class FallbackMeshError(RuntimeError):
    """The DEM and orthomosaic together cannot build a renderable fallback mesh."""


# The fallback mesh's own target triangle budget: comparable to
# blender_flyover_render.DECIMATE_TARGET_FACES_DEFAULT, so the fallback renders in roughly the
# same time per frame as the real, decimated Voyager 2 model, with no extra Decimate-modifier
# pass needed (this module already builds the grid at its final resolution).
FALLBACK_TARGET_TRIANGLES = 180_000
FALLBACK_TEXTURE_LONG_PX = 4096  # plenty of detail for a camera that is never closer than a few
                                 # tenths of a metre above the reef (flyover3d_path's own height floor)
DEM_NODATA_FALLBACK = -32767.0  # step_dem.py's own export default when a tile has no elevation


def _numpy():
    """The numpy module, imported on first use (see the module docstring)."""
    import numpy as np
    return np


def _rasterio():
    """(rasterio, rasterio.enums.Resampling), imported on first use (see the module docstring)."""
    import rasterio
    from rasterio.enums import Resampling
    return rasterio, Resampling


def _pil():
    """PIL.Image, imported on first use (see the module docstring)."""
    from PIL import Image
    return Image


def _read_dem_decimated(dem_path: str, out_w: int, out_h: int) -> tuple:
    """(elevation float32 array, valid bool mask) of `dem_path`, resampled to exactly out_w by out_h.

    Raises:
        FallbackMeshError: when the file cannot be opened, or is not a
            single-band raster.
    """
    rasterio, resampling = _rasterio()
    np = _numpy()
    try:
        dataset = rasterio.open(dem_path)
    except Exception as exc:
        raise FallbackMeshError(f"the DEM {dem_path} cannot be opened: {exc}") from exc
    try:
        if dataset.count < 1:
            raise FallbackMeshError(f"the DEM {dem_path} has no band to read")
        if dataset.width < 2 or dataset.height < 2:
            raise FallbackMeshError(f"the DEM {dem_path} is {dataset.width} by {dataset.height} pixels; "
                                   f"a grid needs at least 2 by 2")
        arr = dataset.read(1, out_shape=(out_h, out_w), resampling=resampling.average).astype(np.float32)
        nodata = dataset.nodata if dataset.nodata is not None else DEM_NODATA_FALLBACK
    finally:
        dataset.close()
    valid = np.isfinite(arr) & (arr > nodata + 1.0)
    return arr, valid


def _read_texture_decimated(ortho_path: str, long_px: int):
    """(rgb uint8 array) of `ortho_path`'s first three bands, resampled so its longer side is
    `long_px`. Reuses flyover.py's own uint16-to-uint8 rule so the fallback's colours match what
    the real-model path would have shown from the same orthomosaic.

    Raises:
        FallbackMeshError: when the orthomosaic cannot be opened or read.
    """
    import flyover  # the sibling module this one is never imported by, to avoid a import cycle
    rasterio, resampling = _rasterio()
    try:
        dataset = rasterio.open(ortho_path)
    except Exception as exc:
        raise FallbackMeshError(f"the orthomosaic {ortho_path} cannot be opened: {exc}") from exc
    try:
        bands = min(3, dataset.count)
        if bands < 3:
            raise FallbackMeshError(f"the orthomosaic {ortho_path} has {dataset.count} band(s); a texture "
                                   f"needs at least 3 (red, green, blue)")
        long_side = max(dataset.width, dataset.height)
        scale = min(1.0, long_px / long_side)
        out_w, out_h = max(1, round(dataset.width * scale)), max(1, round(dataset.height * scale))
        arr = dataset.read([1, 2, 3], out_shape=(3, out_h, out_w), resampling=resampling.average)
    finally:
        dataset.close()
    np = _numpy()
    rgb16 = np.transpose(arr, (1, 2, 0))
    return flyover.to_display_uint8(rgb16)


def _grid_shape_for_budget(width_px: int, height_px: int, target_triangles: int) -> tuple:
    """(grid_w, grid_h) vertex counts whose (grid_w - 1) * (grid_h - 1) * 2 triangles is close to
    `target_triangles`, at the same aspect ratio as a width_px by height_px source."""
    aspect = width_px / height_px
    grid_h = max(2, round(math.sqrt(target_triangles / (2.0 * aspect))))
    grid_w = max(2, round(grid_h * aspect))
    return grid_w, grid_h


def build_heightfield_obj(dem_path: str, ortho_path: str, out_dir, name: str = "fallback") -> str:
    """Write `out_dir`/`name`.obj (plus its .mtl and _texture.png) from `dem_path` and `ortho_path`.

    The mesh is a regular grid at FALLBACK_TARGET_TRIANGLES, one vertex per
    DEM sample: x and y from the DEM's own world transform (metres, the
    same frame a real Voyager 2 OBJ export uses), z the DEM elevation. A
    grid cell with any invalid (nodata or non-finite) corner is left out of
    the face list, so the mesh never bridges across a hole in the DEM with
    a flat, wrong triangle; its own UV follows the same grid position, so
    the downsampled orthomosaic lines up with the DEM it was draped on.

    Returns:
        The written .obj path.

    Raises:
        FallbackMeshError: see _read_dem_decimated and
            _read_texture_decimated, or when the DEM has no valid pixel at
            all.
    """
    np = _numpy()
    grid_w, grid_h = _grid_shape_for_budget(FALLBACK_TEXTURE_LONG_PX, FALLBACK_TEXTURE_LONG_PX,
                                            FALLBACK_TARGET_TRIANGLES)
    rasterio, _resampling = _rasterio()
    try:
        with rasterio.open(dem_path) as dataset:
            transform = dataset.transform
            src_w, src_h = dataset.width, dataset.height
    except Exception as exc:
        raise FallbackMeshError(f"the DEM {dem_path} cannot be opened: {exc}") from exc
    grid_w, grid_h = _grid_shape_for_budget(src_w, src_h, FALLBACK_TARGET_TRIANGLES)
    elevation, valid = _read_dem_decimated(dem_path, grid_w, grid_h)
    if not valid.any():
        raise FallbackMeshError(f"the DEM {dem_path} holds no valid elevation to build a fallback mesh from")
    texture = _read_texture_decimated(ortho_path, FALLBACK_TEXTURE_LONG_PX)

    # world x, y for grid column/row, scaled from the DEM's own pixel size (true metres); the
    # decimated grid's own column/row maps onto the DEM's full pixel span proportionally.
    col_to_src_x = src_w / grid_w
    row_to_src_y = src_h / grid_h
    xs = np.array([transform.c + (col + 0.5) * col_to_src_x * transform.a for col in range(grid_w)])
    ys = np.array([transform.f + (row + 0.5) * row_to_src_y * transform.e for row in range(grid_h)])

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    texture_path = out_dir / f"{name}_texture.png"
    _pil().fromarray(texture, mode="RGB").save(texture_path)

    obj_path = out_dir / f"{name}.obj"
    mtl_path = out_dir / f"{name}.mtl"
    mtl_path.write_text(f"newmtl {name}\nKa 1.0 1.0 1.0\nKd 1.0 1.0 1.0\nKs 0.0 0.0 0.0\n"
                        f"d 1.0\nillum 0\nmap_Kd {texture_path.name}\n", encoding="utf-8")

    lines = [f"mtllib {mtl_path.name}", f"usemtl {name}"]
    for row in range(grid_h):
        z_row = elevation[row]
        for col in range(grid_w):
            lines.append(f"v {xs[col]:.4f} {ys[row]:.4f} {float(z_row[col]):.4f}")
    for row in range(grid_h):
        for col in range(grid_w):
            lines.append(f"vt {col / (grid_w - 1):.6f} {1.0 - row / (grid_h - 1):.6f}")

    def index(row: int, col: int) -> int:
        """The 1-based OBJ vertex index for grid position (row, col)."""
        return row * grid_w + col + 1  # OBJ indices are 1-based

    for row in range(grid_h - 1):
        for col in range(grid_w - 1):
            corners = ((row, col), (row, col + 1), (row + 1, col + 1), (row + 1, col))
            if not all(valid[r, c] for r, c in corners):
                continue
            i00, i10, i11, i01 = (index(r, c) for r, c in corners)
            lines.append(f"f {i00}/{i00} {i10}/{i10} {i11}/{i11}")
            lines.append(f"f {i00}/{i00} {i11}/{i11} {i01}/{i01}")

    obj_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return str(obj_path)
