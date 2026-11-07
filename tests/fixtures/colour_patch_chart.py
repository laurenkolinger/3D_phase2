"""
Module: tests/fixtures/colour_patch_chart.py
Purpose: A known-colour patch chart (3 x 3 sRGB-encoded patches, 8-bit and 16-bit TIFF variants)
    and a flat quad OBJ+MTL textured with it, for tests/test_blender_colour_management.py's own
    round-trip check: every patch's own rendered colour, through the real blender_flyover_render.py
    pipeline, must come back within COLOUR_TOLERANCE_8BIT of what the chart itself says, proving
    the renderer's own colour management (view transform, look, exposure, gamma, each texture's
    own colour space) is a literal passthrough, not Blender 5.2's default AgX tone curve. No bpy:
    this module only writes plain files (TIFF, OBJ, MTL) a Blender subprocess later reads.
Inputs: none (every patch's own colour is this module's own PATCHES).
Outputs: write_chart_tiff and write_chart_quad_obj write files to a caller-given directory;
    nothing is written at import time.
"""
from __future__ import annotations

from pathlib import Path
from typing import List, NamedTuple, Tuple

import numpy as np
import tifffile
from PIL import Image

# -- the chart: a 3 x 3 grid of sRGB 8-bit patches, chosen to span the tone range (black, grey, -
# white; the three primaries; two reef-like tones; one saturated secondary) so a tone-mapping bug
# (AgX's own filmic curve, which compresses highlights and shifts saturated colours toward cyan)
# would visibly fail more than one patch, not hide in a narrow, forgiving range.
GRID_COLS = 3
GRID_ROWS = 3
PATCH_PX = 64  # each patch's own square size in the source chart image, before the quad's own UVs
              # map it onto the render; large enough that even a few pixels of edge antialiasing
              # at a patch's own border leave a solid interior to sample

CHART_WIDTH_PX = GRID_COLS * PATCH_PX
CHART_HEIGHT_PX = GRID_ROWS * PATCH_PX

COLOUR_TOLERANCE_8BIT = 2  # the coordinator's own named tolerance: "within 2 levels out of 255"


class Patch(NamedTuple):
    """One chart patch: its own (row, col) grid position (row 0 at the TOP of the image, matching
    how PIL and Blender's own UV v=1-at-top-of-file convention line up once the quad's own UVs are
    written, see write_chart_quad_obj) and its own known sRGB 8-bit (r, g, b)."""
    row: int
    col: int
    rgb: Tuple[int, int, int]


PATCHES: List[Patch] = [
    Patch(0, 0, (0, 0, 0)),         # black
    Patch(0, 1, (128, 128, 128)),   # mid grey
    Patch(0, 2, (255, 255, 255)),   # white
    Patch(1, 0, (220, 40, 40)),     # red
    Patch(1, 1, (40, 180, 60)),     # green
    Patch(1, 2, (40, 80, 220)),     # blue
    Patch(2, 0, (200, 190, 170)),   # reef-sand-like light tone
    Patch(2, 1, (60, 70, 50)),      # reef-algae-like dark tone
    Patch(2, 2, (230, 140, 40)),    # saturated orange
]
assert len(PATCHES) == GRID_ROWS * GRID_COLS, "PATCHES must cover every grid cell exactly once"
assert len({(p.row, p.col) for p in PATCHES}) == len(PATCHES), "PATCHES must not repeat a cell"


def _chart_array():
    """A CHART_HEIGHT_PX x CHART_WIDTH_PX x 3 uint16 numpy array, each patch's own sRGB 8-bit
    value widened to the full 16-bit range (round(v8 / 255 * 65535)), the same encoding a real
    16-bit sRGB TIFF uses for the same visual colour as its 8-bit counterpart. The 8-bit chart is
    this same array narrowed back down (>> 8), so both variants encode the identical patches."""
    array = np.zeros((CHART_HEIGHT_PX, CHART_WIDTH_PX, 3), dtype=np.uint16)
    for patch in PATCHES:
        y0, y1 = patch.row * PATCH_PX, (patch.row + 1) * PATCH_PX
        x0, x1 = patch.col * PATCH_PX, (patch.col + 1) * PATCH_PX
        rgb16 = tuple(round(channel / 255.0 * 65535.0) for channel in patch.rgb)
        array[y0:y1, x0:x1] = rgb16
    return array


def write_chart_tiff(path, bit_depth: int) -> None:
    """Write the patch chart to `path` as a TIFF, sRGB-encoded, at `bit_depth` (8 or 16): the
    same two depths the coordinator named ("8-bit or 16-bit TIFF, sRGB-encoded") for the
    survey's own real delivered texture pages.

    Raises:
        ValueError: `bit_depth` is not 8 or 16.
    """
    if bit_depth not in (8, 16):
        raise ValueError(f"bit_depth must be 8 or 16, got {bit_depth!r}")
    array16 = _chart_array()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if bit_depth == 8:
        # PIL writes an ordinary 8-bit RGB TIFF natively; matches how every other TIFF this
        # package reads (the real survey's own 8-bit texture pages) is already handled.
        Image.fromarray((array16 >> 8).astype("uint8"), mode="RGB").save(path, format="TIFF")
    else:
        # PIL has no native multi-channel 16-bit TIFF writer (Image.fromarray rejects a 16-bit-
        # per-channel RGB mode outright); tifffile, a standard library for exactly this format,
        # writes the real multi-sample 16-bit-per-channel file a 16-bit survey texture page is.
        tifffile.imwrite(str(path), array16, photometric="rgb")


def write_chart_quad_obj(obj_path, texture_filename: str, long_extent: float, short_extent: float
                         ) -> None:
    """Write a flat, single-quad OBJ (plus its own .mtl beside it) spanning (0, 0) to
    (long_extent, short_extent) at z=0, UV-mapped so the chart image's own row 0 (the TOP of the
    file, see PATCHES's own docstring) lands at the quad's own high-Y edge: the same "image row 0
    is visually on top" convention a real survey's own orthomosaic UV mapping uses, so a sign
    error in either direction would show up as a vertically flipped chart, not just a colour one.
    `texture_filename` is written into the .mtl literally (relative to wherever the .mtl itself
    is read from), matching how Metashape's own OBJ export references its own texture pages.
    """
    obj_path = Path(obj_path)
    obj_path.parent.mkdir(parents=True, exist_ok=True)
    mtl_path = obj_path.with_suffix(".mtl")
    material_name = "chart_material"
    mtl_path.write_text(
        f"newmtl {material_name}\n"
        f"Ka 1.000 1.000 1.000\n"
        f"Kd 1.000 1.000 1.000\n"
        f"Ks 0.000 0.000 0.000\n"
        f"d 1.0\n"
        f"illum 1\n"
        f"map_Kd {texture_filename}\n",
        encoding="utf-8")
    obj_path.write_text(
        f"mtllib {obj_path.name.rsplit('.', 1)[0]}.mtl\n"
        f"v 0.0 0.0 0.0\n"
        f"v {long_extent} 0.0 0.0\n"
        f"v {long_extent} {short_extent} 0.0\n"
        f"v 0.0 {short_extent} 0.0\n"
        f"vt 0.0 0.0\n"
        f"vt 1.0 0.0\n"
        f"vt 1.0 1.0\n"
        f"vt 0.0 1.0\n"
        f"vn 0.0 0.0 1.0\n"
        f"usemtl {material_name}\n"
        f"f 1/1/1 2/2/1 3/3/1 4/4/1\n",
        encoding="utf-8")
