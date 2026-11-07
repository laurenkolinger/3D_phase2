"""
Module: src/blender_flyover_render.py
Purpose: Blender-side driver for the 3D flyover: import one survey's
    delivered textured OBJ, decimate it to a triangle count that renders
    fast, swap every material to an unlit emission of its own captured
    texture (Task W4's "shown as captured, no added lighting"), measure its
    real solid band, two height planes and its own real terrain profile by
    raycasting the real mesh (see compute_band_and_planes and
    extract_terrain_profile), add a backdrop plane beneath it so a real hole
    inside the band reads as reef rather than background, then step the
    camera from flyover3d_path.camera_pose_at (round 11's own universal
    width-fit rule; see that module's own docstring) across every frame and
    write each one as a PNG into --frames-dir. This file is run only as a
    subprocess argument to /snap/bin/blender, launched by src/flyover.py's
    own _run_blender_render (itself step2_export.py's step_flyover, one
    layer further out); Metashape's own Python never imports it, so it is
    free to use bpy, which only exists inside Blender's interpreter.
Inputs (after Blender's own "--", so Blender's argument parser never sees
    them): --obj (the delivered OBJ model), --frames-dir (an existing,
    empty directory to fill with 000000.png upward), --width, --height
    (the render resolution), --decimate-target-faces (optional override),
    --samples (optional override), --diver-altitude-m (the real survey
    diver's own altitude above the reef during the original dive; see
    DEFAULT_DIVER_ALTITUDE_M), --coverage-check (a transparent-film sweep
    instead of a real render; see measure_background_coverage).
Outputs: --frames-dir filled with one PNG per frame, named by a
    zero-padded frame index, one progress line on stdout per frame
    ("FRAME <index> <seconds>"), and a final "RESULT {json}" line
    (bbox_min, bbox_max, band, z_top, z_bot, occupancy_extent,
    frames_rendered) flyover.py's own _run_blender_render parses instead of
    screen-scraping Blender's own log output; the process exits 0 on
    success. Any failure (a missing or unreadable OBJ, zero imported
    geometry, no usable band at all) raises, which Blender reports as a
    non-zero exit and a Python traceback on stderr for the caller to read back.

compute_band_and_planes measures the real mesh once, by raycasting a dense
heightfield, into a band (a world-axis-aligned rectangle the real mesh is
known to fully cover, after closing small holes and shrinking for safety),
two height planes, and the real footprint's own full outer extent;
extract_terrain_profile samples the SAME heightfield's own real surface
height along that extent's own long axis. flyover3d_path.camera_pose_at
derives every frame's own pose from those, checked directly against the
universal width-fit rule (flyover3d_path.width_is_fit) in its own test
suite; this module draws what that pose says, with no further per-frame
verification against the real mesh (round 9 and 10's own BVH ray check,
built for the band-based "provably full" mechanism round 11 replaced, is
removed: nothing in this module still needs it).
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from pathlib import Path

import bpy
import mathutils

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flyover3d_footprint  # noqa: E402  (bpy scripts import after bpy on purpose; see module docstring)
import flyover3d_path  # noqa: E402

DECIMATE_TARGET_FACES_DEFAULT = 180_000  # fast on 64 CPU cores, still reads as a solid reef surface
DECIMATE_MIN_RATIO = 0.01  # never decimate past 1% of the original faces, however dense the source
CYCLES_SAMPLES_DEFAULT = 24  # enough to anti-alias an unlit emission surface; no light transport noise
EMISSION_STRENGTH = 1.0
RAYCAST_CLEARANCE_M = 5.0  # how far above the model's own top every downward raycast starts,
                          # comfortably above the decimated mesh's own highest point on every real
                          # survey measured
CAMERA_CLIP_START_M = 0.02  # every camera this module creates uses this near clip plane: well
                            # under flyover3d_path.MIN_HEIGHT_ABOVE_TOP_M (0.35 m), the floor every
                            # designed camera height in that module respects, so no real pose this
                            # module ever draws is clipped away by the renderer

# Colour management: Blender 5.2's own --factory-startup default is the AgX view transform, a
# filmic tone curve meant for lit, HDR renders. Every material here is an UNLIT emission of the
# survey's own already colour-corrected texture (Task W4: "the texture shown as captured, no
# added lighting"), so AgX's own tone-mapping is not a stylistic choice here, it is a bug: it
# washes out and cyan-shifts the one thing this renderer promises to show as captured (confirmed
# directly against MRS_T1_2023ann's own source texture page; see
# tests/test_blender_colour_management.py's own comparison). Standard, with no look, zero
# exposure and unit gamma, is the one setting that makes Cycles write the emission shader's own
# linear colour straight out, display-encoded for sRGB (TEXTURE_COLORSPACE below) and nothing
# else, the literal passthrough this module's own docstring already promises.
COLOUR_VIEW_TRANSFORM = "Standard"
COLOUR_LOOK = "None"
COLOUR_EXPOSURE = 0.0
COLOUR_GAMMA = 1.0
COLOUR_DISPLAY_DEVICE = "sRGB"
TEXTURE_COLORSPACE = "sRGB"  # every delivered texture page is an 8-bit or 16-bit TIFF, sRGB-
                            # encoded like an ordinary photo; Blender's own importer sometimes
                            # guesses "Non-Color" for a 16-bit file, which is wrong here and
                            # would ALSO distort the colour even with view_transform corrected,
                            # so _make_unlit_emission sets this explicitly on every image it wires


def _set_standard_colour_management(scene) -> None:
    """Set `scene`'s own colour management so an unlit emission renders as a literal passthrough
    of its own texture, not Blender's default AgX tone curve (see COLOUR_VIEW_TRANSFORM's own
    docstring above for why). Called once by every function in this module that creates its own
    scene (compute_mean_surface_colour, render_frames, measure_background_coverage), since each
    configures bpy.context.scene independently and --factory-startup never carries this setting
    over between them."""
    scene.view_settings.view_transform = COLOUR_VIEW_TRANSFORM
    scene.view_settings.look = COLOUR_LOOK
    scene.view_settings.exposure = COLOUR_EXPOSURE
    scene.view_settings.gamma = COLOUR_GAMMA
    scene.display_settings.display_device = COLOUR_DISPLAY_DEVICE


class FlyoverFramingError(RuntimeError):
    """Raised when a survey's own real mesh has no usable band at all (compute_band_and_planes):
    every heightfield cell empty, or the largest occupied rectangle is degenerate once shrunk."""


def _bounding_box_world(objects) -> tuple:
    """(min, max) (x, y, z) triples spanning every mesh object's world-space bounding box."""
    mins = [math.inf, math.inf, math.inf]
    maxs = [-math.inf, -math.inf, -math.inf]
    for obj in objects:
        for corner in obj.bound_box:
            world = obj.matrix_world @ mathutils.Vector(corner)
            for axis in range(3):
                mins[axis] = min(mins[axis], world[axis])
                maxs[axis] = max(maxs[axis], world[axis])
    return tuple(mins), tuple(maxs)


def import_and_prepare(obj_path: str, decimate_target_faces: int) -> tuple:
    """Import `obj_path`, decimate it, and make every material an unlit emission of its own
    texture.

    Returns:
        (bbox_min, bbox_max): the resulting mesh's world bounding box, which
        compute_band_and_planes needs to size its own heightfield.

    Raises:
        RuntimeError: when the import produces no mesh object, or a mesh
            with zero faces (an empty or corrupt OBJ).
    """
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.wm.obj_import(filepath=obj_path, forward_axis="Y", up_axis="Z")
    objects = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    if not objects:
        raise RuntimeError(f"importing {obj_path} produced no mesh object")
    total_faces = sum(len(obj.data.polygons) for obj in objects)
    if total_faces == 0:
        raise RuntimeError(f"importing {obj_path} produced a mesh with zero faces")

    ratio = max(DECIMATE_MIN_RATIO, min(1.0, decimate_target_faces / total_faces))
    for obj in objects:
        if ratio < 1.0:
            bpy.context.view_layer.objects.active = obj
            modifier = obj.modifiers.new(name="flyover_decimate", type="DECIMATE")
            modifier.ratio = ratio
            bpy.ops.object.modifier_apply(modifier=modifier.name)
        _make_unlit_emission(obj)

    return _bounding_box_world(objects)


def _raycast_down(depsgraph, x: float, y: float, start_z: float) -> "float | None":
    """The world Z where a ray cast straight down from (x, y, start_z) first hits any visible
    mesh, or None if it hits nothing (open water, past a ragged edge, inside a hole)."""
    origin = mathutils.Vector((x, y, start_z))
    direction = mathutils.Vector((0.0, 0.0, -1.0))
    hit, location, _normal, _index, _obj, _matrix = bpy.context.scene.ray_cast(
        depsgraph, origin, direction)
    return location.z if hit else None


# -- the band and its two planes: measured once by raycasting the real mesh, never tuned by hand -
# (Lauren, T20261104-171356, round 9): "cast rays straight down at 2 cm cell centres; keep the
# top-surface height per cell and an occupancy mask. Close small holes with about a 10 cm
# morphological closing, take the long axis (u) and short axis (v), and find the largest fully
# occupied rectangle... Call it the band, then shrink it by 3 cm... z_top is the maximum surface
# height in the band; z_bot is its 0.5th percentile."
HEIGHTFIELD_CELL_SIZE_M = 0.02  # 2 cm
BAND_CLOSING_RADIUS_M = 0.10  # "about a 10 cm morphological closing"
BAND_SHRINK_M = 0.03  # "shrink it by 3 cm"
BACKDROP_BELOW_Z_BOT_M = 0.02  # "a backdrop plane at z_bot minus 2 cm"
Z_BOT_PERCENTILE_FRACTION = 0.005  # "its 0.5th percentile": 0.5 percent, not the median
MIN_SLAB_THICKNESS_M = 0.05  # a degenerate, perfectly flat band (z_bot would equal z_top) gets at
                            # least this much real thickness instead, so the slab the per-frame
                            # correction reasons about is never zero-height
MEAN_COLOUR_RESOLUTION_PX = 64  # the backdrop's own flat colour, sampled from a small top-down
                                # render of the real, textured mesh: fine enough to average out a
                                # real texture's own local variation, small enough to cost nothing


def build_heightfield(bbox_min: tuple, bbox_max: tuple,
                      cell_size_m: float = HEIGHTFIELD_CELL_SIZE_M) -> tuple:
    """(occupancy_grid, height_grid, n_cols, n_rows): a straight-down raycast at every
    `cell_size_m` cell centre across the full bounding box's own plan-view extent, keeping the
    real mesh's own top-surface height per cell (height_grid[row][col], None where the ray
    missed) and an occupancy mask (occupancy_grid[row][col], True where it hit)."""
    bpy.context.view_layer.update()  # a decimate modifier was just applied; make sure the
                                     # depsgraph below evaluates the resulting mesh, not a stale one
    depsgraph = bpy.context.evaluated_depsgraph_get()
    width_m = bbox_max[0] - bbox_min[0]
    depth_m = bbox_max[1] - bbox_min[1]
    n_cols = max(1, round(width_m / cell_size_m))
    n_rows = max(1, round(depth_m / cell_size_m))
    start_z = bbox_max[2] + RAYCAST_CLEARANCE_M
    occupancy = [[False] * n_cols for _ in range(n_rows)]
    heights = [[None] * n_cols for _ in range(n_rows)]
    for row in range(n_rows):
        y = bbox_min[1] + (row + 0.5) * depth_m / n_rows
        for col in range(n_cols):
            x = bbox_min[0] + (col + 0.5) * width_m / n_cols
            z = _raycast_down(depsgraph, x, y, start_z)
            if z is not None:
                occupancy[row][col] = True
                heights[row][col] = z
    return occupancy, heights, n_cols, n_rows


def compute_band_and_planes(bbox_min: tuple, bbox_max: tuple,
                            cell_size_m: float = HEIGHTFIELD_CELL_SIZE_M) -> tuple:
    """(band, z_top, z_bot, occupancy_extent, terrain_profile): the solid band this survey's own
    real mesh supports, its own two height planes, the real footprint's own full outer extent
    (ragged edges and internal holes included, never shrunk the way `band` is), and its own real
    terrain profile along that extent's own long axis (extract_terrain_profile, from the SAME
    heightfield this function already measured, never raycast a second time) (see this module's
    own docstring for what each is for).

    Raises:
        FlyoverFramingError: no occupied heightfield cell at all, the largest occupied rectangle
            is degenerate once shrunk by BAND_SHRINK_M, or no height sample falls inside it.
    """
    occupancy, heights, n_cols, n_rows = build_heightfield(bbox_min, bbox_max, cell_size_m)
    closing_radius_cells = max(1, round(BAND_CLOSING_RADIUS_M / cell_size_m))
    closed = flyover3d_footprint.close_occupancy(occupancy, closing_radius_cells)
    row_start, row_end, col_start, col_end = flyover3d_footprint.largest_occupied_rectangle(closed)
    if row_end <= row_start or col_end <= col_start:
        raise FlyoverFramingError(
            "no occupied cell at all in this survey's own heightfield; every downward raycast "
            "across the whole bounding box missed the real mesh")
    occ_row_start, occ_row_end, occ_col_start, occ_col_end = (
        flyover3d_footprint.occupancy_bounding_box(closed))

    width_m = bbox_max[0] - bbox_min[0]
    depth_m = bbox_max[1] - bbox_min[1]

    def _grid_to_world(row_start_cell, row_end_cell, col_start_cell, col_end_cell) -> tuple:
        """(x_min, x_max, y_min, y_max): one heightfield cell range converted to this survey's own
        world metres, shared by the band's own (shrunk) extent and the occupancy extent (not
        shrunk), so the two always agree on the one grid-to-world mapping."""
        return (bbox_min[0] + col_start_cell * width_m / n_cols,
               bbox_min[0] + col_end_cell * width_m / n_cols,
               bbox_min[1] + row_start_cell * depth_m / n_rows,
               bbox_min[1] + row_end_cell * depth_m / n_rows)

    x_min, x_max, y_min, y_max = _grid_to_world(row_start, row_end, col_start, col_end)
    band = (x_min + BAND_SHRINK_M, x_max - BAND_SHRINK_M,
           y_min + BAND_SHRINK_M, y_max - BAND_SHRINK_M)
    if band[1] <= band[0] or band[3] <= band[2]:
        raise FlyoverFramingError(
            f"the largest occupied rectangle {(x_min, x_max, y_min, y_max)!r} is too small to "
            f"survive shrinking by {BAND_SHRINK_M} m on every side")
    occupancy_extent = _grid_to_world(occ_row_start, occ_row_end, occ_col_start, occ_col_end)
    if occupancy_extent[1] <= occupancy_extent[0] or occupancy_extent[3] <= occupancy_extent[2]:
        raise FlyoverFramingError(
            f"the occupancy extent {occupancy_extent!r} is degenerate; this should never happen "
            "when the band above it was found, since the band is always a subset of it")

    band_heights = sorted(heights[r][c] for r in range(row_start, row_end)
                          for c in range(col_start, col_end) if heights[r][c] is not None)
    if not band_heights:
        raise FlyoverFramingError("the band has no real height sample inside it")
    z_top = band_heights[-1]
    percentile_index = round(Z_BOT_PERCENTILE_FRACTION * (len(band_heights) - 1))
    z_bot = band_heights[percentile_index]
    if z_bot >= z_top:
        z_bot = z_top - MIN_SLAB_THICKNESS_M
    terrain_profile = extract_terrain_profile(heights, bbox_min, occupancy_extent, z_top,
                                              n_cols, n_rows, cell_size_m)
    return band, z_top, z_bot, occupancy_extent, terrain_profile


TERRAIN_SAMPLE_SEARCH_RADIUS_CELLS = 25  # how far extract_terrain_profile looks, outward from a
                                         # missed cell, for the nearest real height sample: 25
                                         # cells at HEIGHTFIELD_CELL_SIZE_M's own 2 cm is half a
                                         # metre, comfortably past the morphological closing
                                         # compute_band_and_planes already used to fill small gaps,
                                         # so a cell this search still cannot fill is a real,
                                         # sizeable hole, not heightfield noise


def extract_terrain_profile(height_grid, bbox_min: tuple, occupancy_extent: tuple, z_top: float,
                            n_cols: int, n_rows: int,
                            cell_size_m: float = HEIGHTFIELD_CELL_SIZE_M) -> tuple:
    """flyover3d_path.TERRAIN_PROFILE_SAMPLE_COUNT real surface heights, evenly spaced along
    `occupancy_extent`'s own long axis at its own cross-axis midpoint, near to far (the same
    "near" and "far" flyover3d_path._Geometry derives from the same occupancy_extent, by the same
    rule: the lower long-axis world coordinate is near): the terrain profile
    flyover3d_path.camera_pose_at's own traverse flies at the diver's altitude above.

    Each sample reads `height_grid` (build_heightfield's own result) at the heightfield cell
    nearest that world point; a cell with no real hit (height_grid[row][col] is None, a gap the
    morphological closing in compute_band_and_planes did not fill) is answered with the nearest
    cell that does have one, searched outward up to TERRAIN_SAMPLE_SEARCH_RADIUS_CELLS, or `z_top`
    when nothing valid is found that near (a real, sizeable hole at this one along-track position;
    z_top is a safe, if conservative, stand-in, since it never asks the traverse to fly lower than
    it would at the survey's own highest point).
    """
    x_min, x_max, y_min, y_max = occupancy_extent
    long_axis_is_x = (x_max - x_min) >= (y_max - y_min)
    cross_mid = (y_min + y_max) / 2.0 if long_axis_is_x else (x_min + x_max) / 2.0
    width_m = n_cols * cell_size_m
    depth_m = n_rows * cell_size_m

    def _nearest_valid_height(centre_row: int, centre_col: int) -> float:
        """The real height at or nearest (centre_row, centre_col), searching outward ring by ring
        up to TERRAIN_SAMPLE_SEARCH_RADIUS_CELLS; `z_top` when nothing is found that near."""
        if 0 <= centre_row < n_rows and 0 <= centre_col < n_cols:
            direct = height_grid[centre_row][centre_col]
            if direct is not None:
                return direct
        for radius in range(1, TERRAIN_SAMPLE_SEARCH_RADIUS_CELLS + 1):
            for d_row in range(-radius, radius + 1):
                row = centre_row + d_row
                if not 0 <= row < n_rows:
                    continue
                for d_col in (-radius, radius) if abs(d_row) != radius else range(-radius, radius + 1):
                    col = centre_col + d_col
                    if 0 <= col < n_cols and height_grid[row][col] is not None:
                        return height_grid[row][col]
        return z_top

    samples = []
    for i in range(flyover3d_path.TERRAIN_PROFILE_SAMPLE_COUNT):
        frac = i / (flyover3d_path.TERRAIN_PROFILE_SAMPLE_COUNT - 1)
        along = x_min + (x_max - x_min) * frac if long_axis_is_x else y_min + (y_max - y_min) * frac
        world_x, world_y = (along, cross_mid) if long_axis_is_x else (cross_mid, along)
        col = round((world_x - bbox_min[0]) / width_m * n_cols)
        row = round((world_y - bbox_min[1]) / depth_m * n_rows)
        samples.append(_nearest_valid_height(row, col))
    return tuple(samples)


def compute_mean_surface_colour(bbox_min: tuple, bbox_max: tuple,
                                resolution_px: int = MEAN_COLOUR_RESOLUTION_PX) -> tuple:
    """(r, g, b): the mean colour of the real, decimated, textured mesh, sampled from a small,
    orthographic, top-down, transparent-film render (only the opaque pixels count, the same
    COVERAGE_CHECK_BACKGROUND_ALPHA threshold measure_background_coverage uses): the backdrop
    plane's own flat colour (Lauren, T20261104-171356, round 9: "in the texture's mean colour...
    so a hole shows reef-coloured backdrop"), cheap enough to not need a full orthographic bake.
    Falls back to a neutral mid-grey if the render somehow finds no opaque pixel at all.
    """
    scene = bpy.context.scene
    _set_standard_colour_management(scene)
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = False
    scene.cycles.samples = 8
    scene.render.resolution_x = resolution_px
    scene.render.resolution_y = resolution_px
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.world = bpy.data.worlds.new("flyover_mean_colour_world")
    background = scene.world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    background.inputs["Strength"].default_value = 0.0

    camera_data = bpy.data.cameras.new("flyover_mean_colour_camera")
    camera_data.type = "ORTHO"
    camera_data.ortho_scale = max(bbox_max[0] - bbox_min[0], bbox_max[1] - bbox_min[1]) * 1.05
    camera = bpy.data.objects.new("flyover_mean_colour_camera", camera_data)
    camera.location = ((bbox_min[0] + bbox_max[0]) / 2.0, (bbox_min[1] + bbox_max[1]) / 2.0,
                       bbox_max[2] + RAYCAST_CLEARANCE_M)
    camera.rotation_mode = "QUATERNION"
    camera.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)  # Blender's own un-rotated camera already
                                                       # looks straight down local -Z (see
                                                       # _apply_pose's own convention at pitch 90)
    bpy.context.collection.objects.link(camera)
    scene.camera = camera

    with tempfile.TemporaryDirectory(prefix="flyover3d_meancolour_") as scratch:
        scratch_path = str(Path(scratch) / "frame.png")
        scene.render.filepath = scratch_path
        bpy.ops.render.render(write_still=True)
        image = bpy.data.images.load(scratch_path)
        try:
            pixels = image.pixels[:]
        finally:
            bpy.data.images.remove(image)

    r_total = g_total = b_total = 0.0
    opaque_count = 0
    for i in range(0, len(pixels), 4):
        if pixels[i + 3] >= COVERAGE_CHECK_BACKGROUND_ALPHA:
            r_total += pixels[i]
            g_total += pixels[i + 1]
            b_total += pixels[i + 2]
            opaque_count += 1
    if opaque_count == 0:
        return (0.3, 0.3, 0.3)
    return (r_total / opaque_count, g_total / opaque_count, b_total / opaque_count)


def add_backdrop_plane(band: tuple, z_top: float, z_bot: float, mean_colour: tuple) -> "bpy.types.Object":
    """Adds a flat plane, emitting `mean_colour`, at z_bot minus BACKDROP_BELOW_Z_BOT_M, covering
    `band` exactly, with no margin past it: a real hole inside the band (the mesh itself has a gap
    this module's own heightfield happened to sample through, despite the morphological closing)
    reads as reef-coloured background instead of black (Lauren, T20261104-171356, round 9).
    `z_top` is accepted for symmetry with the rest of this module's own band-and-planes API, even
    though only z_bot governs the plane's own height.

    Sized to the band exactly, never past it (Lauren, round 10: "size the backdrop plane to the
    band exactly, with no 10 cm extension. A band edge always touches empty cells, so an extended
    backdrop would show as a flat coloured strip beside the ragged outline in the full view"): the
    new whole-model hold and end-on-view frames (flyover3d_path's own exempt frame family) see
    past the band's own edge on purpose, where the world's own black (never this plane) is what
    should show; every frame still bound by the provably-full rule stays inside the band by
    construction, so it never reaches this plane's own edge regardless of size.
    """
    del z_top  # documented above: kept for a consistent (band, z_top, z_bot) call shape only
    x_min, x_max, y_min, y_max = band
    z = z_bot - BACKDROP_BELOW_Z_BOT_M

    mesh = bpy.data.meshes.new("flyover_backdrop_mesh")
    mesh.from_pydata([(x_min, y_min, z), (x_max, y_min, z), (x_max, y_max, z), (x_min, y_max, z)],
                     [], [[0, 1, 2, 3]])
    mesh.update()
    obj = bpy.data.objects.new("flyover_backdrop", mesh)
    bpy.context.collection.objects.link(obj)

    material = bpy.data.materials.new("flyover_backdrop_material")
    material.use_nodes = True
    nodes = material.node_tree.nodes
    nodes.clear()
    emission = nodes.new("ShaderNodeEmission")
    emission.inputs["Color"].default_value = (*mean_colour, 1.0)
    emission.inputs["Strength"].default_value = EMISSION_STRENGTH
    output = nodes.new("ShaderNodeOutputMaterial")
    material.node_tree.links.new(emission.outputs["Emission"], output.inputs["Surface"])
    obj.data.materials.append(material)
    return obj


def _make_unlit_emission(obj) -> None:
    """Rewire every material slot on `obj` so its surface is an unlit Emission of the image
    texture Metashape's OBJ export already wired to Base Color (Task W4: "the texture shown as
    captured, no added lighting"). A slot with no image texture node is left alone.

    Each image's own colour space is set explicitly to TEXTURE_COLORSPACE (sRGB): every delivered
    texture page is an 8-bit or 16-bit TIFF written the same way an ordinary sRGB photo is, but
    Blender's own importer guesses a colour space from the file's own bit depth and extension, not
    from how it was actually encoded, and can guess "Non-Color" for a 16-bit file, silently
    skipping the sRGB decode this texture needs on its way into a (linear-space) emission shader.
    Left unset, a page that guessed wrong renders with a visible colour shift even after
    COLOUR_VIEW_TRANSFORM is corrected, since the two are independent stages (decode in, encode
    out) of the same pipeline.
    """
    for slot in obj.material_slots:
        material = slot.material
        if material is None or material.node_tree is None:
            continue
        nodes = material.node_tree.nodes
        image_node = next((node for node in nodes if node.type == "TEX_IMAGE" and node.image), None)
        output_node = next((node for node in nodes if node.type == "OUTPUT_MATERIAL"), None)
        if image_node is None or output_node is None:
            continue
        image_node.image.colorspace_settings.name = TEXTURE_COLORSPACE
        emission = nodes.new("ShaderNodeEmission")
        emission.inputs["Strength"].default_value = EMISSION_STRENGTH
        material.node_tree.links.new(image_node.outputs["Color"], emission.inputs["Color"])
        material.node_tree.links.new(emission.outputs["Emission"], output_node.inputs["Surface"])


def _apply_pose(camera, pose: "flyover3d_path.CameraPose3D") -> None:
    """Set `camera`'s transform and lens shift from one flyover3d_path.CameraPose3D.

    Blender's un-rotated camera looks straight down its local -Z axis; with
    the OBJ imported Z-up (see import_and_prepare), that is already a
    straight-down (pitch_deg=90) view, so the pitch rotation below is
    `90 - pitch_deg` about the camera's own X axis, applied before the
    world-Z yaw (quaternion multiplication is right-to-left), matching
    flyover3d_path.CameraPose3D's own documented convention.
    """
    camera.location = (pose.x, pose.y, pose.z)
    pitch_quat = mathutils.Quaternion((1.0, 0.0, 0.0), math.radians(90.0 - pose.pitch_deg))
    yaw_quat = mathutils.Quaternion((0.0, 0.0, 1.0), math.radians(pose.yaw_deg))
    camera.rotation_mode = "QUATERNION"
    camera.rotation_quaternion = yaw_quat @ pitch_quat
    camera.data.shift_y = pose.shift_y
    # A direct attribute assignment to .location/.rotation_quaternion does not retime
    # camera.matrix_world on its own (verified empirically: the render used the previous frame's
    # stale transform without this call, every time); the render call itself does not force this
    # either, so every frame needs its own explicit evaluation before bpy.ops.render.render.
    bpy.context.view_layer.update()


def render_frames(occupancy_extent: tuple, z_top: float, terrain_profile: tuple,
                  diver_altitude_m: float, frames_dir: Path, width: int, height: int,
                  samples: int, frame_indices) -> None:
    """Render `frame_indices` (each a flyover3d_path frame index) into `frames_dir`.

    Every frame is a complete, independent Cycles CPU render; a camera and
    a minimal scene are set up once and reused, so only the pose and the
    render call change per frame.
    """
    scene = bpy.context.scene
    _set_standard_colour_management(scene)
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = False  # emission-only shading has no light-transport noise to clean
    scene.cycles.samples = samples
    # Only the camera moves between frames, so Cycles keeps the synced scene between render calls:
    # 0.47 s a full-size frame instead of 2.38 s on MRS_T1_2024ann, pixel-identical (2026-11-07).
    scene.render.use_persistent_data = True
    scene.render.resolution_x = width
    scene.render.resolution_y = height
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGB"
    scene.world = bpy.data.worlds.new("flyover_black")
    background = scene.world.node_tree.nodes["Background"]  # a new World defaults to use_nodes=True
    background.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)  # a miss ray reads as black
    background.inputs["Strength"].default_value = 0.0

    camera_data = bpy.data.cameras.new("flyover_camera")
    camera_data.lens_unit = "FOV"
    camera_data.angle = math.radians(flyover3d_path.CAMERA_FOV_DEG)
    camera_data.clip_start = CAMERA_CLIP_START_M
    camera = bpy.data.objects.new("flyover_camera", camera_data)
    bpy.context.collection.objects.link(camera)
    scene.camera = camera

    for frame_index in frame_indices:
        pose = flyover3d_path.camera_pose_at(frame_index / flyover3d_path.FPS, occupancy_extent,
                                             z_top, terrain_profile, diver_altitude_m)
        _apply_pose(camera, pose)
        scene.render.filepath = str(frames_dir / f"{frame_index:06d}.png")
        started = time.monotonic()
        bpy.ops.render.render(write_still=True)
        print(f"FRAME {frame_index} {time.monotonic() - started:.3f}", flush=True)


COVERAGE_CHECK_WIDTH_PX = 160  # the coordinator's own named size for this check: small enough
COVERAGE_CHECK_HEIGHT_PX = 90  # that a dense sweep of the whole path finishes in minutes, not hours
COVERAGE_CHECK_SAMPLES = 1    # "1 sample is enough": this measures geometry (did any ray miss
                              # the mesh), not render quality, so noise does not matter
COVERAGE_CHECK_BACKGROUND_ALPHA = 0.5  # a transparent-film pixel below this alpha counts as
                                       # background: a miss ray's own alpha is exactly 0, any real
                                       # anti-aliased reef edge pixel is close to 1


def measure_background_coverage(occupancy_extent: tuple, z_top: float, terrain_profile: tuple,
                                diver_altitude_m: float, frame_step: int = 6) -> tuple:
    """(worst_fraction, worst_frame_index): a transparent-film render of every `frame_step`'th
    frame across the whole path, at COVERAGE_CHECK_WIDTH_PX by COVERAGE_CHECK_HEIGHT_PX and
    COVERAGE_CHECK_SAMPLES sample, reporting the largest fraction of background (a miss ray,
    alpha 0) pixels found in any one frame: direct, per-pixel evidence of how much of each frame
    is real background, not an inference from the camera path's own geometry.

    Round 11's own universal rule (flyover3d_path.width_is_fit) permits real background outside
    the transect's own width at most poses (never full-frame coverage, the rule round 11 removed),
    so a nonzero worst_fraction here is expected, not by itself a defect; this function is a
    direct, per-pixel sanity check of the real mesh and backdrop together (does a hole inside the
    band, or a gap in the backdrop's own sizing, show up as unexpectedly large background), read
    alongside the camera path's own width-fit test suite rather than in place of it.
    """
    scene = bpy.context.scene
    _set_standard_colour_management(scene)
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = False
    scene.cycles.samples = COVERAGE_CHECK_SAMPLES
    scene.render.resolution_x = COVERAGE_CHECK_WIDTH_PX
    scene.render.resolution_y = COVERAGE_CHECK_HEIGHT_PX
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.world = bpy.data.worlds.new("flyover_coverage_check")
    background = scene.world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    background.inputs["Strength"].default_value = 0.0

    camera_data = bpy.data.cameras.new("flyover_coverage_camera")
    camera_data.lens_unit = "FOV"
    camera_data.angle = math.radians(flyover3d_path.CAMERA_FOV_DEG)
    camera_data.clip_start = CAMERA_CLIP_START_M
    camera = bpy.data.objects.new("flyover_coverage_camera", camera_data)
    bpy.context.collection.objects.link(camera)
    scene.camera = camera

    with tempfile.TemporaryDirectory(prefix="flyover3d_coverage_") as scratch:
        scratch_path = str(Path(scratch) / "frame.png")
        worst_fraction, worst_frame = 0.0, None
        for frame_index in range(0, flyover3d_path.TOTAL_FRAMES, frame_step):
            pose = flyover3d_path.camera_pose_at(frame_index / flyover3d_path.FPS, occupancy_extent,
                                                 z_top, terrain_profile, diver_altitude_m)
            _apply_pose(camera, pose)
            scene.render.filepath = scratch_path
            bpy.ops.render.render(write_still=True)
            image = bpy.data.images.load(scratch_path)
            try:
                pixels = image.pixels[:]
            finally:
                bpy.data.images.remove(image)
            alpha_channel = pixels[3::4]
            background_fraction = sum(1 for a in alpha_channel
                                      if a < COVERAGE_CHECK_BACKGROUND_ALPHA) / len(alpha_channel)
            if background_fraction > worst_fraction:
                worst_fraction, worst_frame = background_fraction, frame_index
    return worst_fraction, worst_frame


def build_parser() -> argparse.ArgumentParser:
    """This driver's own argument parser (argv is everything after Blender's own "--")."""
    parser = argparse.ArgumentParser(description="Render one survey's 3D flyover frames.")
    parser.add_argument("--obj", required=True)
    parser.add_argument("--frames-dir", required=True)
    parser.add_argument("--width", type=int, required=True)
    parser.add_argument("--height", type=int, required=True)
    parser.add_argument("--decimate-target-faces", type=int, default=DECIMATE_TARGET_FACES_DEFAULT)
    parser.add_argument("--samples", type=int, default=CYCLES_SAMPLES_DEFAULT)
    parser.add_argument("--frame-start", type=int, default=0)
    parser.add_argument("--frame-end", type=int, default=flyover3d_path.TOTAL_FRAMES)
    parser.add_argument("--frame-step", type=int, default=1, help="Render every Nth frame index "
                        "(a quick low-frame-rate preview of the full path; 1 for every frame).")
    parser.add_argument("--frame-list", default=None, help="A comma-separated list of exact frame "
                        "indices to render instead of --frame-start/--frame-end/--frame-step (a "
                        "handful of check frames spanning the path in one Blender session).")
    parser.add_argument("--threads", type=int, default=0, help="Cycles' own CPU thread cap (0, "
                        "the default, lets Blender use every core); render politely beside "
                        "other work on this box by capping it, e.g. --threads 32 of 64.")
    parser.add_argument("--diver-altitude-m", type=float,
                        default=flyover3d_path.DEFAULT_DIVER_ALTITUDE_M, help="The real survey "
                        "diver's own altitude above the reef during the original dive (the "
                        "traverse's own height above the real terrain; see "
                        "flyover3d_path.DEFAULT_DIVER_ALTITUDE_M for the fallback this defaults "
                        "to when the survey's own real value is not passed).")
    parser.add_argument("--coverage-check", action="store_true", help="Instead of rendering real "
                        "frames, sweep the whole path at a tiny transparent-film resolution and "
                        "report the worst frame's own background fraction (see "
                        "measure_background_coverage); --coverage-check-frame-step controls how "
                        "dense the sweep is.")
    parser.add_argument("--coverage-check-frame-step", type=int, default=6, help="Check every "
                        "Nth frame during --coverage-check (6, the default, covers the whole "
                        "path in well under the time a real render takes).")
    return parser


def main() -> None:
    """Parse this script's own argv (after Blender's "--"), render, and print the result."""
    argv = sys.argv[sys.argv.index("--") + 1:]
    args = build_parser().parse_args(argv)
    if args.threads > 0:
        bpy.context.scene.render.threads_mode = "FIXED"
        bpy.context.scene.render.threads = args.threads
    frames_dir = Path(args.frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)
    bbox_min, bbox_max = import_and_prepare(args.obj, args.decimate_target_faces)

    band, z_top, z_bot, occupancy_extent, terrain_profile = compute_band_and_planes(bbox_min, bbox_max)
    mean_colour = compute_mean_surface_colour(bbox_min, bbox_max)
    add_backdrop_plane(band, z_top, z_bot, mean_colour)

    if args.coverage_check:
        worst_fraction, worst_frame = measure_background_coverage(
            occupancy_extent, z_top, terrain_profile, args.diver_altitude_m,
            frame_step=args.coverage_check_frame_step)
        print("RESULT " + json.dumps({"bbox_min": list(bbox_min), "bbox_max": list(bbox_max),
                                      "band": list(band), "z_top": z_top, "z_bot": z_bot,
                                      "occupancy_extent": list(occupancy_extent),
                                      "terrain_profile": list(terrain_profile),
                                      "diver_altitude_m": args.diver_altitude_m,
                                      "worst_background_fraction": worst_fraction,
                                      "worst_background_frame": worst_frame}), flush=True)
        return

    if args.frame_list:
        frame_indices = [int(token) for token in args.frame_list.split(",") if token.strip()]
    else:
        frame_indices = list(range(args.frame_start, args.frame_end, args.frame_step))
    render_frames(occupancy_extent, z_top, terrain_profile, args.diver_altitude_m, frames_dir,
                 args.width, args.height, args.samples, frame_indices)
    # One final, machine-readable line the caller parses instead of screen-scraping Blender's own
    # log output (which freely mixes in its own banners and warnings on the same stream).
    # terrain_profile goes out in full (flyover3d_path.TERRAIN_PROFILE_SAMPLE_COUNT floats, a few
    # KB as JSON): flyover.py's own label pass re-derives each frame's exact pose from these same
    # four inputs to draw the scale bar, and must use this survey's own real profile, never a
    # flat stand-in, to match the frame blender_flyover_render.py actually rendered.
    print("RESULT " + json.dumps({"bbox_min": list(bbox_min), "bbox_max": list(bbox_max),
                                  "band": list(band), "z_top": z_top, "z_bot": z_bot,
                                  "occupancy_extent": list(occupancy_extent),
                                  "terrain_profile": list(terrain_profile),
                                  "diver_altitude_m": args.diver_altitude_m,
                                  "frames_rendered": len(frame_indices)}), flush=True)


if __name__ == "__main__":
    main()
