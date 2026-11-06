"""
Module: src/blender_flyover_render.py
Purpose: Blender-side driver for the 3D flyover: import one survey's
    delivered textured OBJ, decimate it to a triangle count that renders
    fast, swap every material to an unlit emission of its own captured
    texture (Task W4's "shown as captured, no added lighting"), measure its
    real solid band and two height planes by raycasting the real mesh (see
    compute_band_and_planes), add a backdrop plane beneath it so a real hole
    inside the band reads as reef rather than background, then step the
    camera from flyover3d_path.camera_pose_at (already provably full for
    every frame; see that module's own docstring) across every frame and
    write each one as a PNG into --frames-dir. This file is run only as a
    subprocess argument to /snap/bin/blender, launched by src/flyover.py's
    own _run_blender_render (itself step2_export.py's step_flyover, one
    layer further out); Metashape's own Python never imports it, so it is
    free to use bpy, which only exists inside Blender's interpreter.
Inputs (after Blender's own "--", so Blender's argument parser never sees
    them): --obj (the delivered OBJ model), --frames-dir (an existing,
    empty directory to fill with 000000.png upward), --width, --height
    (the render resolution), --decimate-target-faces (optional override),
    --samples (optional override), --coverage-check (a transparent-film
    sweep instead of a real render; see measure_background_coverage),
    --raycast-check (a fast, render-free sweep; see raycast_coverage_check).
Outputs: --frames-dir filled with one PNG per frame, named by a
    zero-padded frame index, one progress line on stdout per frame
    ("FRAME <index> <seconds>"), and a final "RESULT {json}" line
    (bbox_min, bbox_max, band, z_top, z_bot, frames_rendered) flyover.py's
    own _run_blender_render parses instead of screen-scraping Blender's own
    log output; the process exits 0 on success. Any failure (a missing or
    unreadable OBJ, zero imported geometry, no usable band at all) raises,
    which Blender reports as a non-zero exit and a Python traceback on
    stderr for the caller to read back.

Guaranteed by construction, not tuned by hand (Lauren, T20261104-171356,
round 9): compute_band_and_planes measures the real mesh once, by
raycasting a dense heightfield, into a band (a world-axis-aligned rectangle
the real mesh is known to fully cover, after closing small holes and
shrinking for safety) and two height planes; flyover3d_path.camera_pose_at
then derives every frame's own pose from those three numbers alone, each
one already proven full (flyover3d_path.frame_is_provably_full) before this
module ever renders it. raycast_coverage_check is this module's own
independent check of that guarantee, by casting rays against the real BVH
rather than trusting the band and planes blindly; it is verification, not
part of the mechanism that makes a frame full.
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
                            # under flyover3d_path.MIN_HEIGHT_ABOVE_BAND_TOP_M (0.3 m), so nothing
                            # the path has already proven full is ever clipped away by the renderer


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
    """(band, z_top, z_bot, occupancy_extent): the solid band this survey's own real mesh
    supports, its own two height planes, and the real footprint's own full outer extent (round
    10: ragged edges and internal holes included, never shrunk the way `band` is) (see this
    module's own docstring for what each is for).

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
    return band, z_top, z_bot, occupancy_extent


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


# -- the independent final verification: casting rays against the real BVH, never part of the ----
# mechanism that makes a frame full (Lauren, T20261104-171356, round 9: "Keep the BVH ray check,
# but only as the independent final verification"). flyover3d_path.camera_pose_at's own poses are
# already proven full against the band and planes before this module ever sees them; this section
# only checks that the band, the planes and the backdrop together actually describe the real mesh
# this renderer draws, catching a bug in any of those rather than trusting them blindly.
RAY_GRID_INTERIOR_SIZE = 9  # the coordinator's own 9 x 9 grid spanning the full frame
RAY_GRID_EDGE_SAMPLES = 17  # the coordinator's own 17 points along each of the frame's 4 edges


def build_bvh_trees(objects) -> list:
    """One mathutils.bvhtree.BVHTree per mesh object in `objects` (the real reef AND the backdrop
    plane, both passed together by this module's own callers), in world space (BVHTree.FromObject
    applies matrix_world itself): built once and reused for every one of
    flyover3d_path.TOTAL_FRAMES frames, since the geometry never changes mid-path."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    return [mathutils.bvhtree.BVHTree.FromObject(obj, depsgraph) for obj in objects]


def _multi_bvh_ray_cast(bvh_trees: list, origin: "mathutils.Vector",
                        direction: "mathutils.Vector") -> tuple:
    """(location, distance): the nearest hit, across every tree in `bvh_trees`, of a ray from
    `origin` toward `direction` (both world-space; `direction` need not be normalised), or
    (None, None) if every tree misses."""
    best_location, best_distance = None, math.inf
    for bvh in bvh_trees:
        location, _normal, _index, distance = bvh.ray_cast(origin, direction)
        if location is not None and distance < best_distance:
            best_location, best_distance = location, distance
    return (best_location, best_distance) if best_location is not None else (None, None)


def _camera_basis(yaw_deg: float, pitch_deg: float) -> tuple:
    """(forward, right, up): the three unit world mathutils.Vectors of a camera at `yaw_deg` and
    `pitch_deg`, by the exact rotation _apply_pose itself builds (pitch about local X by
    90 - pitch_deg, then yaw about world Z): a ray grid built from this basis always matches what
    _apply_pose would actually point the render camera at for the same pose."""
    pitch_quat = mathutils.Quaternion((1.0, 0.0, 0.0), math.radians(90.0 - pitch_deg))
    yaw_quat = mathutils.Quaternion((0.0, 0.0, 1.0), math.radians(yaw_deg))
    rotation = yaw_quat @ pitch_quat
    forward = rotation @ mathutils.Vector((0.0, 0.0, -1.0))
    right = rotation @ mathutils.Vector((1.0, 0.0, 0.0))
    up = rotation @ mathutils.Vector((0.0, 1.0, 0.0))
    return forward, right, up


def _frame_ray_directions(pose: "flyover3d_path.CameraPose3D") -> list:
    """Every ray direction (world-space, unit mathutils.Vector) this pose's own rendered frame
    casts: a RAY_GRID_INTERIOR_SIZE by RAY_GRID_INTERIOR_SIZE grid spanning the full frame, plus
    RAY_GRID_EDGE_SAMPLES points along each of its four edges, so a corner or a thin sliver the
    coarser interior grid alone could straddle is still caught.

    Raises:
        ValueError: pose.shift_y is not exactly 0.0 (every pose this package ever produces keeps
            it there). This grid has no lens-shift term, so a nonzero shift would silently check
            the wrong region of the frame rather than raise.
    """
    if pose.shift_y != 0.0:
        raise ValueError(f"_frame_ray_directions has no lens-shift term; pose.shift_y must be "
                         f"0.0, got {pose.shift_y!r}")
    forward, right, up = _camera_basis(pose.yaw_deg, pose.pitch_deg)
    half_h_tan = math.tan(math.radians(flyover3d_path.CAMERA_FOV_DEG) / 2.0)
    half_v_tan = half_h_tan * flyover3d_path.ASPECT_HEIGHT_OVER_WIDTH

    def direction_at(u: float, v: float) -> "mathutils.Vector":
        """The world ray direction at screen position (u, v), each in [-1, 1]: u=-1 the left
        edge, u=1 the right edge, v=-1 the bottom edge, v=1 the top edge."""
        return (forward + right * (u * half_h_tan) + up * (v * half_v_tan)).normalized()

    interior = [-1.0 + 2.0 * i / (RAY_GRID_INTERIOR_SIZE - 1) for i in range(RAY_GRID_INTERIOR_SIZE)]
    edge = [-1.0 + 2.0 * i / (RAY_GRID_EDGE_SAMPLES - 1) for i in range(RAY_GRID_EDGE_SAMPLES)]
    coords = [(u, v) for v in interior for u in interior]
    coords += [(u, -1.0) for u in edge] + [(u, 1.0) for u in edge]
    coords += [(-1.0, v) for v in edge] + [(1.0, v) for v in edge]
    return [direction_at(u, v) for u, v in coords]


def frame_coverage(bvh_trees: list, pose: "flyover3d_path.CameraPose3D",
                   min_hit_distance_m: float = CAMERA_CLIP_START_M) -> tuple:
    """(all_hit, hit_fraction): whether every ray _frame_ray_directions casts for `pose` lands on
    the real mesh (the reef, or the backdrop plane, whichever `bvh_trees` was built from) at or
    beyond `min_hit_distance_m`, and what fraction did (for diagnostics when it is not every one):
    direct, per-ray evidence of "no black anywhere" at `pose`, independent of whether the band and
    planes that produced it were themselves correct. A hit closer than `min_hit_distance_m` (this
    module's own CAMERA_CLIP_START_M by default) counts as a miss, matching what the renderer
    itself would show once its own near clip plane is in effect."""
    origin = mathutils.Vector((pose.x, pose.y, pose.z))
    directions = _frame_ray_directions(pose)
    hits = 0
    for direction in directions:
        _location, distance = _multi_bvh_ray_cast(bvh_trees, origin, direction)
        if distance is not None and distance >= min_hit_distance_m:
            hits += 1
    return hits == len(directions), hits / len(directions)


def raycast_coverage_check(bvh_trees: list, band: tuple, z_top: float, z_bot: float,
                           occupancy_extent: tuple) -> dict:
    """Every one of flyover3d_path.TOTAL_FRAMES frames' own pose (flyover3d_path.camera_pose_at),
    checked for full coverage by ray casting against the real mesh and backdrop (frame_coverage),
    never by rendering: the independent final verification (see this module's own docstring),
    meant to run after every code change, not only before a render.

    Round 10's own whole-model frame family (flyover3d_path.frame_is_exempt_from_full_frame_rule)
    is deliberately not full (background shows outside the model's own outline there by design)
    and is reported separately, in `exempt_frames_checked`, never counted toward `misses`: this
    function's own TODO, held by the coordinator's own instruction ("hold the ray check... until
    Lauren has reviewed the simulation") until that review lands, is building that family's own
    real check (that every exempt frame satisfies end_on_view_is_fit or the hold's own contain
    fit against the REAL mesh, not only the pure-math version flyover3d_path.py already proves);
    today it is skipped outright, not checked at all.

    Returns:
        {"frames_checked": int, "exempt_frames_checked": int,
        "misses": [{"frame": int, "hit_fraction": float}], "worst_hit_fraction": float}: `misses`
        is empty exactly when every NON-exempt frame is full; `worst_hit_fraction` covers non-exempt
        frames only, for the same reason.
    """
    misses = []
    worst_hit_fraction = 1.0
    frames_checked = exempt_frames_checked = 0
    for frame_index in range(flyover3d_path.TOTAL_FRAMES):
        t_s = frame_index / flyover3d_path.FPS
        if flyover3d_path.frame_is_exempt_from_full_frame_rule(t_s):
            exempt_frames_checked += 1
            continue
        frames_checked += 1
        pose = flyover3d_path.camera_pose_at(t_s, band, z_top, z_bot, occupancy_extent)
        full, hit_fraction = frame_coverage(bvh_trees, pose)
        worst_hit_fraction = min(worst_hit_fraction, hit_fraction)
        if not full:
            misses.append({"frame": frame_index, "hit_fraction": hit_fraction})
    return {"frames_checked": frames_checked, "exempt_frames_checked": exempt_frames_checked,
           "misses": misses, "worst_hit_fraction": worst_hit_fraction}


def _make_unlit_emission(obj) -> None:
    """Rewire every material slot on `obj` so its surface is an unlit Emission of the image
    texture Metashape's OBJ export already wired to Base Color (Task W4: "the texture shown as
    captured, no added lighting"). A slot with no image texture node is left alone."""
    for slot in obj.material_slots:
        material = slot.material
        if material is None or material.node_tree is None:
            continue
        nodes = material.node_tree.nodes
        image_node = next((node for node in nodes if node.type == "TEX_IMAGE" and node.image), None)
        output_node = next((node for node in nodes if node.type == "OUTPUT_MATERIAL"), None)
        if image_node is None or output_node is None:
            continue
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


def render_frames(band: tuple, z_top: float, z_bot: float, occupancy_extent: tuple, frames_dir: Path,
                  width: int, height: int, samples: int, frame_indices) -> None:
    """Render `frame_indices` (each a flyover3d_path frame index) into `frames_dir`.

    Every frame is a complete, independent Cycles CPU render; a camera and
    a minimal scene are set up once and reused, so only the pose and the
    render call change per frame.
    """
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = False  # emission-only shading has no light-transport noise to clean
    scene.cycles.samples = samples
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
        pose = flyover3d_path.camera_pose_at(frame_index / flyover3d_path.FPS, band, z_top, z_bot,
                                             occupancy_extent)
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


def measure_background_coverage(band: tuple, z_top: float, z_bot: float, occupancy_extent: tuple,
                                frame_step: int = 6) -> tuple:
    """(worst_fraction, worst_frame_index): a transparent-film render of every `frame_step`'th
    frame across the whole path, at COVERAGE_CHECK_WIDTH_PX by COVERAGE_CHECK_HEIGHT_PX and
    COVERAGE_CHECK_SAMPLES sample, reporting the largest fraction of background (a miss ray,
    alpha 0) pixels found in any one frame: direct, per-pixel evidence for "no black anywhere",
    not an inference from the camera path's own geometry.

    Round 10's own whole-model frame family (flyover3d_path.frame_is_exempt_from_full_frame_rule)
    is deliberately not full there, so its own background fraction is expected, not a defect; this
    function still sweeps every frame, exempt or not (the coordinator's own ray-check TODO on
    raycast_coverage_check applies here too, held until Lauren's review of the simulation lands),
    so its own worst_fraction today reports the exempt family's own expected background alongside
    any genuine defect elsewhere, not only the latter.
    """
    scene = bpy.context.scene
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
            pose = flyover3d_path.camera_pose_at(frame_index / flyover3d_path.FPS, band, z_top, z_bot,
                                                 occupancy_extent)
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
    parser.add_argument("--coverage-check", action="store_true", help="Instead of rendering real "
                        "frames, sweep the whole path at a tiny transparent-film resolution and "
                        "report the worst frame's own background fraction (see "
                        "measure_background_coverage); --coverage-check-frame-step controls how "
                        "dense the sweep is.")
    parser.add_argument("--coverage-check-frame-step", type=int, default=6, help="Check every "
                        "Nth frame during --coverage-check (6, the default, covers the whole "
                        "path in well under the time a real render takes).")
    parser.add_argument("--raycast-check", action="store_true", help="Instead of rendering or a "
                        "transparent-film sweep, check every one of flyover3d_path.TOTAL_FRAMES "
                        "frames' own pose by casting rays against the real mesh and backdrop (see "
                        "raycast_coverage_check): the fast, render-free independent verification "
                        "meant to run after every code change, not only before a render.")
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
    reef_objects = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]

    band, z_top, z_bot, occupancy_extent = compute_band_and_planes(bbox_min, bbox_max)
    mean_colour = compute_mean_surface_colour(bbox_min, bbox_max)
    backdrop = add_backdrop_plane(band, z_top, z_bot, mean_colour)
    bvh_trees = build_bvh_trees(reef_objects + [backdrop])

    if args.coverage_check:
        worst_fraction, worst_frame = measure_background_coverage(
            band, z_top, z_bot, occupancy_extent, frame_step=args.coverage_check_frame_step)
        print("RESULT " + json.dumps({"bbox_min": list(bbox_min), "bbox_max": list(bbox_max),
                                      "band": list(band), "z_top": z_top, "z_bot": z_bot,
                                      "occupancy_extent": list(occupancy_extent),
                                      "worst_background_fraction": worst_fraction,
                                      "worst_background_frame": worst_frame}), flush=True)
        return

    if args.raycast_check:
        result = raycast_coverage_check(bvh_trees, band, z_top, z_bot, occupancy_extent)
        print("RESULT " + json.dumps({"bbox_min": list(bbox_min), "bbox_max": list(bbox_max),
                                      "band": list(band), "z_top": z_top, "z_bot": z_bot,
                                      "occupancy_extent": list(occupancy_extent),
                                      "frames_checked": result["frames_checked"],
                                      "exempt_frames_checked": result["exempt_frames_checked"],
                                      "miss_count": len(result["misses"]),
                                      "misses": result["misses"][:20],
                                      "worst_hit_fraction": result["worst_hit_fraction"]}),
             flush=True)
        return

    if args.frame_list:
        frame_indices = [int(token) for token in args.frame_list.split(",") if token.strip()]
    else:
        frame_indices = list(range(args.frame_start, args.frame_end, args.frame_step))
    render_frames(band, z_top, z_bot, occupancy_extent, frames_dir, args.width, args.height,
                 args.samples, frame_indices)
    # One final, machine-readable line the caller parses instead of screen-scraping Blender's own
    # log output (which freely mixes in its own banners and warnings on the same stream).
    print("RESULT " + json.dumps({"bbox_min": list(bbox_min), "bbox_max": list(bbox_max),
                                  "band": list(band), "z_top": z_top, "z_bot": z_bot,
                                  "occupancy_extent": list(occupancy_extent),
                                  "frames_rendered": len(frame_indices)}), flush=True)


if __name__ == "__main__":
    main()
