"""
Module: src/blender_flyover_render.py
Purpose: Blender-side driver for the 3D flyover: import one survey's
    delivered textured OBJ, decimate it to a triangle count that renders
    fast, swap every material to an unlit emission of its own captured
    texture (Task W4's "shown as captured, no added lighting"), then step
    the camera from flyover3d_path.camera_pose_at across every frame and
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
    (bbox_min, bbox_max, frames_rendered) flyover.py's own
    _run_blender_render parses instead of screen-scraping Blender's own
    log output; the process exits 0 on success. Any failure (a missing or
    unreadable OBJ, zero imported geometry, a missing font-free render
    path) raises, which Blender reports as a non-zero exit and a Python
    traceback on stderr for the caller to read back.

Every frame's own raw pose (flyover3d_path.camera_pose_at) is corrected before use (see
_corrected_pose_at): tilted toward straight down first, then dollied in toward a point its own
forward ray actually hits on the real mesh, by however much a bisection against that same mesh
finds necessary, never closer than MIN_HIT_DISTANCE_M to what it sees nor lower than
MIN_LOCAL_CLEARANCE_M above the terrain beneath it, smoothed across nearby frames so the
correction eases rather than snaps (T20261104-171356, round 7, "guaranteed by construction
instead of tuned by hand"). --no-footprint skips this along with the footprint-band and
terrain-profile sampling it depends on.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import time
from dataclasses import replace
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

# "Never accept black" (Lauren, T20261104-171356, round 7): the camera path needs real footprint
# and terrain data, not just the bounding box, sampled once by raycasting the real decimated mesh
# (never a separate DEM lookup, which would need coordinates translated between two different
# grids and could disagree with the exact surface this renderer actually draws).
OCCUPANCY_GRID_COLS = 240  # columns along the long axis: fine enough that solid_long_axis_band's
                          # own trim lands within about long_extent / 240 of the real edge
OCCUPANCY_GRID_ROWS = 48   # rows across the short axis
OCCUPANCY_ROW_SPAN_FRACTION = 0.35  # the centred fraction of short_extent a column must be solid
                                    # across to count (see build_occupancy_grid's own docstring)
MIN_USABLE_BAND_FRACTION = 0.5  # if solid_long_axis_band's own trim keeps less than this fraction
                               # of the long axis, treat it as too ragged to usefully trim (the
                               # same conservative call FootprintTooRaggedError already makes when
                               # no column at all is solid) rather than recentre the whole path on
                               # a small, possibly off-centre sliver
TERRAIN_PROFILE_SAMPLES = 60  # points along the traverse the eye-level glide's own height follows
RAYCAST_CLEARANCE_M = 5.0  # how far above top_z every downward raycast starts, comfortably above
                           # the decimated mesh's own highest point on every real survey measured
TERRAIN_SMOOTH_WINDOW_SAMPLES = 7  # roughly an eighth of TERRAIN_PROFILE_SAMPLES: a running
                                   # maximum then average (flyover3d_path.smooth_safety_bound,
                                   # take_min=False) over this many neighbouring samples, enough
                                   # to absorb one sharp pothole or spike without smoothing out a
                                   # real slope the eye-level glide should still visibly follow

# -- guaranteed-by-construction coverage: measured by ray casting against the real mesh, never --
# tuned by hand (Lauren, T20261104-171356, round 7: "make full frames guaranteed by construction
# instead of tuned by hand: the last sweep's worst frame (672) was 56 percent black"). A BVHTree
# of the real, decimated mesh answers "does this ray hit the model" in well under a millisecond;
# every frame's own camera_pose_at pose is corrected, tilt first and dolly only after
# (find_pitch_and_dolly_correction), toward whatever a bisection against the same BVH finds
# necessary (find_dolly_factor), never closer than MIN_HIT_DISTANCE_M to what it sees nor lower
# than MIN_LOCAL_CLEARANCE_M above the terrain beneath it, and the resulting per-frame pitches and
# factors are each smoothed (flyover3d_path.smooth_safety_bound) so the correction eases in and
# out instead of snapping.
RAY_GRID_INTERIOR_SIZE = 9  # the coordinator's own 9 x 9 grid spanning the full frame
RAY_GRID_EDGE_SAMPLES = 17  # the coordinator's own 17 points along each of the frame's 4 edges
DOLLY_FACTOR_FLOOR = 0.05  # the closest a frame is ever dollied toward its own look-at point: if
                          # even this is not full, find_dolly_factor stops rather than closing in
                          # on the look-at point itself, where the frame becomes meaningless
DOLLY_BISECTION_TOLERANCE = 0.01  # how close find_dolly_factor narrows its own bracket before
                                  # accepting the lower (safer) end: finer than any visible
                                  # difference in framing
DOLLY_SMOOTH_WINDOW_FRAMES = 31  # about a second at flyover3d_path.FPS (30): long enough that a
                                 # correction eases in and out rather than snapping frame to
                                 # frame, short enough that one bad frame's own correction does
                                 # not visibly reach a moment a full second away from it

# -- a floor under the correction itself (Lauren, T20261104-171356, round 7, frame 522) ----------
# A dolly factor alone has no floor on how close it may pull the camera toward its own look-at
# point: on a real survey, a traverse-end frame whose raw view reached past the model's real edge
# (fixed separately in flyover3d_path._traverse_ends) needed so much dolly-in to cover its own
# frame that the correction pulled the camera 0.55 m below the model's own top, into the relief
# itself; every one of its own sample rays still hit at 0.09 m, just inside Blender's default
# 0.1 m near clip plane, so the real render discarded that surface and showed background there
# while a plain geometric raycast (no concept of a clip plane) still called the frame full. Fixed
# two ways together: the correction now refuses any position closer than MIN_HIT_DISTANCE_M to
# what it sees or MIN_LOCAL_CLEARANCE_M above the terrain directly beneath it, and tilts the
# camera toward straight down first (which shortens the shallowest ray's own reach without moving
# the camera at all) before ever dollying in, so dolly only has to finish what tilting could not.
MIN_HIT_DISTANCE_M = 0.4  # no sample ray's own hit may be closer than this; comfortably clear of
                          # CAMERA_CLIP_START_M below, so a frame this package accepts as safe is
                          # never also clipped away by the renderer
MIN_LOCAL_CLEARANCE_M = 0.3  # the camera's own height above the real mesh directly beneath it
CAMERA_CLIP_START_M = 0.02  # every camera this module creates uses this near clip plane, well
                            # under MIN_HIT_DISTANCE_M, so nothing this package has already
                            # accepted as safe is ever clipped away by the renderer itself
PITCH_BISECTION_TOLERANCE_DEG = 0.5  # how finely find_pitch_and_dolly_correction narrows its own
                                     # pitch search before accepting its answer: finer than any
                                     # visible difference in framing
PITCH_SMOOTH_WINDOW_FRAMES = 31  # matches DOLLY_SMOOTH_WINDOW_FRAMES: about a second at
                                 # flyover3d_path.FPS (30)
PINNED_REGRESSION_FRAME = 522  # the frame a dolly-only correction pulled 0.55 m below the
                               # model's own top on MRS_T1_2023ann (T20261104-171356 round 7):
                               # --raycast-check always reports this one frame's own hit fraction
                               # and clearance by name, on top of the aggregate worst-case
                               # numbers, so a future change that regresses it specifically is
                               # visible directly rather than only as one more count in a list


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
        flyover3d_path.camera_pose_at needs for every frame.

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


def build_occupancy_grid(bbox_min: tuple, bbox_max: tuple, n_cols: int, n_rows: int,
                         row_span_fraction: float = OCCUPANCY_ROW_SPAN_FRACTION) -> list:
    """A `flyover3d_footprint.solid_long_axis_band`-ready occupancy grid: `n_rows` by `n_cols`
    booleans, True where a straight-down raycast from well above `bbox_max`'s own top finds the
    real decimated mesh, sampled along the bounding box's own full long axis (the columns) but
    only the centred `row_span_fraction` of its short axis (the rows): requiring every row of the
    bounding box's own FULL cross-track width to be solid is far stricter than any beat's own
    camera actually needs (REEF_EYE_HEIGHT_FRACTION frames a window far narrower than short_extent
    itself; even TOPDOWN_HEIGHT_SHORT_FRACTION's own margin is built against raggedness, not
    against every row of the box being literally occupied), and on a real, irregularly-shaped
    reef (never a perfect rectangle) it left almost nothing solid (confirmed directly: a real
    check render against MRS_T1_2023ann found a band covering under 10 percent of the survey's
    own length, T20261104-171356 round 7, which recentred the whole path onto an arbitrary, badly
    off-centre sliver and put real black back in six of seven check frames). A narrower, centred
    row span is both the geometrically honest criterion (what the tightest camera position in
    this path actually needs to see) and the one that is not so strict a ragged real shape fails
    it almost everywhere."""
    bpy.context.view_layer.update()  # the decimate modifier was just applied; make sure the
                                     # depsgraph below evaluates the resulting mesh, not a stale one
    depsgraph = bpy.context.evaluated_depsgraph_get()
    start_z = bbox_max[2] + RAYCAST_CLEARANCE_M
    long_axis_is_x = (bbox_max[0] - bbox_min[0]) >= (bbox_max[1] - bbox_min[1])
    row_margin = (1.0 - row_span_fraction) / 2.0
    grid = []
    for row in range(n_rows):
        row_values = []
        row_frac = row_margin + row_span_fraction * (row + 0.5) / n_rows
        for col in range(n_cols):
            col_frac = (col + 0.5) / n_cols
            if long_axis_is_x:
                x = bbox_min[0] + (bbox_max[0] - bbox_min[0]) * col_frac
                y = bbox_min[1] + (bbox_max[1] - bbox_min[1]) * row_frac
            else:
                x = bbox_min[0] + (bbox_max[0] - bbox_min[0]) * row_frac
                y = bbox_min[1] + (bbox_max[1] - bbox_min[1]) * col_frac
            row_values.append(_raycast_down(depsgraph, x, y, start_z) is not None)
        grid.append(row_values)
    return grid


def sample_terrain_profile(traverse_start: tuple, traverse_end: tuple, top_z: float,
                           n_samples: int) -> list:
    """(frac, local_z) pairs, `n_samples` long, `frac` from 0 (traverse_start) to 1
    (traverse_end): the real decimated mesh's own local elevation along the eye-level glide's
    own path, for flyover3d_path.camera_pose_at's own `terrain_profile` argument. A point with no
    hit (a gap in the mesh exactly on the centreline, rare but possible) falls back to `top_z`,
    the pre-round-7 behaviour, rather than leaving a hole in the profile."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    start_z = top_z + RAYCAST_CLEARANCE_M
    profile = []
    for i in range(n_samples):
        frac = i / (n_samples - 1) if n_samples > 1 else 0.0
        x = traverse_start[0] + (traverse_end[0] - traverse_start[0]) * frac
        y = traverse_start[1] + (traverse_end[1] - traverse_start[1]) * frac
        local_z = _raycast_down(depsgraph, x, y, start_z)
        profile.append((frac, local_z if local_z is not None else top_z))
    return profile


def _smoothed_terrain_profile(raw_profile: list) -> list:
    """`raw_profile` ((frac, local_z) pairs; see sample_terrain_profile), with local_z replaced
    by a running maximum then average (flyover3d_path.smooth_safety_bound, take_min=False) over
    TERRAIN_SMOOTH_WINDOW_SAMPLES neighbours: "a running maximum of the terrain height under and
    ahead of the camera, then a moving average, so the camera never dips into the reef and never
    bobs" (T20261104-171356, round 7). A centred window still looks ahead, by half its own width
    (see smooth_safety_bound's own docstring for why a forward-only window cannot give this same
    guarantee once the extreme and average steps compose)."""
    fracs = [frac for frac, _z in raw_profile]
    heights = [z for _frac, z in raw_profile]
    smoothed_heights = flyover3d_path.smooth_safety_bound(
        heights, TERRAIN_SMOOTH_WINDOW_SAMPLES, TERRAIN_SMOOTH_WINDOW_SAMPLES, take_min=False)
    return list(zip(fracs, smoothed_heights))


def build_bvh_trees(objects) -> list:
    """One mathutils.bvhtree.BVHTree per mesh object in `objects`, in world space (BVHTree.
    FromObject applies matrix_world itself, the same evaluated, decimated mesh render_frames
    itself draws): the fast, render-free structure every ray cast below tests against, built
    once and reused for every one of flyover3d_path.TOTAL_FRAMES frames, since the geometry never
    changes mid-path and a fresh BVH per frame would dominate this check's own runtime for no
    benefit ("All 2182 frames take seconds", T20261104-171356 round 7)."""
    depsgraph = bpy.context.evaluated_depsgraph_get()
    return [mathutils.bvhtree.BVHTree.FromObject(obj, depsgraph) for obj in objects]


def _multi_bvh_ray_cast(bvh_trees: list, origin: "mathutils.Vector",
                        direction: "mathutils.Vector") -> tuple:
    """(location, distance): the nearest hit, across every tree in `bvh_trees`, of a ray from
    `origin` toward `direction` (both world-space; `direction` need not be normalised), or
    (None, None) if every tree misses. More than one tree only ever arises from more than one
    mesh object in the delivered OBJ; the nearest hit across all of them is the one a render
    would actually show. `distance` matters as much as `location`: a hit closer than
    MIN_HIT_DISTANCE_M is one Blender's own near clip plane (CAMERA_CLIP_START_M) would discard,
    rendering as background even though this raw geometric test still calls it a hit
    (T20261104-171356 round 7, frame 522: every sample ray hit at 0.09 m, just inside the
    renderer's own 0.1 m default clip, which a distance-blind check could never see)."""
    best_location, best_distance = None, math.inf
    for bvh in bvh_trees:
        location, _normal, _index, distance = bvh.ray_cast(origin, direction)
        if location is not None and distance < best_distance:
            best_location, best_distance = location, distance
    return (best_location, best_distance) if best_location is not None else (None, None)


def _camera_basis(yaw_deg: float, pitch_deg: float) -> tuple:
    """(forward, right, up): the three unit world mathutils.Vectors of a camera at `yaw_deg` and
    `pitch_deg`, by the exact rotation _apply_pose itself builds (pitch about local X by
    90 - pitch_deg, then yaw about world Z; Blender's own un-rotated camera looks down local -Z
    with +X screen-right and +Y screen-up): a ray grid built from this basis always matches what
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
    RAY_GRID_EDGE_SAMPLES points along each of its four edges (T20261104-171356 round 7's own
    coverage check: "a 9 x 9 grid plus 17 points along each frame edge"), so a corner or a thin
    sliver the coarser interior grid alone could straddle is still caught.

    Raises:
        ValueError: pose.shift_y is not exactly 0.0 (every pose this package ever produces keeps
            it there; see CameraPose3D's own docstring). This grid has no lens-shift term, so a
            nonzero shift would silently check the wrong region of the frame rather than raise.
    """
    if pose.shift_y != 0.0:
        raise ValueError(f"_frame_ray_directions has no lens-shift term; pose.shift_y must be "
                         f"0.0, got {pose.shift_y!r}")
    forward, right, up = _camera_basis(pose.yaw_deg, pose.pitch_deg)
    half_h_tan = math.tan(math.radians(flyover3d_path.CAMERA_FOV_DEG) / 2.0)
    half_v_tan = half_h_tan * flyover3d_path.ASPECT_HEIGHT_OVER_WIDTH

    def direction_at(u: float, v: float) -> "mathutils.Vector":
        """The world ray direction at screen position (u, v), each in [-1, 1]: u=-1 the left
        edge, u=1 the right edge, v=-1 the bottom edge, v=1 the top edge (screen space, matching
        _camera_basis's own +right/+up convention)."""
        return (forward + right * (u * half_h_tan) + up * (v * half_v_tan)).normalized()

    interior = [-1.0 + 2.0 * i / (RAY_GRID_INTERIOR_SIZE - 1) for i in range(RAY_GRID_INTERIOR_SIZE)]
    edge = [-1.0 + 2.0 * i / (RAY_GRID_EDGE_SAMPLES - 1) for i in range(RAY_GRID_EDGE_SAMPLES)]
    coords = [(u, v) for v in interior for u in interior]
    coords += [(u, -1.0) for u in edge] + [(u, 1.0) for u in edge]
    coords += [(-1.0, v) for v in edge] + [(1.0, v) for v in edge]
    return [direction_at(u, v) for u, v in coords]


def frame_coverage(bvh_trees: list, pose: "flyover3d_path.CameraPose3D",
                   min_hit_distance_m: float = MIN_HIT_DISTANCE_M) -> tuple:
    """(all_hit, hit_fraction): whether every ray _frame_ray_directions casts for `pose` lands on
    the real mesh at or beyond `min_hit_distance_m`, and what fraction did (for diagnostics when
    it is not every one): direct, per-ray evidence of "no black anywhere" at `pose`, never an
    inference from the camera path's own geometry. A hit closer than `min_hit_distance_m` counts
    as a miss, matching what the renderer itself would show (see _multi_bvh_ray_cast's own
    docstring for why distance matters as much as hit-or-miss)."""
    origin = mathutils.Vector((pose.x, pose.y, pose.z))
    directions = _frame_ray_directions(pose)
    hits = 0
    for direction in directions:
        _location, distance = _multi_bvh_ray_cast(bvh_trees, origin, direction)
        if distance is not None and distance >= min_hit_distance_m:
            hits += 1
    return hits == len(directions), hits / len(directions)


def local_clearance_m(bvh_trees: list, pose: "flyover3d_path.CameraPose3D") -> "float | None":
    """`pose`'s own height above the real mesh directly beneath it (a straight-down ray from its
    position), or None if that ray misses entirely. Dollying toward a look-at point moves the
    camera along its own view ray, not straight down, so dolly-in can reduce this even though it
    never changes where the camera looks (T20261104-171356 round 7, frame 522: a dolly-only
    correction pulled the camera 0.55 m below the model's own top, into the relief)."""
    origin = mathutils.Vector((pose.x, pose.y, pose.z))
    _location, distance = _multi_bvh_ray_cast(bvh_trees, origin, mathutils.Vector((0.0, 0.0, -1.0)))
    return distance


def frame_is_safe_and_full(bvh_trees: list, pose: "flyover3d_path.CameraPose3D") -> bool:
    """True exactly when frame_coverage's own all_hit holds for `pose` AND local_clearance_m
    clears MIN_LOCAL_CLEARANCE_M: the one combined acceptance test every correction step below
    uses, so neither criterion can be satisfied by silently breaking the other."""
    all_hit, _fraction = frame_coverage(bvh_trees, pose)
    clearance = local_clearance_m(bvh_trees, pose)
    return all_hit and clearance is not None and clearance >= MIN_LOCAL_CLEARANCE_M


def find_look_at_point(bvh_trees: list, pose: "flyover3d_path.CameraPose3D") -> "tuple | None":
    """The world (x, y, z) point this pose's own forward (frame-centre) ray hits on the real
    mesh, or None if that ray misses entirely (open water dead ahead, or past the model's own
    edge): the point find_dolly_factor dollies the camera toward."""
    origin = mathutils.Vector((pose.x, pose.y, pose.z))
    forward, _right, _up = _camera_basis(pose.yaw_deg, pose.pitch_deg)
    hit, _distance = _multi_bvh_ray_cast(bvh_trees, origin, forward)
    return (hit.x, hit.y, hit.z) if hit is not None else None


def find_dolly_factor(bvh_trees: list, pose: "flyover3d_path.CameraPose3D",
                      look_at_world: tuple, upper_bound: float = 1.0) -> float:
    """The largest dolly factor in [DOLLY_FACTOR_FLOOR, `upper_bound`] at which `pose`, dollied
    toward `look_at_world` (flyover3d_path.dolly_toward_look_at), is full and safe
    (frame_is_safe_and_full: every ray hits at or beyond MIN_HIT_DISTANCE_M, and the camera
    clears MIN_LOCAL_CLEARANCE_M above the terrain beneath it), found by bisection: dollying in
    only ever shrinks the frame's own footprint on the ground around the same look-at point, so a
    dolly factor already found safe and full stays that way at every smaller one tried after it
    (every value this bisection accepts as `lo` is one frame_is_safe_and_full itself called true,
    never an untested midpoint).

    `upper_bound` (1.0, the default) lets a caller re-tighten a factor a later step already
    lowered once, rather than re-opening the search above a bound already accepted: see
    compute_pitch_and_dolly_correction's own second pass, which exists because dollying in is not,
    in fact, a perfect guarantee of monotonic coverage on every real, ragged mesh shape (confirmed
    directly, not merely a theoretical worry: T20261104-171356 round 7's own first raycast-check
    on a real survey found 27 of 2182 frames one or two rays short of full at the smoothed factor
    their own neighbours' numbers alone would suggest was safe).

    Returns `upper_bound` immediately when `pose` dollied to it is already safe and full (the
    common case away from a ragged edge), and DOLLY_FACTOR_FLOOR when even the closest dolly this
    package ever applies is not enough (a sign the raw pose's own look-at point is not well
    placed, which more dollying cannot fix on its own; find_pitch_and_dolly_correction tilts the
    camera toward straight down before ever reaching this point, which is usually enough on its
    own)."""
    pose_at_upper = pose if upper_bound >= 1.0 else flyover3d_path.dolly_toward_look_at(
        pose, look_at_world, upper_bound)
    if frame_is_safe_and_full(bvh_trees, pose_at_upper):
        return upper_bound
    lo, hi = DOLLY_FACTOR_FLOOR, upper_bound
    floor_pose = flyover3d_path.dolly_toward_look_at(pose, look_at_world, lo)
    if not frame_is_safe_and_full(bvh_trees, floor_pose):
        return DOLLY_FACTOR_FLOOR
    while hi - lo > DOLLY_BISECTION_TOLERANCE:
        mid = (lo + hi) / 2.0
        candidate = flyover3d_path.dolly_toward_look_at(pose, look_at_world, mid)
        if frame_is_safe_and_full(bvh_trees, candidate):
            lo = mid
        else:
            hi = mid
    return lo


def find_pitch_and_dolly_correction(bvh_trees: list, pose: "flyover3d_path.CameraPose3D") -> tuple:
    """(pitch_deg, dolly_factor, look_at_world): one frame's own correction, pitch first and
    dolly only after (Lauren, T20261104-171356, round 7, frame 522: a dolly-only correction pulled
    the camera 0.55 m below the model's own top, into the relief, because dolly alone has no floor
    on how close it may approach; tilting the view down toward straight-down first shortens the
    shallowest ray's own reach without moving the camera at all, which usually restores full, safe
    coverage with no dolly-in needed; dolly only finishes what tilting at pitch 90 alone could
    not).

    Returns `(pose.pitch_deg, 1.0, None)` unchanged when the raw pose is already full and safe
    (frame_is_safe_and_full): the common case. Otherwise bisects the smallest pitch increase
    toward 90 (straight down) that becomes full and safe, position held fixed; if even pitch 90 at
    the original position is not enough, dollies in (find_dolly_factor) at pitch 90 instead, using
    a look-at point measured at that final pitch (changing pitch changes the forward ray, so an
    earlier look-at point no longer applies). The returned look_at_world is None exactly when no
    dolly was needed (dolly_factor is 1.0) or the final pitch's own forward ray missed the mesh
    entirely.
    """
    if frame_is_safe_and_full(bvh_trees, pose):
        return pose.pitch_deg, 1.0, None
    nadir_pose = replace(pose, pitch_deg=90.0)
    if not frame_is_safe_and_full(bvh_trees, nadir_pose):
        nadir_look_at = find_look_at_point(bvh_trees, nadir_pose)
        if nadir_look_at is None:
            return 90.0, DOLLY_FACTOR_FLOOR, None
        return 90.0, find_dolly_factor(bvh_trees, nadir_pose, nadir_look_at), nadir_look_at
    lo_s, hi_s = 0.0, 1.0  # lo_s: known not safe and full (the raw pitch); hi_s: known safe (nadir)
    tolerance_s = PITCH_BISECTION_TOLERANCE_DEG / max(1.0, 90.0 - pose.pitch_deg)
    while hi_s - lo_s > tolerance_s:
        mid_s = (lo_s + hi_s) / 2.0
        candidate_pitch = pose.pitch_deg + (90.0 - pose.pitch_deg) * mid_s
        if frame_is_safe_and_full(bvh_trees, replace(pose, pitch_deg=candidate_pitch)):
            hi_s = mid_s
        else:
            lo_s = mid_s
    final_pitch = pose.pitch_deg + (90.0 - pose.pitch_deg) * hi_s
    return final_pitch, 1.0, None


def compute_pitch_and_dolly_correction(bvh_trees: list, bbox_min: tuple, bbox_max: tuple,
                                       footprint_band, terrain_profile) -> dict:
    """Every one of flyover3d_path.TOTAL_FRAMES frames' own raw pitch and dolly correction
    (find_pitch_and_dolly_correction), each smoothed independently
    (flyover3d_path.smooth_safety_bound: pitch with take_min=False, since a steeper, more nadir
    pitch is always at least as safe as a shallower one, the same reasoning terrain height uses;
    dolly with take_min=True, as before) so neither correction snaps frame to frame, without ever
    asking for less correction than any individual frame's own real requirement.

    A second pass then re-measures every frame's own coverage at its final, smoothed pitch (a
    fresh look-at point, since changing pitch changes the forward ray) and tightens (never
    loosens) the dolly factor alone if that is not yet enough: smoothing only guarantees
    smoothed[i] is at least as safe as raw[i], and raw[i] was only ever verified safe AT raw[i]
    itself, not at every value smoothing might land on, which assumes the correction is a perfect,
    universal guarantee of improving coverage; T20261104-171356 round 7's own first raycast-check
    on a real survey found that assumption false for a small minority of frames. Pitch itself
    needs no second-pass tightening: smoothed_pitches[i] >= raw_pitches[i] already, by
    smooth_safety_bound's own proof, so no frame ever needs to tilt down further than smoothing
    already gives it.

    Returns:
        {"smoothed_pitches": [float] * TOTAL_FRAMES, "smoothed_factors": [float] * TOTAL_FRAMES,
        "look_at_points": [tuple or None] * TOTAL_FRAMES, "frames_without_a_look_at_point": [int],
        "frames_tightened_in_second_pass": [int]}: "look_at_points" holds each frame's own
        look-at point AT ITS FINAL SMOOTHED PITCH (re-measured in the second pass), ready for
        _corrected_pose_at to dolly toward directly. "frames_without_a_look_at_point" lists any
        frame whose own forward ray missed the mesh entirely even at its final pitch, which no
        amount of dollying can fix; raycast_coverage_check and this module's own main() surface it
        directly rather than silently leaving that frame uncorrected. The last key lists every
        frame the second pass above actually had to tighten.
    """
    raw_pitches, raw_factors = [], []
    for frame_index in range(flyover3d_path.TOTAL_FRAMES):
        t_s = frame_index / flyover3d_path.FPS
        pose = flyover3d_path.camera_pose_at(t_s, bbox_min, bbox_max, footprint_band=footprint_band,
                                             terrain_profile=terrain_profile)
        pitch, factor, _look_at = find_pitch_and_dolly_correction(bvh_trees, pose)
        raw_pitches.append(pitch)
        raw_factors.append(factor)
    smoothed_pitches = flyover3d_path.smooth_safety_bound(
        raw_pitches, PITCH_SMOOTH_WINDOW_FRAMES, PITCH_SMOOTH_WINDOW_FRAMES, take_min=False)
    smoothed_factors = flyover3d_path.smooth_safety_bound(
        raw_factors, DOLLY_SMOOTH_WINDOW_FRAMES, DOLLY_SMOOTH_WINDOW_FRAMES, take_min=True)

    look_at_points, frames_without_look_at, frames_tightened = [], [], []
    for frame_index in range(flyover3d_path.TOTAL_FRAMES):
        t_s = frame_index / flyover3d_path.FPS
        pose = flyover3d_path.camera_pose_at(t_s, bbox_min, bbox_max, footprint_band=footprint_band,
                                             terrain_profile=terrain_profile)
        pitched_pose = replace(pose, pitch_deg=smoothed_pitches[frame_index])
        factor = smoothed_factors[frame_index]
        if factor >= 1.0:
            look_at_points.append(None)  # no dolly needed: pitch alone (or nothing) sufficed
            continue
        look_at = find_look_at_point(bvh_trees, pitched_pose)
        if look_at is None:
            look_at_points.append(None)
            frames_without_look_at.append(frame_index)
            continue
        look_at_points.append(look_at)
        candidate = flyover3d_path.dolly_toward_look_at(pitched_pose, look_at, factor)
        if not frame_is_safe_and_full(bvh_trees, candidate):
            smoothed_factors[frame_index] = find_dolly_factor(
                bvh_trees, pitched_pose, look_at, upper_bound=factor)
            frames_tightened.append(frame_index)

    return {"smoothed_pitches": smoothed_pitches, "smoothed_factors": smoothed_factors,
           "look_at_points": look_at_points,
           "frames_without_a_look_at_point": frames_without_look_at,
           "frames_tightened_in_second_pass": frames_tightened}


def _corrected_pose_at(frame_index: int, bbox_min: tuple, bbox_max: tuple, footprint_band,
                       terrain_profile, correction: "dict | None"
                       ) -> "flyover3d_path.CameraPose3D":
    """camera_pose_at at `frame_index`'s own t_s, tilted to `correction`'s own smoothed pitch and
    dollied in by its own smoothed factor for that frame (flyover3d_path.dolly_toward_look_at)
    when one is available; the raw pose unchanged when `correction` is None (--no-footprint).
    Every render and every coverage check this module runs looks a frame's pose up through this
    one function, so none of them can drift out of sync with what the others show."""
    t_s = frame_index / flyover3d_path.FPS
    pose = flyover3d_path.camera_pose_at(t_s, bbox_min, bbox_max, footprint_band=footprint_band,
                                         terrain_profile=terrain_profile)
    if correction is None:
        return pose
    pitched_pose = replace(pose, pitch_deg=correction["smoothed_pitches"][frame_index])
    look_at = correction["look_at_points"][frame_index]
    factor = correction["smoothed_factors"][frame_index]
    if look_at is None or factor >= 1.0:
        return pitched_pose
    return flyover3d_path.dolly_toward_look_at(pitched_pose, look_at, factor)


def raycast_coverage_check(bvh_trees: list, bbox_min: tuple, bbox_max: tuple, footprint_band,
                           terrain_profile, correction: "dict | None") -> dict:
    """Every one of flyover3d_path.TOTAL_FRAMES frames' own corrected pose (_corrected_pose_at),
    checked for full, safe coverage by ray casting against the real mesh (frame_coverage,
    local_clearance_m), never by rendering: T20261104-171356 round 7's own fast verification,
    meant to run after every code change, not only before a render ("All 2182 frames take
    seconds, so run it after every change").

    Returns:
        {"frames_checked": int, "misses": [{"frame": int, "hit_fraction": float,
        "clearance_m": float or None}], "worst_hit_fraction": float, "worst_clearance_m": float}:
        `misses` is empty exactly when every frame is both full and safe.
    """
    misses = []
    worst_hit_fraction = 1.0
    worst_clearance = math.inf
    for frame_index in range(flyover3d_path.TOTAL_FRAMES):
        pose = _corrected_pose_at(frame_index, bbox_min, bbox_max, footprint_band, terrain_profile,
                                  correction)
        full, hit_fraction = frame_coverage(bvh_trees, pose)
        clearance = local_clearance_m(bvh_trees, pose)
        worst_hit_fraction = min(worst_hit_fraction, hit_fraction)
        if clearance is not None:
            worst_clearance = min(worst_clearance, clearance)
        safe = clearance is not None and clearance >= MIN_LOCAL_CLEARANCE_M
        if not full or not safe:
            misses.append({"frame": frame_index, "hit_fraction": hit_fraction,
                          "clearance_m": clearance})
    return {"frames_checked": flyover3d_path.TOTAL_FRAMES, "misses": misses,
           "worst_hit_fraction": worst_hit_fraction,
           "worst_clearance_m": worst_clearance if worst_clearance != math.inf else None}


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


def render_frames(bbox_min: tuple, bbox_max: tuple, frames_dir: Path, width: int, height: int,
                  samples: int, frame_indices, footprint_band=None, terrain_profile=None,
                  correction=None) -> None:
    """Render `frame_indices` (each a flyover3d_path frame index) into `frames_dir`.

    Every frame is a complete, independent Cycles CPU render; a camera and
    a minimal scene are set up once and reused, so only the pose and the
    render call change per frame. `footprint_band`, `terrain_profile` and `correction` pass
    straight through to _corrected_pose_at (see main's own build_occupancy_grid /
    sample_terrain_profile / compute_pitch_and_dolly_correction calls, which produce them from
    the real decimated mesh).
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
        pose = _corrected_pose_at(frame_index, bbox_min, bbox_max, footprint_band, terrain_profile,
                                  correction)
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


def measure_background_coverage(bbox_min: tuple, bbox_max: tuple, footprint_band=None,
                                terrain_profile=None, frame_step: int = 4,
                                correction=None) -> tuple:
    """(worst_fraction, worst_frame_index): a transparent-film render of every `frame_step`'th
    frame across the whole path, at COVERAGE_CHECK_WIDTH_PX by COVERAGE_CHECK_HEIGHT_PX and
    COVERAGE_CHECK_SAMPLES sample, reporting the largest fraction of background (a miss ray,
    alpha 0) pixels found in any one frame: direct, per-pixel evidence for "no black anywhere"
    (T20261104-171356, round 7), not an inference from the camera path's own geometry.
    `correction` (see compute_pitch_and_dolly_correction), when given, is applied through
    _corrected_pose_at exactly as render_frames applies it, so this check measures the same
    frames a real render would actually produce.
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
            pose = _corrected_pose_at(frame_index, bbox_min, bbox_max, footprint_band,
                                      terrain_profile, correction)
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
    parser.add_argument("--no-footprint", action="store_true", help="Skip occupancy-grid and "
                        "terrain-profile sampling (the raw bounding box's own full extent, no "
                        "terrain-following): for a fast debug or check-frame render where the "
                        "extra raycast pass is not worth its own cost.")
    parser.add_argument("--coverage-check", action="store_true", help="Instead of rendering real "
                        "frames, sweep the whole path at a tiny transparent-film resolution and "
                        "report the worst frame's own background fraction (see "
                        "measure_background_coverage); --coverage-check-frame-step controls how "
                        "dense the sweep is.")
    parser.add_argument("--coverage-check-frame-step", type=int, default=4, help="Check every "
                        "Nth frame during --coverage-check (4, the default, covers the whole "
                        "path in well under the time a real render takes).")
    parser.add_argument("--raycast-check", action="store_true", help="Instead of rendering or a "
                        "transparent-film sweep, check every one of flyover3d_path.TOTAL_FRAMES "
                        "frames' own corrected pose by casting rays against the real mesh (see "
                        "raycast_coverage_check): the fast, render-free verification meant to "
                        "run after every code change, not only before a render.")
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
    objects = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    bvh_trees = build_bvh_trees(objects)

    footprint_band = None
    terrain_profile = None
    correction = None
    if not args.no_footprint:
        grid = build_occupancy_grid(bbox_min, bbox_max, OCCUPANCY_GRID_COLS, OCCUPANCY_GRID_ROWS)
        try:
            candidate_band = flyover3d_footprint.solid_long_axis_band(grid)
            band_fraction = candidate_band[1] - candidate_band[0]
            if band_fraction < MIN_USABLE_BAND_FRACTION:
                print(f"WARNING: the solid band {candidate_band} covers only "
                     f"{band_fraction:.2f} of the long axis, under MIN_USABLE_BAND_FRACTION "
                     f"({MIN_USABLE_BAND_FRACTION}); framing from the full bounding box instead "
                     "rather than recentring the path on a small, possibly off-centre sliver",
                     flush=True)
            else:
                footprint_band = candidate_band
        except flyover3d_footprint.FootprintTooRaggedError as exc:
            print(f"WARNING: {exc}; framing from the full bounding box instead", flush=True)
        traverse_start, traverse_end = flyover3d_path.traverse_ends_for(bbox_min, bbox_max,
                                                                        footprint_band)
        raw_terrain_profile = sample_terrain_profile(traverse_start, traverse_end, bbox_max[2],
                                                     TERRAIN_PROFILE_SAMPLES)
        terrain_profile = _smoothed_terrain_profile(raw_terrain_profile)
        correction = compute_pitch_and_dolly_correction(bvh_trees, bbox_min, bbox_max,
                                                        footprint_band, terrain_profile)
        missing = correction["frames_without_a_look_at_point"]
        if missing:
            print(f"WARNING: {len(missing)} frame(s) had no forward-ray hit at all, so the "
                 f"correction could not finish on them (first few frame indices: {missing[:10]})",
                 flush=True)
        tightened = correction["frames_tightened_in_second_pass"]
        if tightened:
            print(f"NOTE: {len(tightened)} frame(s) needed a second-pass tightening beyond what "
                 f"smoothing alone gave them (first few frame indices: {tightened[:10]})",
                 flush=True)

    if args.coverage_check:
        worst_fraction, worst_frame = measure_background_coverage(
            bbox_min, bbox_max, footprint_band=footprint_band, terrain_profile=terrain_profile,
            frame_step=args.coverage_check_frame_step, correction=correction)
        print("RESULT " + json.dumps({"bbox_min": list(bbox_min), "bbox_max": list(bbox_max),
                                      "footprint_band": list(footprint_band) if footprint_band else None,
                                      "worst_background_fraction": worst_fraction,
                                      "worst_background_frame": worst_frame}), flush=True)
        return

    if args.raycast_check:
        result = raycast_coverage_check(bvh_trees, bbox_min, bbox_max, footprint_band,
                                        terrain_profile, correction)
        pin_frame = PINNED_REGRESSION_FRAME
        pin_pose = _corrected_pose_at(pin_frame, bbox_min, bbox_max, footprint_band,
                                      terrain_profile, correction)
        pin_full, pin_hit_fraction = frame_coverage(bvh_trees, pin_pose)
        pin_clearance = local_clearance_m(bvh_trees, pin_pose)
        print("RESULT " + json.dumps({"bbox_min": list(bbox_min), "bbox_max": list(bbox_max),
                                      "footprint_band": list(footprint_band) if footprint_band else None,
                                      "frames_checked": result["frames_checked"],
                                      "miss_count": len(result["misses"]),
                                      "misses": result["misses"][:20],
                                      "worst_hit_fraction": result["worst_hit_fraction"],
                                      "worst_clearance_m": result["worst_clearance_m"],
                                      "pinned_frame": pin_frame, "pinned_frame_full": pin_full,
                                      "pinned_frame_hit_fraction": pin_hit_fraction,
                                      "pinned_frame_clearance_m": pin_clearance}),
             flush=True)
        return

    if args.frame_list:
        frame_indices = [int(token) for token in args.frame_list.split(",") if token.strip()]
    else:
        frame_indices = list(range(args.frame_start, args.frame_end, args.frame_step))
    render_frames(bbox_min, bbox_max, frames_dir, args.width, args.height, args.samples,
                 frame_indices, footprint_band=footprint_band, terrain_profile=terrain_profile,
                 correction=correction)
    # One final, machine-readable line the caller parses instead of screen-scraping Blender's own
    # log output (which freely mixes in its own banners and warnings on the same stream).
    print("RESULT " + json.dumps({"bbox_min": list(bbox_min), "bbox_max": list(bbox_max),
                                  "frames_rendered": len(frame_indices),
                                  "footprint_band": list(footprint_band) if footprint_band else None}),
         flush=True)


if __name__ == "__main__":
    main()
