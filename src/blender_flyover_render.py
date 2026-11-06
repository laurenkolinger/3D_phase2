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
    --samples (optional override).
Outputs: --frames-dir filled with one PNG per frame, named by a
    zero-padded frame index, one progress line on stdout per frame
    ("FRAME <index> <seconds>"), and a final "RESULT {json}" line
    (bbox_min, bbox_max, frames_rendered) flyover.py's own
    _run_blender_render parses instead of screen-scraping Blender's own
    log output; the process exits 0 on success. Any failure (a missing or
    unreadable OBJ, zero imported geometry, a missing font-free render
    path) raises, which Blender reports as a non-zero exit and a Python
    traceback on stderr for the caller to read back.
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
                  samples: int, frame_indices, footprint_band=None, terrain_profile=None) -> None:
    """Render `frame_indices` (each a flyover3d_path frame index) into `frames_dir`.

    Every frame is a complete, independent Cycles CPU render; a camera and
    a minimal scene are set up once and reused, so only the pose and the
    render call change per frame. `footprint_band` and `terrain_profile` pass straight through
    to flyover3d_path.camera_pose_at (see main's own build_occupancy_grid /
    sample_terrain_profile call, which produces them from the real decimated mesh).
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
    camera = bpy.data.objects.new("flyover_camera", camera_data)
    bpy.context.collection.objects.link(camera)
    scene.camera = camera

    for frame_index in frame_indices:
        t_s = frame_index / flyover3d_path.FPS
        pose = flyover3d_path.camera_pose_at(t_s, bbox_min, bbox_max,
                                             footprint_band=footprint_band,
                                             terrain_profile=terrain_profile)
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
                                terrain_profile=None, frame_step: int = 4) -> tuple:
    """(worst_fraction, worst_frame_index): a transparent-film render of every `frame_step`'th
    frame across the whole path, at COVERAGE_CHECK_WIDTH_PX by COVERAGE_CHECK_HEIGHT_PX and
    COVERAGE_CHECK_SAMPLES sample, reporting the largest fraction of background (a miss ray,
    alpha 0) pixels found in any one frame: direct, per-pixel evidence for "no black anywhere"
    (T20261104-171356, round 7), not an inference from the camera path's own geometry.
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
    camera = bpy.data.objects.new("flyover_coverage_camera", camera_data)
    bpy.context.collection.objects.link(camera)
    scene.camera = camera

    with tempfile.TemporaryDirectory(prefix="flyover3d_coverage_") as scratch:
        scratch_path = str(Path(scratch) / "frame.png")
        worst_fraction, worst_frame = 0.0, None
        for frame_index in range(0, flyover3d_path.TOTAL_FRAMES, frame_step):
            t_s = frame_index / flyover3d_path.FPS
            pose = flyover3d_path.camera_pose_at(t_s, bbox_min, bbox_max,
                                                 footprint_band=footprint_band,
                                                 terrain_profile=terrain_profile)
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

    footprint_band = None
    terrain_profile = None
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
        terrain_profile = sample_terrain_profile(traverse_start, traverse_end, bbox_max[2],
                                                 TERRAIN_PROFILE_SAMPLES)

    if args.coverage_check:
        worst_fraction, worst_frame = measure_background_coverage(
            bbox_min, bbox_max, footprint_band=footprint_band, terrain_profile=terrain_profile,
            frame_step=args.coverage_check_frame_step)
        print("RESULT " + json.dumps({"bbox_min": list(bbox_min), "bbox_max": list(bbox_max),
                                      "footprint_band": list(footprint_band) if footprint_band else None,
                                      "worst_background_fraction": worst_fraction,
                                      "worst_background_frame": worst_frame}), flush=True)
        return

    if args.frame_list:
        frame_indices = [int(token) for token in args.frame_list.split(",") if token.strip()]
    else:
        frame_indices = list(range(args.frame_start, args.frame_end, args.frame_step))
    render_frames(bbox_min, bbox_max, frames_dir, args.width, args.height, args.samples,
                 frame_indices, footprint_band=footprint_band, terrain_profile=terrain_profile)
    # One final, machine-readable line the caller parses instead of screen-scraping Blender's own
    # log output (which freely mixes in its own banners and warnings on the same stream).
    print("RESULT " + json.dumps({"bbox_min": list(bbox_min), "bbox_max": list(bbox_max),
                                  "frames_rendered": len(frame_indices),
                                  "footprint_band": list(footprint_band) if footprint_band else None}),
         flush=True)


if __name__ == "__main__":
    main()
