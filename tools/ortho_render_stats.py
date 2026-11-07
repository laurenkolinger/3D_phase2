#!/usr/bin/env python3
"""
Module: tools/ortho_render_stats.py
Purpose: Blender-side half of the colour-management verification in
    tests/test_blender_colour_management.py's own commit history (T20261106, round 12): an
    orthographic, straight-down, transparent-background render of a whole delivered survey
    model, through the real render path (src/blender_flyover_render.py's own import_and_prepare
    and _set_standard_colour_management, the SAME materials and colour management production
    rendering uses), at a real pixel width, with its own raw RGBA pixels kept rather than reduced
    to the single mean src/blender_flyover_render.compute_mean_surface_colour itself returns.
    Exists to compare against tools/read_ortho_stats.py's own reading of the SAME survey's own
    delivered orthomosaic: both are top-down, ground-area-weighted views of the same reef
    surface, unlike a flat per-pixel mean over the texture atlas (which also holds shaded
    crevices and vertical faces at equal per-texel weight, not comparable on its own).
Inputs: --obj (the delivered OBJ model), --width (render width in pixels; height follows the
    model's own aspect ratio), --out (the PNG path to write).
Outputs: one transparent-background RGBA PNG at --out; one "RESULT {json}" line ({"png": path}).
Environment: real Blender only (bpy exists only inside its own interpreter); run as
    `blender --background --factory-startup -noaudio --python tools/ortho_render_stats.py -- ...`,
    niced and CPU-only (nice 19, CUDA_VISIBLE_DEVICES empty) beside other work on this box.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import bpy

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import blender_flyover_render as render_mod  # noqa: E402


def render_ortho_png(bbox_min: tuple, bbox_max: tuple, width_px: int, out_path: str) -> None:
    """The same orthographic, transparent, straight-down render
    blender_flyover_render.compute_mean_surface_colour itself sets up (same camera type, same
    ortho_scale, same colour management), at `width_px` (height follows the model's own aspect
    ratio) instead of that function's own small MEAN_COLOUR_RESOLUTION_PX, saved to `out_path`
    rather than reduced to a single mean, so the caller can compute its own statistics.
    """
    scene = bpy.context.scene
    render_mod._set_standard_colour_management(scene)
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.use_denoising = False
    scene.cycles.samples = 16
    long_extent = bbox_max[0] - bbox_min[0]
    short_extent = bbox_max[1] - bbox_min[1]
    height_px = max(1, round(width_px * short_extent / long_extent))
    scene.render.resolution_x = width_px
    scene.render.resolution_y = height_px
    scene.render.resolution_percentage = 100
    scene.render.film_transparent = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.image_settings.color_mode = "RGBA"
    scene.world = bpy.data.worlds.new("ortho_stats_world")
    background = scene.world.node_tree.nodes["Background"]
    background.inputs["Color"].default_value = (0.0, 0.0, 0.0, 1.0)
    background.inputs["Strength"].default_value = 0.0

    camera_data = bpy.data.cameras.new("ortho_stats_camera")
    camera_data.type = "ORTHO"
    camera_data.ortho_scale = max(long_extent, short_extent) * 1.05
    camera = bpy.data.objects.new("ortho_stats_camera", camera_data)
    camera.location = ((bbox_min[0] + bbox_max[0]) / 2.0, (bbox_min[1] + bbox_max[1]) / 2.0,
                       bbox_max[2] + render_mod.RAYCAST_CLEARANCE_M)
    camera.rotation_mode = "QUATERNION"
    camera.rotation_quaternion = (1.0, 0.0, 0.0, 0.0)  # Blender's own un-rotated camera already
                                                       # looks straight down local -Z
    bpy.context.collection.objects.link(camera)
    scene.camera = camera

    scene.render.filepath = out_path
    bpy.ops.render.render(write_still=True)


def main() -> None:
    argv = sys.argv[sys.argv.index("--") + 1:]
    obj_path = argv[argv.index("--obj") + 1]
    width_px = int(argv[argv.index("--width") + 1])
    out_path = argv[argv.index("--out") + 1]

    bbox_min, bbox_max = render_mod.import_and_prepare(obj_path, render_mod.DECIMATE_TARGET_FACES_DEFAULT)
    render_ortho_png(bbox_min, bbox_max, width_px, out_path)

    print("RESULT " + json.dumps({"png": out_path}), flush=True)


if __name__ == "__main__":
    main()
