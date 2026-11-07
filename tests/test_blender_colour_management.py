"""
Module: tests/test_blender_colour_management.py
Purpose: Proves blender_flyover_render.py's own colour management (COLOUR_VIEW_TRANSFORM,
    TEXTURE_COLORSPACE; see that module's own docstring) is a literal passthrough of a texture's
    own sRGB colours, not Blender 5.2's default AgX tone curve: a known colour-patch chart (8-bit
    and 16-bit TIFF, tests/fixtures/colour_patch_chart.py), textured onto a flat quad, rendered
    top-down through the real render function (blender_flyover_render.main, the SAME entry point
    the real flyover render uses), with every patch's own rendered colour checked against the
    chart's own known value. Needs real Blender (bpy only exists inside its own interpreter), so
    this test shells out to it, the same way src/flyover.py's own _run_blender_render does; it
    skips, with a stated reason, when Blender is not found on this box.
Inputs: none beyond the chart this module generates itself.
Outputs: none outside tmp_path.
Environment: needs /snap/bin/blender (Blender 5.2 LTS), Pillow and tifffile (the last only to
    write the chart's own 16-bit TIFF variant, tests/fixtures/colour_patch_chart.py); skips with
    a stated reason otherwise. A real Cycles render, politely niced and CPU-only (nice 19,
    CUDA_VISIBLE_DEVICES empty), a few seconds per chart.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

# Pillow and tifffile live in the vicarius-tagfab environment, not in the desktop venv that
# tests/run_all_tests.sh uses by default; skip there instead of failing collection.
DEPENDENCY_SKIP_REASON = "needs Pillow and tifffile (the vicarius-tagfab environment)"
Image = pytest.importorskip("PIL.Image", reason=DEPENDENCY_SKIP_REASON)
pytest.importorskip("tifffile", reason=DEPENDENCY_SKIP_REASON)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent / "fixtures"))
import flyover3d_path as fp  # noqa: E402
from colour_patch_chart import (  # noqa: E402
    COLOUR_TOLERANCE_8BIT, GRID_COLS, GRID_ROWS, PATCHES, write_chart_quad_obj, write_chart_tiff,
)

BLENDER = "/snap/bin/blender"
BLENDER_RENDER_SCRIPT = str(Path(__file__).resolve().parent.parent / "src" / "blender_flyover_render.py")
RENDER_WIDTH_PX = 480
RENDER_HEIGHT_PX = 270
RENDER_SAMPLES = 4  # a flat, unlit emission surface has no light-transport noise to anti-alias
                    # away; a handful of samples is enough for clean pixel-level colour edges
RENDER_TIMEOUT_S = 120.0
QUAD_LONG_EXTENT_M = 3.0
QUAD_SHORT_EXTENT_M = 2.0

pytestmark = pytest.mark.skipif(not Path(BLENDER).exists(),
                                reason=f"needs real Blender at {BLENDER}")


def _patch_world_centre(patch, long_extent: float, short_extent: float) -> tuple:
    """The world (x, y) at `patch`'s own centre, given write_chart_quad_obj's own UV mapping
    (image row 0, the file's own top, lands at the quad's own high-Y edge)."""
    x = (patch.col + 0.5) / GRID_COLS * long_extent
    y = short_extent * (1.0 - (patch.row + 0.5) / GRID_ROWS)
    return x, y


def _render_chart_frame_zero(tmp_path: Path, bit_depth: int) -> Image.Image:
    """Write the chart (`bit_depth` TIFF) and its own quad OBJ, render frame 0 (the hold: a
    straight-down, contain-fit view of the whole quad) through the real
    blender_flyover_render.main, and return the rendered PNG as a Pillow image.

    Raises:
        AssertionError: Blender exits non-zero, or never prints the expected RESULT line.
    """
    texture_name = f"chart_{bit_depth}bit.tif"
    write_chart_tiff(tmp_path / texture_name, bit_depth)
    obj_path = tmp_path / f"chart_quad_{bit_depth}bit.obj"
    write_chart_quad_obj(obj_path, texture_name, QUAD_LONG_EXTENT_M, QUAD_SHORT_EXTENT_M)
    frames_dir = tmp_path / f"frames_{bit_depth}bit"
    frames_dir.mkdir()

    command = ["nice", "-n", "19", BLENDER, "--background", "--factory-startup", "-noaudio",
              "--python", BLENDER_RENDER_SCRIPT, "--", "--obj", str(obj_path), "--frames-dir",
              str(frames_dir), "--width", str(RENDER_WIDTH_PX), "--height", str(RENDER_HEIGHT_PX),
              "--samples", str(RENDER_SAMPLES), "--frame-list", "0"]
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    result = subprocess.run(command, capture_output=True, text=True, timeout=RENDER_TIMEOUT_S, env=env)
    assert result.returncode == 0, (
        f"blender exited {result.returncode} rendering the {bit_depth}-bit chart:\n"
        f"{result.stdout[-4000:]}\n{result.stderr[-4000:]}")
    result_line = next((line for line in reversed(result.stdout.splitlines())
                        if line.startswith("RESULT ")), None)
    assert result_line is not None, f"blender never printed a RESULT line:\n{result.stdout[-4000:]}"
    record = json.loads(result_line[len("RESULT "):])

    occupancy_extent = tuple(record["occupancy_extent"])
    z_top = record["z_top"]
    terrain_profile = tuple(z_top for _ in range(fp.TERRAIN_PROFILE_SAMPLE_COUNT))
    pose = fp.camera_pose_at(0.0, occupancy_extent, z_top, terrain_profile, fp.DEFAULT_DIVER_ALTITUDE_M)

    frame_path = frames_dir / "000000.png"
    assert frame_path.exists(), f"frame 0 was not written to {frames_dir}"
    image = Image.open(frame_path).convert("RGB")

    # Stash the pose and image size on the returned image so the caller can project each patch's
    # own world centre to a pixel without threading extra return values through every call site.
    image.flyover_pose = pose  # type: ignore[attr-defined]
    return image


@pytest.mark.parametrize("bit_depth", [8, 16])
def test_every_patch_renders_within_tolerance(tmp_path, bit_depth):
    """The coordinator's own named check: a known colour-patch chart (8-bit and 16-bit TIFF),
    rendered top-down through the real render function, must come back within
    COLOUR_TOLERANCE_8BIT (2 levels out of 255) on every patch. A real AgX-tone-mapped render
    (verified directly, before the fix in blender_flyover_render.py's own COLOUR_VIEW_TRANSFORM,
    TEXTURE_COLORSPACE and _set_standard_colour_management landed) fails this by dozens of levels
    on the saturated and near-white patches specifically, the same washed-out, cyan-shifted look
    the coordinator described in every real preview so far.
    """
    image = _render_chart_frame_zero(tmp_path, bit_depth)
    pose = image.flyover_pose
    width_px, height_px = image.size
    pixels = image.load()

    failures = []
    for patch in PATCHES:
        world_x, world_y = _patch_world_centre(patch, QUAD_LONG_EXTENT_M, QUAD_SHORT_EXTENT_M)
        u, v = fp._project_to_screen((pose.x, pose.y, pose.z), pose.yaw_deg, pose.pitch_deg,
                                     (world_x, world_y, 0.0))
        px = round((u + 1.0) / 2.0 * (width_px - 1))
        py = round((1.0 - v) / 2.0 * (height_px - 1))
        assert 0 <= px < width_px and 0 <= py < height_px, (
            f"patch ({patch.row}, {patch.col}) projects outside the frame at pixel ({px}, {py})")
        rendered_rgb = pixels[px, py]
        deviation = max(abs(rendered - expected) for rendered, expected in zip(rendered_rgb, patch.rgb))
        if deviation > COLOUR_TOLERANCE_8BIT:
            failures.append(f"patch ({patch.row},{patch.col}) expected {patch.rgb}, got "
                           f"{rendered_rgb} (pixel {px},{py}, max deviation {deviation})")
    assert not failures, f"{bit_depth}-bit chart: " + "; ".join(failures)
