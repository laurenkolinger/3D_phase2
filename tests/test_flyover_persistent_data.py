"""The flyover frame renderer keeps Blender's synced scene between frames.

Only the camera moves from frame to frame, so persistent render data lets Cycles skip the
per-frame scene rebuild. Measured on MRS_T1_2024ann at 1920 x 1080 with 32 threads on
2026-11-07: 2.38 s a frame without it, 0.47 s with it, and pixel-identical frames. Without it a
full flyover at eight renders at once ran past the batch's three-hour limit.
"""
from pathlib import Path

RENDER_SCRIPT = Path(__file__).resolve().parent.parent / "src" / "blender_flyover_render.py"


def test_the_frame_render_setup_keeps_persistent_data_on():
    """The function that sets up the frame renders turns on persistent render data."""
    source = RENDER_SCRIPT.read_text(encoding="utf-8")
    setup = source[source.index("scene.cycles.samples = samples"):]
    setup = setup[:setup.index("camera_data = bpy.data.cameras.new")]
    assert "scene.render.use_persistent_data = True" in setup
