"""
Module: src/flyover3d_simulate.py
Purpose: A pure-Python drawn simulation of the 3D flyover's camera choreography (round 11), for
    Lauren to review before any real Blender render: "simulate this with a drawing of a 10x(1-2)
    square. I will review that simulation." Feeds flyover3d_path.camera_pose_at an occupancy
    extent, its own highest surface point and a terrain profile, then draws each frame with
    Pillow, never with bpy: no Blender needed to review the choreography itself, only a real
    survey's own exact footprint later needs one. Defaults to a synthetic flat strip 10 m long
    and 1.5 m wide (STRIP_LONG_M, STRIP_SHORT_M, STRIP_Z_TOP; a flat terrain profile, since this
    strip has no real undulation to capture) when no real survey's own three are given.
    Round 13, Lauren (watching flyover3d_simulation_MRS_T1_2023ann_v2.mp4, built by feeding a
    real survey's own occupancy extent to the camera while the drawing stayed the synthetic
    strip underneath it): "off centre... just build it right." Every drawing function in this
    module now takes the SAME occupancy_extent and z_top simulate_frames feeds camera_pose_at
    (see build_frame's own docstring), so the drawn footprint and the one the camera flies can
    never disagree again, real survey or synthetic strip alike.
Inputs: none for the synthetic strip's own default shape; a real survey's own occupancy_extent,
    z_top and terrain_profile (simulate_frames, render_simulation) to simulate that survey
    instead.
Outputs: one MP4 at the path main() is given, two panels per frame (the simulated camera view,
    left; a top-down map of the footprint with the camera's own position, heading and field of
    view, right) over a caption naming the current part of the flight, the time, and the diver
    altitude the traverse is flying at.
Environment: needs numpy and Pillow (never bpy, never rasterio): this is reviewed by eye, long
    before any real survey's own mesh is involved.
"""
from __future__ import annotations

import math
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import flyover3d_path

# -- the synthetic strip: a flat 10 x 1.5 m rectangle, lying at z = 0 --------------------------
STRIP_LONG_M = 10.0
STRIP_SHORT_M = 1.5
STRIP_Z_TOP = 0.0

# MRS_T1_2023ann's own real, recorded diver altitude during the original survey dive: Voyager 2's
# step2 processing report (vicarius/_METADATA/3d/snapshots/MRS_T1_2023ann/step2/
# MRS_T1_2023ann_step2.pdf, page 2, "Flying altitude: 68.5 cm"), the scale-calibrated, real-world
# value (Voyager 1's own step1 report carries the same measurement before scale calibration, in
# Metashape's own arbitrary local units, 6.48 m, not a real distance). No VICARIUS-maintained
# structured file (the TCRMP 3D registry, row_facts.csv, the VIGIL manifest) carries this field;
# it exists only as this one PDF's own text, found by a direct search of Voyager 1 and Voyager 2's
# own code and outputs for this survey, not estimated or re-derived. Used here as the coordinator's
# own named fallback source ("use the MRS_T1_2023ann value if you found one, otherwise 1.0 m").
MRS_T1_2023ANN_DIVER_ALTITUDE_M = 0.685

# -- the strip's own markings: light grey, a centre line, a cross line and number at every ------
# metre, a green band at the start end (0 m), a red band at the far end (10 m)
STRIP_RGB = (165, 168, 162)
LINE_RGB = (90, 93, 88)
LINE_HALF_WIDTH_M = 0.015
START_BAND_RGB = (60, 150, 70)
END_BAND_RGB = (170, 60, 55)
END_BAND_WIDTH_M = 0.3
BACKGROUND_RGB = (0, 0, 0)

# -- the left panel: the simulated camera view, the same lens, aspect, fps and duration as the --
# real video; drawn at a lower internal resolution for speed, then scaled up to the real one, so
# a 2182-frame simulation finishes in minutes, not hours (a per-pixel Python raytrace at the full
# resolution would not)
CAMERA_VIEW_WIDTH_PX = 960
CAMERA_VIEW_HEIGHT_PX = 540
RAYTRACE_WIDTH_PX = 240
RAYTRACE_HEIGHT_PX = 135
CAMERA_CLIP_START_M = 0.02  # matches blender_flyover_render.CAMERA_CLIP_START_M (copied, never
                           # imported: one module's code never crosses another's clone, the same
                           # rule flyover.py's own module docstring states for to_display_uint8):
                           # a ray's own real 3D distance to its hit point closer than this reads
                           # as a miss, the same near-clip behaviour the real render's own camera has

# -- the right panel: a fixed top-down map of the whole strip -----------------------------------
MAP_WIDTH_PX = 480
MAP_HEIGHT_PX = 540
MAP_MARGIN_PX = 40
CAMERA_MARKER_RADIUS_PX = 6
CAMERA_HEADING_LENGTH_PX = 30
CAMERA_MARKER_RGB = (235, 200, 60)
FRUSTUM_OUTLINE_RGB = (235, 200, 60)
MAP_BACKGROUND_RGB = (25, 25, 28)

CAPTION_HEIGHT_PX = 56
CAPTION_RGB = (235, 235, 235)
PANEL_GAP_PX = 12
FONT_PATH = Path("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf")
METRE_LABEL_FONT_PX = 14
CAPTION_FONT_PX = 22


class FlyoverSimulateError(RuntimeError):
    """Raised when this module cannot produce the simulation (a missing font, a failed ffmpeg)."""


def strip_z_top_and_occupancy_extent() -> Tuple[float, tuple]:
    """(z_top, occupancy_extent): the synthetic strip's own two values, found the same way
    blender_flyover_render.compute_band_and_planes would for a real, perfectly solid, perfectly
    flat rectangular patch of reef (the occupancy extent is the strip's own full extent; z_top is
    its own flat height)."""
    return STRIP_Z_TOP, (0.0, STRIP_LONG_M, 0.0, STRIP_SHORT_M)


def strip_terrain_profile() -> tuple:
    """A constant-height terrain_profile at STRIP_Z_TOP, flyover3d_path.TERRAIN_PROFILE_SAMPLE_
    COUNT samples long: this strip is flat, with no real undulation for the traverse's own
    terrain-following to capture (a real survey's own profile, with real variation, comes from
    blender_flyover_render.py instead, which this pure-Python simulator never imports)."""
    return tuple(STRIP_Z_TOP for _ in range(flyover3d_path.TERRAIN_PROFILE_SAMPLE_COUNT))


def beat_name_at(t_s: float) -> str:
    """The current part of the flight's own plain-language name at `t_s` seconds into the loop,
    for the caption line: the same beat boundaries flyover3d_path.camera_pose_at uses, named for
    a person reading the simulation rather than for the module's own internal variables.
    """
    fp = flyover3d_path
    if t_s <= fp.TOPDOWN_START_S or t_s >= fp.TOTAL_DURATION_S:
        return "hold: the whole transect, top down"
    offset = t_s - fp.TOPDOWN_START_S
    f1 = fp.ORBIT_DOWN_S
    f2 = f1 + fp.TRAVERSE_S
    f3 = f2 + fp.FLY_UP_S
    f4 = f3 + fp.TOPDOWN_PASS_S
    f5 = f4 + fp.ORBIT_AROUND_S
    if offset <= f1:
        return "descending to the end-on view"
    if offset < f2:
        return "traverse: gliding the full length at diver altitude"
    if offset < f3:
        return "climbing back to top down"
    if offset < f4:
        return "second top-down pass"
    if offset < f5:
        return "orbit: one full turn, oblique"
    return "zoom return: arriving at the hold"


# -- the left panel: a per-pixel raytrace of the camera's own view of the flat strip -------------

def _frame_ray_grid(pose: "flyover3d_path.CameraPose3D", width_px: int, height_px: int
                    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(dx, dy, dz): width_px by height_px arrays, the world-space ray direction (unnormalised,
    matching blender_flyover_render._frame_ray_directions's own "unit forward progress" shape:
    forward plus a right and an up term) for every pixel of `pose`'s own view, the same lens
    (flyover3d_path.CAMERA_FOV_DEG) and aspect (flyover3d_path.ASPECT_HEIGHT_OVER_WIDTH) every
    real frame uses."""
    forward = flyover3d_path._forward_vector(pose.yaw_deg, pose.pitch_deg)
    right = flyover3d_path._right_vector(pose.yaw_deg)
    up = flyover3d_path._up_vector(pose.yaw_deg, pose.pitch_deg)
    half_h_tan = math.tan(math.radians(flyover3d_path.CAMERA_FOV_DEG) / 2.0)
    half_v_tan = half_h_tan * flyover3d_path.ASPECT_HEIGHT_OVER_WIDTH
    u = np.linspace(-half_h_tan, half_h_tan, width_px, dtype=np.float64)
    v = np.linspace(half_v_tan, -half_v_tan, height_px, dtype=np.float64)  # row 0 is the TOP
    u_grid, v_grid = np.meshgrid(u, v)
    dx = forward[0] + right[0] * u_grid + up[0] * v_grid
    dy = forward[1] + right[1] * u_grid + up[1] * v_grid
    dz = forward[2] + right[2] * u_grid + up[2] * v_grid
    return dx, dy, dz


def _classify_strip_colours(x: np.ndarray, y: np.ndarray, occupancy_extent: tuple
                            ) -> Tuple[np.ndarray, np.ndarray]:
    """(rgb, visible): `rgb` is x's own shape plus a trailing 3 (uint8), the drawn footprint's
    own colour at every (x, y) world point; `visible` is True where (x, y) falls inside
    `occupancy_extent` (x_min, x_max, y_min, y_max) at all, False elsewhere (background, drawn by
    the caller, never by this function). Inside the extent: a cross line at every integer metre
    of LOCAL distance from the extent's own near (x_min) end, the centre line, a green band at
    the start end, a red band at the far end, light grey otherwise; checked in that priority
    order, each one drawn over whatever came before it.

    Round 13, the coordinator: "Make the simulator draw exactly the footprint it passes to
    camera_pose_at... so the drawing can never disagree with the camera again." Before this, the
    whole simulator drew the synthetic STRIP_LONG_M by STRIP_SHORT_M rectangle unconditionally,
    while simulate_frames could ALREADY feed camera_pose_at an entirely different real survey's
    own occupancy_extent (MRS_T1_2023ann's own real footprint, round 13's own second simulation):
    the camera flew the real extent while the drawing stayed the synthetic one underneath it,
    visibly "off centre" (Lauren, watching v2) since the two no longer agreed on where the strip
    even was. `occupancy_extent` is now the one shape every drawing function in this module and
    the camera both read, so they cannot drift apart again.
    """
    x_min, x_max, y_min, y_max = occupancy_extent
    visible = (x >= x_min) & (x <= x_max) & (y >= y_min) & (y <= y_max)
    rgb = np.empty(x.shape + (3,), dtype=np.uint8)
    rgb[..., :] = STRIP_RGB
    centre_line = np.abs(y - (y_min + y_max) / 2.0) <= LINE_HALF_WIDTH_M
    rgb[centre_line] = LINE_RGB
    local_x = x - x_min  # 0 at the near (start) end, long_m at the far (end) end
    distance_to_metre = np.abs(local_x - np.round(local_x))
    cross_line = distance_to_metre <= LINE_HALF_WIDTH_M
    rgb[cross_line] = LINE_RGB
    start_band = local_x <= END_BAND_WIDTH_M
    rgb[start_band] = START_BAND_RGB
    end_band = x >= x_max - END_BAND_WIDTH_M
    rgb[end_band] = END_BAND_RGB
    return rgb, visible


def render_camera_view(pose: "flyover3d_path.CameraPose3D", occupancy_extent: tuple, z_top: float,
                       width_px: int = RAYTRACE_WIDTH_PX, height_px: int = RAYTRACE_HEIGHT_PX
                       ) -> np.ndarray:
    """A height_px by width_px by 3 uint8 array, `pose`'s own simulated view of the drawn
    footprint (`occupancy_extent`, flat at `z_top`): the same flat-plane raytrace
    blender_flyover_render's own real renderer draws over a real, textured mesh, simplified to
    one plane since this module's whole point is the camera's own choreography, not a photoreal
    render. A ray that points above the horizon, misses the footprint, or hits closer than
    CAMERA_CLIP_START_M reads as BACKGROUND_RGB, the same "no mesh here" the real render's own
    black world background means.
    """
    dx, dy, dz = _frame_ray_grid(pose, width_px, height_px)
    image = np.empty((height_px, width_px, 3), dtype=np.uint8)
    image[..., :] = BACKGROUND_RGB
    downward = dz < 0.0
    # t: how far along each (unnormalised) ray direction the footprint's own z = z_top plane is;
    # only meaningful where the ray points down at all (downward), else left at a harmless
    # placeholder (1.0) that the downward mask excludes from every later step anyway.
    t = np.where(downward, (z_top - pose.z) / np.where(downward, dz, -1.0), 1.0)
    ray_length = np.sqrt(dx * dx + dy * dy + dz * dz)
    real_distance = t * ray_length
    hit_x = pose.x + t * dx
    hit_y = pose.y + t * dy
    strip_rgb, on_strip = _classify_strip_colours(hit_x, hit_y, occupancy_extent)
    hits = downward & (t > 0.0) & (real_distance >= CAMERA_CLIP_START_M) & on_strip
    image[hits] = strip_rgb[hits]
    return image


def _metre_mark_label_positions(pose: "flyover3d_path.CameraPose3D", occupancy_extent: tuple,
                                z_top: float, width_px: int, height_px: int) -> list:
    """[(metre, x_px, y_px), ...]: every integer metre mark of LOCAL distance from
    `occupancy_extent`'s own near (x_min) end (0 to its own long_m) that projects inside `pose`'s
    own frame, at pixel coordinates in a `width_px` by `height_px` image (origin top-left,
    matching Pillow's own convention: u=-1 is x_px=0, v=1 (top) is y_px=0)."""
    x_min, x_max, y_min, y_max = occupancy_extent
    long_m = x_max - x_min
    positions = []
    for metre in range(int(long_m) + 1):
        world_point = (x_min + metre, (y_min + y_max) / 2.0, z_top)
        try:
            u, v = flyover3d_path._project_to_screen((pose.x, pose.y, pose.z), pose.yaw_deg,
                                                      pose.pitch_deg, world_point)
        except ValueError:
            continue  # behind the camera's own forward plane
        if abs(u) > 1.0 or abs(v) > 1.0:
            continue
        x_px = (u + 1.0) / 2.0 * width_px
        y_px = (1.0 - v) / 2.0 * height_px
        positions.append((metre, x_px, y_px))
    return positions


# -- the right panel: a fixed top-down map of the whole strip -----------------------------------

def _map_scale(occupancy_extent: tuple, width_px: int, height_px: int, margin_px: int) -> float:
    """Pixels per metre for the top-down map: the larger of what `occupancy_extent`'s own long_m
    and short_m each independently need to fit the available width and height, so the whole
    footprint is always visible (an orthographic contain fit, the map's own equivalent of the
    hold's own one)."""
    x_min, x_max, y_min, y_max = occupancy_extent
    available_w, available_h = width_px - 2 * margin_px, height_px - 2 * margin_px
    return min(available_w / (x_max - x_min), available_h / (y_max - y_min))


def _map_xy(world_x: float, world_y: float, occupancy_extent: tuple, scale: float, width_px: int,
           height_px: int) -> Tuple[float, float]:
    """(x_px, y_px): `(world_x, world_y)` on the top-down map, `occupancy_extent` centred, Y
    flipped (world +Y is drawn upward, matching how a map is read, not Pillow's own default
    downward +Y)."""
    x_min, x_max, y_min, y_max = occupancy_extent
    centre_x, centre_y = (x_min + x_max) / 2.0, (y_min + y_max) / 2.0
    x_px = width_px / 2.0 + (world_x - centre_x) * scale
    y_px = height_px / 2.0 - (world_y - centre_y) * scale
    return x_px, y_px


def frustum_ground_outline(pose: "flyover3d_path.CameraPose3D", z_top: float) -> list:
    """[(x, y), ...]: the world (x, y) points where `pose`'s own four frame-corner rays cross the
    footprint's own z = `z_top` plane, in the four-corner order (bottom-left, bottom-right,
    top-right, top-left) that traces the frustum's own outline as a closed quadrilateral. A
    corner ray that does not point downward at all, or that crosses the plane behind the camera,
    is left out (an unusual, oblique pose looking past the horizon), leaving a shorter, honestly
    incomplete outline rather than a fabricated point.
    """
    forward = flyover3d_path._forward_vector(pose.yaw_deg, pose.pitch_deg)
    right = flyover3d_path._right_vector(pose.yaw_deg)
    up = flyover3d_path._up_vector(pose.yaw_deg, pose.pitch_deg)
    half_h_tan = flyover3d_path._HALF_H_FOV_TAN
    half_v_tan = flyover3d_path._HALF_V_FOV_TAN
    outline = []
    for u, v in ((-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)):
        dx = forward[0] + right[0] * u * half_h_tan + up[0] * v * half_v_tan
        dy = forward[1] + right[1] * u * half_h_tan + up[1] * v * half_v_tan
        dz = forward[2] + right[2] * u * half_h_tan + up[2] * v * half_v_tan
        if dz >= 0.0:
            continue
        t = (z_top - pose.z) / dz
        if t <= 0.0:
            continue
        outline.append((pose.x + t * dx, pose.y + t * dy))
    return outline


def _map_box(world_x0: float, world_y0: float, world_x1: float, world_y1: float,
            occupancy_extent: tuple, scale: float, width_px: int, height_px: int) -> list:
    """[left, top, right, bottom] in map pixels for the world box (world_x0, world_y0) to
    (world_x1, world_y1), correctly ordered for ImageDraw.rectangle regardless of corner order:
    _map_xy flips Y (world +Y draws upward), so a world box's own "low" Y corner is NOT
    necessarily the box's own smaller pixel-Y corner, and PIL's own rectangle refuses a box
    whose second point is not the larger one on both axes."""
    x0_px, y0_px = _map_xy(world_x0, world_y0, occupancy_extent, scale, width_px, height_px)
    x1_px, y1_px = _map_xy(world_x1, world_y1, occupancy_extent, scale, width_px, height_px)
    return [min(x0_px, x1_px), min(y0_px, y1_px), max(x0_px, x1_px), max(y0_px, y1_px)]


def draw_top_down_map(pose: "flyover3d_path.CameraPose3D", occupancy_extent: tuple, z_top: float,
                      font, width_px: int = MAP_WIDTH_PX, height_px: int = MAP_HEIGHT_PX
                      ) -> Image.Image:
    """A `width_px` by `height_px` top-down map: the whole footprint (`occupancy_extent`, markings
    included), `pose`'s own position (a dot), heading (a short line from it), and the outline of
    what it sees on the footprint (frustum_ground_outline, a filled, translucent quadrilateral)."""
    x_min, x_max, y_min, y_max = occupancy_extent
    long_m = x_max - x_min
    image = Image.new("RGB", (width_px, height_px), MAP_BACKGROUND_RGB)
    draw = ImageDraw.Draw(image, "RGBA")
    scale = _map_scale(occupancy_extent, width_px, height_px, MAP_MARGIN_PX)

    draw.rectangle(_map_box(x_min, y_min, x_max, y_max, occupancy_extent, scale, width_px, height_px),
                   fill=(*STRIP_RGB, 255))
    for metre in range(int(long_m) + 1):
        top = _map_xy(x_min + metre, y_max, occupancy_extent, scale, width_px, height_px)
        bottom = _map_xy(x_min + metre, y_min, occupancy_extent, scale, width_px, height_px)
        draw.line([top, bottom], fill=(*LINE_RGB, 255), width=1)
    draw.rectangle(_map_box(x_min, y_min, x_min + END_BAND_WIDTH_M, y_max, occupancy_extent, scale,
                           width_px, height_px), fill=(*START_BAND_RGB, 255))
    draw.rectangle(_map_box(x_max - END_BAND_WIDTH_M, y_min, x_max, y_max, occupancy_extent, scale,
                           width_px, height_px), fill=(*END_BAND_RGB, 255))

    outline = frustum_ground_outline(pose, z_top)
    if len(outline) >= 3:
        pixel_outline = [_map_xy(x, y, occupancy_extent, scale, width_px, height_px) for x, y in outline]
        draw.polygon(pixel_outline, fill=(*FRUSTUM_OUTLINE_RGB, 70), outline=(*FRUSTUM_OUTLINE_RGB, 220))

    camera_px = _map_xy(pose.x, pose.y, occupancy_extent, scale, width_px, height_px)
    heading = flyover3d_path._forward_vector(pose.yaw_deg, 0.0)  # the camera's own horizontal
                                                                 # facing, pitch flattened out, so
                                                                 # the heading arrow is readable
                                                                 # from directly above even when
                                                                 # the real camera looks steeply down
    heading_length = math.hypot(heading[0], heading[1])
    if heading_length > 1e-9:
        heading_end = (camera_px[0] + heading[0] / heading_length * CAMERA_HEADING_LENGTH_PX,
                      camera_px[1] - heading[1] / heading_length * CAMERA_HEADING_LENGTH_PX)
        draw.line([camera_px, heading_end], fill=(*CAMERA_MARKER_RGB, 255), width=3)
    draw.ellipse([camera_px[0] - CAMERA_MARKER_RADIUS_PX, camera_px[1] - CAMERA_MARKER_RADIUS_PX,
                 camera_px[0] + CAMERA_MARKER_RADIUS_PX, camera_px[1] + CAMERA_MARKER_RADIUS_PX],
                fill=(*CAMERA_MARKER_RGB, 255))

    height_label = f"{pose.z - z_top:.2f} m above the footprint"
    draw.text((MAP_MARGIN_PX // 2, height_px - MAP_MARGIN_PX // 2 - CAPTION_FONT_PX), height_label,
             font=font, fill=(*CAPTION_RGB, 255))
    return image


# -- one full frame: the two panels, side by side, with the caption below -----------------------

def build_frame(pose: "flyover3d_path.CameraPose3D", occupancy_extent: tuple, z_top: float,
               t_s: float, diver_altitude_m: float, metre_font, caption_font) -> Image.Image:
    """One full simulation frame: the simulated camera view (left, CAMERA_VIEW_WIDTH_PX by
    CAMERA_VIEW_HEIGHT_PX), the top-down map (right), and a caption naming the current part of
    the flight, the time, and `diver_altitude_m` (the altitude the traverse is flying at), below
    both. `occupancy_extent` and `z_top` are the exact footprint `pose` was itself computed
    against (flyover3d_path.camera_pose_at's own first two shape inputs): round 13, Lauren
    (watching the MRS_T1_2023ann simulation that skipped this): "off centre... just build it
    right" (relayed by the coordinator as "make the simulator draw exactly the footprint it
    passes to camera_pose_at"). Passing one shape into both the camera and the drawing, never two
    separately-chosen ones, is what keeps that true by construction from here on.
    """
    raytraced = render_camera_view(pose, occupancy_extent, z_top)
    left = Image.fromarray(raytraced, mode="RGB").resize(
        (CAMERA_VIEW_WIDTH_PX, CAMERA_VIEW_HEIGHT_PX), Image.NEAREST)
    left_draw = ImageDraw.Draw(left)
    for metre, x_px, y_px in _metre_mark_label_positions(pose, occupancy_extent, z_top,
                                                          CAMERA_VIEW_WIDTH_PX, CAMERA_VIEW_HEIGHT_PX):
        label = str(metre)
        text_w = left_draw.textlength(label, font=metre_font)
        left_draw.text((x_px - text_w / 2.0, y_px - METRE_LABEL_FONT_PX / 2.0), label,
                       font=metre_font, fill=CAPTION_RGB)

    right = draw_top_down_map(pose, occupancy_extent, z_top, metre_font)

    total_width = CAMERA_VIEW_WIDTH_PX + PANEL_GAP_PX + MAP_WIDTH_PX
    total_height = max(CAMERA_VIEW_HEIGHT_PX, MAP_HEIGHT_PX) + CAPTION_HEIGHT_PX
    frame = Image.new("RGB", (total_width, total_height), BACKGROUND_RGB)
    frame.paste(left, (0, 0))
    frame.paste(right, (CAMERA_VIEW_WIDTH_PX + PANEL_GAP_PX, 0))

    draw = ImageDraw.Draw(frame)
    caption = (f"{beat_name_at(t_s)}   |   t = {t_s:5.2f} s   |   "
              f"diver altitude = {diver_altitude_m:.2f} m")
    draw.text((PANEL_GAP_PX, max(CAMERA_VIEW_HEIGHT_PX, MAP_HEIGHT_PX) + (CAPTION_HEIGHT_PX - CAPTION_FONT_PX) // 2),
             caption, font=caption_font, fill=CAPTION_RGB)
    return frame


def _font(size_px: int):
    """A DejaVu Sans Bold font at `size_px`.

    Raises:
        FlyoverSimulateError: the font file is not installed on this box.
    """
    try:
        return ImageFont.truetype(str(FONT_PATH), size_px)
    except OSError as exc:
        raise FlyoverSimulateError(f"the font {FONT_PATH} is not installed: {exc}") from exc


def simulate_frames(occupancy_extent: Optional[tuple] = None, z_top: Optional[float] = None,
                    terrain_profile: Optional[tuple] = None,
                    diver_altitude_m: float = MRS_T1_2023ANN_DIVER_ALTITUDE_M):
    """Yield one raw RGB24 frame (bytes) per flyover3d_path.TOTAL_FRAMES, in order, with the
    traverse flying at `diver_altitude_m` (the coordinator's own named default: MRS_T1_2023ann's
    own real, recorded altitude). `occupancy_extent`, `z_top` and `terrain_profile` default to
    the synthetic strip's own (strip_z_top_and_occupancy_extent, strip_terrain_profile) when left
    as None; passing a real survey's own three instead (round 13) drives the camera AND the
    drawing from that same real footprint, never a mismatched synthetic one underneath it (see
    build_frame's own docstring)."""
    if occupancy_extent is None or z_top is None:
        strip_z_top, strip_occupancy_extent = strip_z_top_and_occupancy_extent()
        occupancy_extent = strip_occupancy_extent if occupancy_extent is None else occupancy_extent
        z_top = strip_z_top if z_top is None else z_top
    if terrain_profile is None:
        terrain_profile = strip_terrain_profile()
    metre_font = _font(METRE_LABEL_FONT_PX)
    caption_font = _font(CAPTION_FONT_PX)
    for frame_index in range(flyover3d_path.TOTAL_FRAMES):
        t_s = frame_index / flyover3d_path.FPS
        pose = flyover3d_path.camera_pose_at(t_s, occupancy_extent, z_top, terrain_profile,
                                             diver_altitude_m)
        frame = build_frame(pose, occupancy_extent, z_top, t_s, diver_altitude_m, metre_font,
                           caption_font)
        yield frame.tobytes()


def _frame_size() -> Tuple[int, int]:
    """(width, height) of every frame build_frame produces: the two panels side by side, plus
    the caption's own height below the taller one."""
    return (CAMERA_VIEW_WIDTH_PX + PANEL_GAP_PX + MAP_WIDTH_PX,
           max(CAMERA_VIEW_HEIGHT_PX, MAP_HEIGHT_PX) + CAPTION_HEIGHT_PX)


def _write_frames(stdin, frames) -> None:
    """Write every raw RGB24 frame `frames` yields to `stdin`, then close it (mirrors flyover.
    py's own _write_frames exactly, for the same reason: a pipe's kernel buffer is far smaller
    than one frame, so this runs on its own thread while the caller waits with a timeout)."""
    try:
        for frame in frames:
            stdin.write(frame)
    except (BrokenPipeError, OSError):
        pass
    finally:
        try:
            stdin.close()
        except OSError:
            pass


def render_simulation(out_path, occupancy_extent: Optional[tuple] = None,
                      z_top: Optional[float] = None, terrain_profile: Optional[tuple] = None,
                      diver_altitude_m: float = MRS_T1_2023ANN_DIVER_ALTITUDE_M,
                      ffmpeg: str = "/usr/bin/ffmpeg", timeout_s: float = 1800.0) -> None:
    """Render every simulate_frames(`occupancy_extent`, `z_top`, `terrain_profile`,
    `diver_altitude_m`) frame to `out_path` as an H.264 MP4, at flyover3d_path.FPS, faststart
    (playable before fully downloaded). The three shape arguments default to the synthetic
    strip's own (see simulate_frames's own docstring) when left as None.

    Raises:
        FlyoverSimulateError: ffmpeg cannot be started, exits non-zero, or does not finish
            within `timeout_s`.
    """
    width, height = _frame_size()
    out_path = Path(out_path)
    try:
        out_path.parent.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise FlyoverSimulateError(f"the output folder {out_path.parent} could not be created: {exc}") from exc
    command = [ffmpeg, "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
              "-r", str(flyover3d_path.FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium",
              "-crf", "20", "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-loglevel", "error",
              str(out_path)]
    try:
        log_file = tempfile.TemporaryFile()
    except OSError as exc:
        raise FlyoverSimulateError(f"a temporary file for ffmpeg's log could not be opened: {exc}") from exc
    with log_file:
        try:
            proc = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=log_file)
        except OSError as exc:
            raise FlyoverSimulateError(f"ffmpeg ({ffmpeg}) could not be started: {exc}") from exc
        writer = threading.Thread(
            target=_write_frames,
            args=(proc.stdin, simulate_frames(occupancy_extent, z_top, terrain_profile,
                                              diver_altitude_m)),
            daemon=True)
        writer.start()
        try:
            proc.wait(timeout=timeout_s)
        except subprocess.TimeoutExpired as exc:
            proc.kill()
            proc.wait()
            writer.join(timeout=timeout_s)
            raise FlyoverSimulateError(f"ffmpeg did not finish within {timeout_s} seconds") from exc
        writer.join(timeout=timeout_s)
        if proc.returncode != 0:
            log_file.seek(0)
            raise FlyoverSimulateError(f"ffmpeg exited {proc.returncode}: {log_file.read().decode(errors='replace')}")
    if not out_path.exists() or out_path.stat().st_size == 0:
        raise FlyoverSimulateError(f"ffmpeg exited 0 but {out_path} is missing or empty")


if __name__ == "__main__":
    import sys
    if len(sys.argv) != 2:
        # No default: a trial video belongs in a dated folder of the module's scratch folder, with its card.
        print("usage: flyover3d_simulate.py <output.mp4>", file=sys.stderr)
        sys.exit(2)
    render_simulation(sys.argv[1])
    print(f"wrote {sys.argv[1]}")
