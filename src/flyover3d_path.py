"""
Module: src/flyover3d_path.py
Purpose: The 3D flyover's camera path, as pure geometry: given one survey's
    textured-model bounding box and a time in seconds, where the camera sits
    and which way it looks. Every timing, angle, and distance is a named
    constant below, so the whole path is one fixed schedule every survey
    plays through at its own scale (CLAUDE.md, Modules: named constants, no
    magic numbers). No bpy import here: this module is plain arithmetic
    (math and dataclasses only), so it loads and is testable under any
    interpreter, the same way flyover.py's own pure-Python helpers
    (readable id parsing, label wording) are.
Inputs: a frame time t_s in [0, TOTAL_DURATION_S], and the model's
    axis-aligned world bounding box (bbox_min, bbox_max), each an (x, y, z)
    triple in the survey's own local metres (Voyager 2's exported OBJ
    coordinate frame: Z is elevation, matching the orthomosaic's own grid,
    per ADR 0002's square, unrotated pixel; X and Y are the horizontal plan
    axes the orthomosaic's own pixel grid shares).
Outputs: CameraPose3D (world position, yaw and pitch in degrees, and a lens
    shift) for every t_s; always above the reef top with a clamped margin,
    never further outside either end of the transect than the start pose's
    own _Geometry.outside_distance(), and during the glide the camera's own
    forward gaze never overshoots past the transect's far end either
    (GLIDE_INSET_FRACTION). The pose at t_s=0 equals the pose at
    t_s=TOTAL_DURATION_S exactly (not merely close), so the rendered video
    loops with no visible seam.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

# -- the timeline: five beats, named and summed to the ruling's "60 to 90 seconds" ---------------
# Lauren's ruling (T20261104-171356): oblique diver's dive onto the transect, a slow glide along
# it with a few close immersive passes, a rise into a top-down flyover favouring the frame's top,
# then an eased return to the start pose so the file loops. Never the model's underside or back.

DIVE_IN_S = 12.0       # (a) descend from the outside approach pose into the oblique glide pose
GLIDE_S = 28.0         # (b) glide along the transect at the oblique angle, a few close passes
RISE_TURN_S = 10.0     # swivel from the oblique glide pose up into the top-down pose
TOPDOWN_S = 20.0       # (c) the top-down flyover back along the transect
RETURN_S = 10.0        # (d) ease back to the exact start pose so the loop closes
TOTAL_DURATION_S = DIVE_IN_S + GLIDE_S + RISE_TURN_S + TOPDOWN_S + RETURN_S  # 80.0s: "60 to 90"
FPS = 24
TOTAL_FRAMES = round(TOTAL_DURATION_S * FPS)

# -- beat boundaries, computed once -------------------------------------------------------------

_T_DIVE_END = DIVE_IN_S
_T_GLIDE_END = _T_DIVE_END + GLIDE_S
_T_RISE_END = _T_GLIDE_END + RISE_TURN_S
_T_TOPDOWN_END = _T_RISE_END + TOPDOWN_S
# _T_TOPDOWN_END + RETURN_S == TOTAL_DURATION_S

# -- camera angle, always looking down, never levelling out or looking up ------------------------

DIVE_PITCH_DEG = 38.0        # degrees below the horizon while diving and gliding: the ruling's "30 to 45"
TOPDOWN_PITCH_DEG = 90.0     # straight down for the top-down flyover
MIN_PITCH_DEG = DIVE_PITCH_DEG  # the shallowest the camera is ever allowed to look (never more level)

# -- camera position, as fractions of the transect's own long-axis extent ------------------------
# Every distance below is a fraction of long_extent (the bounding box's longer horizontal span),
# so one schedule fits the compact MRS_T1_2023ann and the roughly ten-times-longer MRS_T1_2025_pbl
# alike; only the clamp floors below are an absolute metre value, for a very short transect.

START_OUTSIDE_FRACTION = 0.22      # how far beyond the transect's near end the start/return pose sits
START_HEIGHT_FRACTION = 0.60       # its height above the reef top: high enough to see the whole site
GLIDE_HEIGHT_FRACTION = 0.16       # the oblique glide's base height above the reef top: low, immersive
# How far inset from each end of the transect the glide's own along-axis travel stays (a fraction
# of long_extent, the same units as `along`): at GLIDE_HEIGHT_FRACTION's height and DIVE_PITCH_DEG,
# the camera's forward gaze lands on the ground GLIDE_HEIGHT_FRACTION / tan(DIVE_PITCH_DEG) ahead of
# the camera's own position (0.205 at this module's own constants); without this inset, a camera
# whose own position has already reached the literal end of the transect looks past it into open
# water, and most of the frame goes empty (observed directly: a real frame at glide_frac 0.9 showed
# reef only in one corner). A margin above that exact reach (tests/test_flyover3d_path.py checks the
# real figure, not this rounded one) keeps a real stretch of reef ahead of the gaze at every point
# in the glide, including right at its own two ends where the close-pass dip is at its own 0, the
# tallest (so furthest-reaching) the glide's height ever is.
GLIDE_INSET_FRACTION = 0.24
CLOSE_PASS_DIP_FRACTION = 0.075    # how much lower the camera dips at each close pass's deepest point
N_CLOSE_PASSES = 3                 # close, immersive passes a diver would make during the glide
TOPDOWN_HEIGHT_FRACTION = 0.68     # the top-down flyover's height: high enough to frame the whole transect

# Absolute floors (metres), so a very short transect never asks for a height below what is
# physically sensible regardless of how small long_extent is.
MIN_HEIGHT_ABOVE_TOP_M = 0.35
MIN_OUTSIDE_M = 0.25

# "Never behind the model" is enforced by construction, not a separate clamp: every beat's own
# along-axis parameter stays within [0, 1] (the transect's own two ends) except the start/return
# pose, which uses exactly one fixed point, _Geometry.outside_distance() beyond the near end, and
# ease_in_out/._lerp never overshoot past the two points they interpolate between. Tests check
# this named property against that same outside_distance() value, the schedule's real ceiling.

# The top-down beat's lens shift, pushing the transect toward the top of the frame rather than
# centring it (the ruling's "favoring the top of the frame"); ramped in and out with the rest of
# the pose, never a hard cut. Blender's shift_y convention: positive moves the framed subject
# down the sensor, which (for a camera looking straight down a world with Y as the model's own
# cross axis) moves the subject's apparent position toward the top of the rendered frame.
TOPDOWN_FRAME_SHIFT_Y = 0.30

CAMERA_FOV_DEG = 62.0  # one fixed lens angle for the whole video, every beat, every survey


@dataclass(frozen=True)
class CameraPose3D:
    """One frame's camera placement, in the model's own local metres.

    Attributes:
        x, y, z: world position (the OBJ's own coordinate frame).
        yaw_deg: heading around world Z; 0 faces the transect's +long-axis
            direction, 180 the opposite, and it never changes mid-flight
            (the ruling's turn is a pitch swivel, never a spin around).
        pitch_deg: degrees below the horizon the camera looks (90 is
            straight down); always at least MIN_PITCH_DEG, so the horizon
            and the reef's underside are never in frame.
        shift_y: the lens's vertical sensor shift for this frame (0 outside
            the top-down beat).
        height_above_top_m: z minus the model's own top_z; kept alongside
            z (rather than recomputed from it) so ground_sampling_distance_m
            never needs the bounding box a second time.
    """

    x: float
    y: float
    z: float
    yaw_deg: float
    pitch_deg: float
    shift_y: float
    height_above_top_m: float


def ease_in_out(t: float) -> float:
    """Smoothstep easing: 0 at t=0, 1 at t=1, zero velocity at both ends (never a jerk cut).

    Example:
        >>> ease_in_out(0.0), round(ease_in_out(0.5), 3), ease_in_out(1.0)
        (0.0, 0.5, 1.0)
    """
    t = min(1.0, max(0.0, t))
    return t * t * (3.0 - 2.0 * t)


def _lerp(a: float, b: float, frac: float) -> float:
    """`a` at frac=0, `b` at frac=1, linear in between. frac is clamped to [0, 1]."""
    frac = min(1.0, max(0.0, frac))
    return a + (b - a) * frac


def _close_pass_dip(frac_along_glide: float) -> float:
    """The extra downward dip (0 or more) at `frac_along_glide` (0 to 1) into the glide beat.

    N_CLOSE_PASSES evenly spaced dips, each a half sine lobe (0 at its own
    edges, 1 at its centre) so every pass eases in and out rather than
    snapping; frac_along_glide values between passes return exactly 0.0.
    """
    frac_along_glide = min(1.0, max(0.0, frac_along_glide))
    span = 1.0 / N_CLOSE_PASSES
    index = min(N_CLOSE_PASSES - 1, int(frac_along_glide / span))
    local = (frac_along_glide - index * span) / span
    return math.sin(local * math.pi)  # 0 at local=0 and local=1, 1 at local=0.5


class _Geometry:
    """The one-time measurements a survey's bounding box gives the camera path.

    Attributes:
        long_extent: the bounding box's longer horizontal (X or Y) span, in
            metres; every distance in this module scales from it.
        short_extent: the other horizontal span.
        top_z: the bounding box's own top (the highest reef point the
            camera must always clear).
        center_cross: the box's midpoint along the cross (short) axis; the
            camera never drifts off this centreline.
        near_end, far_end: the long axis's two ends (near_end is where the
            dive starts and the loop returns to).
    """

    def __init__(self, bbox_min: tuple, bbox_max: tuple):
        """Derive every measurement this module's beats need from one survey's world bounding box."""
        extents = (bbox_max[0] - bbox_min[0], bbox_max[1] - bbox_min[1])
        self.long_axis_is_x = extents[0] >= extents[1]
        self.long_extent = max(extents) if max(extents) > 0 else 1.0  # guards a degenerate point
        self.short_extent = min(extents)
        self.top_z = bbox_max[2]
        if self.long_axis_is_x:
            self.near_end, self.far_end = bbox_min[0], bbox_max[0]
            self.center_cross = (bbox_min[1] + bbox_max[1]) / 2.0
        else:
            self.near_end, self.far_end = bbox_min[1], bbox_max[1]
            self.center_cross = (bbox_min[0] + bbox_max[0]) / 2.0

    def height_above_top(self, fraction: float) -> float:
        """`fraction` of long_extent above top_z, floored at MIN_HEIGHT_ABOVE_TOP_M."""
        return max(MIN_HEIGHT_ABOVE_TOP_M, fraction * self.long_extent)

    def outside_distance(self) -> float:
        """How far outside near_end the start/return pose sits, floored at MIN_OUTSIDE_M."""
        return max(MIN_OUTSIDE_M, START_OUTSIDE_FRACTION * self.long_extent)

    def point_along(self, s: float) -> float:
        """The long-axis world coordinate at s=0 (near_end) to s=1 (far_end); s may go outside
        [0, 1] for the outside start/return pose."""
        return self.near_end + s * (self.far_end - self.near_end)

    def to_world(self, along: float, cross: float, z: float) -> tuple:
        """(along, cross, z) in path space mapped onto this survey's real (x, y, z)."""
        if self.long_axis_is_x:
            return along, cross, z
        return cross, along, z

    @property
    def travel_sign(self) -> float:
        """+1 when the long axis runs from near_end to far_end in increasing world coordinate,
        -1 otherwise; yaw_deg=0 always means "facing from near_end toward far_end" regardless of
        which world axis that is or which direction it increases in."""
        return 1.0 if self.far_end >= self.near_end else -1.0


def _pose_in_path_space(t_s: float, geo: _Geometry) -> tuple:
    """(along, cross, height_above_top, pitch_deg, shift_y) at `t_s`, before the world mapping.

    `along` is in the same units point_along expects (0 at the near end, 1
    at the far end); `cross` and height_above_top are metres.
    """
    start_along = -geo.outside_distance() / geo.long_extent
    start_height = geo.height_above_top(START_HEIGHT_FRACTION)
    start = (start_along, geo.center_cross, start_height, DIVE_PITCH_DEG, 0.0)
    # The glide itself never reaches the transect's literal ends (GLIDE_INSET_FRACTION), so the
    # oblique gaze always has real reef ahead of it, not open water past the edge.
    glide_near, glide_far = GLIDE_INSET_FRACTION, 1.0 - GLIDE_INSET_FRACTION

    if t_s <= _T_DIVE_END:
        glide_start_height = geo.height_above_top(GLIDE_HEIGHT_FRACTION)
        glide_start = (glide_near, geo.center_cross, glide_start_height, DIVE_PITCH_DEG, 0.0)
        frac = ease_in_out(t_s / DIVE_IN_S)
        return tuple(_lerp(a, b, frac) for a, b in zip(start, glide_start))

    if t_s <= _T_GLIDE_END:
        glide_frac = (t_s - _T_DIVE_END) / GLIDE_S
        along = _lerp(glide_near, glide_far, glide_frac)
        base_height = geo.height_above_top(GLIDE_HEIGHT_FRACTION)
        dip = geo.height_above_top(CLOSE_PASS_DIP_FRACTION) * _close_pass_dip(glide_frac)
        height = max(geo.height_above_top(0.0), base_height - dip)
        return (along, geo.center_cross, height, DIVE_PITCH_DEG, 0.0)

    if t_s <= _T_RISE_END:
        glide_end_height = geo.height_above_top(GLIDE_HEIGHT_FRACTION)
        glide_end = (glide_far, geo.center_cross, glide_end_height, DIVE_PITCH_DEG, 0.0)
        topdown_at_far = (1.0, geo.center_cross, geo.height_above_top(TOPDOWN_HEIGHT_FRACTION),
                          TOPDOWN_PITCH_DEG, TOPDOWN_FRAME_SHIFT_Y)
        frac = ease_in_out((t_s - _T_GLIDE_END) / RISE_TURN_S)
        return tuple(_lerp(a, b, frac) for a, b in zip(glide_end, topdown_at_far))

    if t_s <= _T_TOPDOWN_END:
        topdown_frac = (t_s - _T_RISE_END) / TOPDOWN_S
        along = _lerp(1.0, 0.0, topdown_frac)  # the top-down pass flies back toward the near end
        return (along, geo.center_cross, geo.height_above_top(TOPDOWN_HEIGHT_FRACTION),
               TOPDOWN_PITCH_DEG, TOPDOWN_FRAME_SHIFT_Y)

    topdown_at_near = (0.0, geo.center_cross, geo.height_above_top(TOPDOWN_HEIGHT_FRACTION),
                      TOPDOWN_PITCH_DEG, TOPDOWN_FRAME_SHIFT_Y)
    frac = ease_in_out(min(1.0, (t_s - _T_TOPDOWN_END) / RETURN_S))
    return tuple(_lerp(a, b, frac) for a, b in zip(topdown_at_near, start))


def camera_pose_at(t_s: float, bbox_min: tuple, bbox_max: tuple) -> CameraPose3D:
    """The camera's world pose at `t_s` seconds into the flyover of a model spanning
    `bbox_min` to `bbox_max` (each an (x, y, z) triple in the model's own metres).

    Raises:
        ValueError: for a negative time, or a bounding box with bbox_max
            below bbox_min on any axis.
    """
    if t_s < 0:
        raise ValueError(f"a flyover time must be 0 or more, got {t_s!r}")
    if any(bbox_max[i] < bbox_min[i] for i in range(3)):
        raise ValueError(f"bbox_max {bbox_max!r} is below bbox_min {bbox_min!r} on some axis")
    geo = _Geometry(bbox_min, bbox_max)
    along, cross, height_above_top, pitch_deg, shift_y = _pose_in_path_space(t_s, geo)
    world_x, world_y, _ = geo.to_world(geo.point_along(along), cross, 0.0)
    yaw_deg = 0.0 if geo.travel_sign > 0 else 180.0
    return CameraPose3D(x=world_x, y=world_y, z=geo.top_z + height_above_top, yaw_deg=yaw_deg,
                        pitch_deg=pitch_deg, shift_y=shift_y, height_above_top_m=height_above_top)


def frame_times() -> list:
    """Every frame's t_s, TOTAL_FRAMES long, evenly spaced over [0, TOTAL_DURATION_S)."""
    return [frame_index / FPS for frame_index in range(TOTAL_FRAMES)]


# A scale bar only means something when the camera looks straight down at the reef (Task W4: "a
# scale bar in the top-down parts"); during the oblique dive and glide, perspective stretches the
# ground distance non-uniformly across the frame, so no distance there is an honest "this many
# centimetres" caption. 89.5 catches the flat top-down beat itself plus the instant either ramp
# beat reaches pitch 90, and excludes every oblique frame (pitch capped at DIVE_PITCH_DEG=38).
SCALE_BAR_MIN_PITCH_DEG = 89.5


def ground_sampling_distance_m(pose: CameraPose3D, width_px: int, height_px: int) -> Optional[float]:
    """Metres per output pixel at `pose`'s own height, or None when `pose` is not top-down enough
    for a scale bar to mean anything (see SCALE_BAR_MIN_PITCH_DEG).

    The camera's fixed CAMERA_FOV_DEG applies to the render's wider side
    (Blender's AUTO sensor fit; width_px is always wider than height_px for
    this video), so the vertical ground coverage is the horizontal
    coverage scaled by the height-to-width pixel ratio; dividing by
    height_px gives the same metres-per-pixel either axis would. Uses
    pose.height_above_top_m, the camera's height above the reef surface
    itself, never pose.z (the model's own top_z is not 0 in a real
    survey's local coordinate frame).

    Example:
        >>> pose = CameraPose3D(x=0, y=0, z=9.0, yaw_deg=0, pitch_deg=90, shift_y=0,
        ...                     height_above_top_m=2.0)
        >>> round(ground_sampling_distance_m(pose, 1920, 1080), 5)
        0.00125
        >>> pose_oblique = CameraPose3D(x=0, y=0, z=9.0, yaw_deg=0, pitch_deg=38, shift_y=0,
        ...                             height_above_top_m=2.0)
        >>> ground_sampling_distance_m(pose_oblique, 1920, 1080) is None
        True
    """
    if pose.pitch_deg < SCALE_BAR_MIN_PITCH_DEG:
        return None
    coverage_width_m = 2.0 * pose.height_above_top_m * math.tan(math.radians(CAMERA_FOV_DEG) / 2.0)
    coverage_height_m = coverage_width_m * (height_px / width_px)
    return coverage_height_m / height_px
