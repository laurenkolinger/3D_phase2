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
    shift) for every t_s; always above the reef top with a clamped margin.
    The pose at t_s=0 equals the pose at t_s=TOTAL_DURATION_S exactly (not
    merely close), so the rendered video loops with no visible seam.

The seven beats (Lauren, 2026-11-05 20:25 AST, replacing every earlier
camera-path ruling): (1) start top-down with the whole model filling the
frame; (2) orbit downward to reef eye level, a descending spiral, the reef
always in view; (3) traverse the model's full length at reef eye level,
looking along and down onto it; (4) fly back up; (5) a second top-down
pass along the length; (6) one orbit around the whole model at an oblique
angle looking down; (7) zoom out and return to the exact start pose so the
video loops seamlessly.

Travel direction (the one rule every survey follows the same way, per
Lauren's own instruction to write it down here and in the module docs):
always from the model's lower long-axis world coordinate toward the
higher one (_Geometry.near_world is bbox_min on the long axis,
far_world is bbox_max). No marker or manifest field available to this
module disambiguates a semantic "transect start" independent of the
model's own coordinates, so that richer rule is not implemented; this
coordinate-order rule is the sole rule, applied identically to every
survey, exactly as Lauren's own fallback describes it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

# -- the timeline: seven beats, named and summed close to "60 to 90 seconds", slow throughout -----

TOPDOWN_START_S = 5.0    # (1) hold on the whole model, top-down, before orbiting down
ORBIT_DOWN_S = 13.0      # (2) descending spiral from top-down to reef eye level
TRAVERSE_S = 20.0        # (3) fly the model's full length at reef eye level
FLY_UP_S = 8.0           # (4) rise from reef eye level back to a top-down pose
TOPDOWN_PASS_S = 13.0    # (5) a second top-down pass back along the length
ORBIT_AROUND_S = 13.0    # (6) one full orbit around the whole model, oblique, looking down
ZOOM_RETURN_S = 8.0      # (7) zoom out and ease back to the exact start pose, closing the loop
TOTAL_DURATION_S = (TOPDOWN_START_S + ORBIT_DOWN_S + TRAVERSE_S + FLY_UP_S + TOPDOWN_PASS_S
                    + ORBIT_AROUND_S + ZOOM_RETURN_S)  # 80.0s
FPS = 24
TOTAL_FRAMES = round(TOTAL_DURATION_S * FPS)

# -- beat boundaries, computed once -------------------------------------------------------------

_T1 = TOPDOWN_START_S
_T2 = _T1 + ORBIT_DOWN_S
_T3 = _T2 + TRAVERSE_S
_T4 = _T3 + FLY_UP_S
_T5 = _T4 + TOPDOWN_PASS_S
_T6 = _T5 + ORBIT_AROUND_S
# _T6 + ZOOM_RETURN_S == TOTAL_DURATION_S

# -- camera angle: always looking down, never levelling out or looking up -----------------------

REEF_EYE_PITCH_DEG = 38.0    # degrees below the horizon at reef eye level: Lauren's "30 to 45"
ORBIT_PITCH_DEG = 50.0       # the whole-model orbit's own oblique angle, steeper than reef eye level
TOPDOWN_PITCH_DEG = 90.0     # straight down
MIN_PITCH_DEG = REEF_EYE_PITCH_DEG  # the shallowest the camera is ever allowed to look

# -- camera height and orbit radius, as fractions of the transect's own long-axis extent ---------
# Every distance below is a fraction of long_extent (the bounding box's longer horizontal span),
# so one schedule fits a compact survey and a far longer one alike; only the metre floors are
# absolute, for a very short transect.

OVERVIEW_HEIGHT_FRACTION = 1.30     # height for "whole model fills the frame", top-down, with margin
REEF_EYE_HEIGHT_FRACTION = 0.10     # reef eye level: low and close, immersive
TOPDOWN_PASS_HEIGHT_FRACTION = 0.60 # the second top-down pass: frames the transect's width, not the whole site
ORBIT_AROUND_RADIUS_FRACTION = 0.90 # the whole-model orbit's distance from the model's own centre
ORBIT_AROUND_HEIGHT_FRACTION = 0.90 # the whole-model orbit's height above the reef top

# How far inset from each end of the transect the traverse's own travel stays (a fraction of
# long_extent): at REEF_EYE_HEIGHT_FRACTION's height and REEF_EYE_PITCH_DEG, the steepest ray the
# frame's own vertical field of view still reaches lands roughly 1.83 times the camera's own
# height ahead of it (the ray a quarter of the way down from the top of frame, the boundary this
# module's "reef fills the lower three quarters" target sets); 0.25 keeps a safety margin above
# the exact figure (0.183 at this module's own constants) so the oblique traverse never looks
# past the transect's own end into open water (T20261104-171356, round 2: "reef only in one
# corner of the frame").
TRAVERSE_INSET_FRACTION = 0.25

# The spiral descent's own bulge, perpendicular to the direction of travel, as a fraction of
# long_extent; zero at both ends of the beat (ease_in_out-weighted by a half sine), so the camera
# visibly curves around on its way down without the cost and risk of a literal multi-turn helix.
# Kept well inside short_extent / 2 in every real survey so the camera is never pushed out past
# the transect's own narrow width while still fairly high and not yet looking steeply down (a
# larger value, checked directly against a real render, swung the camera out over open water with
# the reef nowhere in the frame, T20261104-171356 round 3).
ORBIT_DOWN_BULGE_FRACTION = 0.08
# Below this fraction of ORBIT_DOWN_S's own progress, yaw is the safe direct interpolation (see
# _pose_in_beats); beyond it, yaw looks directly at centre_world, keeping the reef in view for the
# rest of the descent exactly as the ruling asks ("the reef always in view").
ORBIT_DOWN_YAW_BLEND_FRACTION = 0.12
# How much of ORBIT_AROUND_S eases from the previous beat's own pose into the orbit's own fixed
# radius, height and pitch, before the 360-degree sweep itself begins.
ORBIT_AROUND_EASE_FRACTION = 0.15

# Beat 6's own ease-in travels from traverse_start to orbit_entry, both on the straight line
# through centre_world that near_world, far_world and orbit_entry all share by construction (see
# _Geometry: orbit_entry sits at angle_to_near_deg, the angle to near_world, so it is on that same
# line), so the correct look-at-centre yaw is one constant value for the whole ease-in, not
# something to approach gradually. Only a short leading fraction still blends away from
# nadir_yaw_deg, matching beat 5's own ending orientation at s=0 for continuity (pitch is 90 there
# too, so yaw still means screen rotation, not look direction, for an instant). Spreading that
# blend across the whole ease-in, as an earlier version of this module did, swung yaw up to 135
# degrees off the correct angle at mid-ease-in and put the model out of frame entirely (a real
# rendered frame, T20261104-171356, round 6, confirmed directly against this module's own numbers
# before any render: centre_world fell outside the camera's own field of view from s=0.26 to
# s=0.67 of the ease-in).
ORBIT_ENTRY_YAW_BLEND_FRACTION = 0.12

# Beat 7's own zoom-out travels from orbit_entry to centre_world in a straight line, so the
# correct look-at-centre yaw is similarly one constant value for almost the whole beat; only a
# short trailing fraction blends toward nadir_yaw_deg, for continuity with the loop's own closing
# pose (pitch 90 there, where a look-at vector is undefined anyway: position reaches centre_world
# exactly as v reaches 1). The same mid-beat framing defect as ORBIT_ENTRY_YAW_BLEND_FRACTION's
# own docstring describes, confirmed the same way, for v from about 0.35 to 0.68.
ZOOM_RETURN_YAW_BLEND_FRACTION = 0.12

# Even with yaw exactly correct throughout (ORBIT_ENTRY_YAW_BLEND_FRACTION above), centre_world
# still fell just outside the camera's own vertical field of view early in beat 6's ease-in
# (confirmed directly against this module's own numbers, holding yaw at the ideal value and
# sweeping pitch alone): position moves toward orbit_entry, offsetting further from centre_world,
# faster than a plain lerp(90, ORBIT_PITCH_DEG, s) tilts the camera down to compensate. Raising s
# to this power before that lerp (s stays in [0, 1], so both ends are untouched: still exactly 90
# at s=0, still exactly ORBIT_PITCH_DEG at s=1) makes pitch leave 90 sooner without changing either
# endpoint, which closed the gap with comfortable margin (worst case 13.1 degrees of the 18.7
# available, versus 19.5, over budget, at the plain linear lerp this replaces).
ORBIT_ENTRY_PITCH_EASE_POWER = 0.6

MIN_HEIGHT_ABOVE_TOP_M = 0.35  # an absolute floor, so a very short transect never asks for a height
                              # below what is physically sensible regardless of how small long_extent is

CAMERA_FOV_DEG = 62.0  # one fixed lens angle for the whole video, every beat, every survey


@dataclass(frozen=True)
class CameraPose3D:
    """One frame's camera placement, in the model's own local metres.

    Attributes:
        x, y, z: world position (the OBJ's own coordinate frame).
        yaw_deg: heading around world Z, computed fresh for every frame by
            _yaw_facing (never a fixed 0/180 the way an earlier version of
            this module assumed): the camera's own forward direction after
            pitch alone, before any yaw, already points along world +Y
            (see _apply_pose's convention in blender_flyover_render.py),
            so a transect whose long axis is world X needs a non-zero yaw
            to actually face along it. Facing the wrong way without this
            was a real, found defect (T20261104-171356, round 3): the
            camera moved along the transect's own long axis while looking
            90 degrees away from its own direction of travel.
        pitch_deg: degrees below the horizon the camera looks (90 is
            straight down); always at least MIN_PITCH_DEG, so the horizon
            and the reef's underside are never in frame.
        shift_y: the lens's vertical sensor shift for this frame (always 0
            in this version; an earlier "favour the top of the frame"
            lens-shift ruling was superseded by Lauren's full camera-path
            redesign, T20261104-171356, 20:25 AST, which does not call
            for it).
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


def _lerp_point(a: tuple, b: tuple, frac: float) -> tuple:
    """The (x, y) point between `a` and `b` at `frac` (0 to 1), each axis independently."""
    return _lerp(a[0], b[0], frac), _lerp(a[1], b[1], frac)


def _lerp_angle_deg(a_deg: float, b_deg: float, frac: float) -> float:
    """The angle from `a_deg` toward `b_deg` at `frac` (0 to 1), always the short way around the
    circle (at most 180 degrees of travel), never a plain numeric lerp on the two raw degree
    values. Needed because two yaw values that are the same direction, or nearly so, can still be
    far apart as plain numbers (179 and -179 are 2 degrees apart as angles, 358 as numbers); a
    plain `_lerp` swings the long way around in that case. Found as a real, measured defect
    (T20261104-171356, round 6): beat 6's own leading yaw blend, fixed to a short fraction of the
    ease-in by ORBIT_ENTRY_YAW_BLEND_FRACTION, still swung through 90 and 0 degrees on its way
    from nadir_yaw_deg to the correct look-at angle, taking centre_world outside the camera's own
    field of view for part of that short span, confirmed directly against this module's own
    numbers (a 270-degree swing where the short way around is only 90).

    frac=0 and frac=1 return `a_deg` and `b_deg` exactly (never a wrapped equivalent such as
    -180.0 for 180.0): the two are the same angle for any sin/cos use, but not the same float, and
    this module's own loop-closure contract (the pose at t=0 equals the pose at
    TOTAL_DURATION_S exactly) compares CameraPose3D fields with plain equality.
    """
    if frac <= 0.0:
        return a_deg
    if frac >= 1.0:
        return b_deg
    delta = (b_deg - a_deg + 180.0) % 360.0 - 180.0
    return a_deg + delta * frac


def _yaw_facing(dx: float, dy: float) -> float:
    """World yaw_deg so the camera's horizontal forward points toward the direction (dx, dy).

    The camera's own forward direction, pitch applied but no yaw yet,
    already points along world +Y (blender_flyover_render._apply_pose's
    own documented convention: a pitch-only rotation about local X leaves
    the horizontal component on +Y). Rotating that by yaw_deg about world
    Z gives horizontal forward (-sin(yaw), cos(yaw)); solving that for a
    desired (dx, dy) gives this formula. (dx, dy) need not be normalized.
    (0, 0) (the camera sits exactly at its own look target) returns 0.0,
    an arbitrary but safe fallback that never divides by zero.

    Example:
        >>> round(_yaw_facing(0.0, 1.0), 3) + 0.0
        0.0
        >>> round(_yaw_facing(1.0, 0.0), 3)
        -90.0
        >>> abs(round(_yaw_facing(0.0, -1.0), 3))
        180.0
    """
    if dx == 0.0 and dy == 0.0:
        return 0.0
    return math.degrees(math.atan2(-dx, dy))


def _yaw_look_at(camera_world: tuple, target_world: tuple) -> float:
    """World yaw_deg so the camera at `camera_world` faces `target_world`, both (x, y)."""
    return _yaw_facing(target_world[0] - camera_world[0], target_world[1] - camera_world[1])


class _Geometry:
    """The one-time measurements a survey's bounding box gives the camera path.

    Attributes:
        long_extent: the bounding box's longer horizontal (X or Y) span, in
            metres; every distance in this module scales from it.
        short_extent: the other horizontal span.
        top_z: the bounding box's own top (the highest reef point the
            camera must always clear).
        near_world, far_world: the travel direction's two ends, each an
            (x, y) world point. near_world is always the bounding box's
            own lower coordinate on the long axis, far_world the higher
            one (the module docstring's travel-direction rule); every
            beat that moves along the transect's length goes from
            near_world toward far_world.
        center_world: the long axis's own midpoint, at the cross axis's
            own midpoint: the point every orbiting beat circles and looks
            at, and the whole-model top-down beats' own position.
        direction: the unit (x, y) vector from near_world to far_world.
    """

    def __init__(self, bbox_min: tuple, bbox_max: tuple):
        """Derive every measurement this module's beats need from one survey's world bounding box."""
        extents = (bbox_max[0] - bbox_min[0], bbox_max[1] - bbox_min[1])
        long_axis_is_x = extents[0] >= extents[1]
        self.long_extent = max(extents) if max(extents) > 0 else 1.0  # guards a degenerate point
        self.short_extent = min(extents)
        self.top_z = bbox_max[2]
        center_cross = ((bbox_min[1] + bbox_max[1]) / 2.0 if long_axis_is_x
                        else (bbox_min[0] + bbox_max[0]) / 2.0)
        if long_axis_is_x:
            self.near_world = (bbox_min[0], center_cross)
            self.far_world = (bbox_max[0], center_cross)
        else:
            self.near_world = (center_cross, bbox_min[1])
            self.far_world = (center_cross, bbox_max[1])
        self.center_world = ((self.near_world[0] + self.far_world[0]) / 2.0,
                             (self.near_world[1] + self.far_world[1]) / 2.0)
        dx, dy = self.far_world[0] - self.near_world[0], self.far_world[1] - self.near_world[1]
        length = math.hypot(dx, dy) or 1.0  # guards a degenerate (zero-length) transect
        self.direction = (dx / length, dy / length)

    def height_above_top(self, fraction: float) -> float:
        """`fraction` of long_extent above top_z, floored at MIN_HEIGHT_ABOVE_TOP_M."""
        return max(MIN_HEIGHT_ABOVE_TOP_M, fraction * self.long_extent)

    def along_world(self, world_near: tuple, world_far: tuple, frac: float) -> tuple:
        """The (x, y) point `frac` of the way from `world_near` to `world_far` (0 to 1, or beyond)."""
        return (world_near[0] + (world_far[0] - world_near[0]) * frac,
               world_near[1] + (world_far[1] - world_near[1]) * frac)

    def orbit_point(self, angle_deg: float, radius: float) -> tuple:
        """The (x, y) point `radius` metres from center_world at `angle_deg` (standard math convention:
        0 degrees is +world X, 90 is +world Y)."""
        angle = math.radians(angle_deg)
        return (self.center_world[0] + radius * math.cos(angle),
               self.center_world[1] + radius * math.sin(angle))

    @property
    def angle_to_near_deg(self) -> float:
        """The world-space angle (see orbit_point) from center_world to near_world."""
        return math.degrees(math.atan2(self.near_world[1] - self.center_world[1],
                                       self.near_world[0] - self.center_world[0]))

    @property
    def nadir_yaw_deg(self) -> float:
        """The yaw every straight-down (pitch 90) moment uses: the transect's long axis runs
        horizontally across the frame, and the top-down pass (which travels far_world toward
        near_world, the opposite of the traverse) reads left to right (Lauren, T20261104-171356,
        21:30 AST, round 4: "the top down pass should be from left to right.... not vertically").

        At pitch 90 (straight down) there is no pitch rotation at all (see
        blender_flyover_render._apply_pose: rotation about local X is 90 - pitch_deg, zero here),
        so yaw alone decides screen orientation: the camera's own local +X (screen right) rotated
        by yaw about world Z lands at world (cos(yaw), sin(yaw)) (the standard Z-rotation of
        (1, 0, 0)). Solving that for the desired screen-right direction (the top-down pass's own
        travel direction, near_world minus far_world) gives yaw = atan2(ry, rx) directly; this is
        a different formula from _yaw_facing on purpose, which instead places a direction on the
        oblique beats' own forward (optical) axis, meaningless once that axis points straight down.
        """
        right_x = self.near_world[0] - self.far_world[0]
        right_y = self.near_world[1] - self.far_world[1]
        return math.degrees(math.atan2(right_y, right_x))


def _traverse_ends(geo: _Geometry) -> tuple:
    """(start, end): the traverse beat's own two (x, y) endpoints, inset from near_world and
    far_world by TRAVERSE_INSET_FRACTION so the oblique reef-eye-level view never looks past the
    transect's own end into open water."""
    start = geo.along_world(geo.near_world, geo.far_world, TRAVERSE_INSET_FRACTION)
    end = geo.along_world(geo.near_world, geo.far_world, 1.0 - TRAVERSE_INSET_FRACTION)
    return start, end


def _pose_in_beats(t_s: float, geo: _Geometry) -> tuple:
    """(world_xy, height_above_top, pitch_deg, yaw_deg) at `t_s`, the seven beats in order."""
    overview_height = geo.height_above_top(OVERVIEW_HEIGHT_FRACTION)
    reef_eye_height = geo.height_above_top(REEF_EYE_HEIGHT_FRACTION)
    topdown_pass_height = geo.height_above_top(TOPDOWN_PASS_HEIGHT_FRACTION)
    orbit_height = geo.height_above_top(ORBIT_AROUND_HEIGHT_FRACTION)
    orbit_radius = ORBIT_AROUND_RADIUS_FRACTION * geo.long_extent
    traverse_start, traverse_end = _traverse_ends(geo)
    # beat 1 and the loop point: nadir_yaw_deg, not an arbitrary 0.0, so the opening and closing
    # whole-model frame already has the transect horizontal, matching the top-down pass (beat 5).
    start_pose = (geo.center_world, overview_height, TOPDOWN_PITCH_DEG, geo.nadir_yaw_deg)

    # (1) hold on the whole model, top-down.
    if t_s <= _T1:
        return start_pose

    # (2) orbit downward to reef eye level: a spiral that lands exactly on the traverse's own start.
    # Below ORBIT_DOWN_YAW_BLEND_FRACTION, yaw is interpolated directly (start_pose's own fixed
    # 0.0 toward the traverse's own facing direction), never derived from a look-at-the-centre
    # vector: that vector is well-defined only once the camera has moved some real distance away
    # from centre_world, and position passes exactly through centre_world at s=0 by construction
    # (straight = lerp(centre, ..., 0)), where a look-at yaw swings unpredictably depending on
    # which infinitesimal direction position departs in (confirmed directly: an early version
    # jumped 167 degrees across this one instant). Beyond that fraction, yaw looks directly at
    # centre_world instead, which is what actually keeps the reef in the frame as the camera
    # orbits around and down (direct interpolation alone pointed the camera away from the model
    # entirely partway through the descent, confirmed directly in a real render).
    if t_s <= _T2:
        s = ease_in_out((t_s - _T1) / ORBIT_DOWN_S)
        straight = _lerp_point(geo.center_world, traverse_start, s)
        perp = (-geo.direction[1], geo.direction[0])  # perpendicular to the travel direction
        bulge = ORBIT_DOWN_BULGE_FRACTION * geo.long_extent * math.sin(s * math.pi)
        position = (straight[0] + perp[0] * bulge, straight[1] + perp[1] * bulge)
        height = _lerp(overview_height, reef_eye_height, s)
        pitch = _lerp(TOPDOWN_PITCH_DEG, REEF_EYE_PITCH_DEG, s)
        if s < ORBIT_DOWN_YAW_BLEND_FRACTION:
            yaw = _lerp_angle_deg(start_pose[3], _yaw_look_at(position, geo.center_world),
                       s / ORBIT_DOWN_YAW_BLEND_FRACTION)
        else:
            yaw = _yaw_look_at(position, geo.center_world)
        return position, height, pitch, yaw

    # (3) traverse the full length at reef eye level, looking along and down onto it.
    if t_s <= _T3:
        s = ease_in_out((t_s - _T2) / TRAVERSE_S)
        position = _lerp_point(traverse_start, traverse_end, s)
        yaw = _yaw_facing(*geo.direction)
        return position, reef_eye_height, REEF_EYE_PITCH_DEG, yaw

    # (4) fly back up, position held at the traverse's own far end. Yaw eases from the traverse's
    # own oblique facing direction to nadir_yaw_deg, the top-down pass's own orientation (beat 5),
    # over the same span as the height and pitch it arrives alongside, so nothing jumps at _T4.
    if t_s <= _T4:
        s = ease_in_out((t_s - _T3) / FLY_UP_S)
        height = _lerp(reef_eye_height, topdown_pass_height, s)
        pitch = _lerp(REEF_EYE_PITCH_DEG, TOPDOWN_PITCH_DEG, s)
        yaw = _lerp_angle_deg(_yaw_facing(*geo.direction), geo.nadir_yaw_deg, s)
        return traverse_end, height, pitch, yaw

    # (5) a second top-down pass, back along the length: nadir_yaw_deg throughout, so the transect
    # runs horizontally and the camera's own travel (traverse_end toward traverse_start, the
    # direction nadir_yaw_deg is built from) reads left to right, not vertically (Lauren,
    # T20261104-171356, 21:30 AST, round 4).
    if t_s <= _T5:
        s = ease_in_out((t_s - _T4) / TOPDOWN_PASS_S)
        position = _lerp_point(traverse_end, traverse_start, s)
        return position, topdown_pass_height, TOPDOWN_PITCH_DEG, geo.nadir_yaw_deg

    # (6) one orbit around the whole model, oblique, looking down: a short ease into the orbit's
    # own fixed radius, height and pitch, then a full 360-degree sweep back to the same angle. The
    # ease-in's own yaw holds one constant look-at-centre value (see ORBIT_ENTRY_YAW_BLEND_FRACTION)
    # for nearly the whole span, blending away from nadir_yaw_deg only in a short leading fraction,
    # for continuity with beat 5's own ending orientation at s=0. The sweep phase itself (u at or
    # past ORBIT_AROUND_EASE_FRACTION), the part of this beat Lauren approved unchanged, keeps its
    # own look-at-centre yaw exactly as before.
    if t_s <= _T6:
        u = (t_s - _T5) / ORBIT_AROUND_S
        orbit_entry = geo.orbit_point(geo.angle_to_near_deg, orbit_radius)
        entry_look_at_yaw = _yaw_look_at(orbit_entry, geo.center_world)
        if u < ORBIT_AROUND_EASE_FRACTION:
            s = ease_in_out(u / ORBIT_AROUND_EASE_FRACTION)
            position = _lerp_point(traverse_start, orbit_entry, s)
            height = _lerp(topdown_pass_height, orbit_height, s)
            pitch = _lerp(TOPDOWN_PITCH_DEG, ORBIT_PITCH_DEG, s ** ORBIT_ENTRY_PITCH_EASE_POWER)
            if s < ORBIT_ENTRY_YAW_BLEND_FRACTION:
                yaw = _lerp_angle_deg(geo.nadir_yaw_deg, entry_look_at_yaw, s / ORBIT_ENTRY_YAW_BLEND_FRACTION)
            else:
                yaw = entry_look_at_yaw
        else:
            sweep = (u - ORBIT_AROUND_EASE_FRACTION) / (1.0 - ORBIT_AROUND_EASE_FRACTION)
            angle = geo.angle_to_near_deg + 360.0 * sweep
            position = geo.orbit_point(angle, orbit_radius)
            height, pitch = orbit_height, ORBIT_PITCH_DEG
            yaw = _yaw_look_at(position, geo.center_world)
        return position, height, pitch, yaw

    # (7) zoom out and ease back to the exact start pose, so the loop closes. Position travels in
    # a straight line from orbit_entry to centre_world, so the correct look-at-centre yaw is one
    # constant value (entry_look_at_yaw) for nearly the whole beat; only a short trailing fraction
    # blends toward nadir_yaw_deg (see ZOOM_RETURN_YAW_BLEND_FRACTION), for continuity with the
    # loop's own closing pose, where position reaches centre_world exactly and a look-at vector is
    # no longer well-defined.
    orbit_entry = geo.orbit_point(geo.angle_to_near_deg, orbit_radius)
    entry_look_at_yaw = _yaw_look_at(orbit_entry, geo.center_world)
    v = ease_in_out(min(1.0, (t_s - _T6) / ZOOM_RETURN_S))
    position = _lerp_point(orbit_entry, geo.center_world, v)
    height = _lerp(orbit_height, overview_height, v)
    pitch = _lerp(ORBIT_PITCH_DEG, TOPDOWN_PITCH_DEG, v)
    blend_start = 1.0 - ZOOM_RETURN_YAW_BLEND_FRACTION
    if v < blend_start:
        yaw = entry_look_at_yaw
    else:
        yaw = _lerp_angle_deg(entry_look_at_yaw, start_pose[3], (v - blend_start) / ZOOM_RETURN_YAW_BLEND_FRACTION)
    return position, height, pitch, yaw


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
    (world_x, world_y), height_above_top, pitch_deg, yaw_deg = _pose_in_beats(t_s, geo)
    return CameraPose3D(x=world_x, y=world_y, z=geo.top_z + height_above_top, yaw_deg=yaw_deg,
                        pitch_deg=pitch_deg, shift_y=0.0, height_above_top_m=height_above_top)


def frame_times() -> list:
    """Every frame's t_s, TOTAL_FRAMES long, evenly spaced over [0, TOTAL_DURATION_S)."""
    return [frame_index / FPS for frame_index in range(TOTAL_FRAMES)]


# A scale bar only means something when the camera looks straight down at the reef (Task W4: "a
# scale bar in the top-down parts"); at any other pitch perspective stretches the ground distance
# non-uniformly across the frame, so no distance there is an honest "this many centimetres"
# caption. 89.5 catches every genuinely top-down moment (beat 1, the end of beat 4, all of beat 5,
# the very end of beat 7) and excludes every oblique one (pitch never exceeds 90 nor drops below
# REEF_EYE_PITCH_DEG=38 or ORBIT_PITCH_DEG=50).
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
