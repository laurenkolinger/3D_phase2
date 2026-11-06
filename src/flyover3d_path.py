"""
Module: src/flyover3d_path.py
Purpose: The 3D flyover's camera path, as pure geometry: given one survey's
    solid band (a world-axis-aligned rectangle the real mesh is known to
    fully cover, between two height planes) and a time in seconds, where the
    camera sits and which way it looks. No bpy import here: this module is
    plain arithmetic (math and dataclasses only), so it loads and is
    testable under any interpreter, including Blender's own bundled one
    (used only for the real heightfield that produces a survey's band and
    planes, in blender_flyover_render.py, never for this module's own math).
Inputs: a frame time t_s in [0, TOTAL_DURATION_S], a band (x_min, x_max,
    y_min, y_max, already shrunk for safety) in the survey's own local
    metres, and the band's own two height planes z_top (the highest real
    surface inside it) and z_bot (a robust low estimate, the 0.5th
    percentile): blender_flyover_render.py measures all three by raycasting
    the real, decimated mesh (never a separate DEM, which would need
    coordinates translated between two different grids and could disagree
    with the exact surface a render actually draws).
Outputs: CameraPose3D (world position, yaw and pitch in degrees, and a lens
    shift) for every t_s; every frame is PROVABLY full (frame_is_provably_
    full) by construction, not merely likely so. The pose at t_s=0 equals
    the pose at t_s=TOTAL_DURATION_S exactly (not merely close), so the
    rendered video loops with no visible seam.

The seven beats (Lauren, 2026-11-05 20:25 AST; mechanism replaced entirely
T20261104-171356 round 9, "make full frames guaranteed by construction...
replace it with a planner that is full by construction"): (1) start
top-down with the whole model filling the frame; (2) orbit downward to reef
eye level; (3) traverse the model's full length at reef eye level; (4) fly
back up; (5) a second top-down pass along the length; (6) one orbit around
the whole model at an oblique angle looking down; (7) zoom out and return to
the exact start pose so the video loops seamlessly. Round 9 keeps this
narrative and its own timing (the beat-duration constants below are
unchanged from Lauren's own ruling) but replaces every hand-tuned height,
radius and blend-fraction formula that built each beat's own pose with: a
"designed" look-at point, yaw, pitch and distance for a handful of
keyframes, one continuous periodic C2 cubic spline interpolating them over
the whole loop, and a per-frame correction (tilt the view toward straight
down first, then shorten the distance) that only ever engages when the
spline's own designed value would not be provably full, bisected against
the real band and planes rather than tuned by hand.

Why a dolly-only, per-frame correction (round 7's own mechanism) was
replaced rather than patched again: it had no floor on how close it could
pull the camera toward a single ray's own hit point, and on a real, bumpy
reef a mesh sampled finely enough to need MIN_HIT_DISTANCE_M safety margins
at all made nearly every frame's own strict all-rays-must-individually-clear
test fail, cascading into wild over-correction (round 9's own measured
regression: 2126 of 2182 frames, including the previously perfect frame 0).
The band-and-planes test below does not have this failure mode: a bump or
hole inside the band is absorbed by the slab between z_bot and z_top (and
blender_flyover_render.py's own backdrop plane at z_bot, for an actual
hole), so correction only ever engages when a view's own four corners would
genuinely reach outside the band, a much rarer and more local event.

Travel direction (the one rule every survey follows the same way): always
from the band's lower long-axis world coordinate toward the higher one
(_Geometry.near_world is the band's own x_min or y_min, far_world the
other end). No marker or manifest field available to this module
disambiguates a semantic "transect start" independent of the model's own
coordinates, so that richer rule is not implemented; this coordinate-order
rule is the sole rule, applied identically to every survey.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

# -- the timeline: seven beats, unchanged from Lauren's own ruling (2026-11-05 20:25 AST; sped --
# up 10 percent per T20261104-171356 round 7, 08:10 AST) ------------------------------------------
SPEED_UP_FACTOR = 1.1

TOPDOWN_START_S = 5.0 / SPEED_UP_FACTOR     # (1) hold on the whole model, top-down
ORBIT_DOWN_S = 13.0 / SPEED_UP_FACTOR       # (2) descend to reef eye level
TRAVERSE_S = 20.0 / SPEED_UP_FACTOR         # (3) fly the model's full length at reef eye level
FLY_UP_S = 8.0 / SPEED_UP_FACTOR            # (4) rise from reef eye level back to a top-down pose
TOPDOWN_PASS_S = 13.0 / SPEED_UP_FACTOR     # (5) a second top-down pass back along the length
ORBIT_AROUND_S = 13.0 / SPEED_UP_FACTOR     # (6) one full orbit, oblique, looking down
ZOOM_RETURN_S = 8.0 / SPEED_UP_FACTOR       # (7) zoom out and ease back to the start pose
TOTAL_DURATION_S = (TOPDOWN_START_S + ORBIT_DOWN_S + TRAVERSE_S + FLY_UP_S + TOPDOWN_PASS_S
                    + ORBIT_AROUND_S + ZOOM_RETURN_S)  # about 72.7s
FPS = 30
TOTAL_FRAMES = round(TOTAL_DURATION_S * FPS)
FLIGHT_DURATION_S = TOTAL_DURATION_S - TOPDOWN_START_S  # the periodic spline's own period: the
                                                        # static hold (below) is never part of it

# -- camera angle and lens: always looking down, never levelling out or looking up ---------------
REEF_EYE_PITCH_DEG = 38.0    # degrees below the horizon at reef eye level: Lauren's "30 to 45"
ORBIT_PITCH_DEG = 50.0       # the whole-model orbit's own oblique angle, steeper than reef eye level
TOPDOWN_PITCH_DEG = 90.0     # straight down
CAMERA_FOV_DEG = 62.0        # one fixed lens angle for the whole video, every beat, every survey
ASPECT_HEIGHT_OVER_WIDTH = 9.0 / 16.0  # this package's one fixed output shape, every resolution
_HALF_V_FOV_TAN = math.tan(math.radians(CAMERA_FOV_DEG) / 2.0) * ASPECT_HEIGHT_OVER_WIDTH
_HALF_H_FOV_TAN = math.tan(math.radians(CAMERA_FOV_DEG) / 2.0)

MIN_HEIGHT_ABOVE_TOP_M = 0.35  # an absolute floor under every "fraction of the band" distance, so
                               # a very small survey never asks for a height below what is
                               # physically sensible regardless of scale
MIN_HEIGHT_ABOVE_BAND_TOP_M = 0.3  # Lauren, T20261104-171356, round 9: the camera itself must
                                   # clear z_top (the band's own highest real surface) by at least
                                   # this much; frame_is_provably_full refuses any pose that does
                                   # not, before it even looks at the four corner rays
DISTANCE_FLOOR_M = 0.3  # the closest the per-frame correction below ever asks the camera to sit
                        # from its own look-at point, whatever pitch that correction settles on

# -- designed values: a "look here, from this far away" intent for each beat, before the per- ----
# frame correction (_correct_pitch_and_distance) does whatever tilting or shortening the real band
# and planes actually require. Fractions are of the band's own short axis (its true cross-track
# width), the same reasoning round 7 already established: a camera framed to fit the long axis
# necessarily leaves the frame's own top and bottom empty on a transect far longer than it is wide.
TOPDOWN_MARGIN_FRACTION = 0.08   # every nadir moment: how far inside the exact dual-axis fit the
                                 # designed distance keeps both axes, against the band's own real
                                 # raggedness (the per-frame correction is the actual guarantee;
                                 # this only reduces how often it has to do real work). Tried as a
                                 # fix for a different problem (a cubic spline's own small
                                 # overshoot right next to the static hold) and reverted: widening
                                 # this reduces height, which is the WRONG direction for that
                                 # (less headroom, not more) and would crop the topdown shot's own
                                 # "whole model filling the frame" besides; KEYFRAME_SETTLE_S below
                                 # fixes the overshoot directly instead.
REEF_EYE_HEIGHT_FRACTION = 0.10  # reef eye level: low and close, immersive
ORBIT_HEIGHT_FRACTION = 0.40     # the whole-model orbit's own designed clearance above z_top
TRAVERSE_INSET_FRACTION = 0.15   # how far inset from each end of the band the traverse's own
                                 # designed travel stays, as a fraction of the band's long axis
ORBIT_EASE_FRACTION = 0.15       # how much of ORBIT_AROUND_S eases from the previous beat's own
                                 # pose into the orbit's own fixed pitch and distance, before the
                                 # 360-degree sweep itself begins

PITCH_BISECTION_TOLERANCE_DEG = 0.25     # how finely the per-frame correction narrows its own
                                         # pitch search before accepting an answer
DISTANCE_BISECTION_TOLERANCE_M = 0.01    # same, for the distance search
PITCH_SMOOTH_WINDOW_FRAMES = 31          # about a second at FPS (30): see smooth_safety_bound
DISTANCE_SMOOTH_WINDOW_FRAMES = 31

KEYFRAME_SPACING_S = 1.0  # how densely the designed shape below is sampled into keyframes for the
                         # periodic spline: fine enough for visual smoothness, coarse enough that
                         # the spline's own O(n^3) solve stays fast (a few dozen keyframes), and,
                         # above all, UNIFORM. A sparse set of keyframes at only the beats' own
                         # logical transition points, tried first, left some neighbouring
                         # intervals twenty times the width of others (the orbit's own dense
                         # sweep beside the traverse's own long, slow glide), which a natural
                         # cubic spline answered with real, measured instability: yaw diverging
                         # into the thousands of degrees within half a second of the loop's own
                         # start. Sampling the SAME designed shape at one uniform rate instead
                         # keeps every interval close to this one width, however long or short the
                         # beat it falls in, and the instability was gone the moment it did.
KEYFRAME_SETTLE_S = 1.5  # how long the designed shape holds the hold's own exact values, flat,
                         # just after leaving it and just before returning to it (see the settle
                         # segments in _flight_keyframes's own docstring): small next to any
                         # beat's own duration (5 to 20 s), so it does not change the pacing Lauren
                         # approved in any way a person would notice.
ZOOM_SETTLE_S = 1.0  # round 10: a second, shorter settle, at (hold_yaw, 90 degrees, d_topdown),
                     # between early zoom return's own end and late zoom return's own real climb
                     # to the contain-fit hold distance (see f5b and f5c in _flight_keyframes's own
                     # body): the same fix as KEYFRAME_SETTLE_S, for the same reason, at a second
                     # boundary round 10 adds.
MIN_SAMPLES_PER_SEGMENT = 4  # every segment, however short, gets at least this many keyframes:
                            # see n_samples's own comment in _flight_keyframes for why a short,
                            # two-keyframe segment is not enough on its own to hold a shape flat.

# -- round 10 (Lauren, relayed by the coordinator): the hold and the end-on view show the WHOLE ---
# model, not only the band's own safe, solid subset, so the frame outside the model's own outline
# may show background there and only there: "the entire length of the transect has to fit in the
# horizontal width of the frame... the hold and loop frame must show the whole model in one frame:
# a contain fit... there can be black space on top and bottom, but the full width needs to be
# shown" (the hold); "the camera moves down and toward the left (start) end while turning to look
# along the length. It arrives at an end-on view... in which the whole transect recedes from the
# bottom edge of the frame to its far end near the top, centred, as large as possible while every
# part stays in frame" (the new second beat, replacing the spiral orbit-down). Every other frame
# keeps the band-based provably-full rule unchanged.
CONTAIN_FIT_MARGIN_FRACTION = 0.02  # "the 2 percent margin": both the hold's contain fit and the
                                    # end-on view's own framing keep this much clear room, as a
                                    # fraction of the extent or of the frame (see each use site)
END_ON_FAR_TOP_FRACTION = 0.15  # "its far end within the top 15 percent"
END_ON_BACK_HEIGHT_FRACTION = 0.18  # the end-on view's own initial back-distance and height above
                                    # z_top, both this fraction of the occupancy extent's own long
                                    # axis (a roughly 45-degree behind-and-above vantage: back and
                                    # height start equal). Only the INITIAL ratio of the two, not
                                    # their absolute size: _solve_end_on_pose's own two-step
                                    # bisection (pitch, then one scale factor) finds the exact
                                    # camera placement regardless, proven directly (the near end's
                                    # own screen position depends only on the RATIO of height to
                                    # back-distance, which scaling the two together never changes).
                                    # This only shapes the shot's own general character.
END_ON_PITCH_BISECTION_TOLERANCE_DEG = 0.01
END_ON_SCALE_BISECTION_TOLERANCE = 0.0001  # a unitless scale factor's own tolerance
END_ON_SCALE_SEARCH_MIN = 1e-6  # the end-on pose solver's own scale-factor bisection bracket:
END_ON_SCALE_SEARCH_MAX = 1.0e4  # wide enough that the true root is never missed on any real or
                                 # synthetic survey tested (a 1-to-20000 ratio of long axis to
                                 # camera offset), yet the bisection still converges in under 40 steps
END_ON_FIT_TOLERANCE = 0.005  # how far outside its own exact target (on a -1 to 1 screen scale)
                              # end_on_view_is_fit still accepts the near or far end landing:
                              # _solve_end_on_pose's own two bisections, at their tolerances above,
                              # measured directly to leave a residual under 1e-4 on a real survey
                              # shape, so this is generous headroom, not a loosened requirement

EARLY_TRAVERSE_FRACTION = 0.3  # the first this-much of TRAVERSE_S eases from the end-on view to
                               # reef eye level (Lauren: "The traverse then glides forward along
                               # the full length to the far end, descending smoothly to reef eye
                               # level"); the remainder holds reef eye level exactly as round 9's
                               # own traverse always did. Exempt from the full-frame rule until
                               # this segment's own end, verified (TestEarlyTraverseReachesFull)
                               # to already be provably full there on every band tested, since it
                               # lands precisely on round 9's own already-proven reef-eye keyframe.
LATE_ZOOM_RETURN_FRACTION = 0.3  # the last this-much of ZOOM_RETURN_S eases from an ordinary,
                                 # still provably-full point on the original zoom-out curve to the
                                 # new contain-fit hold (Lauren: "the zoom return as it arrives at
                                 # the hold"); the remainder behaves exactly as round 9's own zoom
                                 # return always did. Exempt from the full-frame rule from this
                                 # segment's own start.

# Flight-relative (offset from TOPDOWN_START_S) boundaries of the whole-model frame family: both
# pure durations, not dependent on any one survey's own geometry, so they are module constants,
# not something _flight_keyframes recomputes per survey. See _is_exempt_offset's own docstring.
# LATE_EXEMPT_START_S mirrors _flight_keyframes's own f5b exactly: late zoom return's real span is
# counted back from the settle-into-hold segment (FLIGHT_DURATION_S minus KEYFRAME_SETTLE_S), not
# from FLIGHT_DURATION_S itself, or the settle segment's own KEYFRAME_SETTLE_S eats into the
# fraction LATE_ZOOM_RETURN_FRACTION promises, leaving less real transition time than intended
# (confirmed directly: counted from FLIGHT_DURATION_S, the distance transition from d_topdown to
# d_contain was squeezed into 0.68 s instead of 2.18 s, a measured 19 m/s smoothness regression).
EARLY_EXEMPT_END_S = ORBIT_DOWN_S + EARLY_TRAVERSE_FRACTION * TRAVERSE_S
LATE_EXEMPT_START_S = FLIGHT_DURATION_S - KEYFRAME_SETTLE_S - LATE_ZOOM_RETURN_FRACTION * ZOOM_RETURN_S


@dataclass(frozen=True)
class CameraPose3D:
    """One frame's camera placement, in the model's own local metres.

    Attributes:
        x, y, z: world position (the OBJ's own coordinate frame).
        yaw_deg: heading around world Z (see _forward_vector's own docstring for the exact
            convention); at pitch_deg=90 this is a screen rotation, not a look direction.
        pitch_deg: degrees below the horizon the camera looks (90 is straight down).
        shift_y: the lens's vertical sensor shift for this frame (always 0 in this version).
        height_above_top_m: z minus the band's own z_top, kept alongside z so
            ground_sampling_distance_m never needs the band a second time.
    """

    x: float
    y: float
    z: float
    yaw_deg: float
    pitch_deg: float
    shift_y: float
    height_above_top_m: float


# -- pure vector and angle primitives -------------------------------------------------------------

def ease_in_out(t: float) -> float:
    """Smoothstep easing: 0 at t=0, 1 at t=1, zero velocity at both ends (never a jerk cut). `t`
    outside [0, 1] is clamped first.

    Example:
        >>> ease_in_out(0.0), round(ease_in_out(0.5), 3), ease_in_out(1.0)
        (0.0, 0.5, 1.0)
    """
    t = min(1.0, max(0.0, t))
    return t * t * (3.0 - 2.0 * t)


def _accumulate_yaw(previous_unwrapped_deg: float, target_deg: float) -> float:
    """`previous_unwrapped_deg` plus the shortest signed delta to a direction equivalent to
    `target_deg` (mod 360): keeps every keyframe's own yaw on one continuous, unwrapped number
    line (so the spline never reasons about a 359-to-0 wraparound as a sudden jump) while still
    choosing the shortest rotational path to each new keyframe, the same choice _lerp_angle_deg
    makes for a single interpolation. The orbit's own deliberate full 360-degree sweep is added
    directly by its own caller instead, bypassing this function on purpose: a full turn is
    explicitly not the shortest path of 0 degrees.

    Example:
        >>> _accumulate_yaw(170.0, -170.0)
        190.0
        >>> _accumulate_yaw(10.0, 10.0)
        10.0
    """
    delta = (target_deg - previous_unwrapped_deg + 180.0) % 360.0 - 180.0
    return previous_unwrapped_deg + delta


def _yaw_facing(dx: float, dy: float) -> float:
    """World yaw_deg so the camera's horizontal forward points toward the direction (dx, dy): see
    _forward_vector's own convention. (0, 0) returns 0.0, an arbitrary but safe fallback.

    Example:
        >>> round(_yaw_facing(0.0, 1.0), 3) + 0.0
        0.0
        >>> round(_yaw_facing(1.0, 0.0), 3)
        -90.0
    """
    if dx == 0.0 and dy == 0.0:
        return 0.0
    return math.degrees(math.atan2(-dx, dy))


def _forward_vector(yaw_deg: float, pitch_deg: float) -> Tuple[float, float, float]:
    """The unit world (x, y, z) direction a camera at `yaw_deg`/`pitch_deg` looks along: pitch
    rotates about local X by (90 - pitch_deg), then yaw rotates about world Z (matching Blender's
    own un-rotated camera, which looks down local -Z with +X screen-right and +Y screen-up;
    blender_flyover_render._apply_pose builds the identical rotation for the real render camera).
    """
    theta = math.radians(90.0 - pitch_deg)
    yaw = math.radians(yaw_deg)
    fx, fy, fz = 0.0, math.sin(theta), -math.cos(theta)
    return fx * math.cos(yaw) - fy * math.sin(yaw), fx * math.sin(yaw) + fy * math.cos(yaw), fz


def _right_vector(yaw_deg: float) -> Tuple[float, float, float]:
    """The unit world "screen right" direction at `yaw_deg` (see _forward_vector's own
    convention): local +X is unchanged by the pitch rotation (a rotation about an axis never
    moves a vector already lying on it), so this depends on yaw alone.

    Example:
        >>> _right_vector(0.0)
        (1.0, 0.0, 0.0)
        >>> tuple(round(c, 6) for c in _right_vector(90.0))
        (0.0, 1.0, 0.0)
    """
    yaw = math.radians(yaw_deg)
    return math.cos(yaw), math.sin(yaw), 0.0


def _up_vector(yaw_deg: float, pitch_deg: float) -> Tuple[float, float, float]:
    """The unit world "screen up" direction at `yaw_deg`/`pitch_deg` (see _forward_vector's own
    convention)."""
    theta = math.radians(90.0 - pitch_deg)
    yaw = math.radians(yaw_deg)
    ux, uy, uz = 0.0, math.cos(theta), math.sin(theta)
    return ux * math.cos(yaw) - uy * math.sin(yaw), ux * math.sin(yaw) + uy * math.cos(yaw), uz


def _angle_between_deg(v1: Tuple[float, float, float], v2: Tuple[float, float, float]) -> float:
    """The angle, in degrees, between two unit vectors (clamped against float roundoff pushing
    their dot product a hair outside [-1, 1], which would otherwise make acos raise)."""
    dot = max(-1.0, min(1.0, v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]))
    return math.degrees(math.acos(dot))


def _position_from_look_at(look_at_xyz: Tuple[float, float, float], yaw_deg: float,
                           pitch_deg: float, distance_m: float) -> Tuple[float, float, float]:
    """The camera position `distance_m` from `look_at_xyz`, back along its own view ray (yaw_deg,
    pitch_deg): the camera sits behind the point it looks at, along the direction opposite its own
    forward vector, which is what "looking at a point from this far away" means."""
    fx, fy, fz = _forward_vector(yaw_deg, pitch_deg)
    lx, ly, lz = look_at_xyz
    return lx - distance_m * fx, ly - distance_m * fy, lz - distance_m * fz


# -- the per-frame guarantee: provably full by construction (Lauren, T20261104-171356, round 9) --
# "The frustum is convex and the band is convex, so every ray crosses the slab inside the band and
# must meet the mesh or the backdrop. That makes the frame provably full, the reason the
# eight-point test is enough." Only the four frame CORNERS are tested, projected onto both z_top
# and z_bot: any ray inside the frustum is a convex combination of the corner rays, any point
# inside the band is a convex combination of points already shown inside it, so if all eight
# corner-and-plane points land inside the band, every ray the camera casts anywhere in its own
# frame also crosses the z_bot-to-z_top slab while still inside the band, where real mesh (by the
# band's own construction) or the backdrop plane (blender_flyover_render.py's own addition at
# z_bot) is guaranteed to be waiting.

def frame_is_provably_full(x: float, y: float, z: float, yaw_deg: float, pitch_deg: float,
                           band: Tuple[float, float, float, float], z_top: float, z_bot: float,
                           min_height_above_top_m: float = MIN_HEIGHT_ABOVE_BAND_TOP_M) -> bool:
    """True exactly when a camera at (x, y, z, yaw_deg, pitch_deg) is at least
    `min_height_above_top_m` above `z_top`, and every one of its own four frame-corner rays,
    projected onto both `z_top` and `z_bot`, points downward and lands inside `band` (x_min,
    x_max, y_min, y_max): see this section's own module-level comment for why eight points, at
    only the four corners and two planes, suffice to prove the WHOLE frame is full.

    Example:
        >>> band = (-10.0, 10.0, -10.0, 10.0)
        >>> frame_is_provably_full(0.0, 0.0, 10.0, 0.0, 90.0, band, z_top=0.0, z_bot=-1.0)
        True
        >>> frame_is_provably_full(0.0, 0.0, 10.0, 0.0, 10.0, band, z_top=0.0, z_bot=-1.0)
        False
    """
    if z - z_top < min_height_above_top_m:
        return False
    forward = _forward_vector(yaw_deg, pitch_deg)
    right = _right_vector(yaw_deg)
    up = _up_vector(yaw_deg, pitch_deg)
    x_min, x_max, y_min, y_max = band
    for u in (-1.0, 1.0):
        for v in (-1.0, 1.0):
            dx = forward[0] + right[0] * u * _HALF_H_FOV_TAN + up[0] * v * _HALF_V_FOV_TAN
            dy = forward[1] + right[1] * u * _HALF_H_FOV_TAN + up[1] * v * _HALF_V_FOV_TAN
            dz = forward[2] + right[2] * u * _HALF_H_FOV_TAN + up[2] * v * _HALF_V_FOV_TAN
            if dz >= 0.0:
                return False  # this corner ray does not point downward at all
            for z_plane in (z_top, z_bot):
                t = (z_plane - z) / dz
                if t <= 0.0:
                    return False
                px, py = x + t * dx, y + t * dy
                if not (x_min <= px <= x_max and y_min <= py <= y_max):
                    return False
    return True


# -- the whole-model frame family: exempt from the rule above (Lauren, round 10) -----------------
# "Exempt from the full-frame rule, with black allowed only outside the model's outline: the hold,
# the move from the hold to the end-on view, the end-on view itself, and the start of the traverse
# until the camera is low and close enough to be provably full, then the zoom return as it arrives
# at the hold. Every other frame stays provably full." EARLY_EXEMPT_END_S and LATE_EXEMPT_START_S
# (both pure durations, defined above, not dependent on any one survey) mark exactly where this
# family's own two windows begin and end, in flight-relative time (t_s minus TOPDOWN_START_S).

def _is_exempt_offset(offset_s: float) -> bool:
    """True when flight-relative `offset_s` (t_s minus TOPDOWN_START_S, so 0 at the first flight
    frame after the hold) falls inside the whole-model frame family's own two windows: before
    EARLY_EXEMPT_END_S (settling out of the hold, descending to the end-on view, and the early,
    still-descending part of the traverse) or at or after LATE_EXEMPT_START_S (the late part of
    the zoom return and settling back into the hold)."""
    return offset_s < EARLY_EXEMPT_END_S or offset_s >= LATE_EXEMPT_START_S


def frame_is_exempt_from_full_frame_rule(t_s: float) -> bool:
    """True when `t_s` (seconds into the flyover) falls inside round 10's own whole-model frame
    family (the hold itself, plus the matching stretches at the start and end of the flight that
    ease into and out of it), where frame_is_provably_full's rule does not apply and background
    may show outside the model's own outline instead of across the whole frame.
    """
    if t_s <= TOPDOWN_START_S or t_s >= TOTAL_DURATION_S:
        return True
    return _is_exempt_offset(t_s - TOPDOWN_START_S)


# -- smoothing a per-frame safety bound without ever losing the safety it guarantees -------------
# Lauren, T20261104-171356, round 7 (08:10 AST follow-up), still used as-is in round 9's own
# redesign: a real per-frame safety number (how steep the pitch, or how short the distance, a
# frame's own corrected pose needs), smoothed so neither number ever moves backward past what a
# frame actually needs: a running extreme (the steepest pitch, or the shortest distance, found
# anywhere within a WINDOW_FRAMES-wide neighbourhood of each frame) is itself a valid bound for
# every frame in that neighbourhood, by construction; averaging THAT series over a window no wider
# than the one just used cannot push any value back past the bound again, since every input to the
# average already respects it.

def _running_extreme(values: Sequence[float], window_frames: int, take_min: bool) -> list:
    """The min (`take_min`) or max of `values` in a `window_frames`-wide neighbourhood CENTRED on
    each index (a forward-only window was tried and dropped: see smooth_safety_bound's own
    docstring for why the proof needs a centred window specifically)."""
    n = len(values)
    chooser = min if take_min else max
    half = window_frames // 2
    return [chooser(values[max(0, i - half):min(n, i + half + 1)]) for i in range(n)]


def _moving_average(values: Sequence[float], window_frames: int) -> list:
    """The mean of `values` in a `window_frames`-wide neighbourhood centred on each index."""
    n = len(values)
    half = window_frames // 2
    windows = (values[max(0, i - half):min(n, i + half + 1)] for i in range(n))
    return [sum(w) / len(w) for w in windows]


def smooth_safety_bound(values: Sequence[float], extreme_window_frames: int,
                        average_window_frames: int, take_min: bool) -> list:
    """`values` (one per frame), smoothed without ever becoming less safe than any individual
    frame's own real requirement: a running extreme (see _running_extreme) first, then a moving
    average over a window no wider than the extreme's own (asserted below). Both windows are
    centred on each index, not forward-only (a forward-only version does not actually preserve the
    safety guarantee once both steps compose: a 200-trial randomised check found a concrete
    counterexample before this was trusted). A centred window still looks ahead, by half its own
    width.

    `take_min=True` for a distance (shorter is always safe: a smaller distance than strictly
    required never uncovers a background pixel); `take_min=False` for a pitch (steeper, more
    nadir, is always safe: a shallower ray's own reach only ever shrinks as pitch steepens).
    Proof sketch (verified directly by a 500-trial randomised check): write h1 = extreme_window //
    2, h2 = average_window // 2. smoothed[i] averages extreme[j] for j in [i-h2, i+h2]. Each such
    extreme[j] is the min/max of values[k] for k in [j-h1, j+h1], which includes k=i exactly when
    |i-j| <= h1; since |i-j| <= h2 <= h1 (h2 <= h1 following from average_window_frames <=
    extreme_window_frames, asserted below), every extreme[j] in the average already respects
    values[i], so their average does too.
    """
    if average_window_frames > extreme_window_frames:
        raise ValueError(f"average_window_frames ({average_window_frames}) must not exceed "
                         f"extreme_window_frames ({extreme_window_frames}), or the averaging step "
                         "can smooth a value back past the bound the extreme step just established")
    extremes = _running_extreme(values, extreme_window_frames, take_min)
    return _moving_average(extremes, average_window_frames)


# -- the per-frame correction: tilt first, shorten only after (Lauren, T20261104-171356, round 9) -

def _min_distance_at_pitch(pitch_deg: float) -> float:
    """The shortest distance at which a camera at `pitch_deg` still clears
    MIN_HEIGHT_ABOVE_BAND_TOP_M above its own look-at point's own z_top (height above the look-at
    point is distance * sin(pitch), so this is that relationship solved for distance), floored at
    DISTANCE_FLOOR_M regardless of pitch."""
    return max(DISTANCE_FLOOR_M, MIN_HEIGHT_ABOVE_BAND_TOP_M / math.sin(math.radians(pitch_deg)))


def _correct_pitch_and_distance(look_at_xyz: Tuple[float, float, float], yaw_deg: float,
                                pitch_designed: float, dist_designed: float,
                                band: Tuple[float, float, float, float], z_top: float,
                                z_bot: float) -> Tuple[float, float]:
    """(pitch_deg, distance_m): `pitch_designed`/`dist_designed` unchanged when that pose is
    already provably full; otherwise the smallest pitch increase toward 90 (straight down, found
    by bisection) that makes the pose full at ITS OWN minimum safe distance (_min_distance_at_
    pitch), holding the look-at point and yaw fixed throughout, and only after that a bisected
    distance (between that minimum and `dist_designed`) at whatever pitch resulted. Tilting first
    shortens the shallowest ray's own reach without moving the camera's own distance at all, which
    is usually sufficient on its own; distance only ever finishes what tilting could not.

    Returns the steepest, closest pose this mechanism ever considers (90 degrees, its own minimum
    distance) when even that is not provably full: a sign the look-at point itself is not well
    placed, which neither tilting nor shortening can fix on their own; the independent BVH
    verification (blender_flyover_render.raycast_coverage_check) surfaces this directly rather
    than silently accepting an unsafe pose.
    """
    def is_full(pitch: float, dist: float) -> bool:
        """Whether the pose `dist` from look_at_xyz, at `pitch` (this closure's own enclosing
        yaw_deg, band, z_top and z_bot), is provably full."""
        x, y, z = _position_from_look_at(look_at_xyz, yaw_deg, pitch, dist)
        return frame_is_provably_full(x, y, z, yaw_deg, pitch, band, z_top, z_bot)

    if is_full(pitch_designed, dist_designed):
        return pitch_designed, dist_designed

    pitch_used = pitch_designed
    if not is_full(pitch_designed, _min_distance_at_pitch(pitch_designed)):
        if not is_full(90.0, _min_distance_at_pitch(90.0)):
            return 90.0, _min_distance_at_pitch(90.0)
        lo_s, hi_s = 0.0, 1.0
        tolerance_s = PITCH_BISECTION_TOLERANCE_DEG / max(1.0, 90.0 - pitch_designed)
        while hi_s - lo_s > tolerance_s:
            mid_s = (lo_s + hi_s) / 2.0
            candidate_pitch = pitch_designed + (90.0 - pitch_designed) * mid_s
            if is_full(candidate_pitch, _min_distance_at_pitch(candidate_pitch)):
                hi_s = mid_s
            else:
                lo_s = mid_s
        pitch_used = pitch_designed + (90.0 - pitch_designed) * hi_s

    lo, hi = _min_distance_at_pitch(pitch_used), dist_designed
    if hi <= lo:
        return pitch_used, lo
    if is_full(pitch_used, hi):
        return pitch_used, hi
    while hi - lo > DISTANCE_BISECTION_TOLERANCE_M:
        mid = (lo + hi) / 2.0
        if is_full(pitch_used, mid):
            lo = mid
        else:
            hi = mid
    return pitch_used, lo


# -- a periodic, C2-continuous cubic spline, pure Python (Lauren, T20261104-171356, round 9: -----
# "Interpolate the keyframes as one periodic C2 spline"). No numpy or scipy dependency: Blender's
# own bundled Python ships numpy but not scipy, and the keyframe count is tiny (a few dozen, at
# most), so a plain O(n^3) dense linear solve, in pure Python, costs nothing real and has far fewer
# places for an off-by-one to hide than a specialised cyclic-tridiagonal algorithm would.

def _solve_linear_system(matrix: Sequence[Sequence[float]], rhs: Sequence[float]) -> list:
    """`x` such that `matrix @ x == rhs`, by Gauss-Jordan elimination with partial pivoting.

    Raises:
        ValueError: the system is singular (or too close to it to solve reliably).
    """
    n = len(rhs)
    aug = [list(matrix[i]) + [rhs[i]] for i in range(n)]
    for col in range(n):
        pivot_row = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) < 1e-12:
            raise ValueError(f"the system is singular (or too close to it) at column {col}")
        aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        pivot = aug[col][col]
        for c in range(col, n + 1):
            aug[col][c] /= pivot
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor != 0.0:
                for c in range(col, n + 1):
                    aug[r][c] -= factor * aug[col][c]
    return [aug[i][n] for i in range(n)]


class _PeriodicCubicSpline:
    """A cubic spline through (times, values), periodic with period `period`: value, first
    derivative and second derivative all match smoothly where the curve wraps from the last
    keyframe back to the first, exactly as if the keyframes repeated forever. Built once (a small
    linear solve, below); evaluated as many times as needed, cheaply.
    """

    def __init__(self, times: Sequence[float], values: Sequence[float], period: float):
        """
        Raises:
            ValueError: fewer than 3 keyframes, a non-positive period, times not strictly
                increasing, a time outside [0, period), or a wrapped interval that is not
                strictly positive (two keyframes at, or past, the same moment).
        """
        n = len(times)
        if n < 3:
            raise ValueError(f"a periodic cubic spline needs at least 3 keyframes, got {n}")
        if len(values) != n:
            raise ValueError(f"times ({n}) and values ({len(values)}) must be the same length")
        if period <= 0.0:
            raise ValueError(f"period must be positive, got {period!r}")
        if list(times) != sorted(times):
            raise ValueError("times must be strictly increasing")
        if times[0] < 0.0 or times[-1] >= period:
            raise ValueError(f"every time must be in [0, period); got {times!r} for period {period!r}")
        h = [(times[i + 1] - times[i]) if i < n - 1 else (period - times[-1] + times[0])
            for i in range(n)]
        if any(hi <= 0.0 for hi in h):
            raise ValueError(f"every interval between keyframes (wrapping) must be positive, got {h!r}")

        matrix = [[0.0] * n for _ in range(n)]
        rhs = [0.0] * n
        for i in range(n):
            im1, ip1 = (i - 1) % n, (i + 1) % n
            h_im1, h_i = h[im1], h[i]
            matrix[i][im1] += h_im1
            matrix[i][i] += 2.0 * (h_im1 + h_i)
            matrix[i][ip1] += h_i
            rhs[i] = 6.0 * ((values[ip1] - values[i]) / h_i - (values[i] - values[im1]) / h_im1)

        self._second_derivatives = _solve_linear_system(matrix, rhs)
        self._times = list(times)
        self._values = list(values)
        self._h = h
        self._period = period
        self._n = n

    def value_at(self, t: float) -> float:
        """The spline's own value at `t` (wrapped into [0, period) first, so any real t, including
        a negative one or one past the first loop, reads the same periodic curve)."""
        t = t % self._period
        n = self._n
        i = n - 1
        for candidate in range(n - 1, -1, -1):
            if self._times[candidate] <= t:
                i = candidate
                break
        h_i = self._h[i]
        local = t - self._times[i]
        if local < 0.0:
            local += self._period
        ip1 = (i + 1) % n
        m_i, m_ip1 = self._second_derivatives[i], self._second_derivatives[ip1]
        y_i, y_ip1 = self._values[i], self._values[ip1]
        a = (h_i - local) / h_i
        b = local / h_i
        return (a * y_i + b * y_ip1
               + ((a ** 3 - a) * m_i + (b ** 3 - b) * m_ip1) * (h_i ** 2) / 6.0)


# -- the band's own geometry: near/far ends, centre, short and long extents ----------------------

def _extent_ends_and_extents(extent: Tuple[float, float, float, float], noun: str
                             ) -> Tuple[Tuple[float, float], Tuple[float, float], float, float]:
    """(near_world, far_world, short_extent, long_extent) for one (x_min, x_max, y_min, y_max)
    `extent`, at its own cross-axis midpoint, by this module's one travel-direction rule: always
    from the lower long-axis world coordinate toward the higher one (see this module's own
    docstring, "Travel direction"). Shared by _Geometry (for the band and, separately, the
    occupancy extent) and end_on_view_is_fit (which has no _Geometry of its own to read this
    from, only a bare occupancy_extent tuple), so the one rule lives in one place.

    Raises:
        ValueError: `extent` has zero or negative width or height (`noun` names it in the
            message, for example "a band" or "an occupancy extent").
    """
    x_min, x_max, y_min, y_max = extent
    if x_max <= x_min or y_max <= y_min:
        raise ValueError(f"{noun} must have positive width and height, got {extent!r}")
    long_axis_is_x = (x_max - x_min) >= (y_max - y_min)
    short_extent = (y_max - y_min) if long_axis_is_x else (x_max - x_min)
    long_extent = (x_max - x_min) if long_axis_is_x else (y_max - y_min)
    center_cross = (y_min + y_max) / 2.0 if long_axis_is_x else (x_min + x_max) / 2.0
    if long_axis_is_x:
        near_world, far_world = (x_min, center_cross), (x_max, center_cross)
    else:
        near_world, far_world = (center_cross, y_min), (center_cross, y_max)
    return near_world, far_world, short_extent, long_extent


def _unit_direction_between(near_world: Tuple[float, float], far_world: Tuple[float, float]
                            ) -> Tuple[float, float]:
    """The unit (x, y) vector from `near_world` to `far_world`."""
    dx = far_world[0] - near_world[0]
    dy = far_world[1] - near_world[1]
    length = math.hypot(dx, dy)
    return dx / length, dy / length


class _Geometry:
    """The one-time measurements a survey's own band AND occupancy extent give the camera path.

    Attributes:
        band: the (x_min, x_max, y_min, y_max) this _Geometry was built from.
        short_extent: the band's own shorter horizontal span (its true cross-track width).
        long_extent: the band's own longer horizontal span.
        near_world, far_world: the travel direction's two ends, each an (x, y) world point, at the
            band's own cross-axis midpoint. near_world is always the lower coordinate on the long
            axis, far_world the higher one; every beat that moves along the band's own length
            goes from near_world toward far_world.
        center_world: the long axis's own midpoint, at the cross axis's own midpoint.
        direction: the unit (x, y) vector from near_world to far_world.
        occupancy_extent: the (x_min, x_max, y_min, y_max) this _Geometry was ALSO built from
            (round 10): the real footprint's own full outer extent, ragged edges and internal
            holes included, never shrunk the way the band is (flyover3d_footprint.
            occupancy_bounding_box). Used only by the hold and the end-on view, the two moments
            that show the whole model rather than only the band's own safe, solid subset.
        occupancy_short_extent, occupancy_long_extent, occupancy_near_world, occupancy_far_world,
        occupancy_center_world, occupancy_direction: occupancy_extent's own versions of this
            class's band-based attributes above, by the same lower-to-higher-coordinate travel
            rule (this module's one "start" rule, applied to occupancy_extent on its own terms,
            independently of where the band's own near and far ends happen to fall).
    """

    def __init__(self, band: Tuple[float, float, float, float],
                occupancy_extent: Tuple[float, float, float, float]):
        """Derives every measurement this module's beats need from `band` and `occupancy_extent`
        (each x_min, x_max, y_min, y_max): see this class's own docstring for what each one means.

        Raises:
            ValueError: `band` or `occupancy_extent` has zero or negative width or height.
        """
        self.band = band
        self.near_world, self.far_world, self.short_extent, self.long_extent = (
            _extent_ends_and_extents(band, "a band"))
        self.center_world = ((self.near_world[0] + self.far_world[0]) / 2.0,
                             (self.near_world[1] + self.far_world[1]) / 2.0)
        self.direction = _unit_direction_between(self.near_world, self.far_world)

        self.occupancy_extent = occupancy_extent
        (self.occupancy_near_world, self.occupancy_far_world, self.occupancy_short_extent,
         self.occupancy_long_extent) = _extent_ends_and_extents(occupancy_extent, "an occupancy extent")
        self.occupancy_center_world = (
            (self.occupancy_near_world[0] + self.occupancy_far_world[0]) / 2.0,
            (self.occupancy_near_world[1] + self.occupancy_far_world[1]) / 2.0)
        self.occupancy_direction = _unit_direction_between(self.occupancy_near_world, self.occupancy_far_world)

    def along_world(self, frac: float) -> Tuple[float, float]:
        """The (x, y) point `frac` of the way from near_world to far_world (0 to 1, or beyond)."""
        return (self.near_world[0] + (self.far_world[0] - self.near_world[0]) * frac,
               self.near_world[1] + (self.far_world[1] - self.near_world[1]) * frac)

    def occupancy_along_world(self, frac: float) -> Tuple[float, float]:
        """The (x, y) point `frac` of the way from occupancy_near_world to occupancy_far_world (0
        to 1, or beyond: round 10's end-on view sits behind the near end, at a negative frac)."""
        return (self.occupancy_near_world[0]
               + (self.occupancy_far_world[0] - self.occupancy_near_world[0]) * frac,
               self.occupancy_near_world[1]
               + (self.occupancy_far_world[1] - self.occupancy_near_world[1]) * frac)

    def band_fraction_of(self, world_xy: Tuple[float, float]) -> float:
        """The band-relative fraction along_world would need to reach `world_xy`'s own projection
        onto the band's near-to-far line: the inverse of along_world, so a look-at point defined
        relative to the occupancy extent (the hold, the end-on view) can still be expressed as the
        one (s, yaw, pitch, distance) keyframe shape _flight_keyframes uses for every beat, and
        camera_pose_at's own per-frame evaluation never needs to know which extent a given
        keyframe's own s was really measured against."""
        dx = world_xy[0] - self.near_world[0]
        dy = world_xy[1] - self.near_world[1]
        return (dx * self.direction[0] + dy * self.direction[1]) / self.long_extent

    @property
    def nadir_yaw_deg(self) -> float:
        """The yaw every straight-down (pitch 90) moment inside the provably-full rule uses, so
        the band's own long axis runs horizontally across the frame and the top-down pass (which
        travels far_world toward near_world) reads left to right. At pitch 90 there is no pitch
        rotation at all, so yaw alone decides screen orientation: the camera's own local +X
        (screen right) rotated by yaw about world Z lands at world (cos(yaw), sin(yaw)); solving
        that for the desired screen-right direction (near_world minus far_world) gives
        yaw = atan2(ry, rx) directly."""
        right_x = self.near_world[0] - self.far_world[0]
        right_y = self.near_world[1] - self.far_world[1]
        return math.degrees(math.atan2(right_y, right_x))

    @property
    def hold_yaw_deg(self) -> float:
        """The hold and end-on-view family's own yaw (round 10, Lauren: "start end on the left"):
        the opposite of nadir_yaw_deg, and built from the occupancy extent's own near and far ends
        rather than the band's, since this family frames the occupancy extent, not the band.
        nadir_yaw_deg puts near_world on the screen's own RIGHT (so the topdown PASS, travelling
        far to near, reads left to right); negating that screen-right direction instead puts the
        occupancy extent's own near (start) end on the LEFT."""
        right_x = self.occupancy_far_world[0] - self.occupancy_near_world[0]
        right_y = self.occupancy_far_world[1] - self.occupancy_near_world[1]
        return math.degrees(math.atan2(right_y, right_x))


def _topdown_distance(long_extent: float, short_extent: float, slab_thickness_m: float,
                      margin_fraction: float = TOPDOWN_MARGIN_FRACTION) -> float:
    """The nadir distance (equivalently, height above z_top, since sin(90) is 1) that keeps BOTH
    axes inside frame, AT BOTH z_top and z_bot, with `margin_fraction` in hand: a corner ray's own
    reach at z_bot is always `slab_thickness_m` (z_top minus z_bot) worth of extra travel beyond
    its own reach at z_top, at the same outward angle, so the height that keeps the reach at
    z_top within frame is not by itself enough; subtracting slab_thickness_m from each axis's own
    otherwise-safe height makes the z_bot reach fit too (confirmed directly: the first version of
    this function, before round 9's own first real raycast-check, ignored z_bot entirely and left
    the opening hold itself, which bypasses the per-frame correction below on purpose, not
    provably full). short_extent fills the narrower (vertical) field of view, long_extent the
    wider (horizontal) one; the smaller of what each axis independently allows governs."""
    height_for_short = (short_extent * (1.0 - margin_fraction)) / (2.0 * _HALF_V_FOV_TAN) - slab_thickness_m
    height_for_long = (long_extent * (1.0 - margin_fraction)) / (2.0 * _HALF_H_FOV_TAN) - slab_thickness_m
    return max(MIN_HEIGHT_ABOVE_TOP_M, min(height_for_short, height_for_long))


def _oblique_distance(short_extent: float, height_fraction: float, pitch_deg: float,
                      slab_thickness_m: float) -> float:
    """The designed distance for an oblique (non-nadir) beat: `height_fraction` of short_extent,
    reduced by `slab_thickness_m` for the same reason _topdown_distance's own docstring explains
    (a conservative approximation for an oblique view: the exact oblique relationship between
    reach-at-z_bot and reach-at-z_top depends on pitch too, not only slab thickness, but the
    per-frame correction below is the actual guarantee regardless, so this only needs to get close
    enough that correction rarely has real work left to do), floored at MIN_HEIGHT_ABOVE_TOP_M,
    then converted from a vertical clearance to a distance along the view ray (height = distance *
    sin(pitch))."""
    height = max(MIN_HEIGHT_ABOVE_TOP_M, height_fraction * short_extent - slab_thickness_m)
    return height / math.sin(math.radians(pitch_deg))


def _contain_fit_topdown_distance(long_extent: float, short_extent: float, slab_thickness_m: float,
                                  margin_fraction: float = CONTAIN_FIT_MARGIN_FRACTION) -> float:
    """The nadir distance (height above z_top) at which the camera's own full frame shows AT
    LEAST `long_extent` by `short_extent`, with `margin_fraction` of extra room on every side: a
    "contain" fit (Lauren, round 10: "Scale so that both the full length (horizontal) and the full
    width (vertical) fit, whichever is tighter, with the 2 percent margin"), the opposite goal
    from _topdown_distance's own "stay safely inside a known-solid rectangle": this ADDS room, it
    never removes it, so the LARGER of the two axis-driven heights is the one that guarantees
    BOTH axes fit (the smaller one would leave whichever axis needed the larger height cropped);
    _topdown_distance instead takes the smaller, for the opposite reason, explained in its own
    docstring.

    `slab_thickness_m` is accepted for a consistent call shape with _topdown_distance and
    _oblique_distance (every designed distance in this module takes it), but never actually used
    to adjust the height: containment is checked against the occupancy extent flattened onto
    z_top (end_on_view_is_fit and this function's own test suite do the same simplification
    frame_is_provably_full's own corner test makes), and a world point at z_bot, being further
    from an overhead camera than the same (x, y) at z_top, projects CLOSER to the frame's own
    centre, not further from it, so z_top is already the binding case; subtracting slab_thickness_m
    here (copied, at first, from _topdown_distance's own pattern, for the opposite reason that
    function has it) pulled the camera closer instead of giving it more room, and the occupancy
    extent's own long-axis ends measurably projected outside the frame (confirmed directly:
    u = -1.147 on MRS_T1_2023ann's own real shape, against a required |u| <= 1).
    """
    del slab_thickness_m  # documented above: kept for a consistent (long, short, slab) call shape
    height_for_short = (short_extent * (1.0 + margin_fraction)) / (2.0 * _HALF_V_FOV_TAN)
    height_for_long = (long_extent * (1.0 + margin_fraction)) / (2.0 * _HALF_H_FOV_TAN)
    return max(MIN_HEIGHT_ABOVE_TOP_M, max(height_for_short, height_for_long))


# -- the end-on view: the whole model seen lengthwise, from just behind and above its start end --
# (Lauren, round 10, replacing the spiral orbit-down): "the camera moves down and toward the left
# (start) end while turning to look along the length. It arrives at an end-on view from just
# behind and above the start end, in which the whole transect recedes from the bottom edge of the
# frame to its far end near the top, centred, as large as possible while every part stays in
# frame." Exempt from the provably-full rule, like the hold: background may show outside the
# model's own outline.

def _project_to_screen(camera_xyz: Tuple[float, float, float], yaw_deg: float, pitch_deg: float,
                       world_point_xyz: Tuple[float, float, float]) -> Tuple[float, float]:
    """(u, v): where `world_point_xyz` projects on a camera at `camera_xyz`/`yaw_deg`/`pitch_deg`'s
    own screen (u=-1 left, u=1 right, v=-1 bottom, v=1 top): the inverse of
    blender_flyover_render._frame_ray_directions's own direction_at, decomposing the point's own
    direction from the camera onto the forward, right and up basis and dividing by each axis's own
    half-FOV tangent, the same convention _frame_ray_directions itself documents.

    Raises:
        ValueError: `world_point_xyz` is at or behind the camera's own forward plane (forward
            component 0 or negative): there is no finite, meaningful screen position for a point
            the camera cannot see at all, however far u or v would otherwise read.
    """
    forward = _forward_vector(yaw_deg, pitch_deg)
    right = _right_vector(yaw_deg)
    up = _up_vector(yaw_deg, pitch_deg)
    dx = world_point_xyz[0] - camera_xyz[0]
    dy = world_point_xyz[1] - camera_xyz[1]
    dz = world_point_xyz[2] - camera_xyz[2]
    forward_component = dx * forward[0] + dy * forward[1] + dz * forward[2]
    if forward_component <= 0.0:
        raise ValueError(f"world point {world_point_xyz!r} is behind or at the camera's own "
                         f"forward plane (forward component {forward_component!r})")
    right_component = dx * right[0] + dy * right[1] + dz * right[2]
    up_component = dx * up[0] + dy * up[1] + dz * up[2]
    u = (right_component / forward_component) / _HALF_H_FOV_TAN
    v = (up_component / forward_component) / _HALF_V_FOV_TAN
    return u, v


def _angle_below_horizontal_deg(height_m: float, horizontal_distance_m: float) -> float:
    """The angle below horizontal (positive downward) from a camera `height_m` above a ground
    point `horizontal_distance_m` away (atan2, so a non-positive horizontal_distance_m, a point
    directly below or behind the camera's own ground projection, still returns a sensible answer
    rather than raising)."""
    return math.degrees(math.atan2(height_m, horizontal_distance_m))


def _end_on_screen_v(angle_below_horizontal_deg: float, pitch_deg: float) -> float:
    """The screen-v (-1 bottom to +1 top) a point at `angle_below_horizontal_deg` below the
    camera's own horizontal projects to, for a camera aimed `pitch_deg` below horizontal: a point
    steeper below horizontal than the camera's own aim lands toward the bottom of frame. Used only
    by _solve_end_on_pose's own bisections, where camera, near end and far end all lie in one
    vertical plane (the end-on view's own yaw points directly along the occupancy extent's long
    axis), the one case this shortcut (rather than the general _project_to_screen) is valid for."""
    delta = math.radians(angle_below_horizontal_deg - pitch_deg)
    return -math.tan(delta) / _HALF_V_FOV_TAN


def _solve_end_on_pose(occupancy_long_extent: float, occupancy_short_extent: float
                       ) -> Tuple[float, float, float]:
    """(back_m, height_m, pitch_deg): the end-on view's own camera offset, behind and above the
    occupancy extent's own near (start) end along its own long axis, and pitch, solved so the near
    end projects to the bottom of frame within CONTAIN_FIT_MARGIN_FRACTION and the far end
    projects within the top END_ON_FAR_TOP_FRACTION.

    Two SEQUENTIAL bisections, not one combined search, because of a clean property proven by
    direct derivation (and checked numerically against several survey shapes before this was
    trusted): scaling (back_m, height_m) together by any factor s > 0 leaves the near end's own
    screen position EXACTLY unchanged (the angle from the camera down to the near end,
    atan2(height_m, back_m), is scale-invariant, since atan2 depends only on the ratio of its two
    arguments), so first bisecting pitch alone, for a fixed, arbitrary initial back_m and height_m
    (END_ON_BACK_HEIGHT_FRACTION), to plant the near end exactly at its own target, then bisecting
    one scale factor to plant the far end at ITS target without disturbing the near end at all,
    converges to the unique exact answer in two passes, never an iterated search.

    occupancy_short_extent is accepted for a future width safeguard: an unusually short, wide
    occupancy extent can need the camera held further back than this function alone provides, to
    keep the near end's own width inside frame too; not yet needed by any survey or synthetic
    shape this package tests against (every one stays well inside frame; see
    tests/test_flyover3d_path.py's own TestSolveEndOnPose), so not yet built. A known, narrower
    scope than the long, thin transects round 10 was asked to frame, the same kind of explicitly
    scoped limit round 9 left for an unusually elongated survey.
    """
    back0 = height0 = END_ON_BACK_HEIGHT_FRACTION * occupancy_long_extent
    alpha_near = _angle_below_horizontal_deg(height0, back0)
    bottom_target_v = -1.0 + 2.0 * CONTAIN_FIT_MARGIN_FRACTION
    top_target_v = 1.0 - 2.0 * END_ON_FAR_TOP_FRACTION

    # Step 1: v(near) increases monotonically with pitch (verified directly before this was
    # trusted: a steeper pitch turns the camera further away from the near end's own fixed
    # downward angle, pushing it toward, then past, the bottom of frame); bisect for the pitch
    # where it lands exactly on bottom_target_v.
    lo_pitch, hi_pitch = 0.0, 89.0
    while hi_pitch - lo_pitch > END_ON_PITCH_BISECTION_TOLERANCE_DEG:
        mid_pitch = (lo_pitch + hi_pitch) / 2.0
        if _end_on_screen_v(alpha_near, mid_pitch) < bottom_target_v:
            lo_pitch = mid_pitch
        else:
            hi_pitch = mid_pitch
    pitch_deg = (lo_pitch + hi_pitch) / 2.0

    def far_v(scale: float) -> float:
        """Screen-v of the far end (occupancy_long_extent away from the near end) at `scale`
        times the initial back0/height0, at this closure's own enclosing pitch_deg."""
        alpha_far = _angle_below_horizontal_deg(scale * height0, scale * back0 + occupancy_long_extent)
        return _end_on_screen_v(alpha_far, pitch_deg)

    # Step 2: v(far) decreases monotonically with scale (a camera scaled further back and up sees
    # the far end at a shallower angle, closer to its own now-fixed pitch, which reads as moving
    # DOWN the frame from a large positive v toward, then past, v(near)'s own value); bisect for
    # the scale where it lands exactly on top_target_v.
    lo_scale, hi_scale = END_ON_SCALE_SEARCH_MIN, END_ON_SCALE_SEARCH_MAX
    while hi_scale - lo_scale > END_ON_SCALE_BISECTION_TOLERANCE:
        mid_scale = (lo_scale + hi_scale) / 2.0
        if far_v(mid_scale) < top_target_v:
            hi_scale = mid_scale
        else:
            lo_scale = mid_scale
    scale = (lo_scale + hi_scale) / 2.0
    return scale * back0, scale * height0, pitch_deg


def end_on_view_is_fit(x: float, y: float, z: float, yaw_deg: float, pitch_deg: float,
                       occupancy_extent: Tuple[float, float, float, float], z_top: float,
                       bottom_margin_fraction: float = CONTAIN_FIT_MARGIN_FRACTION,
                       far_top_fraction: float = END_ON_FAR_TOP_FRACTION) -> bool:
    """True exactly when a camera at (x, y, z, yaw_deg, pitch_deg) sees the WHOLE occupancy_extent
    (its four corners, flattened onto z_top, the same simplification frame_is_provably_full's own
    corner test makes) inside its own frame, with the near end (occupancy_extent's own lower
    long-axis coordinate, this module's one "start" rule) within `bottom_margin_fraction` of
    touching the bottom edge, and the far end within the top `far_top_fraction` (Lauren, round
    10's own end-on-fit test).

    Example:
        >>> extent = (0.0, 10.0, 0.0, 1.5)
        >>> back_m, height_m, pitch_deg = _solve_end_on_pose(10.0, 1.5)
        >>> end_on_view_is_fit(-back_m, 0.75, height_m, -90.0, pitch_deg, extent, z_top=0.0)
        True
    """
    near_world, far_world, short_extent, _long_extent = _extent_ends_and_extents(
        occupancy_extent, "an occupancy extent")
    direction = _unit_direction_between(near_world, far_world)
    perp = (-direction[1], direction[0])
    half_short = short_extent / 2.0
    corners = {
        "near_left": (near_world[0] + perp[0] * half_short, near_world[1] + perp[1] * half_short, z_top),
        "near_right": (near_world[0] - perp[0] * half_short, near_world[1] - perp[1] * half_short, z_top),
        "far_left": (far_world[0] + perp[0] * half_short, far_world[1] + perp[1] * half_short, z_top),
        "far_right": (far_world[0] - perp[0] * half_short, far_world[1] - perp[1] * half_short, z_top),
    }
    try:
        projected = {name: _project_to_screen((x, y, z), yaw_deg, pitch_deg, corner)
                    for name, corner in corners.items()}
    except ValueError:
        return False

    u_limit = 1.0 - bottom_margin_fraction
    if any(abs(u) > u_limit for u, _v in projected.values()):
        return False
    # Both v bounds below carry END_ON_FIT_TOLERANCE's own small headroom on the side that is
    # genuinely a boundary _solve_end_on_pose's own two bisections aim AT (not merely inside):
    # a bisected answer settles a hair short of its exact target, never past it, and without this
    # slack that residual alone (confirmed directly against a real solved pose, see
    # END_ON_FIT_TOLERANCE's own docstring) reads as a failure though the pose is correct.
    bottom_limit = -1.0 + 2.0 * bottom_margin_fraction
    if any(v < -1.0 or v > bottom_limit + END_ON_FIT_TOLERANCE for _u, v in
          (projected["near_left"], projected["near_right"])):
        return False
    top_limit = 1.0 - 2.0 * far_top_fraction
    if any(v < top_limit - END_ON_FIT_TOLERANCE or v > 1.0 for _u, v in
          (projected["far_left"], projected["far_right"])):
        return False
    return True


def _end_on_keyframe(geo: "_Geometry") -> Tuple[float, float, float, float]:
    """(s, yaw_deg, pitch_deg, distance_m): the end-on view's own keyframe, in the same
    band-relative (s, yaw, pitch, distance) shape _flight_keyframes uses for every beat (see
    _Geometry.band_fraction_of for why a keyframe built from the occupancy extent still fits this
    shape, verified directly, not only by this derivation, before it was trusted: re-expressing a
    (back_m, height_m, pitch_deg) camera position this way and comparing the two reproduces the
    same (x, y, z) to floating-point precision).

    Solves _solve_end_on_pose against `geo`'s own occupancy extent (the whole model, round 10),
    then re-expresses that camera position as a look-at fraction and distance along the BAND's own
    near-to-far line, the one every other keyframe's own s is measured against: distance_m follows
    directly from height_m = distance_m * sin(pitch_deg); the look-at point's own occupancy-
    relative fraction follows from back_m = distance_m * cos(pitch_deg) minus how far along the
    occupancy axis that look-at point itself sits.
    """
    back_m, height_m, pitch_deg = _solve_end_on_pose(geo.occupancy_long_extent, geo.occupancy_short_extent)
    distance_m = height_m / math.sin(math.radians(pitch_deg))
    s_occupancy = (height_m / math.tan(math.radians(pitch_deg)) - back_m) / geo.occupancy_long_extent
    world_point = geo.occupancy_along_world(s_occupancy)
    s_band = geo.band_fraction_of(world_point)
    yaw_deg = _yaw_facing(*geo.occupancy_direction)
    return s_band, yaw_deg, pitch_deg, distance_m


_UNWIND_TO_FIRST_KEYFRAME = object()  # a sentinel _flight_keyframes's own yaw_target can carry,
                                      # distinct from any real angle or from None: see its own
                                      # handling in the segment loop below for why the zoom-out
                                      # beat needs this third case, neither a shortest-path target
                                      # nor "hold what you already have".


def _flight_keyframes(geo: _Geometry, slab_thickness_m: float
                      ) -> Tuple[List[float], List[float], List[float],
                                List[float], List[float]]:
    """(times, s_values, yaw_values, pitch_values, distance_values): the narrative's own
    "designed" shape, sampled at one uniform rate (KEYFRAME_SPACING_S) into keyframes for one
    periodic C2 spline over FLIGHT_DURATION_S (the static opening hold, t_s in [0,
    TOPDOWN_START_S], is never part of this: camera_pose_at special-cases it directly, exactly as
    the hold's own value here is only ever used to make the spline's own first keyframe continuous
    with it). Each beat eases (ease_in_out) from its own start values to its own end values across
    its own span, except the orbit's own 360-degree sweep, which turns at a constant rate.

    Round 10 (Lauren, relayed by the coordinator) replaces two of the seven beats' own shape, and
    the hold's own values, while leaving every other beat exactly as round 9 left it: (1) the hold
    now shows the WHOLE model (the occupancy extent, a contain fit, "start end on the left"), not
    only the band; (2) in place of the spiral orbit-down, the camera descends toward the start end
    while turning to face along the transect, arriving at an end-on view (_end_on_keyframe) that
    also shows the whole model, lengthwise; the first EARLY_TRAVERSE_FRACTION of the traverse then
    eases from there down to reef eye level, where the remainder of the traverse (unchanged from
    round 9) takes over. Climbing, the second top-down pass, and the orbit are entirely unchanged.
    The last LATE_ZOOM_RETURN_FRACTION of the zoom return eases from an ordinary, still
    provably-full point on round 9's own original zoom-out curve to the new whole-model hold,
    rather than to round 9's own band-fit topdown pose. frame_is_exempt_from_full_frame_rule marks
    exactly where these replaced stretches fall; _cached_flight_plan reads it to know which frames
    this function's own per-frame correction must never touch.

    `s_values` are fractions along geo's own near_world-to-far_world line (the BAND's line: even a
    keyframe built from the occupancy extent, the hold and the end-on view, is re-expressed onto
    this same line first, see _Geometry.band_fraction_of, so camera_pose_at's own per-frame
    evaluation never needs to know which extent a given keyframe's own s was really measured
    against). `yaw_values` are unwrapped (see _accumulate_yaw), so the orbit's own full
    360-degree sweep is a plain, continuous increase, never a wrap. `slab_thickness_m` (z_top
    minus z_bot) sizes every band-fit designed distance down so each already accounts for the
    band's own two planes, not only z_top (see _topdown_distance's own docstring); the contain-fit
    and end-on distances do the same for the same reason, documented at their own definitions.
    """
    d_topdown = _topdown_distance(geo.long_extent, geo.short_extent, slab_thickness_m)
    d_reef = _oblique_distance(geo.short_extent, REEF_EYE_HEIGHT_FRACTION, REEF_EYE_PITCH_DEG,
                               slab_thickness_m)
    d_orbit = _oblique_distance(geo.short_extent, ORBIT_HEIGHT_FRACTION, ORBIT_PITCH_DEG,
                                slab_thickness_m)
    d_contain = _contain_fit_topdown_distance(geo.occupancy_long_extent, geo.occupancy_short_extent,
                                              slab_thickness_m)
    s_near, s_far = TRAVERSE_INSET_FRACTION, 1.0 - TRAVERSE_INSET_FRACTION
    yaw_nadir = geo.nadir_yaw_deg
    yaw_facing = _yaw_facing(*geo.direction)
    yaw_hold = geo.hold_yaw_deg
    s_hold = geo.band_fraction_of(geo.occupancy_center_world)
    s_endon, yaw_endon, pitch_endon, dist_endon = _end_on_keyframe(geo)

    f1 = ORBIT_DOWN_S
    f1b = f1 + EARLY_TRAVERSE_FRACTION * TRAVERSE_S  # early traverse (end-on to reef eye) ends here
    f2 = f1 + TRAVERSE_S
    f3 = f2 + FLY_UP_S
    f4 = f3 + TOPDOWN_PASS_S
    f4b = f4 + ORBIT_EASE_FRACTION * ORBIT_AROUND_S
    f5 = f4 + ORBIT_AROUND_S
    f6 = f5 + ZOOM_RETURN_S  # == FLIGHT_DURATION_S, the spline's own period: the zoom-out
                            # segment's own LAST sample is deliberately left unemitted below
                            # (never placed at, or within one KEYFRAME_SPACING_S of, the period
                            # itself), so the wrap interval this makes (the last real keyframe
                            # back to the first, at t=0) stays close to KEYFRAME_SPACING_S wide
                            # like every other interval, instead of the sliver a keyframe placed
                            # right at the boundary would leave: that sliver is exactly the same
                            # instability class KEYFRAME_SPACING_S's own module comment already
                            # explains, found the same way (a keyframe one single frame before the
                            # period, tried first, left a 0.033 s wrap interval beside neighbours
                            # thirty times as wide, and yaw diverged into the hundreds of degrees
                            # within the very first second of the loop)
    # Late zoom return's own real span is (f5c, settle_in_start), not (f5b, f6): the settle-into-
    # hold segment (KEYFRAME_SETTLE_S, below) already eats into the end of ZOOM_RETURN_S, so f5c
    # is placed LATE_ZOOM_RETURN_FRACTION * ZOOM_RETURN_S back from settle_in_start, not from f6,
    # or late zoom return is left with far less time than its own fraction promises (confirmed
    # directly: computed from f6, the distance transition from d_topdown to d_contain was
    # squeezed into 0.68 s instead of 2.18 s, a measured 19 m/s spike, well past the smoothness
    # cap, landing exactly on the segment boundary this produces). A short settle (ZOOM_SETTLE_S,
    # f5b to f5c) sits between early zoom return's own end and that real transition, for the same
    # reason KEYFRAME_SETTLE_S sits beside the hold (its own docstring, below): without it, the
    # spline still curves early zoom return's own approach toward late zoom return's steep climb
    # before the boundary is even reached, overshooting pitch past 90 degrees and forcing a real,
    # measured correction in the last normal frames before the exempt rule takes over, read as a
    # 12.7 m/s jump exactly at that boundary; this settle decouples the two curves, as it already
    # does for the hold, and removes the overshoot the same way.
    f5c = f6 - KEYFRAME_SETTLE_S - LATE_ZOOM_RETURN_FRACTION * ZOOM_RETURN_S
    f5b = f5c - ZOOM_SETTLE_S
    assert f1b < f2 and f5 < f5b < f5c < f6, "EARLY_TRAVERSE_FRACTION and LATE_ZOOM_RETURN_FRACTION " \
        "must each stay strictly between 0 and 1, and ZOOM_SETTLE_S must leave room before them, " \
        "so the splits they add never collapse a beat"

    # Each tuple: (t_start, t_end, s_start, s_end, yaw_target_at_end (physical, mod 360) or None
    # for the orbit sweep, pitch_start, pitch_end, dist_start, dist_end, is_orbit_sweep).
    #
    # The first and last segments are a brief, unchanging "settle" at the hold's own exact values
    # (KEYFRAME_SETTLE_S long), not the real transition itself: a natural cubic spline's own
    # curvature is set by the WHOLE sequence, and right beside the static hold (zero change for
    # seconds on either side, in real time well outside the spline entirely) a transition that
    # starts moving immediately creates a kink a spline answers with real, measured overshoot (yaw
    # dipping the wrong way for a few hundredths of a second, just past the hold, large enough on
    # its own to fail the full-by-construction test at the hold's own tightly fit distance and
    # force a hard correction, read as an 85 m/s lurch in the very first flight frame). A short,
    # explicit settle at the same value the hold already holds gives the spline a flat run-up (and
    # run-down, symmetrically, into the wrap) instead, which removed the overshoot entirely.
    settle_out_end = KEYFRAME_SETTLE_S
    settle_in_start = f6 - KEYFRAME_SETTLE_S
    segments = [
        (0.0, settle_out_end, s_hold, s_hold, yaw_hold, TOPDOWN_PITCH_DEG, TOPDOWN_PITCH_DEG,
        d_contain, d_contain, False),                                     # settle out of the hold
        (settle_out_end, f1, s_hold, s_endon, yaw_endon, TOPDOWN_PITCH_DEG, pitch_endon,
        d_contain, dist_endon, False),                                   # (2) descend to end-on
        (f1, f1b, s_endon, s_near, yaw_facing, pitch_endon, REEF_EYE_PITCH_DEG,
        dist_endon, d_reef, False),                                      # (3a) early traverse
        (f1b, f2, s_near, s_far, yaw_facing, REEF_EYE_PITCH_DEG, REEF_EYE_PITCH_DEG,
        d_reef, d_reef, False),                                          # (3b) late traverse
        (f2, f3, s_far, s_far, yaw_nadir, REEF_EYE_PITCH_DEG, TOPDOWN_PITCH_DEG,
        d_reef, d_topdown, False),                                       # (4) climb
        (f3, f4, s_far, s_near, yaw_nadir, TOPDOWN_PITCH_DEG, TOPDOWN_PITCH_DEG,
        d_topdown, d_topdown, False),                                    # (5) topdown pass
        (f4, f4b, s_near, 0.5, yaw_nadir, TOPDOWN_PITCH_DEG, ORBIT_PITCH_DEG,
        d_topdown, d_orbit, False),                                      # (6) orbit ease-in
        (f4b, f5, 0.5, 0.5, None, ORBIT_PITCH_DEG, ORBIT_PITCH_DEG,
        d_orbit, d_orbit, True),                                         # (6) orbit sweep
        (f5, f5b, 0.5, 0.5, _UNWIND_TO_FIRST_KEYFRAME, ORBIT_PITCH_DEG, TOPDOWN_PITCH_DEG,
        d_orbit, d_topdown, False),                                      # (7a) early zoom return
        (f5b, f5c, 0.5, 0.5, None, TOPDOWN_PITCH_DEG, TOPDOWN_PITCH_DEG,
        d_topdown, d_topdown, False),                                    # settle before the climb
        (f5c, settle_in_start, 0.5, s_hold, None, TOPDOWN_PITCH_DEG, TOPDOWN_PITCH_DEG,
        d_topdown, d_contain, False),                                    # (7b) late zoom return
        (settle_in_start, f6, s_hold, s_hold, None, TOPDOWN_PITCH_DEG, TOPDOWN_PITCH_DEG,
        d_contain, d_contain, False),                                    # settle into the hold
    ]

    times: List[float] = [0.0]
    s_vals: List[float] = [s_hold]
    yaw_vals: List[float] = [yaw_hold]
    pitch_vals: List[float] = [TOPDOWN_PITCH_DEG]
    dist_vals: List[float] = [d_contain]
    yaw_now = yaw_hold

    last_segment_index = len(segments) - 1
    for segment_index, (t_start, t_end, s_start, s_end, yaw_target, pitch_start, pitch_end,
                        dist_start, dist_end, is_orbit_sweep) in enumerate(segments):
        span = t_end - t_start
        # At least MIN_SAMPLES_PER_SEGMENT, however short the segment: a segment bounded by only
        # two keyframes (its own start and end) is free to curve between them however the REST of
        # the sequence's own global smoothness happens to pull it, which is exactly what left the
        # settle segments above (one sample each, round(0.5 / 1.0) rounding down to zero under
        # Python's own banker's rounding) still wobbling, even though both of their own endpoints
        # genuinely matched the hold. More points inside a short segment pin its own shape down
        # locally instead, the direct fix for that.
        n_samples = max(MIN_SAMPLES_PER_SEGMENT, round(span / KEYFRAME_SPACING_S))
        # Every segment but the last emits a keyframe at its own t_end (i == n_samples), which
        # becomes the next segment's own implicit starting point; the LAST segment (zoom out, back
        # to the hold) does not, so the wrap interval back to t=0 is close to KEYFRAME_SPACING_S
        # wide instead of a sliver (see f6's own comment above for the instability this avoids).
        last_i = n_samples - 1 if segment_index == last_segment_index else n_samples
        if is_orbit_sweep:
            yaw_end_total = yaw_now + 360.0
        elif yaw_target is _UNWIND_TO_FIRST_KEYFRAME:
            # The zoom-out beat's own real job: wind the yaw accumulated since the hold (by the
            # orbit's own deliberate +360 sweep) back down to the exact literal number keyframe[0]
            # holds, over the whole beat, not the shortest MODULAR path. _accumulate_yaw would see
            # the orbit's own +360 as already physically equivalent to keyframe[0]'s own value and
            # choose a delta of zero, leaving the entire real -360 degree unwind to happen inside
            # the wrap interval alone, well under a second wide: a real, measured regression (round
            # 9's own second smoothness check) that forced exactly the same kind of overshoot the
            # settle segments above were built to remove, just moved to the opposite end of the
            # loop instead of fixed.
            yaw_end_total = yaw_vals[0]
        elif yaw_target is not None:
            yaw_end_total = _accumulate_yaw(yaw_now, yaw_target)
        else:
            yaw_end_total = yaw_now
        yaw_start_this_segment = yaw_now
        for i in range(1, last_i + 1):
            frac_linear = i / n_samples
            frac_eased = frac_linear if is_orbit_sweep else ease_in_out(frac_linear)
            times.append(t_start + span * frac_linear)
            s_vals.append(s_start + (s_end - s_start) * frac_eased)
            pitch_vals.append(pitch_start + (pitch_end - pitch_start) * frac_eased)
            dist_vals.append(dist_start + (dist_end - dist_start) * frac_eased)
            # Yaw eases exactly like every other channel in an ordinary segment (frac_eased): a
            # real, measured regression (T20261104-171356 round 9's own first smoothness check)
            # found that interpolating yaw LINEARLY while pitch and distance still ease from a
            # near-nadir, tightly framed start rotates the frame's own rectangular footprint
            # relative to the band's long and short axes before pitch and distance have eased
            # enough to afford the room that rotation costs, forcing the per-frame correction to
            # shrink distance hard in the first few frames after the hold. Only the orbit sweep
            # itself turns at a constant rate (frac_linear), which is what "a constant rate" means
            # there specifically.
            yaw_vals.append(yaw_start_this_segment
                           + (yaw_end_total - yaw_start_this_segment) * frac_eased)
        yaw_now = yaw_end_total

    return times, s_vals, yaw_vals, pitch_vals, dist_vals


@functools.lru_cache(maxsize=8)
def _cached_flight_plan(band: Tuple[float, float, float, float], z_top: float, z_bot: float,
                        occupancy_extent: Tuple[float, float, float, float]
                        ) -> Tuple[_Geometry, _PeriodicCubicSpline, _PeriodicCubicSpline, list, list]:
    """Builds (or returns the cached) _Geometry, the s and yaw splines, and the per-frame pitch and
    distance for one (band, z_top, z_bot, occupancy_extent): expensive enough (TOTAL_FRAMES
    corrections, each up to a few dozen frame_is_provably_full calls) to build once and reuse
    across every frame of one render; still well under a second, since frame_is_provably_full is
    plain trigonometry, no raycasting.

    A frame outside the whole-model frame family (frame_is_exempt_from_full_frame_rule) is never
    passed through _correct_pitch_and_distance at all: that correction exists to guarantee the
    band-based provably-full rule, which round 10's hold and end-on view deliberately do not
    follow (Lauren: "there can be black space on top and bottom, but the full width needs to be
    shown"), so an exempt frame's own pitch and distance are exactly its own designed (spline)
    value, never corrected and never smoothed together with a neighbour's.
    """
    geo = _Geometry(band, occupancy_extent)
    slab_thickness_m = z_top - z_bot
    times, s_vals, yaw_vals, pitch_vals, dist_vals = _flight_keyframes(geo, slab_thickness_m)
    s_spline = _PeriodicCubicSpline(times, s_vals, FLIGHT_DURATION_S)
    yaw_spline = _PeriodicCubicSpline(times, yaw_vals, FLIGHT_DURATION_S)
    pitch_spline = _PeriodicCubicSpline(times, pitch_vals, FLIGHT_DURATION_S)
    dist_spline = _PeriodicCubicSpline(times, dist_vals, FLIGHT_DURATION_S)

    # The hold's own frames (t_s outside (TOPDOWN_START_S, TOTAL_DURATION_S)) are never read back
    # through this array (camera_pose_at special-cases them directly), but smooth_safety_bound's
    # own window, for a flight frame close to the hold/flight boundary, DOES reach back across it:
    # filling these placeholders with the hold's own real, already-correct contain-fit distance
    # (never an arbitrary floor) keeps that window honest (a real, measured regression otherwise,
    # round 9: an arbitrary DISTANCE_FLOOR_M placeholder here pulled the very first flight frame's
    # own smoothed distance down to that floor too, an 85 m/s lurch away from the hold's own true
    # distance). d_contain, not round 9's own d_topdown: the hold's own distance changed in round
    # 10 (the hold now contain-fits the occupancy extent, not the band), so this placeholder must
    # match it or the same contamination returns, just against the new value instead of the old.
    d_contain = _contain_fit_topdown_distance(geo.occupancy_long_extent, geo.occupancy_short_extent,
                                              slab_thickness_m)
    raw_pitch = [TOPDOWN_PITCH_DEG] * TOTAL_FRAMES
    raw_dist = [d_contain] * TOTAL_FRAMES
    exempt = [True] * TOTAL_FRAMES  # a hold-period frame index is exempt too: it is never read
                                    # back through this array either way, but marking it exempt
                                    # keeps this list's own meaning consistent with frame_is_
                                    # exempt_from_full_frame_rule for every frame it does cover
    for frame_index in range(TOTAL_FRAMES):
        t_s = frame_index / FPS
        if t_s <= TOPDOWN_START_S or t_s >= TOTAL_DURATION_S:
            continue
        offset = t_s - TOPDOWN_START_S
        pitch_designed = pitch_spline.value_at(offset)
        dist_designed = dist_spline.value_at(offset)
        if _is_exempt_offset(offset):
            raw_pitch[frame_index] = pitch_designed
            raw_dist[frame_index] = dist_designed
            continue
        exempt[frame_index] = False
        s = s_spline.value_at(offset)
        yaw = yaw_spline.value_at(offset)
        look_at = (*geo.along_world(s), z_top)
        pitch, dist = _correct_pitch_and_distance(look_at, yaw, pitch_designed, dist_designed,
                                                   band, z_top, z_bot)
        raw_pitch[frame_index] = pitch
        raw_dist[frame_index] = dist

    smoothed_pitch = smooth_safety_bound(raw_pitch, PITCH_SMOOTH_WINDOW_FRAMES,
                                         PITCH_SMOOTH_WINDOW_FRAMES, take_min=False)
    smoothed_dist = smooth_safety_bound(raw_dist, DISTANCE_SMOOTH_WINDOW_FRAMES,
                                        DISTANCE_SMOOTH_WINDOW_FRAMES, take_min=True)
    # An exempt frame keeps its own exact designed value: the smoothing pass above exists only to
    # protect a NORMAL frame's own safety bound near a boundary (see this function's own docstring
    # and the placeholder comment above); running it over an exempt frame too, and then discarding
    # that result here, is simpler and exactly as correct as excluding exempt frames from the pass
    # outright, since raw_pitch/raw_dist already hold the exempt frame's own unsmoothed value.
    for frame_index in range(TOTAL_FRAMES):
        if exempt[frame_index]:
            smoothed_pitch[frame_index] = raw_pitch[frame_index]
            smoothed_dist[frame_index] = raw_dist[frame_index]
    return geo, s_spline, yaw_spline, smoothed_pitch, smoothed_dist


def camera_pose_at(t_s: float, band: Tuple[float, float, float, float], z_top: float, z_bot: float,
                   occupancy_extent: Tuple[float, float, float, float]) -> CameraPose3D:
    """The camera's world pose at `t_s` seconds into the flyover of a survey whose solid band is
    `band` (x_min, x_max, y_min, y_max), with real-surface planes `z_top` (its highest point) and
    `z_bot` (a robust low estimate), and whose full real footprint (ragged edges and internal
    holes included, never shrunk the way `band` is) is `occupancy_extent`: see this module's own
    docstring for where these four values come from (blender_flyover_render.py: `band`, `z_top`
    and `z_bot` by raycasting the real mesh into a heightfield, `occupancy_extent` from that same
    heightfield's own occupancy mask, flyover3d_footprint.occupancy_bounding_box) and why every
    frame outside the whole-model frame family (frame_is_exempt_from_full_frame_rule) this
    function returns is provably full (frame_is_provably_full), not merely likely so; a frame
    inside that family instead satisfies end_on_view_is_fit (the hold and the end-on view) or is a
    smooth transition between the two rules, with no test of its own.

    t_s in [0, TOPDOWN_START_S] (the opening hold) and t_s >= TOTAL_DURATION_S (the loop's own
    closing instant) return the exact same static pose; every t_s between is the periodic spline's
    own value at that moment, corrected (outside the exempt family) and smoothed once per (band,
    z_top, z_bot, occupancy_extent) and cached (_cached_flight_plan).

    Raises:
        ValueError: a negative time, or `z_bot` at or above `z_top`.
    """
    if t_s < 0:
        raise ValueError(f"a flyover time must be 0 or more, got {t_s!r}")
    if z_bot >= z_top:
        raise ValueError(f"z_bot ({z_bot!r}) must be below z_top ({z_top!r})")
    geo, s_spline, yaw_spline, smoothed_pitch, smoothed_dist = _cached_flight_plan(
        band, z_top, z_bot, occupancy_extent)

    if t_s <= TOPDOWN_START_S or t_s >= TOTAL_DURATION_S:
        slab_thickness_m = z_top - z_bot
        look_at = (*geo.occupancy_center_world, z_top)
        distance = _contain_fit_topdown_distance(geo.occupancy_long_extent, geo.occupancy_short_extent,
                                                 slab_thickness_m)
        x, y, z = _position_from_look_at(look_at, geo.hold_yaw_deg, TOPDOWN_PITCH_DEG, distance)
        return CameraPose3D(x=x, y=y, z=z, yaw_deg=geo.hold_yaw_deg, pitch_deg=TOPDOWN_PITCH_DEG,
                            shift_y=0.0, height_above_top_m=z - z_top)

    offset = t_s - TOPDOWN_START_S
    frame_index = max(0, min(TOTAL_FRAMES - 1, round(t_s * FPS)))
    s = s_spline.value_at(offset)
    yaw = yaw_spline.value_at(offset)
    pitch = smoothed_pitch[frame_index]
    distance = smoothed_dist[frame_index]
    look_at = (*geo.along_world(s), z_top)
    x, y, z = _position_from_look_at(look_at, yaw, pitch, distance)
    return CameraPose3D(x=x, y=y, z=z, yaw_deg=yaw, pitch_deg=pitch, shift_y=0.0,
                        height_above_top_m=z - z_top)


def frame_times() -> list:
    """Every frame's t_s, TOTAL_FRAMES long, evenly spaced over [0, TOTAL_DURATION_S)."""
    return [frame_index / FPS for frame_index in range(TOTAL_FRAMES)]


# A scale bar only means something when the camera looks straight down at the reef (Task W4: "a
# scale bar in the top-down parts"); at any other pitch perspective stretches the ground distance
# non-uniformly across the frame, so no distance there is an honest "this many centimetres"
# caption. 89.5 catches every genuinely top-down moment and excludes every oblique one (pitch
# never exceeds 90 nor drops below REEF_EYE_PITCH_DEG=38 or ORBIT_PITCH_DEG=50).
SCALE_BAR_MIN_PITCH_DEG = 89.5


def ground_sampling_distance_m(pose: CameraPose3D, width_px: int, height_px: int) -> Optional[float]:
    """Metres per output pixel at `pose`'s own height, or None when `pose` is not top-down enough
    for a scale bar to mean anything (see SCALE_BAR_MIN_PITCH_DEG).

    The camera's fixed CAMERA_FOV_DEG applies to the render's wider side
    (Blender's AUTO sensor fit; width_px is always wider than height_px for
    this video), so the vertical ground coverage is the horizontal
    coverage scaled by the height-to-width pixel ratio; dividing by
    height_px gives the same metres-per-pixel either axis would. Uses
    pose.height_above_top_m, the camera's height above the band's own
    z_top, never pose.z (a real survey's own local coordinate frame does
    not put z_top at 0).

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
