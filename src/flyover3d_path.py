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

import bisect
import functools
import math
from dataclasses import dataclass, replace
from typing import Optional, Sequence, Tuple

# -- the timeline: seven beats, named and summed close to "60 to 90 seconds", slow throughout -----
# Lauren, T20261104-171356, round 7, 08:10 AST: "they also need to go about 10% faster." Every
# beat's own duration divides by SPEED_UP_FACTOR, keeping the same order and relative pacing (a
# beat that was twice as long as another still is); only the real-time scale changes.
SPEED_UP_FACTOR = 1.1

TOPDOWN_START_S = 5.0 / SPEED_UP_FACTOR     # (1) hold on the whole model, top-down
ORBIT_DOWN_S = 13.0 / SPEED_UP_FACTOR       # (2) descending spiral from top-down to reef eye level
TRAVERSE_S = 20.0 / SPEED_UP_FACTOR         # (3) fly the model's full length at reef eye level
FLY_UP_S = 8.0 / SPEED_UP_FACTOR            # (4) rise from reef eye level back to a top-down pose
TOPDOWN_PASS_S = 13.0 / SPEED_UP_FACTOR     # (5) a second top-down pass back along the length
ORBIT_AROUND_S = 13.0 / SPEED_UP_FACTOR     # (6) one full orbit, oblique, looking down
ZOOM_RETURN_S = 8.0 / SPEED_UP_FACTOR       # (7) zoom out and ease back to the start pose
TOTAL_DURATION_S = (TOPDOWN_START_S + ORBIT_DOWN_S + TRAVERSE_S + FLY_UP_S + TOPDOWN_PASS_S
                    + ORBIT_AROUND_S + ZOOM_RETURN_S)  # about 72.7s
FPS = 30
TOTAL_FRAMES = round(TOTAL_DURATION_S * FPS)

# -- smoothness: one continuous flight from the end of the opening hold to the end of the loop ---
# Lauren watched the first full-quality renders and asked "how are they so jerky?" (T20261104-
# 171356, round 7). Diagnosis (confirmed numerically, see tests/test_flyover3d_path.py's own
# TestSmoothFlightHasNoBeatSeamStops and the module's own design note below): every one of the
# seven beats eased its own local progress from 0 to 1 independently, so the camera decelerated
# to a near standstill and re-accelerated from rest at every one of the five internal beat
# boundaries within the flight (the coordinator's own measurement on a synthetic 20x4m strip at
# 24fps: under 2cm/s at 5, 18, 38, 46 and 72s). A second, separate defect at the same moment:
# the short yaw blends added in round 6 to fix the orbit and zoom-out's own framing (
# ORBIT_ENTRY_YAW_BLEND_FRACTION, ZOOM_RETURN_YAW_BLEND_FRACTION) cram a real angular change into
# a short span of time, which fixed where the camera looked but not how fast it turned to get
# there: a measured 373 degrees a second at the orbit entry, a genuine snap turn.
#
# The fix: beat 1's own hold (t in [0, TOPDOWN_START_S]) stays a literal, static pose, exactly as
# Lauren's own seven-beat ruling asks ("start top-down with the whole model filling the frame");
# everything from the end of the hold to the end of the loop (beats 2 through 7) is built once as
# a dense sequence of samples (_dense_flight_samples, still produced by the same per-beat shape
# formulas below, which keep every defect fix from rounds 2 through 6 unchanged), then walked at
# a speed-limited pace (_build_smooth_flight): never faster than MAX_TRANSLATION_SPEED_FRACTION_S
# long_extents a second or MAX_ANGULAR_SPEED_DEG_S a second, with a short, floor-limited ease
# only where the flight meets the hold at either end (FLIGHT_EASE_S), never at an internal beat
# boundary. camera_pose_at looks a requested time up in this one continuous table by arc length,
# so the seven beats' own old timing (each eased independently) no longer controls playback speed
# at all, only the shapes they trace out in space.
MAX_TRANSLATION_SPEED_FRACTION_S = 0.30   # long_extents a second; comfortably under the
                                          # coordinator's own measured 11 m/s peak on a 20m
                                          # strip (0.30 x 20 = 6 m/s) while still reading as
                                          # "slow... immersive" (Lauren's own words) at every scale
MAX_ANGULAR_SPEED_DEG_S = 45.0            # degrees a second; 1.5x the orbit sweep's own steady
                                          # rate (360 degrees over ORBIT_AROUND_S's own post-ease
                                          # span), comfortably under the coordinator's measured
                                          # 373 deg/s snap turn
FLIGHT_EASE_S = 1.5         # how long, at each end of the continuous flight, speed ramps from
                            # near-rest (see FLIGHT_EASE_FLOOR) up to (or down from) its own
                            # cap-limited pace, so leaving and returning to the hold is a visible
                            # glide, not an instant jump to full speed
FLIGHT_EASE_FLOOR = 0.1     # the slowest the ease multiplier ever reaches (10x slower than the
                            # cap-limited pace, never a literal zero: "no stop anywhere" rules out
                            # true rest mid-flight, including at the hold's own two edges)
DENSE_SAMPLE_HZ = 100       # raw samples a second used to build the arc-length table: fine enough
                            # that linear interpolation between consecutive samples is visually
                            # exact at any output frame rate this module supports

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

# -- camera height and orbit radius: "never accept black" (Lauren, T20261104-171356, round 7, ----
# 08:10 AST) -------------------------------------------------------------------------------------
# Every nadir and oblique height/radius below is now a fraction of short_extent (the bounding
# box's own SHORTER horizontal span, the transect's true cross-track width), not long_extent: a
# camera framed to fit the long axis inside the frame necessarily leaves black above and below a
# long, narrow transect (every real TCRMP transect is far longer than it is wide), so filling the
# frame edge to edge means zooming to the SHORT axis instead, at every beat, and letting the long
# axis run past the frame's own left and right edges, cropped, exactly as Lauren's own wording
# asks ("zoomed in so the transect's width fills the frame from top to bottom"). Every value below
# is verified against flyover3d_footprint.view_coverage on a flat rectangular stand-in for both of
# this package's own two real surveys (5.71 x 2.88m and 10.27 x 1.26m: as different in proportion
# as two real transects are likely to be) before being checked again, per-frame, against this
# module's own tests and a real transparent-film render.

TOPDOWN_HEIGHT_MARGIN_FRACTION = 0.08  # every nadir moment (the opening and closing hold, the
                                      # second top-down pass): how far inside the exact fit
                                      # _Geometry.topdown_height_m keeps both axes, against a real
                                      # footprint's own raggedness. A single fixed multiple of
                                      # short_extent cannot be safe for every survey, or even for
                                      # one survey both trimmed and untrimmed: it bounds the
                                      # vertical fit only, and whether that height also fits the
                                      # long axis inside frame depends on the long-to-short ratio
                                      # in effect at the time, which footprint_band trimming
                                      # changes. Found as a real, measured defect (T20261104-
                                      # 171356, round 7): 1.30 of short_extent, picked from a hand
                                      # calculation never actually checked at that value (only
                                      # smaller, always-safe fractions were checked), left up to
                                      # 68 percent background once a real survey's own trimmed
                                      # long axis (3.998m, down from 5.711m untrimmed) no longer
                                      # comfortably exceeded that height's own horizontal reach
                                      # (4.497m). topdown_height_m now takes the smaller of what
                                      # each axis needs, so it is correct for any ratio.
REEF_EYE_HEIGHT_FRACTION = 0.10       # reef eye level: low and close, immersive; now a fraction
                                      # of short_extent (was long_extent), verified zero
                                      # background on both real surveys up to a height_frac of
                                      # about 0.11, so 0.10 keeps a real margin
ORBIT_AROUND_RADIUS_SHORT_FRACTION = 0.40  # the whole-model orbit's distance from the model's
                                           # own centre, now a fraction of short_extent (was 0.90
                                           # of long_extent): a transect's own long axis is often
                                           # several times its short axis (10.27 vs 1.26m on
                                           # MRS_T1_2025_pbl), so an orbit wide enough to see the
                                           # whole length from every angle cannot also stay full
                                           # at every angle; this keeps the camera close enough to
                                           # the transect's own centreline that the frame stays
                                           # full from any angle around the circle (verified: zero
                                           # background up to about 0.48 on both real surveys'
                                           # own stand-ins, so 0.40 keeps a real margin), at the
                                           # cost of no longer showing the survey's own full
                                           # length in one frame during this beat
ORBIT_AROUND_HEIGHT_SHORT_FRACTION = 0.40  # the whole-model orbit's height above the reef top,
                                           # same fraction and the same reasoning as the radius

# How far inset from each end of the transect the traverse's own travel stays (a fraction of
# long_extent): keeps the oblique traverse's own gaze from looking past the transect's own end
# into open water (T20261104-171356, round 2: "reef only in one corner of the frame"); unaffected
# by the short_extent-based height change above, since insets move along the long axis only.
TRAVERSE_INSET_FRACTION = 0.30

# Beats 2 and 4 (the spiral descent and the climb back up) hold position fixed at one end of the
# traverse while height and pitch move between their own two endpoint states; both endpoints are
# independently safe (reef eye level inherits the traverse's own TRAVERSE_INSET_FRACTION margin;
# nadir inherits topdown_height_m's own dual-axis safety), but nothing previously stopped the
# forward gaze from reaching past the solid band's own edge at an INTERMEDIATE pitch, where height
# has already grown (climbing) or not yet shrunk (descending) as much as the steepening pitch
# alone would suggest is needed. Found as a real, measured defect (T20261104-171356, round 7,
# confirmed numerically against this module's own numbers before any render): the climb's own
# shallow-edge ray reached nearly half a metre past the solid band's own far edge at an
# intermediate pitch, on a real survey. CLIMB_DESCENT_PITCH_CAP_CEILING_DEG is where capping
# stops: beyond it the nadir endpoint's own established safety takes over directly, blended in
# smoothly over the final CLIMB_DESCENT_CAP_BLEND_FRACTION of the beat so the capped and uncapped
# schedules meet exactly, not with a jump, at the beat's own close.
CLIMB_DESCENT_PITCH_CAP_CEILING_DEG = 85.0
CLIMB_DESCENT_CAP_BLEND_FRACTION = 0.15


def _climb_descent_height_cap_m(pitch_deg: float, inset_margin_m: float) -> float:
    """The height, at `pitch_deg` (degrees below horizon), whose own shallowest visible ray (the
    top of frame, pitch_deg minus the vertical half field of view) reaches no further than
    `inset_margin_m` ahead: the same reach-from-height relationship TRAVERSE_INSET_FRACTION's own
    docstring already uses for the traverse's own fixed reef-eye pitch, generalized to any pitch
    so beats 2 and 4 can apply it across their own full pitch range, not just at one fixed angle.
    Returns a very large (effectively uncapped) value once the shallow ray's own angle above
    horizontal is near zero or negative, where "how far it reaches" stops being a useful bound."""
    shallow_ray_deg = pitch_deg - math.degrees(math.atan(_HALF_V_FOV_TAN))
    if shallow_ray_deg <= 1.0:
        return math.inf
    return inset_margin_m * math.tan(math.radians(shallow_ray_deg))


def _view_reach_ahead_m(height_m: float, pitch_deg: float) -> float:
    """How far ahead of the point directly below the camera its own shallowest visible ray (the
    top of frame) reaches, at `height_m` above that point and `pitch_deg` below horizon: the
    inverse of _climb_descent_height_cap_m's own reach-from-height relationship (that function
    solves "what height keeps the reach inside a given margin"; this solves "how far does a given
    height actually reach"), used by _traverse_ends to size the traverse's own inset from the
    real, measured geometry instead of a flat fraction of long_extent that takes no account of
    how far an oblique view actually looks ahead (Lauren, T20261104-171356, round 7: a dolly
    correction pulled the camera 0.55 m below the model's own top, into the relief, because the
    traverse's own fixed-fraction inset left its 38-degree view reaching past the model's real
    edge at the far end of a real survey, forcing far more correction there than anywhere else on
    the same path). Returns a very large (effectively unbounded) reach once the shallow ray's own
    angle above horizontal is near zero or negative, the same convention
    _climb_descent_height_cap_m uses for the same edge case.
    """
    shallow_ray_deg = pitch_deg - math.degrees(math.atan(_HALF_V_FOV_TAN))
    if shallow_ray_deg <= 1.0:
        return math.inf
    return height_m / math.tan(math.radians(shallow_ray_deg))


def _capped_climb_descent_height(raw_height: float, pitch_deg: float, s: float, geo: "_Geometry"
                                 ) -> float:
    """`raw_height`, capped by _climb_descent_height_cap_m while `pitch_deg` is below
    CLIMB_DESCENT_PITCH_CAP_CEILING_DEG, blended smoothly back to the uncapped `raw_height` over
    the beat's own final CLIMB_DESCENT_CAP_BLEND_FRACTION of `s` (0 to 1), so the capped and
    uncapped schedules meet exactly at s=1, never a jump where capping stops. Never below
    MIN_HEIGHT_ABOVE_TOP_M: on a very short transect the reach-based cap can ask for less than
    what is physically sensible regardless of scale, the same floor height_above_top and
    height_above_short already enforce for every other beat."""
    inset_margin_m = TRAVERSE_INSET_FRACTION * geo.long_extent
    capped = max(MIN_HEIGHT_ABOVE_TOP_M,
                min(raw_height, _climb_descent_height_cap_m(pitch_deg, inset_margin_m)))
    blend_start = 1.0 - CLIMB_DESCENT_CAP_BLEND_FRACTION
    if s <= blend_start:
        return capped
    return _lerp(capped, raw_height, (s - blend_start) / CLIMB_DESCENT_CAP_BLEND_FRACTION)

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

# Beat 4's own climb holds position fixed at traverse_end, so the correct forward-facing yaw
# (_yaw_facing(*geo.direction), the same heading the traverse itself just used) is one constant
# value for almost the whole beat; only a short trailing fraction blends toward nadir_yaw_deg, for
# continuity with beat 5's own opening pose (pitch 90 there, where a forward-facing yaw no longer
# means a look direction at all). Blending across the whole beat, as an earlier version of this
# module did, dragged the camera's own gaze point sideways by over half a metre at mid-climb on a
# real survey (T20261104-171356, round 7, confirmed directly against this module's own numbers
# before any render), the same class of defect ORBIT_ENTRY_YAW_BLEND_FRACTION's own docstring
# describes for a different beat.
FLY_UP_YAW_BLEND_FRACTION = 0.12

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
ASPECT_HEIGHT_OVER_WIDTH = 9.0 / 16.0  # this package's one fixed output shape, every resolution
# tan(half the vertical FOV): ground_sampling_distance_m's own documented relationship
# (vertical ground coverage is the horizontal coverage scaled by height/width) rearranged, since
# both sides of a right triangle scale together: tan(half_v) = tan(half_h) * (height / width).
_HALF_V_FOV_TAN = math.tan(math.radians(CAMERA_FOV_DEG) / 2.0) * ASPECT_HEIGHT_OVER_WIDTH
CLEARANCE_SAFETY_FRACTION = 0.15  # extra margin beat 6's own ease-in keeps above the bare
                                  # minimum height a flat look-at calculation would need, against
                                  # a real footprint's own raggedness (see _pose_in_beats, beat 6)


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
            metres, trimmed to `footprint_band` when one is given.
        short_extent: the other horizontal span (never trimmed: the band is
            along the long axis only, and is "fully covered" precisely
            because every row across the full short axis is occupied there).
        top_z: the bounding box's own top (the highest reef point the
            camera must always clear).
        near_world, far_world: the travel direction's two ends, each an
            (x, y) world point, trimmed to `footprint_band` when one is
            given. near_world is always the lower coordinate on the long
            axis, far_world the higher one (the module docstring's
            travel-direction rule); every beat that moves along the
            transect's length goes from near_world toward far_world.
        center_world: the long axis's own midpoint, at the cross axis's
            own midpoint: the point every orbiting beat circles and looks
            at, and the whole-model top-down beats' own position.
        direction: the unit (x, y) vector from near_world to far_world.
    """

    def __init__(self, bbox_min: tuple, bbox_max: tuple,
                footprint_band: Optional[Tuple[float, float]] = None):
        """Derive every measurement this module's beats need from one survey's world bounding
        box, trimmed along the long axis to `footprint_band` (start_frac, end_frac), each in
        [0, 1] from bbox_min's own long coordinate to bbox_max's, when one is given: the solid
        band flyover3d_footprint.solid_long_axis_band finds, excluding a real footprint's own
        ragged edges and holes, so the camera never frames a stretch with no mesh under it.
        `None` (the default) keeps the full bounding box, exactly as before this trim existed."""
        extents = (bbox_max[0] - bbox_min[0], bbox_max[1] - bbox_min[1])
        long_axis_is_x = extents[0] >= extents[1]
        self.short_extent = min(extents)
        self.top_z = bbox_max[2]
        center_cross = ((bbox_min[1] + bbox_max[1]) / 2.0 if long_axis_is_x
                        else (bbox_min[0] + bbox_max[0]) / 2.0)
        if long_axis_is_x:
            near_world = (bbox_min[0], center_cross)
            far_world = (bbox_max[0], center_cross)
        else:
            near_world = (center_cross, bbox_min[1])
            far_world = (center_cross, bbox_max[1])
        if footprint_band is not None:
            start_frac, end_frac = footprint_band
            near_world, far_world = (self.along_world(near_world, far_world, start_frac),
                                     self.along_world(near_world, far_world, end_frac))
        self.near_world, self.far_world = near_world, far_world
        self.center_world = ((self.near_world[0] + self.far_world[0]) / 2.0,
                             (self.near_world[1] + self.far_world[1]) / 2.0)
        dx, dy = self.far_world[0] - self.near_world[0], self.far_world[1] - self.near_world[1]
        length = math.hypot(dx, dy) or 1.0  # guards a degenerate (zero-length) transect
        self.direction = (dx / length, dy / length)
        self.long_extent = length  # already guarded above; reflects the trimmed band, not the raw bbox

    def height_above_top(self, fraction: float) -> float:
        """`fraction` of long_extent above top_z, floored at MIN_HEIGHT_ABOVE_TOP_M."""
        return max(MIN_HEIGHT_ABOVE_TOP_M, fraction * self.long_extent)

    def height_above_short(self, fraction: float) -> float:
        """`fraction` of short_extent, floored at MIN_HEIGHT_ABOVE_TOP_M: the "never accept
        black" framing constants (REEF_EYE_HEIGHT_FRACTION, ORBIT_AROUND_RADIUS_SHORT_FRACTION,
        ORBIT_AROUND_HEIGHT_SHORT_FRACTION) all scale from the transect's own true, narrow
        cross-track width, not its length, so the frame fills with reef at every beat rather than
        showing black above and below a long, thin transect."""
        short = self.short_extent if self.short_extent > 0 else self.long_extent
        return max(MIN_HEIGHT_ABOVE_TOP_M, fraction * short)

    def topdown_height_m(self, margin_fraction: float = TOPDOWN_HEIGHT_MARGIN_FRACTION) -> float:
        """The nadir height that keeps BOTH axes inside frame with `margin_fraction` in hand:
        short_extent fills the narrower (vertical) field of view, long_extent fills the wider
        (horizontal) one, at whatever long-to-short ratio this _Geometry actually has (which
        footprint_band trimming can change from the raw bounding box's own ratio). The smaller of
        what each axis independently allows governs, so this is correct for any survey's own
        proportions, not tuned against one case and assumed safe for every other (see
        TOPDOWN_HEIGHT_MARGIN_FRACTION's own docstring for the regression this replaced)."""
        # height * 2*tan(half_v_fov) <= short_extent * (1 - margin): short_extent still exceeds
        # the frame's own vertical coverage, so it overflows top and bottom with margin.
        height_for_short = (self.short_extent * (1.0 - margin_fraction)) / (2.0 * _HALF_V_FOV_TAN)
        # height * 2*tan(half_h_fov) <= long_extent * (1 - margin): the frame's own horizontal
        # coverage still fits inside long_extent, so it never reaches past the left or right edge.
        half_h_fov_tan = math.tan(math.radians(CAMERA_FOV_DEG) / 2.0)
        height_for_long = (self.long_extent * (1.0 - margin_fraction)) / (2.0 * half_h_fov_tan)
        return max(MIN_HEIGHT_ABOVE_TOP_M, min(height_for_short, height_for_long))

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
    far_world by whichever is larger of TRAVERSE_INSET_FRACTION and the reef-eye view's own real
    reach ahead (_view_reach_ahead_m, at REEF_EYE_HEIGHT_FRACTION's own height and
    REEF_EYE_PITCH_DEG), so the oblique reef-eye-level view never looks past the transect's own
    end into open water: a flat fraction alone can leave the view reaching past the real edge on
    a survey whose proportions it was never tuned against (Lauren, T20261104-171356, round 7: a
    dolly correction pulled the camera 0.55 m below the model's own top, into the relief, because
    the traverse's far end's own 38-degree view reached past the model's real edge at x 4.9 of
    5.7 m on a real survey, forcing far more correction there than the flat fraction anticipated).
    Clamped to at most half of long_extent, so a pathologically large reach can never invert
    start and end."""
    reach_m = _view_reach_ahead_m(geo.height_above_short(REEF_EYE_HEIGHT_FRACTION), REEF_EYE_PITCH_DEG)
    reach_fraction = reach_m / geo.long_extent if math.isfinite(reach_m) else 0.5
    inset_fraction = min(0.5, max(TRAVERSE_INSET_FRACTION, reach_fraction))
    start = geo.along_world(geo.near_world, geo.far_world, inset_fraction)
    end = geo.along_world(geo.near_world, geo.far_world, 1.0 - inset_fraction)
    return start, end


def _local_elevation(terrain_profile: Optional[Sequence[Tuple[float, float]]], frac: float,
                     fallback_z: float) -> float:
    """The reef's own local surface elevation `frac` of the way from traverse_start to
    traverse_end (0 to 1), linearly interpolated from `terrain_profile` (a sequence of (frac,
    local_z) pairs sorted by frac, each spanning the same [0, 1] the traverse beat itself uses).

    Returns `fallback_z` (the bounding box's own global top, the pre-round-7 behaviour) when
    `terrain_profile` is None (no real elevation sampling available, as in most unit tests and
    the DEM/orthomosaic fallback render) or empty, and clamps `frac` to the profile's own first
    and last sample outside its range rather than extrapolating.

    Needed because a fixed height above the model's single highest point left real black sky in
    the eye-level glide wherever the reef's own local surface sat well below that one point
    (T20261104-171356, round 5 trial, and this package's own P21 report, "a ninth issue... not
    fixed this round"): round 7 fixes it by measuring the real surface instead of assuming it.
    """
    if not terrain_profile:
        return fallback_z
    if frac <= terrain_profile[0][0]:
        return terrain_profile[0][1]
    if frac >= terrain_profile[-1][0]:
        return terrain_profile[-1][1]
    fracs = [p[0] for p in terrain_profile]
    i = bisect.bisect_right(fracs, frac) - 1
    i = max(0, min(i, len(terrain_profile) - 2))
    frac_a, z_a = terrain_profile[i]
    frac_b, z_b = terrain_profile[i + 1]
    span = frac_b - frac_a
    local_t = 0.0 if span <= 0.0 else (frac - frac_a) / span
    return _lerp(z_a, z_b, local_t)


def _pose_in_beats(t_s: float, geo: _Geometry,
                   terrain_profile: Optional[Sequence[Tuple[float, float]]] = None) -> tuple:
    """(world_xy, height_above_top, pitch_deg, yaw_deg) at `t_s`, the seven beats in order.
    `terrain_profile` (see _local_elevation) lets the eye-level glide (beat 3) hold its own
    clearance above the reef's real local surface instead of the bounding box's single highest
    point; every other beat is unaffected (each already references the model's own global top_z,
    which is what "always above the reef" means for a beat that is not skimming the surface)."""
    overview_height = geo.topdown_height_m()
    reef_eye_clearance = geo.height_above_short(REEF_EYE_HEIGHT_FRACTION)
    orbit_height = geo.height_above_short(ORBIT_AROUND_HEIGHT_SHORT_FRACTION)
    orbit_radius = ORBIT_AROUND_RADIUS_SHORT_FRACTION * geo.short_extent
    traverse_start, traverse_end = _traverse_ends(geo)
    # Beat 4 and 5 (the climb back up and the second top-down pass) use the same nadir height as
    # the opening and closing hold: both are genuinely top-down, so the same short-axis framing
    # applies without a separate constant.
    topdown_pass_height = overview_height
    # beat 1 and the loop point: nadir_yaw_deg, not an arbitrary 0.0, so the opening and closing
    # whole-model frame already has the transect horizontal, matching the top-down pass (beat 5).
    start_pose = (geo.center_world, overview_height, TOPDOWN_PITCH_DEG, geo.nadir_yaw_deg)

    def reef_eye_height_at(frac: float) -> float:
        """height_above_top for reef_eye_clearance above the reef's own real local surface
        `frac` of the way along the traverse (see _local_elevation): with no terrain_profile,
        _local_elevation falls back to geo.top_z, which collapses this to the flat
        reef_eye_clearance every beat used before terrain-following existed."""
        return (_local_elevation(terrain_profile, frac, geo.top_z) + reef_eye_clearance) - geo.top_z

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
        pitch = _lerp(TOPDOWN_PITCH_DEG, REEF_EYE_PITCH_DEG, s)
        raw_height = _lerp(overview_height, reef_eye_height_at(0.0), s)
        # this beat runs nadir (s=0, already safe) toward reef eye (s=1, already safe via
        # TRAVERSE_INSET_FRACTION): capping and its own blend-back run in the opposite direction
        # from beat 4's, so 1 - s plays the role _capped_climb_descent_height's own s plays there.
        height = _capped_climb_descent_height(raw_height, pitch, 1.0 - s, geo)
        if s < ORBIT_DOWN_YAW_BLEND_FRACTION:
            yaw = _lerp_angle_deg(start_pose[3], _yaw_look_at(position, geo.center_world),
                       s / ORBIT_DOWN_YAW_BLEND_FRACTION)
        else:
            yaw = _yaw_look_at(position, geo.center_world)
        return position, height, pitch, yaw

    # (3) traverse the full length at reef eye level, looking along and down onto it. Height
    # tracks the reef's own real local surface the whole way (reef_eye_height_at(s), not a flat
    # reef_eye_clearance above the bounding box's single highest point): a fixed clearance above
    # one global high point left real black sky wherever the local surface sat well below it
    # (this package's own P21 report, "a ninth issue... not fixed this round"; fixed in round 7).
    if t_s <= _T3:
        s = ease_in_out((t_s - _T2) / TRAVERSE_S)
        position = _lerp_point(traverse_start, traverse_end, s)
        yaw = _yaw_facing(*geo.direction)
        return position, reef_eye_height_at(s), REEF_EYE_PITCH_DEG, yaw

    # (4) fly back up, position held at the traverse's own far end. Yaw holds the traverse's own
    # forward-facing direction (position is fixed, so that heading does not change) for nearly the
    # whole beat, blending to nadir_yaw_deg only in a short trailing fraction, for continuity with
    # beat 5's own opening pose (see FLY_UP_YAW_BLEND_FRACTION).
    if t_s <= _T4:
        s = ease_in_out((t_s - _T3) / FLY_UP_S)
        pitch = _lerp(REEF_EYE_PITCH_DEG, TOPDOWN_PITCH_DEG, s)
        raw_height = _lerp(reef_eye_height_at(1.0), topdown_pass_height, s)
        # this beat runs reef eye (s=0, already safe) toward nadir (s=1, already safe): s itself
        # plays the role _capped_climb_descent_height expects directly.
        height = _capped_climb_descent_height(raw_height, pitch, s, geo)
        facing_yaw = _yaw_facing(*geo.direction)
        blend_start = 1.0 - FLY_UP_YAW_BLEND_FRACTION
        if s < blend_start:
            yaw = facing_yaw
        else:
            yaw = _lerp_angle_deg(facing_yaw, geo.nadir_yaw_deg, (s - blend_start) / FLY_UP_YAW_BLEND_FRACTION)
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
            # height and pitch are derived from the look-at geometry itself (how far centre_world
            # is from the current position, horizontally), not a fixed lerp toward orbit_height
            # and ORBIT_PITCH_DEG: beat 5 can end this ease-in anywhere along the transect's own
            # length (traverse_start is not generally close to centre_world on an elongated
            # survey, T20261104-171356 round 7), so a fixed-schedule lerp that assumes a roughly
            # constant distance-to-centre, tuned for a compact survey, left centre_world outside
            # the frame for a real, measured stretch on a long, narrow one (confirmed directly:
            # MRS_T1_2025_pbl's own proportions, over 50 degrees off at the very start of the
            # ease-in). CLEARANCE_SAFETY_FRACTION keeps real margin above the bare minimum a flat
            # look-at would need, against a real footprint's own raggedness.
            dist_to_centre = math.hypot(position[0] - geo.center_world[0],
                                        position[1] - geo.center_world[1])
            needed_height = (dist_to_centre / _HALF_V_FOV_TAN * (1.0 + CLEARANCE_SAFETY_FRACTION)
                            if dist_to_centre > 0.0 else orbit_height)
            needed_pitch = (math.degrees(math.atan2(needed_height, dist_to_centre))
                           if dist_to_centre > 0.0 else TOPDOWN_PITCH_DEG)
            if s < ORBIT_ENTRY_YAW_BLEND_FRACTION:
                blend = s / ORBIT_ENTRY_YAW_BLEND_FRACTION
                height = _lerp(topdown_pass_height, max(needed_height, orbit_height), blend)
                pitch = _lerp(TOPDOWN_PITCH_DEG, needed_pitch, blend)
                yaw = _lerp_angle_deg(geo.nadir_yaw_deg, entry_look_at_yaw, blend)
            else:
                height = max(needed_height, orbit_height)
                pitch = needed_pitch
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


def _forward_vector(yaw_deg: float, pitch_deg: float) -> Tuple[float, float, float]:
    """The unit world (x, y, z) direction a camera at `yaw_deg`/`pitch_deg` looks along, by the
    same convention _yaw_facing's own docstring documents (pitch about local X, then yaw about
    world Z). Used only to measure the angle between two consecutive poses' own look directions
    (see _build_smooth_flight), never to set a pose: camera_pose_at still returns yaw/pitch."""
    theta = math.radians(90.0 - pitch_deg)
    yaw = math.radians(yaw_deg)
    fx, fy, fz = 0.0, math.sin(theta), -math.cos(theta)
    return fx * math.cos(yaw) - fy * math.sin(yaw), fx * math.sin(yaw) + fy * math.cos(yaw), fz


def _angle_between_deg(v1: Tuple[float, float, float], v2: Tuple[float, float, float]) -> float:
    """The angle, in degrees, between two unit vectors (clamped against float roundoff pushing
    their dot product a hair outside [-1, 1], which would otherwise make acos raise)."""
    dot = max(-1.0, min(1.0, v1[0] * v2[0] + v1[1] * v2[1] + v1[2] * v2[2]))
    return math.degrees(math.acos(dot))


def _dense_flight_samples(geo: _Geometry,
                          terrain_profile: Optional[Tuple[Tuple[float, float], ...]]
                          ) -> list:
    """(t_raw, x, y, z, yaw_deg, pitch_deg) for DENSE_SAMPLE_HZ samples a second from the end of
    the opening hold (_T1) to the end of the loop (TOTAL_DURATION_S): the continuous flight's own
    raw shape, straight from _pose_in_beats (every beat-2-through-7 fix from rounds 2 through 6
    unchanged), before _build_smooth_flight reparametrizes how fast it is walked."""
    span = TOTAL_DURATION_S - _T1
    n = max(2, round(span * DENSE_SAMPLE_HZ))
    samples = []
    for i in range(n + 1):
        t = _T1 + span * i / n
        (x, y), height_above_top, pitch_deg, yaw_deg = _pose_in_beats(t, geo, terrain_profile)
        samples.append((t, x, y, geo.top_z + height_above_top, yaw_deg, pitch_deg))
    return samples


def _build_smooth_flight(geo: _Geometry,
                         terrain_profile: Optional[Tuple[Tuple[float, float], ...]]
                         ) -> Tuple[list, list]:
    """(samples, tau_cumulative): `samples` is _dense_flight_samples' own list; `tau_cumulative`
    is each sample's own cumulative position along a speed-limited walk of that same list, in
    seconds, from 0 (the first sample, at _T1) to FLIGHT_S (the last, at TOTAL_DURATION_S).

    Every step's own minimum time is the larger of what MAX_TRANSLATION_SPEED_FRACTION_S and
    MAX_ANGULAR_SPEED_DEG_S would need (never faster than either cap allows), divided by a
    smoothstep ease multiplier, floored at FLIGHT_EASE_FLOOR, that only differs from 1 within
    FLIGHT_EASE_S of either end of the flight: elsewhere the walk only ever slows down for a
    genuinely sharp turn, never for an old beat boundary the seven-beat design no longer marks in
    any way the timing can see (T20261104-171356, round 7: "how are they so jerky?"). The whole
    raw walk is then rescaled by one constant factor so its own total exactly fills FLIGHT_S,
    preserving where it went faster or slower relative to the rest, never violating either cap
    (the rescale can only slow the whole walk down further, when the cap-limited raw minimum
    already fits inside FLIGHT_S, which every real survey this package has measured does).
    """
    samples = _dense_flight_samples(geo, terrain_profile)
    max_translation_speed = max(1e-6, MAX_TRANSLATION_SPEED_FRACTION_S * geo.long_extent)
    flight_s = TOTAL_DURATION_S - _T1
    cumulative = [0.0] * len(samples)
    for i in range(1, len(samples)):
        t0, x0, y0, z0, yaw0, pitch0 = samples[i - 1]
        t1, x1, y1, z1, yaw1, pitch1 = samples[i]
        arc_m = math.sqrt((x1 - x0) ** 2 + (y1 - y0) ** 2 + (z1 - z0) ** 2)
        # Two different angular changes, the larger governs: the look direction's own change
        # (_angle_between_deg on the forward vectors) understates a fast yaw change near nadir,
        # where pitch alone already points the forward vector straight down and yaw barely moves
        # it further, yet the image still visibly spins about its own centre; raw_yaw_deg_s
        # catches that screen-spin case directly (confirmed as the coordinator's own reported 373
        # deg/s snap at the old orbit entry, T20261104-171356 round 7: a near-nadir moment where
        # the look-direction angle alone measured only 73 deg/s for the same frame pair).
        look_angle_deg = _angle_between_deg(_forward_vector(yaw0, pitch0), _forward_vector(yaw1, pitch1))
        raw_yaw_delta = abs(yaw1 - yaw0)
        raw_yaw_delta = min(raw_yaw_delta, 360.0 - raw_yaw_delta)
        angle_deg = max(look_angle_deg, raw_yaw_delta)
        min_dt = max(arc_m / max_translation_speed, angle_deg / MAX_ANGULAR_SPEED_DEG_S, 1e-9)
        t_mid = (t0 + t1) / 2.0
        if FLIGHT_EASE_S > 0.0:
            from_start = ease_in_out((t_mid - _T1) / FLIGHT_EASE_S)
            from_end = ease_in_out((TOTAL_DURATION_S - t_mid) / FLIGHT_EASE_S)
            ease_mult = max(FLIGHT_EASE_FLOOR, min(from_start, from_end))
        else:
            ease_mult = 1.0
        cumulative[i] = cumulative[i - 1] + min_dt / ease_mult
    raw_total = cumulative[-1] if cumulative[-1] > 0.0 else 1.0
    rescale = flight_s / raw_total
    tau_cumulative = [c * rescale for c in cumulative]
    return samples, tau_cumulative


@functools.lru_cache(maxsize=8)
def _cached_smooth_flight(bbox_min: tuple, bbox_max: tuple,
                          footprint_band: Optional[Tuple[float, float]],
                          terrain_profile: Optional[Tuple[Tuple[float, float], ...]]
                          ) -> Tuple[_Geometry, list, list]:
    """Builds (or returns the cached) _Geometry and _build_smooth_flight result for one
    (bbox, footprint_band, terrain_profile) combination: expensive enough (thousands of
    _pose_in_beats calls) to build once and reuse across every frame of one render, cheap enough
    (well under a second) that rebuilding it for a genuinely new survey is never a concern."""
    geo = _Geometry(bbox_min, bbox_max, footprint_band)
    samples, tau_cumulative = _build_smooth_flight(geo, terrain_profile)
    return geo, samples, tau_cumulative


def camera_pose_at(t_s: float, bbox_min: tuple, bbox_max: tuple,
                   footprint_band: Optional[Tuple[float, float]] = None,
                   terrain_profile: Optional[Sequence[Tuple[float, float]]] = None
                   ) -> CameraPose3D:
    """The camera's world pose at `t_s` seconds into the flyover of a model spanning
    `bbox_min` to `bbox_max` (each an (x, y, z) triple in the model's own metres).

    `footprint_band` (start_frac, end_frac), from flyover3d_footprint.solid_long_axis_band, trims
    the long axis to the stretch a real footprint is solid across; `None` keeps the full bounding
    box. `terrain_profile` ((frac, local_z) pairs; see _local_elevation) lets the eye-level glide
    follow the reef's own real surface; `None` falls back to the bounding box's own global top.

    t_s in [0, TOPDOWN_START_S] (the opening hold) and t_s >= TOTAL_DURATION_S (the loop's own
    closing instant) return the exact same static pose (see _pose_in_beats); every t_s between
    is looked up by arc length in a continuous, speed-limited flight built once per (bbox,
    footprint_band, terrain_profile) and cached (_cached_smooth_flight), not computed by
    re-easing each of the seven beats independently the way earlier rounds of this module did
    (T20261104-171356, round 7, diagnosed the jerk that caused: every beat decelerating to a near
    standstill at its own two ends, seven times a loop).

    Raises:
        ValueError: for a negative time, or a bounding box with bbox_max
            below bbox_min on any axis.
    """
    if t_s < 0:
        raise ValueError(f"a flyover time must be 0 or more, got {t_s!r}")
    if any(bbox_max[i] < bbox_min[i] for i in range(3)):
        raise ValueError(f"bbox_max {bbox_max!r} is below bbox_min {bbox_min!r} on some axis")
    tp_key = tuple(terrain_profile) if terrain_profile else None
    geo, samples, tau_cumulative = _cached_smooth_flight(tuple(bbox_min), tuple(bbox_max),
                                                          footprint_band, tp_key)
    if t_s <= _T1 or t_s >= TOTAL_DURATION_S:
        # The exact same pose either way (see _pose_in_beats's own start_pose, reused verbatim at
        # the loop's own close): always anchored at t_s=0.0 (never TOTAL_DURATION_S, which would
        # instead fall through to beat 7's own ease-out formula, a floating-point-equivalent but
        # not bit-identical value), so the loop closes by exact equality, not mere proximity.
        (world_x, world_y), height_above_top, pitch_deg, yaw_deg = _pose_in_beats(
            0.0, geo, tp_key)
        return CameraPose3D(x=world_x, y=world_y, z=geo.top_z + height_above_top, yaw_deg=yaw_deg,
                            pitch_deg=pitch_deg, shift_y=0.0, height_above_top_m=height_above_top)

    target_tau = t_s - _T1
    i = bisect.bisect_right(tau_cumulative, target_tau)
    i = max(1, min(i, len(tau_cumulative) - 1))
    tau_a, tau_b = tau_cumulative[i - 1], tau_cumulative[i]
    span = tau_b - tau_a
    frac = 0.0 if span <= 0.0 else (target_tau - tau_a) / span
    _, xa, ya, za, yawa, pitcha = samples[i - 1]
    _, xb, yb, zb, yawb, pitchb = samples[i]
    world_x, world_y = _lerp(xa, xb, frac), _lerp(ya, yb, frac)
    z = _lerp(za, zb, frac)
    pitch_deg = _lerp(pitcha, pitchb, frac)
    yaw_deg = _lerp_angle_deg(yawa, yawb, frac)
    height_above_top = z - geo.top_z
    return CameraPose3D(x=world_x, y=world_y, z=z, yaw_deg=yaw_deg, pitch_deg=pitch_deg,
                        shift_y=0.0, height_above_top_m=height_above_top)


def traverse_ends_for(bbox_min: tuple, bbox_max: tuple,
                      footprint_band: Optional[Tuple[float, float]] = None) -> Tuple[tuple, tuple]:
    """(traverse_start, traverse_end): the eye-level glide's own two (x, y) endpoints for a
    survey spanning `bbox_min` to `bbox_max`, trimmed to `footprint_band` when one is given (see
    _Geometry). The one public entry point blender_flyover_render.py's own terrain-profile
    sampling needs, so it never reaches into this module's own private _Geometry/_traverse_ends."""
    return _traverse_ends(_Geometry(bbox_min, bbox_max, footprint_band))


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


# -- smoothing a per-frame safety bound without ever losing the safety it guarantees ---------------
# Lauren, T20261104-171356, round 7 (08:10 AST follow-up): rather than hand-tuned margins, two real
# per-frame safety numbers (how far the camera may dolly in before its own view stops being full,
# and how high the terrain under and ahead of it reaches) are measured directly, then smoothed by
# this one shared technique so neither number ever moves backward past what a frame actually needs:
# a running extreme (the minimum dolly factor, or the maximum terrain height, found anywhere within
# a WINDOW_FRAMES-wide neighbourhood of each frame) is itself a valid bound for every frame in that
# neighbourhood, by construction; averaging THAT series over a window no wider than the one just
# used cannot push any value back past the bound again, since every input to the average already
# respects it. The result is smooth (no frame-to-frame jump sharper than the data itself has) and
# provably safe (every frame's own smoothed value still satisfies what that frame, specifically,
# needs), never a guess at how much margin "ought" to be enough.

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
    centred on each index, not forward-only: a forward-only (causal) version was tried first, to
    read "the terrain under and ahead of the camera" literally, but does not actually preserve the
    safety guarantee once both steps compose (found directly, by a 500-trial randomised check
    before this was trusted: for a frame i, only the extreme window centred on, or starting at, i
    itself is provably bounded by values[i]; a forward-only average mixes in later extreme values
    computed from windows that no longer cover i at all, so the averaged result can exceed
    values[i]). A centred window still looks ahead, by half its own width, which is what "ahead of
    the camera" needs in practice, and is the version actually proven safe below.

    `take_min=True` for a dolly factor (smaller is always safe: more dolly-in than strictly
    required never uncovers a background pixel); `take_min=False` for a terrain height (taller is
    always safe: more clearance than strictly required never dips the camera into the reef).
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


def dolly_toward_look_at(pose: CameraPose3D, look_at_world: Tuple[float, float, float],
                         dolly_factor: float) -> CameraPose3D:
    """`pose`, moved `dolly_factor` of the way from `look_at_world` (the real point, on the real
    mesh, this pose's own forward ray hits: blender_flyover_render.find_look_at_point) back to
    `pose`'s own original position: 1.0 leaves it unchanged, toward 0.0 moves the camera
    arbitrarily close to look_at_world itself. yaw_deg, pitch_deg and shift_y are untouched, so
    this never changes WHAT the frame is centred on, only how much of it fills the frame: the
    camera slides along its own existing view ray, it does not turn.

    This is the "guaranteed by construction" half of T20261104-171356 round 7's correction
    mechanism (the other half is blender_flyover_render.find_dolly_factor, which measures, by
    real raycasting against the actual mesh, the largest dolly_factor at which every ray this
    pose's own frame casts still lands on the model): rather than one more hand-tuned margin
    constant, guessed and then checked against two real surveys, the correction is measured
    directly against whichever survey is actually running, so it holds for a shape this module's
    own constants were never tuned against.

    height_above_top_m is kept consistent with the new z (CameraPose3D's own documented
    `z minus top_z`), recovering top_z from `pose` itself (`pose.z - pose.height_above_top_m`)
    rather than taking it as a second argument: every pose camera_pose_at produces already
    satisfies that identity exactly, so there is nothing a caller could get wrong by passing a
    mismatched top_z separately.

    Raises:
        ValueError: for a dolly_factor outside (0, 1].

    Example:
        >>> p = CameraPose3D(x=10.0, y=0.0, z=5.0, yaw_deg=0.0, pitch_deg=90.0, shift_y=0.0,
        ...                  height_above_top_m=4.0)
        >>> dolly_toward_look_at(p, (0.0, 0.0, 1.0), 0.5)
        CameraPose3D(x=5.0, y=0.0, z=3.0, yaw_deg=0.0, pitch_deg=90.0, shift_y=0.0, height_above_top_m=2.0)
    """
    if not (0.0 < dolly_factor <= 1.0):
        raise ValueError(f"a dolly factor must be in (0, 1], got {dolly_factor!r}")
    top_z = pose.z - pose.height_above_top_m
    look_x, look_y, look_z = look_at_world
    new_x = look_x + (pose.x - look_x) * dolly_factor
    new_y = look_y + (pose.y - look_y) * dolly_factor
    new_z = look_z + (pose.z - look_z) * dolly_factor
    return replace(pose, x=new_x, y=new_y, z=new_z, height_above_top_m=new_z - top_z)
