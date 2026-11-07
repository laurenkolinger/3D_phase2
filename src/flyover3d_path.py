"""
Module: src/flyover3d_path.py
Purpose: The 3D flyover's camera path, as pure geometry: given one survey's full occupancy
    extent (a world-axis-aligned rectangle spanning the real mesh's own full footprint, ragged
    edges and holes included) and a time in seconds, where the camera sits and which way it
    looks. No bpy import here: this module is plain arithmetic (math and dataclasses only), so it
    loads and is testable under any interpreter, including Blender's own bundled one (used only
    for the real heightfield that produces a survey's own occupancy extent, height plane and
    terrain profile, in blender_flyover_render.py, never for this module's own math).
Inputs: a frame time t_s in [0, TOTAL_DURATION_S], an occupancy_extent (x_min, x_max, y_min,
    y_max) in the survey's own local metres, its own highest real surface z_top, and a
    terrain_profile (TERRAIN_PROFILE_SAMPLE_COUNT real surface heights, evenly spaced along the
    occupancy extent's own long axis, near to far): blender_flyover_render.py measures all three
    by raycasting the real, decimated mesh (never a separate DEM, which would need coordinates
    translated between two different grids and could disagree with the exact surface a render
    actually draws).
Outputs: CameraPose3D (world position, yaw and pitch in degrees, and a lens shift) for every
    t_s. The pose at t_s=0 equals the pose at t_s=TOTAL_DURATION_S exactly (not merely close), so
    the rendered video loops with no visible seam.

Round 11 (Lauren, relayed by the coordinator, reviewing round 10's own simulation): "her 'no
excess black space' meant a tight fit, not zero black, so the full-frame rule goes." Round 9 and
10's whole "provably full by construction" mechanism (frame_is_provably_full, the band, the
per-frame tilt-then-shorten correction, the BVH ray check) answered a stricter requirement than
Lauren actually asked for, and is removed entirely. The one rule now, for every frame outside the
hold, the descent and the end-on view (unchanged from round 10): the occupancy extent's own full
WIDTH (its short axis) is always in frame, both side edges inside it with a 5 percent margin,
framed as tightly as that allows; black beyond the transect's own outline is fine, in every
frame, not only a named exempt family. Per beat: the traverse flies at the real survey diver's
own altitude above the reef surface (not a width-fit height), following the terrain smoothly (a
running maximum, then a moving average, reusing smooth_safety_bound's own two-step technique),
tilted at whatever pitch (bounded 25 to 60 degrees, held constant through the beat) makes the
full width span the bottom edge of the frame at that altitude; the second top-down pass keeps the
length horizontal, moving left to right, with the full width spanning the frame's own height; the
orbit makes one turn around the transect's own centre at about 45 degrees down, as close as keeps
the full width in frame at every angle of the turn.

Travel direction (the one rule every survey follows the same way): always from the occupancy
extent's lower long-axis world coordinate toward the higher one (_Geometry.near_world is the
occupancy extent's own x_min or y_min, far_world the other end). No marker or manifest field
available to this module disambiguates a semantic "transect start" independent of the model's own
coordinates, so that richer rule is not implemented; this coordinate-order rule is the sole rule,
applied identically to every survey.
"""
from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

# -- the timeline: seven beats, unchanged from Lauren's own ruling (2026-11-05 20:25 AST; sped --
# up 10 percent per T20261104-171356 round 7, 08:10 AST) ------------------------------------------
SPEED_UP_FACTOR = 1.1

# Round 13, Lauren (relayed by the coordinator): "the return to the main view is awkward and too
# fast... can you reverse and smooth something for a less chaotic last twirl"; "you can also give
# less time to first move." The zoom return (7) grows from 8 to 16.5 base seconds (7.3 to 15.0 s
# actual) so its own gentle finish has real room; that time comes from the orbit (6) and the
# second pass (5), Lauren's own first-named sources, and from the descent (2) and the hold (1),
# her own follow-up ("the hold itself if it reads long"). The traverse (3) and the climb (4) are
# untouched: Lauren's own complaint was about the ending alone ("flyover is pretty perfect").
# Round 14, Lauren, watching the real v3 render: "that last orbit, slow it down about 15 percent."
# ORBIT_AROUND_S alone grows another 15 percent (12 -> 13.8 base seconds); every other beat, the
# zoom return's own no-unwind mechanism and every smoothness cap stay exactly as round 13 left
# them. Every beat's own base seconds, round 12 -> round 13 -> round 14: hold 5 -> 4 -> 4, descent
# 13 -> 10.5 -> 10.5, traverse 20 -> 20 -> 20, climb 8 -> 8 -> 8, pass 13 -> 10.5 -> 10.5, orbit
# 13 -> 12 -> 13.8, zoom return 8 -> 16.5 -> 16.5 (sum 80 -> 81.5 -> 83.3, so TOTAL_DURATION_S
# moves from about 74.1 to about 75.7 s; past Lauren's own round-13 72 to 75 s window, and
# accepted explicitly this round, not silently).
TOPDOWN_START_S = 4.0 / SPEED_UP_FACTOR     # (1) hold on the whole model, top-down
ORBIT_DOWN_S = 10.5 / SPEED_UP_FACTOR       # (2) descend to the end-on view
TRAVERSE_S = 20.0 / SPEED_UP_FACTOR         # (3) fly the model's full length at diver altitude
FLY_UP_S = 8.0 / SPEED_UP_FACTOR            # (4) rise from the traverse back to a top-down pose
TOPDOWN_PASS_S = 10.5 / SPEED_UP_FACTOR     # (5) a second top-down pass back along the length
ORBIT_AROUND_S = 13.8 / SPEED_UP_FACTOR     # (6) one full orbit, oblique, looking down: round 14,
                                            # 12.0 base seconds * 1.15 ("slow it down about 15
                                            # percent"), exactly 13.8
ZOOM_RETURN_S = 16.5 / SPEED_UP_FACTOR      # (7) zoom out and ease back to the start pose: 15.0
                                            # s, matching the coordinator's own "last 15 s" test
                                            # window exactly, so that window and "the zoom
                                            # return" name the identical stretch (see
                                            # LATE_ZOOM_RETURN_FRACTION below for why this
                                            # matters: all of it, not just part, now carries the
                                            # yaw undo the orbit's own full turn leaves behind)
TOTAL_DURATION_S = (TOPDOWN_START_S + ORBIT_DOWN_S + TRAVERSE_S + FLY_UP_S + TOPDOWN_PASS_S
                    + ORBIT_AROUND_S + ZOOM_RETURN_S)  # about 75.7s, round 14 (was about 74.1s)
FPS = 30
TOTAL_FRAMES = round(TOTAL_DURATION_S * FPS)
FLIGHT_DURATION_S = TOTAL_DURATION_S - TOPDOWN_START_S  # the periodic spline's own period: the
                                                        # static hold (below) is never part of it

# Round 13, Lauren (relayed by the coordinator): "the return to the main view is... too fast...
# a less chaotic last twirl... at most a small yaw change (30 degrees or less in total), and no
# spin." A first attempt at this (shrinking the orbit's own sweep, handing the rest to the zoom
# return) broke loop continuity instead: the fitted spline jumped about 6 degrees in a single
# 0.002 s probe right at the loop seam, because the orbit's own completed lap and the zoom
# return's own undo of it are exact opposites when yaw is fit as a RAW, unwrapped number
# (_accumulate_yaw's own round trip through the descent and the climb returns to the hold's own
# literal yaw before the orbit ever starts, confirmed on every shape this package has tested, so
# nothing is left over for a smaller undo to spend).
#
# The coordinator's own correction: that constraint is an artefact of fitting the RAW yaw, not a
# physical one. A yaw of 0 and a yaw of 360 are the same camera (sin and cos are periodic), so
# the orbit's own completed lap needs no undoing at all; what breaks is only the SPLINE'S OWN FIT
# when its own first and last keyframe disagree by exactly the turn they are not supposed to
# disagree by. Unwrapping the keyframes so the loop ends at the first yaw PLUS the orbit's own
# full turn, fitting the periodic spline to yaw MINUS a straight ramp (that same turn, spread
# linearly across the period) instead of to yaw itself, and adding the ramp back afterward,
# removes the artefact: the fitted part is then genuinely periodic (see _cached_flight_plan),
# continuous in value, rate and curvature at the seam, and the reconstructed yaw differs there by
# exactly the orbit's own turn, the same orientation under sin and cos.
# ORBIT_SWEEP_DEG_MAGNITUDE can then sit close to, but short of, 360 (leaving
# ZOOM_RETURN_YAW_BUDGET_DEG for the zoom return's own small, genuinely final nudge) without
# breaking anything: the fit no longer cares how far short.
#
# climb_direction above picks the orbit's own sign so the zoom return's own nudge continues that
# same turn rather than reversing it (_accumulate_yaw's own shortest path already does this
# automatically once the shortfall is under 180 degrees, confirmed directly for both signs); this
# just makes the choice explicit and survey-dependent rather than always the same hardcoded sign.
ORBIT_SWEEP_DEG_MAGNITUDE = 335.0  # short of a full 360 by ZOOM_RETURN_YAW_BUDGET_DEG, still
                                   # reads as one essentially complete lap (93 percent of the
                                   # circle)
ZOOM_RETURN_YAW_BUDGET_DEG = 360.0 - ORBIT_SWEEP_DEG_MAGNITUDE  # the zoom return's own share: 25
                                                                # degrees, comfortably under the
                                                                # coordinator's own 30-degree cap
assert 0.0 < ZOOM_RETURN_YAW_BUDGET_DEG <= 30.0, (
    "the zoom return's own share of the full turn must be a real, small, positive angle, inside "
    "the coordinator's own 30-degree cap")

LATE_ZOOM_RETURN_FRACTION = 0.15  # round 13 (was 0.30): the late zoom return only eases distance
                                  # (d_topdown to d_contain, one channel, already smooth at any
                                  # reasonable pace), so it is cut to its own smaller share,
                                  # handing the difference to the early zoom return, where the
                                  # yaw nudge above actually happens, more room to stay gentle.

# -- camera angle and lens: always looking down, never levelling out or looking up ---------------
TOPDOWN_PITCH_DEG = 90.0     # straight down
ORBIT_PITCH_DEG = 45.0       # Lauren, round 11: "about 45 degrees down"
CAMERA_FOV_DEG = 62.0        # one fixed lens angle for the whole video, every beat, every survey
ASPECT_HEIGHT_OVER_WIDTH = 9.0 / 16.0  # this package's one fixed output shape, every resolution
_HALF_V_FOV_TAN = math.tan(math.radians(CAMERA_FOV_DEG) / 2.0) * ASPECT_HEIGHT_OVER_WIDTH
_HALF_H_FOV_TAN = math.tan(math.radians(CAMERA_FOV_DEG) / 2.0)

MIN_HEIGHT_ABOVE_TOP_M = 0.35  # an absolute floor under every designed distance below, so a very
                               # small survey never asks for a height below what is physically
                               # sensible regardless of scale
DISTANCE_FLOOR_M = 0.3  # the closest any designed look-at distance below ever asks the camera to
                        # sit from its own look-at point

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
ZOOM_SETTLE_S = 0.4  # a second, shorter settle, between the early and late parts of the zoom
                     # return (see f5b and f5c in _flight_keyframes's own body): the same fix as
                     # KEYFRAME_SETTLE_S, for the same reason, at a second boundary round 10 added
                     # and round 11 keeps ("the zoom return is unchanged"). Round 13 slowed the
                     # yaw undo that still crosses this settle (see LATE_ZOOM_RETURN_FRACTION
                     # above) but left this settle's own width alone: the early and late zoom
                     # return still meet here and a short settle still removes the same
                     # kink KEYFRAME_SETTLE_S answers everywhere else, independent of how far yaw
                     # itself travels through the early phase.
MIN_SAMPLES_PER_SEGMENT = 4  # every segment, however short, gets at least this many keyframes:
                            # see n_samples's own comment in _flight_keyframes for why a short,
                            # two-keyframe segment is not enough on its own to hold a shape flat.

# -- the hold and the end-on view: show the WHOLE model, unchanged from round 10 (Lauren, round ---
# 11: "the hold, the descent and the end-on view stay as they are"): "the hold and loop frame must
# show the whole model in one frame: a contain fit... Scale so that both the full length
# (horizontal) and the full width (vertical) fit, whichever is tighter, with the 2 percent
# margin"; "the camera moves down and toward the left (start) end while turning to look along the
# length. It arrives at an end-on view from just behind and above the start end, in which the
# whole transect recedes from the bottom edge of the frame to its far end near the top, centred,
# as large as possible while every part stays in frame."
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

# -- round 11: the width-fit rule every other frame follows (Lauren, relayed by the coordinator) -
# "The new rule for every frame: the transect's full width (the occupancy extent across the long
# axis, not the band) is always in frame, with both side edges inside the frame where the camera
# looks and a 5 percent margin, framed as tightly as that allows. Black is fine outside the
# transect."
WIDTH_FIT_MARGIN_FRACTION = 0.05  # "a 5 percent margin"
WIDTH_FIT_TOLERANCE = 0.01  # the same kind of small, bisection-residual headroom END_ON_FIT_
                           # TOLERANCE documents, for width_is_fit's own bisected solves below
WIDTH_FIT_VISIBILITY_SLACK_FRACTION = 0.2  # how far past the frame's own opposite edge (on the
                                           # length axis, a fraction of the frame's own half
                                           # extent) an end's centreline point may scroll before
                                           # width_is_fit stops checking its width at all: see
                                           # that function's own docstring for the real, measured
                                           # perspective artefact (a screen-v past -5) this excludes

# The traverse: Lauren's own refinement ("the traverse basically needs to match the altitude of
# the diver above the model, but at an angle"). The altitude is a real, per-survey input
# (DEFAULT_DIVER_ALTITUDE_M below is this module's own fallback only; flyover.py's own
# --diver-altitude-m is the real setting); pitch is SOLVED from that altitude (the pitch at which
# the full width spans the frame's own centre, the look-at point, at exactly that height; round
# 12, Lauren: "Check the full width at the look-at point... not at the bottom edge"), not the
# other way round. Held constant through the steady part of the beat, after a brief descent (round
# 12: "Descend from the end-on view to the diver's altitude within the first 15 percent of the
# traverse, then hold that altitude... for the rest of the length"), so the camera never tilts
# mid-glide once it has settled.
DEFAULT_DIVER_ALTITUDE_M = 1.0  # used only when no caller passes a real, per-survey altitude
TRAVERSE_PITCH_MIN_DEG = 15.0  # round 12, Lauren: "bounded 15 to 60 degrees"
TRAVERSE_PITCH_MAX_DEG = 60.0
TRAVERSE_PITCH_BISECTION_TOLERANCE_DEG = 0.01
TRAVERSE_EASE_IN_FRACTION = 0.15  # round 12, Lauren: "within the first 15 percent of the traverse"
TRAVERSE_SETTLE_S = 1.0  # matches ZOOM_SETTLE_S's own magnitude: a short settle at the steady
                         # traverse pitch and distance, on each side of the ease-in's own short
                         # span, the same kink-removing fix KEYFRAME_SETTLE_S and ZOOM_SETTLE_S
                         # already use elsewhere in this file
TERRAIN_PROFILE_SAMPLE_COUNT = 200  # how many evenly spaced samples along the occupancy extent's
                                    # own long axis terrain_profile carries, near to far; the
                                    # caller (blender_flyover_render.py, from the real
                                    # heightfield; flyover3d_simulate.py, a flat synthetic strip)
                                    # supplies exactly this many
TERRAIN_EXTREME_WINDOW_SAMPLES = 15  # "a running maximum of the surface height under and just
                                     # ahead of the camera": how many terrain_profile samples
                                     # ahead (never behind) of each point this maximum looks,
                                     # about 1 m of real ground on a 10 m transect at
                                     # TERRAIN_PROFILE_SAMPLE_COUNT's own default density
TERRAIN_AVERAGE_WINDOW_SAMPLES = 15  # the moving average's own centred window afterward, no wider
                                     # than the extreme window above (smooth_safety_bound's own
                                     # requirement, for the same reason its own docstring proves)

# Flight-relative (offset from TOPDOWN_START_S) end of the descend-to-end-on-view beat, and start
# of the zoom return: both pure durations, not dependent on any one survey's own geometry.
# TRAVERSE_START_S and ZOOM_RETURN_START_S mark where the width-fit rule's own test range begins
# and ends (Lauren: "the width-fit test on every frame from the start of the traverse to the
# start of the zoom return").
TRAVERSE_START_S = ORBIT_DOWN_S
ZOOM_RETURN_START_S = ORBIT_DOWN_S + TRAVERSE_S + FLY_UP_S + TOPDOWN_PASS_S + ORBIT_AROUND_S


@dataclass(frozen=True)
class CameraPose3D:
    """One frame's camera placement, in the model's own local metres.

    Attributes:
        x, y, z: world position (the OBJ's own coordinate frame).
        yaw_deg: heading around world Z (see _forward_vector's own docstring for the exact
            convention); at pitch_deg=90 this is a screen rotation, not a look direction.
        pitch_deg: degrees below the horizon the camera looks (90 is straight down).
        shift_y: the lens's vertical sensor shift for this frame (always 0 in this version).
        height_above_top_m: z minus the occupancy extent's own z_top, kept alongside z so
            ground_sampling_distance_m never needs z_top a second time.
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
    makes for a single interpolation. The orbit's own deliberate near-full-turn sweep
    (ORBIT_SWEEP_DEG_MAGNITUDE, round 13; see ZOOM_RETURN_YAW_BUDGET_DEG's own docstring) is
    added directly by its own caller instead, bypassing this function on purpose: a turn that
    size is explicitly not the shortest path of 0 degrees _accumulate_yaw would otherwise choose.
    The zoom return's own small nudge that follows it, by contrast, uses this function ordinarily
    (target yaw_hold): the shortest path from just short of a full turn back to an angle
    equivalent to yaw_hold is exactly that short remainder, continuing the same rotational sense,
    never a reversal (round 11's own full-360 version made this function's own shortest path
    choose zero instead, leaving the entire turn for a forced, non-shortest-path correction;
    round 13's own near-full turn needs no such force).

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


# -- smoothing a running value without ever losing the bound it guarantees, or (round 11) --------
# following the terrain smoothly: the SAME two-step technique, repurposed. Lauren, T20261104-
# 171356, round 7 (08:10 AST follow-up): a real per-frame number (how steep the pitch, or how
# short the distance, a frame's own corrected pose needed, in round 9 and 10's own now-removed
# correction), smoothed so it never moves backward past what a frame actually needed: a running
# extreme (the steepest pitch, or the shortest distance, found in a window around each frame) is
# itself a valid bound for every frame in that window, by construction; averaging THAT series over
# a window no wider cannot push any value back past the bound again. Round 11 reuses the identical
# proof for a different quantity: "following the terrain smoothly (a running maximum of the
# surface height under and just ahead of the camera, then a moving average)" is the same shape
# (a running extreme, then a moving average no wider), just forward-looking instead of centred,
# and a maximum instead of either min or max depending on the caller.

def _running_extreme(values: Sequence[float], window_frames: int, take_min: bool) -> list:
    """The min (`take_min`) or max of `values` in a `window_frames`-wide neighbourhood CENTRED on
    each index (a forward-only window was tried and dropped for the pitch/distance safety bound
    this was built for: see smooth_safety_bound's own docstring for why that proof needs a
    centred window specifically; _running_forward_extreme below is the forward-only sibling
    round 11's own terrain following uses instead, where "just ahead" is the literal requirement)."""
    n = len(values)
    chooser = min if take_min else max
    half = window_frames // 2
    return [chooser(values[max(0, i - half):min(n, i + half + 1)]) for i in range(n)]


def _running_forward_extreme(values: Sequence[float], window_samples: int, take_min: bool) -> list:
    """The min (`take_min`) or max of `values` from each index UP TO `window_samples` samples
    ahead of it, never behind (Lauren, round 11: "a running maximum of the surface height under
    and just ahead of the camera"): the forward-only counterpart to _running_extreme, used only
    for terrain following, where looking behind the camera's own current position would let an
    already-passed bump pull the smoothed terrain back up long after the camera cleared it."""
    n = len(values)
    chooser = min if take_min else max
    return [chooser(values[i:min(n, i + window_samples)]) for i in range(n)]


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


def smoothed_terrain_profile(terrain_profile: Sequence[float],
                             extreme_window_samples: int = TERRAIN_EXTREME_WINDOW_SAMPLES,
                             average_window_samples: int = TERRAIN_AVERAGE_WINDOW_SAMPLES) -> list:
    """`terrain_profile`'s own real surface height, smoothed for the traverse to follow (Lauren,
    round 11: "following the terrain smoothly (a running maximum of the surface height under and
    just ahead of the camera, then a moving average)"): a running maximum looking only forward
    (_running_forward_extreme, so the camera never dips toward a bump about to pass beneath it,
    and never gets pulled back up by one it has already cleared), then a centred moving average no
    wider than the extreme window (_moving_average; smooth_safety_bound's own proof, which this
    mirrors, needs the average window no wider than the extreme window's own, asserted here the
    same way). Carries no altitude of its own: _traverse_look_at_z adds the diver's own altitude
    above this, through the same distance-and-pitch channel every other beat already uses, so the
    traverse never switches to a different positioning formula (see that function's own docstring
    for why the shared formula, not this one, is what keeps the whole path continuous).

    Raises:
        ValueError: `average_window_samples` exceeds `extreme_window_samples`.
    """
    if average_window_samples > extreme_window_samples:
        raise ValueError(f"average_window_samples ({average_window_samples}) must not exceed "
                         f"extreme_window_samples ({extreme_window_samples}), or the averaging "
                         "step can pull a point back under a bump the extreme step just cleared")
    running_max_terrain = _running_forward_extreme(terrain_profile, extreme_window_samples, take_min=False)
    return _moving_average(running_max_terrain, average_window_samples)


def _interpolated_profile_value(profile: Sequence[float], frac: float) -> float:
    """`profile`'s own value at `frac` (0 to 1 across its own samples), linearly interpolated
    between its two nearest samples (never a nearest-sample lookup, which would stair-step the
    traverse's own height once per terrain_profile sample, a real, measured discontinuity of its
    own at TERRAIN_PROFILE_SAMPLE_COUNT places along the path); `frac` outside [0, 1] clamps to
    the nearest end sample."""
    n = len(profile)
    position = max(0.0, min(1.0, frac)) * (n - 1)
    lower = int(position)
    upper = min(n - 1, lower + 1)
    local = position - lower
    return profile[lower] + (profile[upper] - profile[lower]) * local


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


# -- the occupancy extent's own geometry: near/far ends, centre, short and long extents -----------

def _extent_ends_and_extents(extent: Tuple[float, float, float, float], noun: str
                             ) -> Tuple[Tuple[float, float], Tuple[float, float], float, float]:
    """(near_world, far_world, short_extent, long_extent) for one (x_min, x_max, y_min, y_max)
    `extent`, at its own cross-axis midpoint, by this module's one travel-direction rule: always
    from the lower long-axis world coordinate toward the higher one (see this module's own
    docstring, "Travel direction"). Shared by _Geometry and end_on_view_is_fit (which has no
    _Geometry of its own to read this from, only a bare occupancy_extent tuple), so the one rule
    lives in one place.

    Raises:
        ValueError: `extent` has zero or negative width or height (`noun` names it in the
            message, for example "an occupancy extent").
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
    """The one-time measurements a survey's own occupancy extent gives the camera path.

    Attributes:
        occupancy_extent: the (x_min, x_max, y_min, y_max) this _Geometry was built from: the
            real footprint's own full outer extent, ragged edges and internal holes included
            (flyover3d_footprint.occupancy_bounding_box).
        short_extent: the occupancy extent's own shorter horizontal span (its true cross-track
            width: "the transect's full width", round 11's one per-frame rule).
        long_extent: the occupancy extent's own longer horizontal span.
        near_world, far_world: the travel direction's two ends, each an (x, y) world point, at the
            occupancy extent's own cross-axis midpoint. near_world is always the lower coordinate
            on the long axis, far_world the higher one; every beat that moves along the occupancy
            extent's own length goes from near_world toward far_world.
        center_world: the long axis's own midpoint, at the cross axis's own midpoint: the point
            the whole-model beats look at, and the point the orbit circles.
        direction: the unit (x, y) vector from near_world to far_world.
    """

    def __init__(self, occupancy_extent: Tuple[float, float, float, float]):
        """Derives every measurement this module's beats need from `occupancy_extent` (x_min,
        x_max, y_min, y_max): see this class's own docstring for what each one means.

        Raises:
            ValueError: `occupancy_extent` has zero or negative width or height.
        """
        self.occupancy_extent = occupancy_extent
        self.near_world, self.far_world, self.short_extent, self.long_extent = (
            _extent_ends_and_extents(occupancy_extent, "an occupancy extent"))
        self.center_world = ((self.near_world[0] + self.far_world[0]) / 2.0,
                             (self.near_world[1] + self.far_world[1]) / 2.0)
        self.direction = _unit_direction_between(self.near_world, self.far_world)

    def along_world(self, frac: float) -> Tuple[float, float]:
        """The (x, y) point `frac` of the way from near_world to far_world (0 to 1, or beyond:
        the end-on view sits behind the near end, at a negative frac)."""
        return (self.near_world[0] + (self.far_world[0] - self.near_world[0]) * frac,
               self.near_world[1] + (self.far_world[1] - self.near_world[1]) * frac)

    @property
    def nadir_yaw_deg(self) -> float:
        """The yaw every straight-down (pitch 90), length-horizontal moment uses (the topdown
        pass): so the occupancy extent's own long axis runs horizontally across the frame and the
        pass (which travels far_world toward near_world) reads left to right. At pitch 90 there is
        no pitch rotation at all, so yaw alone decides screen orientation: the camera's own local
        +X (screen right) rotated by yaw about world Z lands at world (cos(yaw), sin(yaw));
        solving that for the desired screen-right direction (near_world minus far_world) gives
        yaw = atan2(ry, rx) directly."""
        right_x = self.near_world[0] - self.far_world[0]
        right_y = self.near_world[1] - self.far_world[1]
        return math.degrees(math.atan2(right_y, right_x))

    @property
    def hold_yaw_deg(self) -> float:
        """The hold and end-on-view family's own yaw (Lauren: "start end on the left"): the
        opposite of nadir_yaw_deg. nadir_yaw_deg puts near_world on the screen's own RIGHT (so the
        topdown PASS, travelling far to near, reads left to right); negating that screen-right
        direction instead puts the occupancy extent's own near (start) end on the LEFT."""
        right_x = self.far_world[0] - self.near_world[0]
        right_y = self.far_world[1] - self.near_world[1]
        return math.degrees(math.atan2(right_y, right_x))


def _contain_fit_topdown_distance(long_extent: float, short_extent: float,
                                  margin_fraction: float = CONTAIN_FIT_MARGIN_FRACTION) -> float:
    """The nadir distance (height above z_top) at which the camera's own full frame shows AT
    LEAST `long_extent` by `short_extent`, with `margin_fraction` of extra room on every side: a
    "contain" fit (Lauren: "Scale so that both the full length (horizontal) and the full width
    (vertical) fit, whichever is tighter, with the 2 percent margin"): the LARGER of the two
    axis-driven heights is the one that guarantees BOTH axes fit (the smaller one would leave
    whichever axis needed the larger height cropped)."""
    height_for_short = (short_extent * (1.0 + margin_fraction)) / (2.0 * _HALF_V_FOV_TAN)
    height_for_long = (long_extent * (1.0 + margin_fraction)) / (2.0 * _HALF_H_FOV_TAN)
    return max(MIN_HEIGHT_ABOVE_TOP_M, max(height_for_short, height_for_long))


# -- the end-on view: the whole model seen lengthwise, from just behind and above its start end --
# (Lauren: "the camera moves down and toward the left (start) end while turning to look along the
# length. It arrives at an end-on view from just behind and above the start end, in which the
# whole transect recedes from the bottom edge of the frame to its far end near the top, centred,
# as large as possible while every part stays in frame.")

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
    scope than the long, thin transects this view is designed for.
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
    (its four corners, flattened onto z_top) inside its own frame, with the near end
    (occupancy_extent's own lower long-axis coordinate, this module's one "start" rule) within
    `bottom_margin_fraction` of touching the bottom edge, and the far end within the top
    `far_top_fraction` (the coordinator's own end-on-fit test).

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
    """(s, yaw_deg, pitch_deg, distance_m): the end-on view's own keyframe, in the (s, yaw, pitch,
    distance) shape _flight_keyframes uses for every beat.

    Solves _solve_end_on_pose against `geo`'s own occupancy extent, then re-expresses that camera
    position as a look-at fraction (along geo's own near-to-far line) and distance:
    distance_m follows directly from height_m = distance_m * sin(pitch_deg); the look-at point's
    own fraction follows from back_m = distance_m * cos(pitch_deg) minus how far along the axis
    that look-at point itself sits.
    """
    back_m, height_m, pitch_deg = _solve_end_on_pose(geo.long_extent, geo.short_extent)
    distance_m = height_m / math.sin(math.radians(pitch_deg))
    s = (height_m / math.tan(math.radians(pitch_deg)) - back_m) / geo.long_extent
    yaw_deg = _yaw_facing(*geo.direction)
    return s, yaw_deg, pitch_deg, distance_m


# -- round 11's one per-frame rule for every other beat: the full width, in frame, as tightly as -
# that allows (Lauren, relayed by the coordinator): "the transect's full width (the occupancy
# extent across the long axis, not the band) is always in frame, with both side edges inside the
# frame where the camera looks and a 5 percent margin, framed as tightly as that allows. Black is
# fine outside the transect."

def _gaze_ground_point(x: float, y: float, z: float, yaw_deg: float, pitch_deg: float,
                       z_top: float) -> Optional[Tuple[float, float]]:
    """The world (x, y) where a camera at (x, y, z, yaw_deg, pitch_deg)'s own pure forward ray
    (screen u=0, v=0, frame centre) crosses the z_top plane, or None when that ray does not point
    downward at all.

    This is the single ground point width_is_fit checks the width at, for every beat alike: every
    pose this module ever produces is built by _position_from_look_at (a look-at point, yaw,
    pitch and distance), which places the camera so its own forward ray reaches its own look-at
    point at exactly parameter t = distance, by construction (position = look_at - distance *
    forward, so position + distance * forward = look_at identically); this function simply finds
    that same point back out from a raw pose, with no need to know distance or look_at directly.
    Checking the width at the point the camera is actually looking at, rather than the occupancy
    extent's own absolute near and far ends, is what makes this check correct at every beat: those
    absolute ends sit a long axis's own half-length from the look-at point the orbit actually
    circles, often far outside any frame the orbit's own close distance was ever sized to show
    (confirmed directly: screen-u past 20 for a transect whose own orbit distance was barely more
    than one metre); the bottom row of frame, tried first, is wrong for a different reason: at the
    topdown pass's own nadir pitch, "up" on screen is the transect's own WIDTH direction, not its
    length (confirmed directly: the bottom row sat a transect's own half-width error away from
    centre), so "the bottom row" there means something altogether different from what it means
    for the traverse's own forward-leaning pitch.
    """
    forward = _forward_vector(yaw_deg, pitch_deg)
    if forward[2] >= 0.0:
        return None
    t = (z_top - z) / forward[2]
    if t <= 0.0:
        return None
    return x + t * forward[0], y + t * forward[1]


def width_is_fit(x: float, y: float, z: float, yaw_deg: float, pitch_deg: float,
                 occupancy_extent: Tuple[float, float, float, float], z_top: float,
                 margin_fraction: float = WIDTH_FIT_MARGIN_FRACTION) -> bool:
    """True exactly when a camera at (x, y, z, yaw_deg, pitch_deg) sees the occupancy extent's own
    full WIDTH (its short axis, flattened onto z_top) inside its own frame, with `margin_fraction`
    of extra room, at the ground point the camera is currently framing (_gaze_ground_point; see
    that function's own docstring for why this, rather than the occupancy extent's own absolute
    near and far ends, is the point to check at every beat).

    Checks whichever screen axis the width actually falls on at THIS pose, not always the
    horizontal one: the traverse looks along the transect's own length, so its width naturally
    reads as a horizontal (u) spread, but the topdown pass looks straight down with the length
    already horizontal by design ("keeps the length horizontal... with the full width spanning
    the frame height"), so there the SAME width reads as a vertical (v) spread instead; the orbit
    sweeps through every angle in between over its own full turn. This projects the width's own
    left and right edge, at the framed ground point, and compares how far apart they land on each
    screen axis, then checks the axis they actually differ on (the larger of the two separations)
    against that axis's own margin: the general, pose-independent form of "both side edges inside
    the frame," rather than assuming in advance which axis "inside" means.

    True (vacuously) when the camera does not look down at all (_gaze_ground_point returns None):
    a camera with no ground in view shows no width to judge either way; this never happens for
    any pose this package's own beats produce once width fitting even approximately holds, so it
    is a safety fallback, not a real case.
    """
    ground_point = _gaze_ground_point(x, y, z, yaw_deg, pitch_deg, z_top)
    if ground_point is None:
        return True
    near_world, far_world, short_extent, _long_extent = _extent_ends_and_extents(
        occupancy_extent, "an occupancy extent")
    direction = _unit_direction_between(near_world, far_world)  # the transect's own fixed long
                                                                # axis direction, independent of
                                                                # ground_point (which could equal
                                                                # near_world or far_world exactly)
    perp = (-direction[1], direction[0])
    half_short = short_extent / 2.0
    limit = 1.0 - margin_fraction
    left = (ground_point[0] + perp[0] * half_short, ground_point[1] + perp[1] * half_short, z_top)
    right = (ground_point[0] - perp[0] * half_short, ground_point[1] - perp[1] * half_short, z_top)
    try:
        u_left, v_left = _project_to_screen((x, y, z), yaw_deg, pitch_deg, left)
        u_right, v_right = _project_to_screen((x, y, z), yaw_deg, pitch_deg, right)
    except ValueError:
        return True  # the width's own edge, right at the framed ground point, is behind the
                    # camera: a numerical edge case (the ground point itself is barely in front),
                    # not a real failure to judge either way
    if abs(u_right - u_left) >= abs(v_right - v_left):
        width_coords = (u_left, u_right)
    else:
        width_coords = (v_left, v_right)
    return all(abs(c) <= limit + WIDTH_FIT_TOLERANCE for c in width_coords)


def _width_fit_height_at_centre(short_extent: float, pitch_deg: float,
                                margin_fraction: float = WIDTH_FIT_MARGIN_FRACTION) -> float:
    """The height above z_top at which a camera looking forward at `pitch_deg` sees `short_extent`
    (with `margin_fraction` of extra room) spanning exactly the full WIDTH at the frame's own
    CENTRE (the look-at point, screen u=0, v=0), not the bottom edge (Lauren, round 12: "Check the
    full width at the look-at point (the frame centre), not at the bottom edge. The near reef may
    be cut at the bottom corners"): width_is_fit itself already checks at the camera's own gaze
    point (_gaze_ground_point), so this aligns the DESIGN target with what the TEST predicate
    actually measures, rather than the stricter, taller bottom-edge target an earlier version used.

    Derivation: the camera's own RIGHT vector has no vertical (Z) component at any pitch, so for
    any fixed screen-row v, every point along it reaches z_top at the SAME ray parameter t(v); the
    row's own full width is then 2 * t(v) * half_h_tan. At the centre row (v=0, the forward ray
    itself) t = height / sin(pitch) (the forward ray's own downward angle is exactly pitch).
    Solving 2 * t * half_h_tan = short_extent * (1 + margin_fraction) for height gives the formula
    below. Floored at MIN_HEIGHT_ABOVE_TOP_M.
    """
    height = short_extent * (1.0 + margin_fraction) * math.sin(math.radians(pitch_deg)) / (2.0 * _HALF_H_FOV_TAN)
    return max(MIN_HEIGHT_ABOVE_TOP_M, height)


def _solve_traverse_pitch(short_extent: float, altitude_m: float,
                          margin_fraction: float = WIDTH_FIT_MARGIN_FRACTION,
                          pitch_min_deg: float = TRAVERSE_PITCH_MIN_DEG,
                          pitch_max_deg: float = TRAVERSE_PITCH_MAX_DEG) -> float:
    """The pitch, bounded to [`pitch_min_deg`, `pitch_max_deg`], at which
    _width_fit_height_at_centre(short_extent, pitch) exactly equals `altitude_m` (Lauren, round
    12: "Solve the pitch from that, bounded 15 to 60 degrees; for a 1.5 m strip at 0.685 m that
    gives about 31 degrees" -- verified directly: 31.51 degrees).

    _width_fit_height_at_centre is strictly increasing in pitch over [0, 90) degrees (sin is
    strictly increasing there), so a bisection is well-posed; clamped to the nearer bound when
    `altitude_m` is outside what any in-range pitch can produce (an unusually close or far
    altitude on an unusually wide or narrow transect), a tight-as-possible answer rather than an
    out-of-range pitch.
    """
    if _width_fit_height_at_centre(short_extent, pitch_min_deg, margin_fraction) >= altitude_m:
        return pitch_min_deg
    if _width_fit_height_at_centre(short_extent, pitch_max_deg, margin_fraction) <= altitude_m:
        return pitch_max_deg
    lo, hi = pitch_min_deg, pitch_max_deg
    while hi - lo > TRAVERSE_PITCH_BISECTION_TOLERANCE_DEG:
        mid = (lo + hi) / 2.0
        if _width_fit_height_at_centre(short_extent, mid, margin_fraction) < altitude_m:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0


def _width_fit_height_at_frame_height(short_extent: float,
                                      margin_fraction: float = WIDTH_FIT_MARGIN_FRACTION) -> float:
    """The nadir height above z_top at which `short_extent` (with `margin_fraction` of extra room)
    spans exactly the frame's own full HEIGHT (Lauren, the topdown pass: "the full width spanning
    the frame height"). The same formula _contain_fit_topdown_distance's own height_for_short
    uses, at WIDTH_FIT_MARGIN_FRACTION's own 5 percent rather than the hold's 2, and never compared
    against the long axis (the topdown pass does not need the whole length in frame, only the
    width, tightly). Floored at MIN_HEIGHT_ABOVE_TOP_M."""
    height = short_extent * (1.0 + margin_fraction) / (2.0 * _HALF_V_FOV_TAN)
    return max(MIN_HEIGHT_ABOVE_TOP_M, height)


ORBIT_DISTANCE_BISECTION_TOLERANCE_M = 0.001  # the orbit distance solver's own bisection
                                              # tolerance: small next to any real transect's own
                                              # short extent (centimetres, not the metres a
                                              # survey's width is measured in)


def _orbit_width_fit_distance(short_extent: float, pitch_deg: float = ORBIT_PITCH_DEG,
                              margin_fraction: float = WIDTH_FIT_MARGIN_FRACTION) -> float:
    """The look-at distance at which a camera circling a transect's own centre at `pitch_deg`,
    looking at it from every angle of a full turn, keeps `short_extent` (with `margin_fraction` of
    extra room) inside frame at every one of those angles (Lauren, the orbit: "as close as keeps
    the full width in frame at every angle").

    An earlier version of this function used D = short_extent * (1 + margin) / (2 * half_h_tan),
    reasoning that a point offset from the look-at point along the camera's own RIGHT direction
    projects to screen-u = (offset / D) / half_h_tan regardless of pitch, and treating the orbit
    angle where right points exactly along the width as the worst case. That reasoning is correct
    on its own terms but answers the wrong question: it is the worst case only among angles where
    the width stays perpendicular to the camera's own view direction. At the OTHER extreme, where
    the camera's own FORWARD direction points along the width instead, the width's two edges sit
    at different depths from the camera (nearer and farther along the view axis, the same kind of
    near and far asymmetry _solve_end_on_pose's own angle-to-screen-v mapping already handles for
    the transect's length), which the old formula never accounted for at all (confirmed directly: at
    its own distance, roughly half of a full sweep's own angles failed width_is_fit, the near/far
    edge having swept well past the margin). This solves for the worst case AT THAT extreme
    instead, which a fine sweep (3600 points per shape, several shapes) confirms is itself the
    binding one, with the old formula's own candidate safely inside it in every case tested.

    The two edges sit `short_extent / 2` either side of the look-at point along the view axis, at
    horizontal distance `D * cos(pitch) -+ short_extent / 2` from the camera's own horizontal
    footprint and the SAME height `D * sin(pitch)`: the same (angle, pitch) to screen-v mapping
    the end-on view's own _angle_below_horizontal_deg and _end_on_screen_v already give, reused
    here for a different shape of problem (centred on a fixed look-at point, not a point receding
    from one end), bisected on `D` for the largest `D` at which either edge's own |v| still
    exceeds the margin.
    """
    half_short = short_extent / 2.0
    pitch_rad = math.radians(pitch_deg)
    limit = 1.0 - margin_fraction

    def worst_edge_v(distance: float) -> float:
        """The larger of |v| for the width's own near and far edge, at `distance` (this
        closure's own enclosing pitch_deg and half_short): the bisection's own target quantity."""
        setback = distance * math.cos(pitch_rad)
        height = distance * math.sin(pitch_rad)
        near_angle = _angle_below_horizontal_deg(height, setback - half_short)
        far_angle = _angle_below_horizontal_deg(height, setback + half_short)
        return max(abs(_end_on_screen_v(near_angle, pitch_deg)), abs(_end_on_screen_v(far_angle, pitch_deg)))

    lo = max(DISTANCE_FLOOR_M, half_short + DISTANCE_FLOOR_M)
    hi = max(lo * 2.0, short_extent * (1.0 + margin_fraction) / (2.0 * _HALF_H_FOV_TAN) * 3.0)
    while worst_edge_v(hi) > limit:
        hi *= 1.5
    while hi - lo > ORBIT_DISTANCE_BISECTION_TOLERANCE_M:
        mid = (lo + hi) / 2.0
        if worst_edge_v(mid) > limit:
            lo = mid
        else:
            hi = mid
    return max(DISTANCE_FLOOR_M, hi)


# Round 13, Lauren (relayed by the coordinator): "smooth transition between that nice [arrival at
# the end-on view] and the flyover, don't halt it... The descent should flow through the end-on
# view into the traverse with continuous, nonzero forward speed, so the end-on composition is
# passed through, not paused at." Every ordinary segment eases (ease_in_out) from rest to rest:
# exactly what the hold's own settle segments need (so the spline meets a long static run-up
# without a kink), but wrong for "(2) descend to end-on" and "(3a) traverse: descend", which SHARE
# one keyframe (f1, the end-on view itself) and, under the ordinary shape, each independently
# decelerate to rest approaching it and accelerate from rest leaving it: two real, measured stops,
# back to back, right at the one moment the camera is meant to glide through. _EASE_IN_ONLY (rest
# at the segment's own start, full rate at its own end: ease_in_out's own first half, rescaled) on
# the descend and _EASE_OUT_ONLY (full rate at the start, rest at the end: ease_in_out's own
# second half) on the traverse's own ease-in give the two segments MATCHING nonzero rates right at
# their shared keyframe, so the combined motion flows through it instead of resting there, while
# each segment still rests at its OTHER end exactly as before (the hold's own settle on one side,
# TRAVERSE_SETTLE_S's own flat run on the other), so neither of those existing anti-kink fixes
# loses the flat run-up it depends on. Applies to the s/pitch/distance channels only, never yaw
# (_flight_keyframes's own sampling loop keeps yaw on the ordinary, full ease_in_out shape
# regardless): yaw's own real change happens entirely within the descend (the end-on view's own
# facing direction is reached there), with zero further change through the traverse's own ease-in
# (the traverse holds that same facing throughout), so easing yaw the SAME way as a channel that
# keeps moving across the boundary would reintroduce a mismatched-rate kink in yaw specifically,
# the one channel the ease-shape change must not touch.
_EASE_BOTH_ENDS = "both"      # the ordinary shape: rest at this segment's own start AND end
_EASE_IN_ONLY = "in_only"     # rest at this segment's own start, full rate at its own end
_EASE_OUT_ONLY = "out_only"   # full rate at this segment's own start, rest at its own end


def _eased_motion_fraction(frac_linear: float, ease_shape: str) -> float:
    """`frac_linear` (0 to 1) eased for the s/pitch/distance channels, shaped by `ease_shape`
    (_EASE_BOTH_ENDS, _EASE_IN_ONLY or _EASE_OUT_ONLY): see this module's own comment just above
    _EASE_BOTH_ENDS for why a segment ever needs anything but the ordinary, both-ends-at-rest
    shape. _EASE_IN_ONLY and _EASE_OUT_ONLY both reuse ease_in_out itself, evaluated over half its
    own domain and rescaled back to [0, 1]: ease_in_out is point-symmetric about its own midpoint
    (0.5), so its first half alone already has the right shape (rest at 0, that midpoint's own
    maximum rate at what becomes this function's own t=1) and its second half alone has the
    mirror image (that same maximum rate at t=0, rest at 1), with no new easing curve needed.

    Example:
        >>> round(_eased_motion_fraction(1.0, _EASE_IN_ONLY), 6)
        1.0
        >>> round(_eased_motion_fraction(0.0, _EASE_OUT_ONLY), 6)
        0.0
    """
    if ease_shape == _EASE_IN_ONLY:
        return 2.0 * ease_in_out(0.5 * frac_linear)
    if ease_shape == _EASE_OUT_ONLY:
        return 2.0 * ease_in_out(0.5 * frac_linear + 0.5) - 1.0
    return ease_in_out(frac_linear)


def _flight_keyframes(geo: _Geometry, diver_altitude_m: float
                      ) -> Tuple[List[float], List[float], List[float],
                                List[float], List[float]]:
    """(times, s_values, yaw_values, pitch_values, distance_values): the narrative's own
    "designed" shape, sampled at one uniform rate (KEYFRAME_SPACING_S) into keyframes for one
    periodic C2 spline over FLIGHT_DURATION_S (the static opening hold, t_s in [0,
    TOPDOWN_START_S], is never part of this: camera_pose_at special-cases it directly, exactly as
    the hold's own value here is only ever used to make the spline's own first keyframe continuous
    with it). Each beat eases (ease_in_out) from its own start values to its own end values across
    its own span, except the orbit's own full 360-degree sweep, which turns at a constant rate.

    Round 11 keeps the hold, the descent and the end-on view exactly as round 10 left them, and
    replaces every other beat's own framing with the width-fit rule (width_is_fit): the traverse's
    own distance channel here is a REPRESENTATIVE value only (its own designed pitch, held
    constant via _solve_traverse_pitch at diver_altitude_m), since its own real per-frame HEIGHT
    is terrain-following, built separately in _cached_flight_plan from a real terrain profile this
    function never sees; the climb and the early zoom return's own intermediate targets use the
    topdown pass's own new width-fit distance in place of round 9's removed band-fit one.

    `s_values` are fractions along geo's own near_world-to-far_world line. `yaw_values` are
    unwrapped (see _accumulate_yaw), so the orbit's own full 360-degree sweep is a plain,
    continuous increase, never a wrap.
    """
    d_contain = _contain_fit_topdown_distance(geo.long_extent, geo.short_extent)
    s_endon, yaw_endon, pitch_endon, dist_endon = _end_on_keyframe(geo)
    traverse_pitch = _solve_traverse_pitch(geo.short_extent, diver_altitude_m)
    dist_traverse = diver_altitude_m / math.sin(math.radians(traverse_pitch))
    d_topdown = _width_fit_height_at_frame_height(geo.short_extent)
    d_orbit = _orbit_width_fit_distance(geo.short_extent)
    # The topdown pass (and, to meet it, the climb's own late yaw and the orbit's own early yaw)
    # use the HOLD's own yaw, not a separate nadir convention, so every top-down frame reads the
    # same way the hold itself does (round 12, Lauren: "Every top-down frame keeps the hold's own
    # orientation, start end on the left"; an earlier version used geo.nadir_yaw_deg instead,
    # deliberately the OPPOSITE of hold_yaw_deg, which is exactly the 180-degree flip Lauren
    # found: "at 52.8 s the green start end is on the right").
    yaw_facing = _yaw_facing(*geo.direction)
    yaw_hold = geo.hold_yaw_deg

    # Round 13, the coordinator: "Choose the orbit's direction so that, with the descent, the
    # pass and the return, no beat reverses the turning direction it just had." The climb's own
    # "yaw second" sub-segment is the last real rotation before the orbit (the topdown pass, the
    # settle before the orbit and the orbit's own ease-in all hold yaw_hold flat, no rotation at
    # all); climb_direction is that same rotation, signed, computed here exactly as the segment
    # loop below computes it for real (_accumulate_yaw(yaw_facing, yaw_hold) minus yaw_facing),
    # so the orbit continues the climb's own sense rather than reversing it. The descent and the
    # climb are necessarily opposite (the climb undoes the descent's own turn to face along the
    # transect, proven: a round trip through two shortest-path calls cancels exactly outside the
    # one genuine tie at 180 degrees), so "no reversal" cannot mean every rotation shares one
    # sign; it means the orbit, the one free choice left, matches the turn immediately before it.
    climb_direction = _accumulate_yaw(yaw_facing, yaw_hold) - yaw_facing
    orbit_sign = -1.0 if climb_direction < 0.0 else 1.0
    s_hold = 0.5  # the occupancy extent's own centre, by definition of near_world/far_world

    # The topdown pass's own frame, at nadir height d_topdown, spans this many real metres along
    # the long axis either side of its own centre (half_h_tan's own ground reach at that height);
    # inset_fraction is that reach as a fraction of the whole long axis, so starting and ending the
    # pass this far short of each true end keeps the pass's own FRAME (not just its centre) inside
    # the transect throughout (round 12, Lauren: "The pass also runs past the end, leaving a third
    # of the frame black beyond it... the pass's frame stays inside the strip's ends"). Clamped to
    # 0.49 so an unusually short, wide survey (the frame's own length reach already exceeding half
    # the transect's own length) still leaves a valid, if narrow, s range rather than an inverted one.
    inset_fraction = min(0.49, (d_topdown * _HALF_H_FOV_TAN) / geo.long_extent)

    f1 = ORBIT_DOWN_S
    f1e = f1 + TRAVERSE_EASE_IN_FRACTION * TRAVERSE_S  # the traverse's own brief descent from the
                                                       # end-on view's own height to the diver's
                                                       # own altitude (round 12, Lauren: "Descend
                                                       # from the end-on view to the diver's
                                                       # altitude within the first 15 percent of
                                                       # the traverse, then hold that altitude,
                                                       # terrain-following, for the rest of the
                                                       # length"): an earlier version eased pitch
                                                       # and distance across the WHOLE traverse,
                                                       # so the camera was still descending when it
                                                       # reached the far end (confirmed directly:
                                                       # the diver's own altitude was reached only
                                                       # at about 33 s, near the end of an about 22
                                                       # s beat). s_e below follows the same 15
                                                       # percent fraction of the REMAINING distance
                                                       # to the far end, so the glide's own pacing
                                                       # stays smooth through the split.
    s_e = s_endon + TRAVERSE_EASE_IN_FRACTION * (1.0 - s_endon)
    f1_settle = f1e + TRAVERSE_SETTLE_S  # a short settle at the steady traverse pitch and
                                        # distance, the same fix KEYFRAME_SETTLE_S and
                                        # ZOOM_SETTLE_S are built for: the ease-in's own few
                                        # samples (a short span) meeting the hold's own long, flat
                                        # stretch right at f1e creates a kink the spline answers
                                        # with real, measured overshoot (height dipping below the
                                        # diver's own altitude by several centimetres just past the
                                        # split, confirmed directly). A matching settle before f2
                                        # (f2_settle below) removes the same kink where the hold
                                        # meets the climb.
    f2 = f1 + TRAVERSE_S
    f2_settle = f2 - TRAVERSE_SETTLE_S
    f2b = f2 + 0.5 * FLY_UP_S  # the climb's own yaw starts rotating toward the topdown pass's own
                              # orientation only after this point, once pitch and distance are
                              # already most of the way to their own nadir values: rotating yaw
                              # while pitch is still oblique AND close to the nadir convention is
                              # exactly the combination that failed width-fit (measured directly:
                              # pitch near 80 degrees together with yaw already within about 20
                              # degrees of nadir pushed the gaze point's own width outside frame,
                              # though the climb's own two endpoints, each safe on their own, never
                              # showed it); finishing pitch and distance first removes that
                              # combination, regardless of which nadir-compatible yaw value the
                              # pass itself ends up using
    f3 = f2 + FLY_UP_S
    f4 = f3 + TOPDOWN_PASS_S
    f4_settle = f4 + 0.05 * ORBIT_AROUND_S  # a short settle at the topdown pass's own exact
                                           # ending values (pitch=90, s=0, distance=d_topdown),
                                           # the same fix KEYFRAME_SETTLE_S and ZOOM_SETTLE_S are
                                           # built for: the topdown pass holds pitch flat at
                                           # exactly 90 for its own whole span, and a transition
                                           # that starts easing it down immediately afterward
                                           # creates a kink the spline answers with real, measured
                                           # overshoot (pitch ticking up past 90 instead of
                                           # straight down toward 45, confirmed directly: 91.3
                                           # degrees, a few frames into what should already be a
                                           # descent). This settle, flat before the real
                                           # transition starts, removes that the same way the
                                           # others do.
    f4b = f4 + 0.30 * ORBIT_AROUND_S  # the orbit's own gaze point eases from the topdown pass's
                                     # own ending position (the near end) to the transect's own
                                     # centre while pitch eases from the topdown pass's own nadir
                                     # to the orbit's own fixed angle; distance tracks the
                                     # already-eased pitch at each sample via
                                     # _orbit_width_fit_distance (dist_from_pitch on this segment,
                                     # below) rather than easing between two fixed endpoints: that
                                     # distance's own required value is not monotonic in pitch (it
                                     # peaks near 70 degrees, above what either 45 or 90 alone
                                     # need), so computing it from the pitch actually being flown,
                                     # at every sample, tracks that peak instead of cutting across
                                     # below it
    f5 = f4 + ORBIT_AROUND_S
    f6 = f5 + ZOOM_RETURN_S  # == FLIGHT_DURATION_S, the spline's own period: the zoom-out
                            # segment's own LAST sample is deliberately left unemitted below
                            # (never placed at, or within one KEYFRAME_SPACING_S of, the period
                            # itself), so the wrap interval this makes (the last real keyframe
                            # back to the first, at t=0) stays close to KEYFRAME_SPACING_S wide
                            # like every other interval, instead of the sliver a keyframe placed
                            # right at the boundary would leave
    # Late zoom return's own real span is (f5c, settle_in_start), not (f5b, f6): see
    # ZOOM_SETTLE_S's own docstring and f5b/f5c below.
    f5c = f6 - KEYFRAME_SETTLE_S - LATE_ZOOM_RETURN_FRACTION * ZOOM_RETURN_S
    f5b = f5c - ZOOM_SETTLE_S
    assert f5 < f5b < f5c < f6, "ZOOM_SETTLE_S and the zoom return's own late fraction must leave " \
        "room between them, so the split never collapses the beat"

    # Each tuple: (t_start, t_end, s_start, s_end, yaw_target_at_end (physical, mod 360) or None
    # for the orbit sweep, pitch_start, pitch_end, dist_start, dist_end, is_orbit_sweep,
    # dist_from_pitch, ease_shape). ease_shape (the trailing field, see _EASE_BOTH_ENDS's own
    # comment above) is _EASE_BOTH_ENDS for every segment except "(2) descend to end-on"
    # (_EASE_IN_ONLY) and "(3a) traverse: descend" (_EASE_OUT_ONLY), the one pair sharing a
    # keyframe (f1) that must flow through it rather than resting there.
    #
    # The first and last segments are a brief, unchanging "settle" at the hold's own exact values
    # (KEYFRAME_SETTLE_S long), not the real transition itself: a natural cubic spline's own
    # curvature is set by the WHOLE sequence, and right beside the static hold (zero change for
    # seconds on either side, in real time well outside the spline entirely) a transition that
    # starts moving immediately creates a kink a spline answers with real, measured overshoot. A
    # short, explicit settle at the same value the hold already holds gives the spline a flat
    # run-up (and run-down, symmetrically, into the wrap) instead, which removes the overshoot.
    settle_out_end = KEYFRAME_SETTLE_S
    settle_in_start = f6 - KEYFRAME_SETTLE_S
    # dist_from_pitch (the trailing field): False for an ordinary eased distance, or True to
    # derive distance from THIS sample's own already-eased pitch instead, via
    # _orbit_width_fit_distance(geo.short_extent, pitch) rather than easing between dist_start and
    # dist_end directly. The orbit ease-in and the early zoom return (its exact mirror) both cross
    # the full pitch range between the orbit's own 45 degrees and the topdown pass's 90, and a
    # plain two-point ease of distance between d_orbit and d_topdown under-shoots partway through:
    # _orbit_width_fit_distance's own required distance peaks near 70 degrees, ABOVE both
    # endpoints (measured directly: about 2.45 m against 2.18 m at 45 degrees and 2.34 m at 90, on
    # a 1.5 m wide transect), so only computing distance from the pitch actually being flown,
    # at every sample, tracks that peak rather than cutting across below it. dist_start/dist_end
    # are unused when this is True (kept for a consistent tuple shape) and the orbit sweep itself
    # still eases nothing here, so is_orbit_sweep and dist_from_pitch are never both true.
    segments = [
        (0.0, settle_out_end, s_hold, s_hold, yaw_hold, TOPDOWN_PITCH_DEG, TOPDOWN_PITCH_DEG,
        d_contain, d_contain, False, False, _EASE_BOTH_ENDS),             # settle out of the hold
        (settle_out_end, f1, s_hold, s_endon, yaw_endon, TOPDOWN_PITCH_DEG, pitch_endon,
        d_contain, dist_endon, False, False, _EASE_IN_ONLY),             # (2) descend to end-on
        (f1, f1e, s_endon, s_e, yaw_facing, pitch_endon, traverse_pitch,
        dist_endon, dist_traverse, False, False, _EASE_OUT_ONLY),        # (3a) traverse: descend
        (f1e, f1_settle, s_e, s_e, yaw_facing, traverse_pitch, traverse_pitch,
        dist_traverse, dist_traverse, False, False, _EASE_BOTH_ENDS),    # settle after the descend
        (f1_settle, f2_settle, s_e, 1.0, yaw_facing, traverse_pitch, traverse_pitch,
        dist_traverse, dist_traverse, False, False, _EASE_BOTH_ENDS),    # (3b) traverse: hold
        (f2_settle, f2, 1.0, 1.0, yaw_facing, traverse_pitch, traverse_pitch,
        dist_traverse, dist_traverse, False, False, _EASE_BOTH_ENDS),    # settle before the climb
        (f2, f2b, 1.0, 1.0, yaw_facing, traverse_pitch, TOPDOWN_PITCH_DEG,
        dist_traverse, d_topdown, False, False, _EASE_BOTH_ENDS),        # (4a) climb: pitch first
        (f2b, f3, 1.0, 1.0 - inset_fraction, yaw_hold, TOPDOWN_PITCH_DEG, TOPDOWN_PITCH_DEG,
        d_topdown, d_topdown, False, False, _EASE_BOTH_ENDS),            # (4b) climb: yaw second
        (f3, f4, 1.0 - inset_fraction, inset_fraction, yaw_hold, TOPDOWN_PITCH_DEG, TOPDOWN_PITCH_DEG,
        d_topdown, d_topdown, False, False, _EASE_BOTH_ENDS),             # (5) topdown pass
        (f4, f4_settle, inset_fraction, inset_fraction, yaw_hold, TOPDOWN_PITCH_DEG, TOPDOWN_PITCH_DEG,
        d_topdown, d_topdown, False, False, _EASE_BOTH_ENDS),             # settle before the orbit
        (f4_settle, f4b, inset_fraction, 0.5, yaw_hold, TOPDOWN_PITCH_DEG, ORBIT_PITCH_DEG,
        d_topdown, d_orbit, False, True, _EASE_BOTH_ENDS),                # (6) orbit ease-in
        (f4b, f5, 0.5, 0.5, None, ORBIT_PITCH_DEG, ORBIT_PITCH_DEG,
        d_orbit, d_orbit, True, False, _EASE_BOTH_ENDS),                 # (6) orbit sweep
        (f5, f5b, 0.5, 0.5, yaw_hold, ORBIT_PITCH_DEG, TOPDOWN_PITCH_DEG,
        d_orbit, d_topdown, False, True, _EASE_BOTH_ENDS),                # (7a) early zoom return
        (f5b, f5c, 0.5, 0.5, None, TOPDOWN_PITCH_DEG, TOPDOWN_PITCH_DEG,
        d_topdown, d_topdown, False, False, _EASE_BOTH_ENDS),             # settle before the climb
        (f5c, settle_in_start, 0.5, s_hold, None, TOPDOWN_PITCH_DEG, TOPDOWN_PITCH_DEG,
        d_topdown, d_contain, False, False, _EASE_BOTH_ENDS),             # (7b) late zoom return
        (settle_in_start, f6, s_hold, s_hold, None, TOPDOWN_PITCH_DEG, TOPDOWN_PITCH_DEG,
        d_contain, d_contain, False, False, _EASE_BOTH_ENDS),             # settle into the hold
    ]

    times: List[float] = [0.0]
    s_vals: List[float] = [s_hold]
    yaw_vals: List[float] = [yaw_hold]
    pitch_vals: List[float] = [TOPDOWN_PITCH_DEG]
    dist_vals: List[float] = [d_contain]
    yaw_now = yaw_hold

    last_segment_index = len(segments) - 1
    for segment_index, (t_start, t_end, s_start, s_end, yaw_target, pitch_start, pitch_end,
                        dist_start, dist_end, is_orbit_sweep,
                        dist_from_pitch, ease_shape) in enumerate(segments):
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
        # becomes the next segment's own implicit starting point; the LAST segment (settle into
        # the hold) does not, so the wrap interval back to t=0 is close to KEYFRAME_SPACING_S
        # wide instead of a sliver.
        last_i = n_samples - 1 if segment_index == last_segment_index else n_samples
        if is_orbit_sweep:
            # ORBIT_SWEEP_DEG_MAGNITUDE, signed by orbit_sign (round 13: continues the climb's
            # own turning direction rather than reversing it; see that variable's own comment
            # above): a real, deliberate turn, bypassing _accumulate_yaw's own shortest-path
            # choice on purpose, short of a full 360 by ZOOM_RETURN_YAW_BUDGET_DEG so the zoom
            # return's own ordinary target (below) closes the remainder as a genuinely small,
            # same-direction nudge rather than a forced, full-magnitude undo.
            yaw_end_total = yaw_now + orbit_sign * ORBIT_SWEEP_DEG_MAGNITUDE
        elif yaw_target is not None:
            yaw_end_total = _accumulate_yaw(yaw_now, yaw_target)
        else:
            yaw_end_total = yaw_now
        yaw_start_this_segment = yaw_now
        for i in range(1, last_i + 1):
            frac_linear = i / n_samples
            frac_eased_motion = frac_linear if is_orbit_sweep else _eased_motion_fraction(
                frac_linear, ease_shape)
            times.append(t_start + span * frac_linear)
            s_vals.append(s_start + (s_end - s_start) * frac_eased_motion)
            this_pitch = pitch_start + (pitch_end - pitch_start) * frac_eased_motion
            pitch_vals.append(this_pitch)
            if dist_from_pitch:
                dist_vals.append(_orbit_width_fit_distance(geo.short_extent, this_pitch))
            else:
                dist_vals.append(dist_start + (dist_end - dist_start) * frac_eased_motion)
            # Yaw eases on the ORDINARY ease_in_out shape always, never ease_shape's own
            # (_EASE_IN_ONLY or _EASE_OUT_ONLY only ever apply to s/pitch/distance; see
            # _EASE_BOTH_ENDS's own comment above for why): a real, measured regression found
            # that interpolating yaw LINEARLY while pitch and distance still ease from a
            # near-nadir, tightly framed start rotates the frame's own rectangular footprint
            # relative to the occupancy extent's long and short axes before pitch and distance
            # have eased enough to afford the room that rotation costs, and yaw's own real change
            # across "(2) descend to end-on" and "(3a) traverse: descend" is entirely the FIRST
            # segment's own job (the end-on view's own facing direction, reached there; the
            # traverse's own ease-in holds that same facing with zero further change), so giving
            # it ease_shape's own asymmetric rate there would mismatch it against the zero rate
            # the second segment already needs, a kink in yaw specifically. Only the orbit sweep
            # itself turns at a constant rate (frac_linear), which is what "a constant rate"
            # means there specifically.
            frac_eased_yaw = frac_linear if is_orbit_sweep else ease_in_out(frac_linear)
            yaw_vals.append(yaw_start_this_segment
                           + (yaw_end_total - yaw_start_this_segment) * frac_eased_yaw)
        yaw_now = yaw_end_total

    return times, s_vals, yaw_vals, pitch_vals, dist_vals


def _yaw_at(offset: float, total_yaw_change_deg: float,
           yaw_residual_spline: "_PeriodicCubicSpline") -> float:
    """The full reconstructed yaw at `offset` seconds into the flight (TOPDOWN_START_S-relative,
    in [0, FLIGHT_DURATION_S) for every caller in this module): the straight ramp
    (total_yaw_change_deg, the orbit's own near-full turn, spread linearly across
    FLIGHT_DURATION_S) plus `yaw_residual_spline`'s own, genuinely periodic, remainder (see
    ORBIT_SWEEP_DEG_MAGNITUDE's own comment, and _cached_flight_plan, for how each is built).

    An angle, not a bounded number: a caller that builds a rotation from this (every one of them
    in this module, via _forward_vector, _right_vector and _up_vector's own sin and cos) reads it
    correctly however large it gets, since those are periodic in their own input. A caller that
    instead compares two yaw values for "the same direction" (a loop-closure check, say) must
    reduce modulo 360 first, never compare the raw numbers: the ramp's own whole point is that
    the value a full flight later differs from the value now by exactly total_yaw_change_deg, the
    same orientation, not the same number.
    """
    return total_yaw_change_deg * offset / FLIGHT_DURATION_S + yaw_residual_spline.value_at(offset)


@functools.lru_cache(maxsize=8)
def _cached_flight_plan(occupancy_extent: Tuple[float, float, float, float], z_top: float,
                        terrain_profile: Tuple[float, ...], diver_altitude_m: float
                        ) -> Tuple[_Geometry, _PeriodicCubicSpline, float, _PeriodicCubicSpline,
                                  _PeriodicCubicSpline, _PeriodicCubicSpline, list]:
    """Builds (or returns the cached) _Geometry, the s spline, the yaw ramp's own total degrees
    (total_yaw_change_deg, for _yaw_at) and the periodic spline fit to what is left once that
    ramp is subtracted back out (yaw_residual_spline, also for _yaw_at; see
    ORBIT_SWEEP_DEG_MAGNITUDE's own comment for why yaw is fit this way, not directly), the pitch
    and distance splines, and the traverse's own smoothed terrain profile
    (smoothed_terrain_profile) for one (occupancy_extent, z_top, terrain_profile,
    diver_altitude_m): cheap (no bisected per-frame correction, round 9 and 10's own removed
    mechanism) and built once, reused across every frame of one render.
    """
    geo = _Geometry(occupancy_extent)
    times, s_vals, yaw_vals, pitch_vals, dist_vals = _flight_keyframes(geo, diver_altitude_m)
    s_spline = _PeriodicCubicSpline(times, s_vals, FLIGHT_DURATION_S)
    # The orbit's own near-full turn, signed (ORBIT_SWEEP_DEG_MAGNITUDE's own sign, plus the zoom
    # return's own small same-direction nudge): yaw_vals[-1] already carries this exactly, since
    # every segment before and after those two leaves yaw unchanged (round trips cancel, settles
    # hold flat), so reading it back out of the keyframes themselves, rather than recomputing it,
    # can never drift out of step with whatever _flight_keyframes actually built.
    total_yaw_change_deg = yaw_vals[-1] - yaw_vals[0]
    yaw_residual_vals = [yaw - total_yaw_change_deg * t / FLIGHT_DURATION_S
                         for t, yaw in zip(times, yaw_vals)]
    yaw_residual_spline = _PeriodicCubicSpline(times, yaw_residual_vals, FLIGHT_DURATION_S)
    pitch_spline = _PeriodicCubicSpline(times, pitch_vals, FLIGHT_DURATION_S)
    dist_spline = _PeriodicCubicSpline(times, dist_vals, FLIGHT_DURATION_S)
    terrain_smoothed = smoothed_terrain_profile(terrain_profile)
    return (geo, s_spline, total_yaw_change_deg, yaw_residual_spline, pitch_spline, dist_spline,
           terrain_smoothed)


def _traverse_look_at_z(offset: float, s: float, z_top: float,
                        terrain_smoothed: Sequence[float]) -> float:
    """The traverse's own look-at Z at `offset` seconds into the flight (TOPDOWN_START_S-relative,
    the same clock camera_pose_at's own `offset` already runs on) and long-axis fraction `s`: the
    real, smoothed terrain height at `s`, blended against the flat z_top plane every beat outside
    the traverse uses, over the SAME two short windows the traverse already eases pitch and
    distance across (TRAVERSE_EASE_IN_FRACTION of TRAVERSE_S at the start, TRAVERSE_SETTLE_S at
    the end), so the height reference is anchored to the traverse's own time boundaries, not to
    `s`, which the end-on view's own geometry sets and this function has no say over.

    Round 11 blended on `s` alone (flat z_top for s <= -TERRAIN_BLEND_S_WIDTH; the real terrain
    outright for s >= 0), reasoning that _end_on_keyframe's own s "usually" sits behind the near
    end (s < 0) at the traverse's own first instant, so the camera would already be inside the
    blend, or past it, before terrain-following ever turned on. That reasoning was wrong: measured
    directly, s at the traverse's own first instant (_end_on_keyframe's own s) is +0.31 for every
    shape this package has ever solved, not negative at all, already well inside the old "read the
    real terrain outright" branch with no blend run at all. On a FLAT terrain profile this was
    invisible (the unblended real terrain IS z_top everywhere, so the skipped blend cost nothing);
    on MRS_T1_2023ann's own real, undulating profile it produced a measured 35 cm one-frame jump
    at frame 491 (16.4 s, the traverse's own first frame): height above the top fell from 1.85 m
    to 1.50 m in a single frame while yaw and pitch stayed smooth, because the flat z_top plane
    used one frame earlier (0.14 m, this survey's own highest point) met the real terrain at
    s=0.31 (-0.20 m, this survey's own actual height that far along the transect) with no
    transition between them at all.

    Blending on TIME since the traverse's own start, and time until its own end, instead, fixes
    this by construction for whatever `s` the end-on view's own geometry hands off at, not only a
    negative one: at `offset == TRAVERSE_START_S` exactly (the traverse's own first instant),
    blend_in is 0 by definition (ease_in_out's own zero), so this function returns exactly z_top,
    matching the flat plane camera_pose_at used one sample earlier outside the traverse, whatever
    `s` and the real terrain under it happen to be. The same construction, mirrored, covers the
    traverse's own OTHER boundary, the hand-off into the climb at `offset == TRAVERSE_START_S +
    TRAVERSE_S`: blend_out is 0 there too, so this function again returns exactly z_top, matching
    the flat plane the climb is about to use. Taking the min of the two blends, rather than
    branching on which window `offset` falls in, costs nothing while the windows do not overlap
    (true for every shape this package solves: TRAVERSE_S runs tens of seconds, the two windows a
    few each) and degrades safely if they ever did (the smaller of the two still reaches 0 right
    at each true boundary).

    A real captured terrain_profile is smoothed (smoothed_terrain_profile) before this function
    ever sees it, and _interpolated_profile_value reads it between samples rather than snapping to
    the nearest one (and clamps `s` outside [0, 1] to its nearest end sample), so camera_pose_at's
    own output stays continuous everywhere `s` and `offset` range, including at every
    TERRAIN_PROFILE_SAMPLE_COUNT-th sample boundary.
    """
    terrain_z = _interpolated_profile_value(terrain_smoothed, s)
    traverse_end_s = TRAVERSE_START_S + TRAVERSE_S
    ease_in_width_s = TRAVERSE_EASE_IN_FRACTION * TRAVERSE_S
    blend_in = ease_in_out((offset - TRAVERSE_START_S) / ease_in_width_s)
    blend_out = ease_in_out((traverse_end_s - offset) / TRAVERSE_SETTLE_S)
    blend = min(blend_in, blend_out)
    return z_top + (terrain_z - z_top) * blend


def camera_pose_at(t_s: float, occupancy_extent: Tuple[float, float, float, float], z_top: float,
                   terrain_profile: Sequence[float],
                   diver_altitude_m: float = DEFAULT_DIVER_ALTITUDE_M) -> CameraPose3D:
    """The camera's world pose at `t_s` seconds into the flyover of a survey whose full occupancy
    extent (ragged edges and internal holes included) is `occupancy_extent` (x_min, x_max, y_min,
    y_max), with real-surface highest point `z_top`, and whose real surface height along the
    occupancy extent's own long axis is `terrain_profile` (TERRAIN_PROFILE_SAMPLE_COUNT values,
    near to far; see this module's own docstring for where all three come from). `diver_altitude_m`
    is the real survey diver's own altitude above the reef during the original dive (flyover.py's
    own --diver-altitude-m, found per survey where Voyager 1 or Voyager 2 record it, or
    DEFAULT_DIVER_ALTITUDE_M when nothing does): the traverse's own height above the terrain,
    Lauren's own round 11 refinement ("the traverse basically needs to match the altitude of the
    diver above the model, but at an angle").

    t_s in [0, TOPDOWN_START_S] (the opening hold) and t_s >= TOTAL_DURATION_S (the loop's own
    closing instant) return the exact same static pose (the hold's own contain fit,
    _contain_fit_topdown_distance); every t_s between is the periodic spline's own value at that
    moment (corrected and smoothed once per (occupancy_extent, z_top, terrain_profile,
    diver_altitude_m) and cached, _cached_flight_plan). Every pose, including the traverse's own,
    is built through the same _position_from_look_at (a look-at point, yaw, pitch and distance);
    only the look-at point's own Z changes, during the traverse, from the flat z_top plane every
    other beat uses to the real, smoothed terrain (_traverse_look_at_z), so the diver's own
    altitude rides the SAME continuous pitch-and-distance channel every other beat already uses
    rather than a second, disconnected positioning formula (see _traverse_look_at_z's own
    docstring for why an earlier version of this function, which did exactly that, produced a
    real, measured 13 m one-frame jump at the traverse's own start).

    Raises:
        ValueError: a negative time, or `terrain_profile` is not exactly
            TERRAIN_PROFILE_SAMPLE_COUNT values long.
    """
    if t_s < 0:
        raise ValueError(f"a flyover time must be 0 or more, got {t_s!r}")
    if len(terrain_profile) != TERRAIN_PROFILE_SAMPLE_COUNT:
        raise ValueError(f"terrain_profile must carry exactly {TERRAIN_PROFILE_SAMPLE_COUNT} "
                         f"samples, got {len(terrain_profile)}")
    terrain_profile = tuple(terrain_profile)
    (geo, s_spline, total_yaw_change_deg, yaw_residual_spline, pitch_spline, dist_spline,
    terrain_smoothed) = _cached_flight_plan(occupancy_extent, z_top, terrain_profile,
                                            diver_altitude_m)

    if t_s <= TOPDOWN_START_S or t_s >= TOTAL_DURATION_S:
        look_at = (*geo.center_world, z_top)
        distance = _contain_fit_topdown_distance(geo.long_extent, geo.short_extent)
        x, y, z = _position_from_look_at(look_at, geo.hold_yaw_deg, TOPDOWN_PITCH_DEG, distance)
        return CameraPose3D(x=x, y=y, z=z, yaw_deg=geo.hold_yaw_deg, pitch_deg=TOPDOWN_PITCH_DEG,
                            shift_y=0.0, height_above_top_m=z - z_top)

    offset = t_s - TOPDOWN_START_S
    s = s_spline.value_at(offset)
    yaw = _yaw_at(offset, total_yaw_change_deg, yaw_residual_spline)
    pitch = pitch_spline.value_at(offset)
    distance = dist_spline.value_at(offset)
    in_traverse = TRAVERSE_START_S <= offset <= TRAVERSE_START_S + TRAVERSE_S
    look_at_z = _traverse_look_at_z(offset, s, z_top, terrain_smoothed) if in_traverse else z_top
    look_at = (*geo.along_world(s), look_at_z)
    x, y, z = _position_from_look_at(look_at, yaw, pitch, distance)
    return CameraPose3D(x=x, y=y, z=z, yaw_deg=yaw, pitch_deg=pitch, shift_y=0.0,
                        height_above_top_m=z - z_top)


def frame_times() -> list:
    """Every frame's t_s, TOTAL_FRAMES long, evenly spaced over [0, TOTAL_DURATION_S)."""
    return [frame_index / FPS for frame_index in range(TOTAL_FRAMES)]


# A scale bar only means something when the camera looks straight down at the reef (Task W4: "a
# scale bar in the top-down parts"); at any other pitch perspective stretches the ground distance
# non-uniformly across the frame, so no distance there is an honest "this many centimetres"
# caption. 89.5 catches every genuinely top-down moment and excludes every oblique one.
SCALE_BAR_MIN_PITCH_DEG = 89.5


def ground_sampling_distance_m(pose: CameraPose3D, width_px: int, height_px: int) -> Optional[float]:
    """Metres per output pixel at `pose`'s own height, or None when `pose` is not top-down enough
    for a scale bar to mean anything (see SCALE_BAR_MIN_PITCH_DEG).

    The camera's fixed CAMERA_FOV_DEG applies to the render's wider side
    (Blender's AUTO sensor fit; width_px is always wider than height_px for
    this video), so the vertical ground coverage is the horizontal
    coverage scaled by the height-to-width pixel ratio; dividing by
    height_px gives the same metres-per-pixel either axis would. Uses
    pose.height_above_top_m, the camera's height above z_top, never
    pose.z (a real survey's own local coordinate frame does not put
    z_top at 0).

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
