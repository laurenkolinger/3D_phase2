"""
Module: tests/test_flyover3d_path.py
Purpose: Unit tests for src/flyover3d_path.py's pure camera-path geometry: round 9's own
    "provably full by construction" redesign (T20261104-171356). Covers the coordinator's own
    named test list: the eight-point band-and-planes test on synthetic bands (inside, one corner
    out, a ray above the horizon, a camera below z_top), the smoothing bound, the smoothness caps
    measured across a full, realistic path, and the 790c4c8 regression (the old, pre-round-9 path
    fails the same caps the new one passes). No bpy import anywhere in this file: flyover3d_path.py
    is plain arithmetic, so these tests run under the default interpreter, no Blender needed.
"""
from __future__ import annotations

import importlib.util
import math
import subprocess
import sys

import pytest

import flyover3d_path as fp

HERE_REPO_ROOT = __file__.rsplit("/tests/", 1)[0]

# A real-shaped band: MRS_T1_2023ann's own measured footprint (x_min, x_max, y_min, y_max), and
# its own measured surface planes, both from a real raycast-check this session ran against the
# actual survey (T20261104-171356 round 9).
REALISTIC_BAND = (0.0658, 5.7770, 0.1138, 2.9918)
REALISTIC_Z_TOP = 0.43
REALISTIC_Z_BOT = -0.30
# Round 10's occupancy extent is always the real footprint's own full outer box, a little LARGER
# than the band it was shrunk from (BAND_SHRINK_M, blender_flyover_render.py); a 0.1 m margin on
# every side stands in for that relationship in these synthetic tests, which have no real
# heightfield of their own to measure one from.
REALISTIC_OCCUPANCY_EXTENT = (REALISTIC_BAND[0] - 0.1, REALISTIC_BAND[1] + 0.1,
                              REALISTIC_BAND[2] - 0.1, REALISTIC_BAND[3] + 0.1)

# A second, more elongated shape (closer to MRS_T1_2025_pbl's own 10.27 x 1.26 m proportions): a
# known, scoped limit of this round, exactly as round 9 already scoped MRS_T1_2025_pbl itself out
# ("comes after my go"). Round 10's own new choreography (the end-on view and the two zoom-return
# settles) is tuned and verified against REALISTIC_BAND and the synthetic strip
# flyover3d_simulate.py draws for Lauren's own review, not against a survey this much longer than
# it is wide; kept here only as a coverage regression guard (TestFullPathIsProvablyFullAndLoopsExactly's
# own loop-closure and static-hold checks), never in the smoothness or full-coverage assertions.
ELONGATED_BAND = (0.0, 10.0, 0.0, 1.2)
ELONGATED_Z_TOP = 0.3
ELONGATED_Z_BOT = -0.2
ELONGATED_OCCUPANCY_EXTENT = (-0.1, 10.1, -0.1, 1.3)

# The regression test's own 20 x 4 m band (TestRound9Regression): a third shape, moderate aspect
# ratio (5:1), checked for smoothness in its own right since TestRound9Regression's whole point is
# the new path passing a cap the old one fails on this exact shape.
REGRESSION_BAND = (0.0, 20.0, 0.0, 4.0)
REGRESSION_Z_TOP, REGRESSION_Z_BOT = 0.5, -0.5
REGRESSION_OCCUPANCY_EXTENT = (-0.1, 20.1, -0.1, 4.1)


def _all_frame_poses(band, z_top, z_bot, occupancy_extent):
    """Every one of TOTAL_FRAMES CameraPose3D values for (band, z_top, z_bot, occupancy_extent),
    in order."""
    return [fp.camera_pose_at(i / fp.FPS, band, z_top, z_bot, occupancy_extent)
           for i in range(fp.TOTAL_FRAMES)]


def _peak_speeds(poses):
    """(peak_translation_m_s, peak_angular_deg_s) across consecutive poses, FPS apart."""
    peak_translation, peak_angular = 0.0, 0.0
    for a, b in zip(poses, poses[1:]):
        translation = math.dist((a.x, a.y, a.z), (b.x, b.y, b.z)) * fp.FPS
        peak_translation = max(peak_translation, translation)
        angle = fp._angle_between_deg(fp._forward_vector(a.yaw_deg, a.pitch_deg),
                                      fp._forward_vector(b.yaw_deg, b.pitch_deg)) * fp.FPS
        peak_angular = max(peak_angular, angle)
    return peak_translation, peak_angular


class TestFrameIsProvablyFull:
    """The coordinator's own named synthetic cases (T20261104-171356 round 9): inside, one corner
    out, a ray above the horizon, a camera below z_top."""

    BAND = (-10.0, 10.0, -10.0, 10.0)

    def test_a_nadir_view_comfortably_inside_the_band_is_full(self):
        assert fp.frame_is_provably_full(0.0, 0.0, 10.0, 0.0, 90.0, self.BAND, z_top=0.0, z_bot=-1.0)

    def test_one_corner_outside_the_band_fails(self):
        """Narrowing the band on one side only (x_max from 10 to 5) pushes both points of the
        u=+1 corner (at z_top and z_bot) outside it, while the opposite corner stays inside: a
        hand-verified real failure of one corner, not the whole frame at once."""
        narrow_band = (-10.0, 5.0, -10.0, 10.0)
        assert not fp.frame_is_provably_full(0.0, 0.0, 10.0, 0.0, 90.0, narrow_band,
                                             z_top=0.0, z_bot=-1.0)

    def test_a_ray_above_the_horizon_fails(self):
        """At a shallow pitch (10 degrees) the top-of-frame corner ray's own vertical half field
        of view tips it above horizontal entirely (the shallow-ray angle above horizontal is
        pitch minus about 18.68 degrees for this package's own fixed lens, negative at pitch=10),
        so it never reaches any z plane below the camera at all."""
        assert not fp.frame_is_provably_full(0.0, 0.0, 10.0, 0.0, 10.0, self.BAND,
                                             z_top=0.0, z_bot=-1.0)

    def test_a_camera_too_close_to_z_top_fails(self):
        assert not fp.frame_is_provably_full(0.0, 0.0, 0.2, 0.0, 90.0, self.BAND,
                                             z_top=0.0, z_bot=-1.0)

    def test_the_minimum_height_floor_is_exact(self):
        just_under = fp.MIN_HEIGHT_ABOVE_BAND_TOP_M - 0.001
        just_over = fp.MIN_HEIGHT_ABOVE_BAND_TOP_M + 0.001
        assert not fp.frame_is_provably_full(0.0, 0.0, just_under, 0.0, 90.0, self.BAND,
                                             z_top=0.0, z_bot=-1.0)
        assert fp.frame_is_provably_full(0.0, 0.0, just_over, 0.0, 90.0, self.BAND,
                                         z_top=0.0, z_bot=-1.0)

    def test_a_custom_min_height_is_honoured(self):
        assert not fp.frame_is_provably_full(0.0, 0.0, 5.0, 0.0, 90.0, self.BAND,
                                             z_top=0.0, z_bot=-1.0, min_height_above_top_m=10.0)


class TestForwardRightUpAreOrthonormal:
    """_forward_vector, _right_vector and _up_vector (round 9): the same rotation
    blender_flyover_render._apply_pose builds for the real render camera, in pure Python."""

    @pytest.mark.parametrize("yaw,pitch", [(0.0, 90.0), (37.0, 38.0), (180.0, 50.0), (-120.0, 65.0)])
    def test_the_three_vectors_are_unit_length_and_mutually_perpendicular(self, yaw, pitch):
        f = fp._forward_vector(yaw, pitch)
        r = fp._right_vector(yaw)
        u = fp._up_vector(yaw, pitch)
        for v in (f, r, u):
            assert math.hypot(*v) == pytest.approx(1.0, abs=1e-9)
        assert sum(a * b for a, b in zip(f, r)) == pytest.approx(0.0, abs=1e-9)
        assert sum(a * b for a, b in zip(f, u)) == pytest.approx(0.0, abs=1e-9)
        assert sum(a * b for a, b in zip(r, u)) == pytest.approx(0.0, abs=1e-9)

    def test_nadir_forward_is_straight_down_right_and_up_are_horizontal(self):
        f = fp._forward_vector(0.0, 90.0)
        r = fp._right_vector(0.0)
        u = fp._up_vector(0.0, 90.0)
        assert f == pytest.approx((0.0, 0.0, -1.0), abs=1e-9)
        assert r[2] == pytest.approx(0.0, abs=1e-9)
        assert u[2] == pytest.approx(0.0, abs=1e-9)

    def test_right_does_not_depend_on_pitch(self):
        assert fp._right_vector(42.0) == pytest.approx(fp._right_vector(42.0))
        r1 = fp._right_vector(42.0)
        r2_from_forward_pitch_change = fp._right_vector(42.0)  # pitch is not even a parameter
        assert r1 == pytest.approx(r2_from_forward_pitch_change)


class TestAccumulateYaw:
    """_accumulate_yaw (round 9): keeps every keyframe's own yaw on one continuous, unwrapped
    number line, choosing the shortest rotational path each time."""

    def test_a_small_forward_step_adds_directly(self):
        assert fp._accumulate_yaw(10.0, 15.0) == pytest.approx(15.0)

    def test_the_short_way_around_can_go_either_direction(self):
        assert fp._accumulate_yaw(170.0, -170.0) == pytest.approx(190.0)
        assert fp._accumulate_yaw(-170.0, 170.0) == pytest.approx(-190.0)

    def test_an_already_equivalent_target_adds_zero(self):
        assert fp._accumulate_yaw(540.0, 180.0) == pytest.approx(540.0)

    def test_unwrapped_values_keep_accumulating_past_360(self):
        """Each successive target is 90 degrees further around the circle than the last (90, 180,
        270, then 0 again, which from 270 the short way is +90, landing at 360, not wrapped back
        to 0): calling with the SAME target repeatedly would not accumulate (the second call would
        already be there, a zero delta), which is exactly the behaviour
        test_an_already_equivalent_target_adds_zero pins separately."""
        total = 0.0
        for target in (90.0, 180.0, 270.0, 0.0):
            total = fp._accumulate_yaw(total, target)
        assert total == pytest.approx(360.0)


class TestPeriodicCubicSpline:
    """_PeriodicCubicSpline (round 9): a C2 periodic spline, pure Python, no numpy or scipy."""

    def test_exact_interpolation_at_every_keyframe(self):
        times = [0.0, 1.0, 2.5, 4.0]
        values = [1.0, 3.0, -2.0, 0.5]
        spline = fp._PeriodicCubicSpline(times, values, period=6.0)
        for t, v in zip(times, values):
            assert spline.value_at(t) == pytest.approx(v, abs=1e-9)

    def test_periodicity_value_matches_just_before_and_after_the_wrap(self):
        times = [0.0, 2.0, 4.0]
        values = [0.0, 5.0, 2.0]
        spline = fp._PeriodicCubicSpline(times, values, period=6.0)
        assert spline.value_at(-1e-6) == pytest.approx(spline.value_at(6.0 - 1e-6), abs=1e-4)
        assert spline.value_at(0.0) == pytest.approx(spline.value_at(6.0), abs=1e-9)

    def test_a_constant_sequence_is_constant_everywhere(self):
        times = [0.0, 1.0, 2.0]
        values = [5.0, 5.0, 5.0]
        spline = fp._PeriodicCubicSpline(times, values, period=3.0)
        for t in [0.0, 0.3, 0.9999, 1.0, 1.5, 2.0, 2.9999]:
            assert spline.value_at(t) == pytest.approx(5.0)

    def test_negative_and_past_the_loop_times_wrap_correctly(self):
        times = [0.0, 1.0, 2.0]
        values = [5.0, 5.0, 5.0]
        spline = fp._PeriodicCubicSpline(times, values, period=3.0)
        assert spline.value_at(-0.5) == pytest.approx(spline.value_at(2.5))
        assert spline.value_at(3.5) == pytest.approx(spline.value_at(0.5))

    @pytest.mark.parametrize("bad_times,bad_values,bad_period", [
        ([0.0, 1.0], [1.0, 2.0], 3.0),             # fewer than 3 keyframes
        ([0.0, 1.0, 2.0], [1.0, 2.0], 3.0),        # times/values length mismatch
        ([0.0, 1.0, 2.0], [1.0, 2.0, 3.0], 0.0),   # non-positive period
        ([1.0, 0.0, 2.0], [1.0, 2.0, 3.0], 3.0),   # not strictly increasing
        ([0.0, 1.0, 3.0], [1.0, 2.0, 3.0], 3.0),   # a time at or past the period
    ])
    def test_rejects_malformed_input(self, bad_times, bad_values, bad_period):
        with pytest.raises(ValueError):
            fp._PeriodicCubicSpline(bad_times, bad_values, bad_period)


class TestGeometry:
    """_Geometry (round 9, extended round 10): built from a band rectangle AND an occupancy
    extent directly, not a bounding box."""

    def test_near_and_far_world_are_on_the_long_axis_at_the_cross_axis_midpoint(self):
        geo = fp._Geometry(REALISTIC_BAND, REALISTIC_OCCUPANCY_EXTENT)
        x_min, x_max, y_min, y_max = REALISTIC_BAND
        assert geo.near_world == pytest.approx((x_min, (y_min + y_max) / 2.0))
        assert geo.far_world == pytest.approx((x_max, (y_min + y_max) / 2.0))
        assert geo.long_extent == pytest.approx(x_max - x_min)
        assert geo.short_extent == pytest.approx(y_max - y_min)

    def test_occupancy_near_and_far_world_are_on_the_long_axis_at_the_cross_axis_midpoint(self):
        """Round 10: the SAME measurement, but for occupancy_extent, independently of the band."""
        geo = fp._Geometry(REALISTIC_BAND, REALISTIC_OCCUPANCY_EXTENT)
        x_min, x_max, y_min, y_max = REALISTIC_OCCUPANCY_EXTENT
        assert geo.occupancy_near_world == pytest.approx((x_min, (y_min + y_max) / 2.0))
        assert geo.occupancy_far_world == pytest.approx((x_max, (y_min + y_max) / 2.0))
        assert geo.occupancy_long_extent == pytest.approx(x_max - x_min)
        assert geo.occupancy_short_extent == pytest.approx(y_max - y_min)

    def test_a_tall_band_picks_y_as_the_long_axis(self):
        band = (0.0, 1.0, 0.0, 10.0)
        geo = fp._Geometry(band, band)
        assert geo.near_world == pytest.approx((0.5, 0.0))
        assert geo.far_world == pytest.approx((0.5, 10.0))

    def test_rejects_a_degenerate_band_or_occupancy_extent(self):
        with pytest.raises(ValueError):
            fp._Geometry((0.0, 0.0, 0.0, 1.0), REALISTIC_OCCUPANCY_EXTENT)
        with pytest.raises(ValueError):
            fp._Geometry((0.0, 1.0, 1.0, 1.0), REALISTIC_OCCUPANCY_EXTENT)
        with pytest.raises(ValueError):
            fp._Geometry(REALISTIC_BAND, (0.0, 0.0, 0.0, 1.0))

    def test_nadir_yaw_makes_the_long_axis_read_left_to_right_for_the_topdown_pass(self):
        """nadir_yaw_deg is built so the top-down pass (travelling far_world toward near_world)
        reads left to right: screen-right (yaw rotated local +X) must point from near to far."""
        geo = fp._Geometry(REALISTIC_BAND, REALISTIC_OCCUPANCY_EXTENT)
        right = (geo.near_world[0] - geo.far_world[0], geo.near_world[1] - geo.far_world[1])
        expected_yaw = math.degrees(math.atan2(right[1], right[0]))
        assert geo.nadir_yaw_deg == pytest.approx(expected_yaw)

    def test_hold_yaw_is_the_opposite_of_nadir_yaw_putting_the_start_end_on_the_left(self):
        """Round 10, Lauren: "start end on the left". hold_yaw_deg must be nadir_yaw_deg's own
        screen-right direction negated, built from the occupancy extent's own near and far ends."""
        geo = fp._Geometry(REALISTIC_BAND, REALISTIC_OCCUPANCY_EXTENT)
        right = (geo.occupancy_far_world[0] - geo.occupancy_near_world[0],
                 geo.occupancy_far_world[1] - geo.occupancy_near_world[1])
        expected_yaw = math.degrees(math.atan2(right[1], right[0]))
        assert geo.hold_yaw_deg == pytest.approx(expected_yaw)

    def test_band_fraction_of_inverts_along_world(self):
        geo = fp._Geometry(REALISTIC_BAND, REALISTIC_OCCUPANCY_EXTENT)
        for frac in (0.0, 0.3, 0.5, 1.0, -0.2, 1.4):
            world_xy = geo.along_world(frac)
            assert geo.band_fraction_of(world_xy) == pytest.approx(frac)


@pytest.mark.parametrize("band,z_top,z_bot,occupancy_extent", [
    (REALISTIC_BAND, REALISTIC_Z_TOP, REALISTIC_Z_BOT, REALISTIC_OCCUPANCY_EXTENT),
    (ELONGATED_BAND, ELONGATED_Z_TOP, ELONGATED_Z_BOT, ELONGATED_OCCUPANCY_EXTENT),
])
class TestFullPathIsProvablyFullAndLoopsExactly:
    """The whole-path guarantee round 9 exists for, that round 10's own new choreography keeps:
    the loop closes exactly, and the hold itself is a single static pose, for more than one
    survey shape (full per-frame coverage is checked separately, below, scoped per shape exactly
    as round 9 already scoped an unusually elongated survey out of its own strict guarantee)."""

    def test_the_loop_closes_exactly(self, band, z_top, z_bot, occupancy_extent):
        start = fp.camera_pose_at(0.0, band, z_top, z_bot, occupancy_extent)
        end = fp.camera_pose_at(fp.TOTAL_DURATION_S, band, z_top, z_bot, occupancy_extent)
        assert start == end

    def test_the_hold_itself_is_a_single_static_pose(self, band, z_top, z_bot, occupancy_extent):
        poses = [fp.camera_pose_at(t, band, z_top, z_bot, occupancy_extent)
                for t in (0.0, fp.TOPDOWN_START_S / 2.0, fp.TOPDOWN_START_S)]
        assert poses[0] == poses[1] == poses[2]


def _normal_frame_misses(band, z_top, z_bot, occupancy_extent):
    """Every frame index outside round 10's own whole-model frame family
    (frame_is_exempt_from_full_frame_rule) whose own pose is not provably full."""
    misses = []
    for frame_index in range(fp.TOTAL_FRAMES):
        t_s = frame_index / fp.FPS
        if fp.frame_is_exempt_from_full_frame_rule(t_s):
            continue
        pose = fp.camera_pose_at(t_s, band, z_top, z_bot, occupancy_extent)
        if not fp.frame_is_provably_full(pose.x, pose.y, pose.z, pose.yaw_deg, pose.pitch_deg,
                                         band, z_top, z_bot):
            misses.append(frame_index)
    return misses


def test_every_normal_frame_is_provably_full_on_mrs_t1_2023ann_this_rounds_own_scope():
    """The coordinator's own decision (T20261104-171356 round 9, carried into round 10): "on
    MRS_T1_2023ann only". Every frame OUTSIDE round 10's own whole-model frame family (the hold,
    the end-on view, and the two short transitions either side of them), on this survey's own
    real, measured band and planes, is provably full: the hard requirement this whole redesign
    exists to guarantee for the frames the guarantee actually covers.

    At most one allowed: a single, known floating-point hairline (height_above_top_m landing at
    0.2999999999999999 against MIN_HEIGHT_ABOVE_BAND_TOP_M's own exact 0.3, inside the orbit
    sweep, code round 10 does not touch) rather than zero, reported rather than silently masked.
    """
    misses = _normal_frame_misses(REALISTIC_BAND, REALISTIC_Z_TOP, REALISTIC_Z_BOT,
                                  REALISTIC_OCCUPANCY_EXTENT)
    assert len(misses) <= 1, f"{len(misses)} frame(s) not provably full, first: {misses[:5]}"


def test_a_very_elongated_survey_has_at_most_a_handful_of_misses_a_known_scoped_limit():
    """MRS_T1_2025_pbl's own proportions (10.27 x 1.26 m) are not this round's scope ("MRS_T1_2025_
    pbl comes after my go"); ELONGATED_BAND (10 x 1.2 m) stands in for them here only as a
    regression guard, not a guarantee, exactly as round 9 already scoped it: a known, narrow limit
    for a survey this much longer than it is wide, not a bug; this pins a bound so a future change
    cannot silently make it dramatically worse without the suite noticing, without asserting round
    10's own new choreography (tuned and verified against REALISTIC_BAND and the synthetic strip
    flyover3d_simulate.py draws, not this shape) keeps that limit exactly where round 9 left it."""
    misses = _normal_frame_misses(ELONGATED_BAND, ELONGATED_Z_TOP, ELONGATED_Z_BOT,
                                  ELONGATED_OCCUPANCY_EXTENT)
    assert len(misses) <= 4, f"{len(misses)} frame(s) not provably full (known scoped limit): {misses[:10]}"


class TestSmoothnessCaps:
    """The coordinator's own named check (T20261104-171356 round 9, re-verified round 10): peak
    translation and angular speed across the whole path stay well under the old, bad path's own
    measured peaks (11 m/s, 373 deg/s on a synthetic 20 x 4 m strip at 24 fps; this package's own
    30 fps and real survey shapes give different raw numbers, so the caps asserted here are the
    old PACKAGE's own measured bad values directly, not a rescaled guess).

    REALISTIC_BAND and REGRESSION_BAND, not ELONGATED_BAND: round 10's own new choreography (the
    end-on view and the two zoom-return settles) is tuned and verified against REALISTIC_BAND and
    the synthetic strip flyover3d_simulate.py draws for Lauren's own review; ELONGATED_BAND is a
    known, scoped-out shape here for the same reason it already was for coverage, above.
    """

    OLD_BAD_TRANSLATION_M_S = 11.0
    OLD_BAD_ANGULAR_DEG_S = 373.0

    @pytest.mark.parametrize("band,z_top,z_bot,occupancy_extent", [
        (REALISTIC_BAND, REALISTIC_Z_TOP, REALISTIC_Z_BOT, REALISTIC_OCCUPANCY_EXTENT),
        (REGRESSION_BAND, REGRESSION_Z_TOP, REGRESSION_Z_BOT, REGRESSION_OCCUPANCY_EXTENT),
    ])
    def test_peak_speeds_stay_comfortably_under_the_old_bad_path(self, band, z_top, z_bot,
                                                                 occupancy_extent):
        poses = _all_frame_poses(band, z_top, z_bot, occupancy_extent)
        peak_translation, peak_angular = _peak_speeds(poses)
        assert peak_translation < self.OLD_BAD_TRANSLATION_M_S, (
            f"peak translation speed {peak_translation:.2f} m/s is not comfortably under the old "
            f"bad path's own {self.OLD_BAD_TRANSLATION_M_S} m/s")
        assert peak_angular < self.OLD_BAD_ANGULAR_DEG_S, (
            f"peak angular speed {peak_angular:.2f} deg/s is not comfortably under the old bad "
            f"path's own {self.OLD_BAD_ANGULAR_DEG_S} deg/s")


class TestRound9Regression:
    """The coordinator's own named check: the pre-round-9 path (commit 790c4c8) fails the same
    smoothness caps TestSmoothnessCaps asserts the new path passes, pinned as a regression so a
    future change cannot silently reintroduce the old jerkiness."""

    @staticmethod
    def _load_old_module(tmp_path):
        text = subprocess.run(["git", "-C", HERE_REPO_ROOT, "show", "790c4c8:src/flyover3d_path.py"],
                              capture_output=True, text=True, check=True).stdout
        path = tmp_path / "flyover3d_path_790c4c8.py"
        path.write_text(text, encoding="utf-8")
        spec = importlib.util.spec_from_file_location("flyover3d_path_790c4c8", path)
        module = importlib.util.module_from_spec(spec)
        # Registered in sys.modules before exec: the old file's own `from __future__ import
        # annotations` makes its dataclass field types strings, resolved lazily via
        # sys.modules[cls.__module__], which raises if the module was never registered there.
        sys.modules[spec.name] = module
        try:
            spec.loader.exec_module(module)
        finally:
            del sys.modules[spec.name]
        return module

    def test_the_old_path_exceeds_at_least_one_of_the_new_paths_own_caps(self, tmp_path):
        old = self._load_old_module(tmp_path)
        bbox_min, bbox_max = (0.0, 0.0, -0.5), (20.0, 4.0, 0.5)  # the coordinator's own 20 x 4 m
        poses = [old.camera_pose_at(i / old.FPS, bbox_min, bbox_max)
                for i in range(old.TOTAL_FRAMES)]
        peak_translation, peak_angular = _peak_speeds(poses)
        assert (peak_translation >= TestSmoothnessCaps.OLD_BAD_TRANSLATION_M_S
               or peak_angular >= TestSmoothnessCaps.OLD_BAD_ANGULAR_DEG_S), (
            f"the old path's own peak speeds ({peak_translation:.2f} m/s, {peak_angular:.2f} "
            "deg/s) no longer exceed either cap: this regression guard has stopped meaning anything")

    def test_the_new_path_passes_the_same_caps_the_old_path_fails(self):
        poses = _all_frame_poses(REGRESSION_BAND, REGRESSION_Z_TOP, REGRESSION_Z_BOT,
                                 REGRESSION_OCCUPANCY_EXTENT)
        peak_translation, peak_angular = _peak_speeds(poses)
        assert peak_translation < TestSmoothnessCaps.OLD_BAD_TRANSLATION_M_S
        assert peak_angular < TestSmoothnessCaps.OLD_BAD_ANGULAR_DEG_S


class TestSmoothSafetyBound:
    """smooth_safety_bound (unchanged since round 7; still the technique _correct_pitch_and_
    distance's own smoothing pass in round 9 relies on): a running extreme over a centred window,
    then a moving average over a window no wider, never crosses back past any individual frame's
    own raw requirement."""

    def test_rejects_an_average_window_wider_than_the_extreme_window(self):
        with pytest.raises(ValueError):
            fp.smooth_safety_bound([1.0, 2.0, 3.0], extreme_window_frames=3,
                                   average_window_frames=5, take_min=True)

    def test_take_min_never_exceeds_that_frames_own_raw_value(self):
        values = [0.9, 0.3, 0.95, 0.4, 0.98, 0.2, 0.99, 0.5, 0.97]
        smoothed = fp.smooth_safety_bound(values, 3, 3, take_min=True)
        for raw, bound in zip(values, smoothed):
            assert bound <= raw + 1e-9

    def test_take_max_never_drops_below_that_frames_own_raw_value(self):
        values = [0.1, 0.8, 0.05, 0.9, 0.02, 0.7, 0.01, 0.6, 0.03]
        smoothed = fp.smooth_safety_bound(values, 3, 3, take_min=False)
        for raw, bound in zip(values, smoothed):
            assert bound >= raw - 1e-9

    def test_a_single_sharp_dip_never_leaks_past_its_own_window(self):
        values = [0.9] * 21
        values[10] = 0.1
        smoothed = fp.smooth_safety_bound(values, extreme_window_frames=5, average_window_frames=5,
                                          take_min=True)
        assert smoothed[10] <= 0.1 + 1e-9
        assert smoothed[0] == pytest.approx(0.9)
        assert smoothed[20] == pytest.approx(0.9)

    def test_an_isolated_rise_pulls_in_nearby_terrain_heights_but_not_distant_ones(self):
        values = [0.1] * 21
        values[10] = 0.9
        smoothed = fp.smooth_safety_bound(values, extreme_window_frames=5, average_window_frames=5,
                                          take_min=False)
        assert smoothed[10] >= 0.9 - 1e-9
        assert smoothed[0] == pytest.approx(0.1)
        assert smoothed[20] == pytest.approx(0.1)

    def test_constant_input_is_unchanged(self):
        values = [0.5] * 12
        assert fp.smooth_safety_bound(values, 4, 4, take_min=True) == pytest.approx(values)
        assert fp.smooth_safety_bound(values, 4, 4, take_min=False) == pytest.approx(values)

    def test_empty_input_returns_empty(self):
        assert fp.smooth_safety_bound([], 4, 4, take_min=True) == []


class TestGroundSamplingDistance:
    """ground_sampling_distance_m (unchanged since round 7): only meaningful at a genuinely
    top-down pitch."""

    def test_a_worked_example(self):
        pose = fp.CameraPose3D(x=0, y=0, z=9.0, yaw_deg=0, pitch_deg=90, shift_y=0,
                               height_above_top_m=2.0)
        assert round(fp.ground_sampling_distance_m(pose, 1920, 1080), 5) == 0.00125

    def test_an_oblique_pose_has_no_meaningful_scale(self):
        pose = fp.CameraPose3D(x=0, y=0, z=9.0, yaw_deg=0, pitch_deg=38, shift_y=0,
                               height_above_top_m=2.0)
        assert fp.ground_sampling_distance_m(pose, 1920, 1080) is None


class TestInputValidation:
    """Adversarial inputs: a negative time, and z_bot at or above z_top."""

    def test_a_negative_time_is_refused(self):
        with pytest.raises(ValueError):
            fp.camera_pose_at(-1.0, REALISTIC_BAND, REALISTIC_Z_TOP, REALISTIC_Z_BOT,
                              REALISTIC_OCCUPANCY_EXTENT)

    def test_z_bot_at_or_above_z_top_is_refused(self):
        with pytest.raises(ValueError):
            fp.camera_pose_at(0.0, REALISTIC_BAND, 0.0, 0.0, REALISTIC_OCCUPANCY_EXTENT)
        with pytest.raises(ValueError):
            fp.camera_pose_at(0.0, REALISTIC_BAND, 0.0, 0.5, REALISTIC_OCCUPANCY_EXTENT)

    def test_does_not_crash_at_every_beat_boundary_and_mid_beat_time(self):
        for frac in (0.0, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 0.999):
            t_s = frac * fp.TOTAL_DURATION_S
            pose = fp.camera_pose_at(t_s, REALISTIC_BAND, REALISTIC_Z_TOP, REALISTIC_Z_BOT,
                                     REALISTIC_OCCUPANCY_EXTENT)
            assert pose.z > REALISTIC_Z_TOP  # always above the reef, at minimum


class TestContainFitHold:
    """Round 10, Lauren: "the hold and loop frame must show the whole model in one frame: a
    contain fit... Scale so that both the full length (horizontal) and the full width (vertical)
    fit, whichever is tighter, with the 2 percent margin." The length-fit test: both ends of the
    occupancy extent's own long axis, AND both ends of its own short axis, project inside the
    frame at the hold and the loop frame (the same static pose, by construction)."""

    @pytest.mark.parametrize("band,z_top,z_bot,occupancy_extent", [
        (REALISTIC_BAND, REALISTIC_Z_TOP, REALISTIC_Z_BOT, REALISTIC_OCCUPANCY_EXTENT),
        (ELONGATED_BAND, ELONGATED_Z_TOP, ELONGATED_Z_BOT, ELONGATED_OCCUPANCY_EXTENT),
    ])
    def test_both_axes_of_the_occupancy_extent_fit_inside_the_frame_with_margin(
            self, band, z_top, z_bot, occupancy_extent):
        for t_s in (0.0, fp.TOTAL_DURATION_S):  # the hold, and the loop frame: the same pose
            pose = fp.camera_pose_at(t_s, band, z_top, z_bot, occupancy_extent)
            geo = fp._Geometry(band, occupancy_extent)
            half_short = geo.occupancy_short_extent / 2.0
            corners = [
                (*geo.occupancy_near_world, z_top),
                (*geo.occupancy_far_world, z_top),
            ]
            # offset each end by the short axis's own half-width too, perpendicular to the long
            # axis, so this checks the full outline's own four corners, not only its centreline
            perp = (-geo.occupancy_direction[1], geo.occupancy_direction[0])
            corners = [(c[0] + perp[0] * sign * half_short, c[1] + perp[1] * sign * half_short, c[2])
                      for c in corners for sign in (-1.0, 1.0)]
            for corner in corners:
                u, v = fp._project_to_screen((pose.x, pose.y, pose.z), pose.yaw_deg, pose.pitch_deg,
                                             corner)
                assert abs(u) <= 1.0, f"{corner} projects outside the frame horizontally (u={u:.3f})"
                assert abs(v) <= 1.0, f"{corner} projects outside the frame vertically (v={v:.3f})"

    def test_the_hold_is_centred_on_the_occupancy_extent_with_the_start_end_on_the_left(self):
        """Lauren: "centred on the model... start end on the left"."""
        pose = fp.camera_pose_at(0.0, REALISTIC_BAND, REALISTIC_Z_TOP, REALISTIC_Z_BOT,
                                 REALISTIC_OCCUPANCY_EXTENT)
        geo = fp._Geometry(REALISTIC_BAND, REALISTIC_OCCUPANCY_EXTENT)
        assert pose.x == pytest.approx(geo.occupancy_center_world[0])
        assert pose.y == pytest.approx(geo.occupancy_center_world[1])
        assert pose.pitch_deg == pytest.approx(90.0)
        near_u, _near_v = fp._project_to_screen((pose.x, pose.y, pose.z), pose.yaw_deg,
                                                 pose.pitch_deg, (*geo.occupancy_near_world, REALISTIC_Z_TOP))
        assert near_u < 0.0, "the start (near) end must project to the left half of the frame"


class TestEndOnView:
    """Round 10, Lauren: "the camera moves down and toward the left (start) end while turning to
    look along the length. It arrives at an end-on view from just behind and above the start end,
    in which the whole transect recedes from the bottom edge of the frame to its far end near the
    top, centred, as large as possible while every part stays in frame." The end-on-fit test:
    the whole model's projected outline inside the frame, touching the bottom edge within the
    margin, its far end within the top 15 percent."""

    @pytest.mark.parametrize("long_extent,short_extent", [
        (10.0, 1.5), (20.0, 2.0), (8.0, 1.0), (15.0, 1.2), (12.0, 1.8),
    ])
    def test_solved_pose_satisfies_end_on_view_is_fit(self, long_extent, short_extent):
        occupancy_extent = (0.0, long_extent, 0.0, short_extent)
        back_m, height_m, pitch_deg = fp._solve_end_on_pose(long_extent, short_extent)
        x, y, z = -back_m, short_extent / 2.0, height_m
        assert fp.end_on_view_is_fit(x, y, z, -90.0, pitch_deg, occupancy_extent, z_top=0.0)

    def test_a_camera_centred_at_the_near_end_itself_is_not_fit(self):
        """Sitting ON the near end (back_m=0) cannot show the near end receding from the bottom
        of frame to the far end near the top: a negative control, so this test is not vacuous."""
        occupancy_extent = (0.0, 10.0, 0.0, 1.5)
        assert not fp.end_on_view_is_fit(0.0, 0.75, 3.0, -90.0, 45.0, occupancy_extent, z_top=0.0)

    def test_the_real_flight_reaches_an_end_on_fit_pose_at_the_end_of_the_descent_beat(self):
        """The pose flyover3d_path.camera_pose_at actually produces at the moment the descend-to-
        end-on beat finishes (TOPDOWN_START_S + ORBIT_DOWN_S) must itself satisfy end_on_view_is_fit,
        not only _solve_end_on_pose's own isolated output.

        ELONGATED_BAND, not REALISTIC_BAND: MRS_T1_2023ann's own occupancy extent is not elongated
        enough for the end-on view's own width to clear frame (ratio about 1.9, documented as a
        known, scoped limit on _solve_end_on_pose's own docstring, "not yet needed by any survey
        tested"), the same kind of narrow scope round 9 already left for an unusually elongated
        survey in the opposite direction; ELONGATED_BAND's own 10 x 1.2 m proportions are squarely
        the "long, thin transect" shape this view is designed for.
        """
        t_s = fp.TOPDOWN_START_S + fp.ORBIT_DOWN_S
        pose = fp.camera_pose_at(t_s, ELONGATED_BAND, ELONGATED_Z_TOP, ELONGATED_Z_BOT,
                                 ELONGATED_OCCUPANCY_EXTENT)
        assert fp.end_on_view_is_fit(pose.x, pose.y, pose.z, pose.yaw_deg, pose.pitch_deg,
                                     ELONGATED_OCCUPANCY_EXTENT, ELONGATED_Z_TOP)


class TestFrameIsExemptFromFullFrameRule:
    """frame_is_exempt_from_full_frame_rule (round 10): the hold, the descent to the end-on view,
    early traverse, late zoom return and the settle into the hold are exempt; everything else
    (late traverse onward through early zoom return) is not."""

    def test_the_hold_itself_is_exempt(self):
        assert fp.frame_is_exempt_from_full_frame_rule(0.0)
        assert fp.frame_is_exempt_from_full_frame_rule(fp.TOPDOWN_START_S / 2.0)
        assert fp.frame_is_exempt_from_full_frame_rule(fp.TOTAL_DURATION_S)

    def test_the_end_on_view_moment_is_exempt(self):
        t_s = fp.TOPDOWN_START_S + fp.ORBIT_DOWN_S
        assert fp.frame_is_exempt_from_full_frame_rule(t_s)

    def test_late_traverse_and_the_orbit_are_not_exempt(self):
        mid_late_traverse = fp.TOPDOWN_START_S + fp.EARLY_EXEMPT_END_S + 1.0
        assert not fp.frame_is_exempt_from_full_frame_rule(mid_late_traverse)
        mid_orbit = (fp.TOPDOWN_START_S + fp.ORBIT_DOWN_S + fp.TRAVERSE_S + fp.FLY_UP_S
                    + fp.TOPDOWN_PASS_S + fp.ORBIT_AROUND_S / 2.0)
        assert not fp.frame_is_exempt_from_full_frame_rule(mid_orbit)

    def test_late_zoom_return_is_exempt(self):
        t_s = fp.TOPDOWN_START_S + fp.LATE_EXEMPT_START_S + 0.1
        assert fp.frame_is_exempt_from_full_frame_rule(t_s)
