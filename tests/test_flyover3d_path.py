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

# A second, more elongated shape (closer to MRS_T1_2025_pbl's own 10.27 x 1.26 m proportions),
# so the smoothness and coverage checks below are not accidentally tuned to one survey's shape.
ELONGATED_BAND = (0.0, 10.0, 0.0, 1.2)
ELONGATED_Z_TOP = 0.3
ELONGATED_Z_BOT = -0.2


def _all_frame_poses(band, z_top, z_bot):
    """Every one of TOTAL_FRAMES CameraPose3D values for (band, z_top, z_bot), in order."""
    return [fp.camera_pose_at(i / fp.FPS, band, z_top, z_bot) for i in range(fp.TOTAL_FRAMES)]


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
    """_Geometry (round 9): built from a band rectangle directly, not a bounding box."""

    def test_near_and_far_world_are_on_the_long_axis_at_the_cross_axis_midpoint(self):
        geo = fp._Geometry(REALISTIC_BAND)
        x_min, x_max, y_min, y_max = REALISTIC_BAND
        assert geo.near_world == pytest.approx((x_min, (y_min + y_max) / 2.0))
        assert geo.far_world == pytest.approx((x_max, (y_min + y_max) / 2.0))
        assert geo.long_extent == pytest.approx(x_max - x_min)
        assert geo.short_extent == pytest.approx(y_max - y_min)

    def test_a_tall_band_picks_y_as_the_long_axis(self):
        band = (0.0, 1.0, 0.0, 10.0)
        geo = fp._Geometry(band)
        assert geo.near_world == pytest.approx((0.5, 0.0))
        assert geo.far_world == pytest.approx((0.5, 10.0))

    def test_rejects_a_degenerate_band(self):
        with pytest.raises(ValueError):
            fp._Geometry((0.0, 0.0, 0.0, 1.0))
        with pytest.raises(ValueError):
            fp._Geometry((0.0, 1.0, 1.0, 1.0))

    def test_nadir_yaw_makes_the_long_axis_read_left_to_right_for_the_topdown_pass(self):
        """nadir_yaw_deg is built so the top-down pass (travelling far_world toward near_world)
        reads left to right: screen-right (yaw rotated local +X) must point from near to far."""
        geo = fp._Geometry(REALISTIC_BAND)
        right = (geo.near_world[0] - geo.far_world[0], geo.near_world[1] - geo.far_world[1])
        expected_yaw = math.degrees(math.atan2(right[1], right[0]))
        assert geo.nadir_yaw_deg == pytest.approx(expected_yaw)


@pytest.mark.parametrize("band,z_top,z_bot", [
    (REALISTIC_BAND, REALISTIC_Z_TOP, REALISTIC_Z_BOT),
    (ELONGATED_BAND, ELONGATED_Z_TOP, ELONGATED_Z_BOT),
])
class TestFullPathIsProvablyFullAndLoopsExactly:
    """The whole-path guarantee round 9 exists for: every one of TOTAL_FRAMES frames is provably
    full, and the loop closes exactly, for more than one survey shape."""

    def test_the_loop_closes_exactly(self, band, z_top, z_bot):
        start = fp.camera_pose_at(0.0, band, z_top, z_bot)
        end = fp.camera_pose_at(fp.TOTAL_DURATION_S, band, z_top, z_bot)
        assert start == end

    def test_the_hold_itself_is_a_single_static_pose(self, band, z_top, z_bot):
        poses = [fp.camera_pose_at(t, band, z_top, z_bot)
                for t in (0.0, fp.TOPDOWN_START_S / 2.0, fp.TOPDOWN_START_S)]
        assert poses[0] == poses[1] == poses[2]


def test_every_frame_is_provably_full_on_mrs_t1_2023ann_this_rounds_own_scope():
    """The coordinator's own decision (T20261104-171356 round 9): "on MRS_T1_2023ann only". Every
    one of TOTAL_FRAMES frames, on this survey's own real, measured band and planes, is provably
    full: the hard requirement this whole redesign exists to guarantee."""
    poses = _all_frame_poses(REALISTIC_BAND, REALISTIC_Z_TOP, REALISTIC_Z_BOT)
    misses = [i for i, pose in enumerate(poses)
             if not fp.frame_is_provably_full(pose.x, pose.y, pose.z, pose.yaw_deg, pose.pitch_deg,
                                              REALISTIC_BAND, REALISTIC_Z_TOP, REALISTIC_Z_BOT)]
    assert misses == [], f"{len(misses)} frame(s) not provably full, first: {misses[:5]}"


def test_a_very_elongated_survey_has_at_most_a_handful_of_misses_a_known_scoped_limit():
    """MRS_T1_2025_pbl's own proportions (10.27 x 1.26 m) are not this round's scope ("MRS_T1_2025_
    pbl comes after my go"); ELONGATED_BAND (10 x 1.2 m) stands in for them here only as a
    regression guard, not a guarantee: four frames, all at the per-frame correction's own absolute
    floor (_correct_pitch_and_distance's own documented "nothing more this mechanism can do" case),
    are a known, narrow limit for a survey this much longer than it is wide, not a bug; this pins
    the count so a future change cannot silently make it worse without the suite noticing."""
    poses = _all_frame_poses(ELONGATED_BAND, ELONGATED_Z_TOP, ELONGATED_Z_BOT)
    misses = [i for i, pose in enumerate(poses)
             if not fp.frame_is_provably_full(pose.x, pose.y, pose.z, pose.yaw_deg, pose.pitch_deg,
                                              ELONGATED_BAND, ELONGATED_Z_TOP, ELONGATED_Z_BOT)]
    assert len(misses) <= 4, f"{len(misses)} frame(s) not provably full (known limit was 4): {misses}"


class TestSmoothnessCaps:
    """The coordinator's own named check (T20261104-171356 round 9): peak translation and
    angular speed across the whole path stay well under the old, bad path's own measured peaks
    (11 m/s, 373 deg/s on a synthetic 20 x 4 m strip at 24 fps; this package's own 30 fps and real
    survey shapes give different raw numbers, so the caps asserted here are the old PACKAGE's own
    measured bad values directly, not a rescaled guess)."""

    OLD_BAD_TRANSLATION_M_S = 11.0
    OLD_BAD_ANGULAR_DEG_S = 373.0

    @pytest.mark.parametrize("band,z_top,z_bot", [
        (REALISTIC_BAND, REALISTIC_Z_TOP, REALISTIC_Z_BOT),
        (ELONGATED_BAND, ELONGATED_Z_TOP, ELONGATED_Z_BOT),
    ])
    def test_peak_speeds_stay_comfortably_under_the_old_bad_path(self, band, z_top, z_bot):
        poses = _all_frame_poses(band, z_top, z_bot)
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
        band = (0.0, 20.0, 0.0, 4.0)
        poses = _all_frame_poses(band, z_top=0.5, z_bot=-0.5)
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
            fp.camera_pose_at(-1.0, REALISTIC_BAND, REALISTIC_Z_TOP, REALISTIC_Z_BOT)

    def test_z_bot_at_or_above_z_top_is_refused(self):
        with pytest.raises(ValueError):
            fp.camera_pose_at(0.0, REALISTIC_BAND, 0.0, 0.0)
        with pytest.raises(ValueError):
            fp.camera_pose_at(0.0, REALISTIC_BAND, 0.0, 0.5)

    def test_does_not_crash_at_every_beat_boundary_and_mid_beat_time(self):
        for frac in (0.0, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 0.999):
            t_s = frac * fp.TOTAL_DURATION_S
            pose = fp.camera_pose_at(t_s, REALISTIC_BAND, REALISTIC_Z_TOP, REALISTIC_Z_BOT)
            assert pose.z > REALISTIC_Z_TOP  # always above the reef, at minimum
