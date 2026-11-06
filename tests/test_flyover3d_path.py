"""
Module: tests/test_flyover3d_path.py
Purpose: Unit tests for src/flyover3d_path.py's pure camera-path geometry:
    the seven-beat orbital path Lauren ruled (T20261104-171356, 20:25 AST)
    and the properties that rule and this package's own brief name
    explicitly (always above the model, the loop closes, the reef stays
    in view during the traverse, every beat boundary is continuous). No
    bpy import anywhere in this file: flyover3d_path.py is plain
    arithmetic, so these tests run under the default interpreter, no
    Blender or conda environment needed.
"""
from __future__ import annotations

import math

import pytest

import flyover3d_path as fp

# A handful of real-shaped bounding boxes: compact (close to square, like MRS_T1_2023ann),
# long-and-thin along X, long-and-thin along Y (the transpose), and a degenerate single point.
COMPACT_BBOX = ((0.0658, 0.1138, -0.6135), (5.7770, 2.9918, 0.4314))
LONG_X_BBOX = ((0.0, 0.0, -0.5), (10.0, 1.0, 0.5))
LONG_Y_BBOX = ((0.0, 0.0, -0.5), (1.0, 10.0, 0.5))
TINY_BBOX = ((0.0, 0.0, 0.0), (0.2, 0.15, 0.05))
POINT_BBOX = ((3.0, 4.0, 1.0), (3.0, 4.0, 1.0))

ALL_REAL_BBOXES = (COMPACT_BBOX, LONG_X_BBOX, LONG_Y_BBOX, TINY_BBOX)
# Every real TCRMP transect is metres long; TINY_BBOX (centimetres) is excluded from
# framing-quality checks below, where the absolute MIN_HEIGHT_ABOVE_TOP_M floor stops being
# proportionate to the subject itself. TINY_BBOX stays in ALL_REAL_BBOXES for the does-not-crash
# and stays-above checks, which hold at any scale.
REALISTIC_BBOXES = (COMPACT_BBOX, LONG_X_BBOX, LONG_Y_BBOX)

BEAT_BOUNDARIES = [fp._T1, fp._T2, fp._T3, fp._T4, fp._T5, fp._T6]


class TestEaseInOut:
    """Smoothstep easing: the primitive every beat transition builds on."""

    def test_endpoints(self):
        assert fp.ease_in_out(0.0) == 0.0
        assert fp.ease_in_out(1.0) == 1.0

    def test_midpoint(self):
        assert fp.ease_in_out(0.5) == pytest.approx(0.5)

    def test_clamps_outside_unit_range(self):
        assert fp.ease_in_out(-5.0) == 0.0
        assert fp.ease_in_out(5.0) == 1.0

    def test_monotonic(self):
        xs = [i / 200.0 for i in range(201)]
        ys = [fp.ease_in_out(x) for x in xs]
        assert all(b >= a for a, b in zip(ys, ys[1:]))


class TestYawFacing:
    """_yaw_facing: the one formula every beat's heading comes from."""

    def test_facing_world_plus_y_is_yaw_zero(self):
        assert fp._yaw_facing(0.0, 1.0) == pytest.approx(0.0)

    def test_facing_world_plus_x_is_yaw_minus_90(self):
        assert fp._yaw_facing(1.0, 0.0) == pytest.approx(-90.0)

    def test_facing_world_minus_x_is_yaw_90(self):
        assert fp._yaw_facing(-1.0, 0.0) == pytest.approx(90.0)

    def test_facing_world_minus_y_is_yaw_180_or_minus_180(self):
        assert abs(fp._yaw_facing(0.0, -1.0)) == pytest.approx(180.0)

    def test_zero_direction_is_a_safe_fallback_not_an_error(self):
        assert fp._yaw_facing(0.0, 0.0) == 0.0

    def test_the_resulting_horizontal_forward_actually_points_the_requested_way(self):
        """The real contract: a camera with this yaw and some pitch, built the way
        blender_flyover_render._apply_pose builds it (pitch about local X, no yaw yet, leaves the
        horizontal forward on +Y; yaw then rotates that about world Z), must have its horizontal
        forward component point along (dx, dy), not just produce *a* number."""
        for dx, dy in [(1, 0), (0, 1), (-1, 0), (0, -1), (1, 1), (-1, 2), (3, -4)]:
            yaw = fp._yaw_facing(dx, dy)
            rad = math.radians(yaw)
            forward = (-math.sin(rad), math.cos(rad))  # Rz(yaw) @ (0, 1)
            target_len = math.hypot(dx, dy)
            cos_angle = (forward[0] * dx + forward[1] * dy) / target_len
            assert cos_angle == pytest.approx(1.0, abs=1e-9), f"yaw {yaw} does not face ({dx}, {dy})"


class TestGeometry:
    """_Geometry's own bookkeeping: which axis is long, and the travel-direction rule the module
    docstring names (always the model's lower long-axis world coordinate toward the higher one)."""

    def test_near_world_is_the_lower_coordinate_on_the_long_axis(self):
        geo = fp._Geometry(*LONG_X_BBOX)
        assert geo.near_world[0] == pytest.approx(LONG_X_BBOX[0][0])
        assert geo.far_world[0] == pytest.approx(LONG_X_BBOX[1][0])

    def test_near_world_on_the_y_long_axis(self):
        geo = fp._Geometry(*LONG_Y_BBOX)
        assert geo.near_world[1] == pytest.approx(LONG_Y_BBOX[0][1])
        assert geo.far_world[1] == pytest.approx(LONG_Y_BBOX[1][1])

    def test_direction_is_a_unit_vector_from_near_to_far(self):
        geo = fp._Geometry(*LONG_X_BBOX)
        assert geo.direction == pytest.approx((1.0, 0.0))
        assert math.hypot(*geo.direction) == pytest.approx(1.0)

    def test_center_world_is_the_midpoint_of_near_and_far(self):
        geo = fp._Geometry(*COMPACT_BBOX)
        assert geo.center_world == pytest.approx(((geo.near_world[0] + geo.far_world[0]) / 2.0,
                                                   (geo.near_world[1] + geo.far_world[1]) / 2.0))

    def test_orbit_point_at_zero_radius_is_the_centre(self):
        geo = fp._Geometry(*COMPACT_BBOX)
        assert geo.orbit_point(37.0, 0.0) == pytest.approx(geo.center_world)

    def test_orbit_point_at_angle_zero_is_due_plus_x(self):
        geo = fp._Geometry(*COMPACT_BBOX)
        point = geo.orbit_point(0.0, 2.0)
        assert point == pytest.approx((geo.center_world[0] + 2.0, geo.center_world[1]))

    def test_angle_to_near_deg_points_at_near_world(self):
        geo = fp._Geometry(*COMPACT_BBOX)
        recomputed = geo.orbit_point(geo.angle_to_near_deg, math.hypot(geo.near_world[0] - geo.center_world[0],
                                                                       geo.near_world[1] - geo.center_world[1]))
        assert recomputed == pytest.approx(geo.near_world)

    def test_a_single_point_bbox_never_raises_or_divides_by_zero(self):
        geo = fp._Geometry(*POINT_BBOX)
        assert math.isfinite(geo.long_extent) and geo.long_extent > 0
        assert math.isfinite(geo.direction[0]) and math.isfinite(geo.direction[1])


class TestLoopCloses:
    """Lauren's ruling: "zoom out and return to the exact start pose... so it can loop seamless"."""

    @pytest.mark.parametrize("bbox", ALL_REAL_BBOXES)
    def test_pose_at_zero_equals_pose_at_total_duration(self, bbox):
        bbox_min, bbox_max = bbox
        start = fp.camera_pose_at(0.0, bbox_min, bbox_max)
        end = fp.camera_pose_at(fp.TOTAL_DURATION_S, bbox_min, bbox_max)
        assert start == end

    @pytest.mark.parametrize("bbox", ALL_REAL_BBOXES)
    def test_start_pose_is_top_down_on_the_whole_model(self, bbox):
        """Beat 1: "start top-down with the whole model filling the frame"."""
        bbox_min, bbox_max = bbox
        geo = fp._Geometry(bbox_min, bbox_max)
        pose = fp.camera_pose_at(0.0, bbox_min, bbox_max)
        assert pose.pitch_deg == pytest.approx(fp.TOPDOWN_PITCH_DEG)
        assert (pose.x, pose.y) == pytest.approx(geo.center_world)
        assert pose.height_above_top_m == pytest.approx(geo.height_above_top(fp.OVERVIEW_HEIGHT_FRACTION))


class TestAlwaysAboveTheReef:
    """The ruling: "always above the reef"; the underside is never in reach."""

    @pytest.mark.parametrize("bbox", ALL_REAL_BBOXES)
    def test_height_above_top_never_drops_below_the_floor(self, bbox):
        bbox_min, bbox_max = bbox
        top_z = bbox_max[2]
        margins = [fp.camera_pose_at(t, bbox_min, bbox_max).z - top_z for t in fp.frame_times()]
        assert min(margins) >= fp.MIN_HEIGHT_ABOVE_TOP_M - 1e-9

    @pytest.mark.parametrize("bbox", ALL_REAL_BBOXES)
    def test_dense_time_sweep_never_dips_under(self, bbox):
        bbox_min, bbox_max = bbox
        top_z = bbox_max[2]
        for i in range(4001):
            t = fp.TOTAL_DURATION_S * i / 4000
            assert fp.camera_pose_at(t, bbox_min, bbox_max).z >= top_z + fp.MIN_HEIGHT_ABOVE_TOP_M - 1e-9


class TestPitchBounds:
    """The camera only ever looks down: never more level than reef eye level, never past straight down."""

    @pytest.mark.parametrize("bbox", ALL_REAL_BBOXES)
    def test_pitch_within_named_bounds(self, bbox):
        bbox_min, bbox_max = bbox
        for t in fp.frame_times():
            pitch = fp.camera_pose_at(t, bbox_min, bbox_max).pitch_deg
            assert fp.MIN_PITCH_DEG - 1e-9 <= pitch <= fp.TOPDOWN_PITCH_DEG + 1e-9

    @pytest.mark.parametrize("bbox", ALL_REAL_BBOXES)
    def test_pitch_is_always_a_finite_number(self, bbox):
        bbox_min, bbox_max = bbox
        for t in fp.frame_times():
            pose = fp.camera_pose_at(t, bbox_min, bbox_max)
            assert math.isfinite(pose.pitch_deg) and math.isfinite(pose.yaw_deg)


class TestBeatBoundariesAreContinuous:
    """No hard cut anywhere: position, pitch and yaw all agree just before and just after every
    beat boundary (a real, found defect: an early version of beat 2's yaw jumped 167 degrees
    across the boundary with beat 1, T20261104-171356 round 3)."""

    @pytest.mark.parametrize("bbox", ALL_REAL_BBOXES)
    def test_no_position_pitch_or_yaw_jump_at_any_beat_boundary(self, bbox):
        bbox_min, bbox_max = bbox
        eps = 1e-3
        for boundary in BEAT_BOUNDARIES:
            before = fp.camera_pose_at(max(0.0, boundary - eps), bbox_min, bbox_max)
            after = fp.camera_pose_at(boundary + eps, bbox_min, bbox_max)
            pos_jump = math.dist((before.x, before.y, before.z), (after.x, after.y, after.z))
            yaw_jump = abs(before.yaw_deg - after.yaw_deg)
            yaw_jump = min(yaw_jump, 360.0 - yaw_jump)
            assert pos_jump < 0.05, f"boundary {boundary}: position jumped {pos_jump:.4f}m"
            assert yaw_jump < 5.0, f"boundary {boundary}: yaw jumped {yaw_jump:.2f} degrees"
            assert abs(before.pitch_deg - after.pitch_deg) < 2.0

    @pytest.mark.parametrize("bbox", ALL_REAL_BBOXES)
    def test_dense_sweep_has_no_hidden_yaw_discontinuity(self, bbox):
        """The same check as above, but at 4000 points across the whole timeline, not only the
        six named boundaries: the defect this guards against (a look-at vector evaluated exactly
        at its own target, where the direction is undefined) can in principle appear anywhere
        position passes near centre_world, not only at a beat's own labelled start or end."""
        bbox_min, bbox_max = bbox
        prev_yaw = None
        for i in range(4001):
            t = fp.TOTAL_DURATION_S * i / 4000
            pose = fp.camera_pose_at(t, bbox_min, bbox_max)
            if prev_yaw is not None:
                delta = abs(pose.yaw_deg - prev_yaw)
                delta = min(delta, 360.0 - delta)
                assert delta < 10.0, f"t={t}: yaw jumped {delta:.2f} degrees from the previous sample"
            prev_yaw = pose.yaw_deg


class TestTraverseNeverOvershootsTheReef:
    """Regression (T20261104-171356 round 3): the traverse beat's own oblique gaze must never
    point past the transect's own end into open water. Recomputes the same forward-reach geometry
    the fix is built on and checks it during beat 3, the sustained reef-eye-level pass this
    guarantee matters most for."""

    @pytest.mark.parametrize("bbox", REALISTIC_BBOXES)
    def test_the_forward_gaze_point_stays_within_the_transect_during_the_traverse(self, bbox):
        bbox_min, bbox_max = bbox
        geo = fp._Geometry(bbox_min, bbox_max)
        traverse_start, traverse_end = fp._traverse_ends(geo)
        span = math.hypot(traverse_end[0] - traverse_start[0], traverse_end[1] - traverse_start[1])
        near_dist = math.hypot(geo.near_world[0] - traverse_start[0], geo.near_world[1] - traverse_start[1])
        far_dist = math.hypot(geo.far_world[0] - traverse_end[0], geo.far_world[1] - traverse_end[1])
        for t in fp.frame_times():
            if not (fp._T2 <= t <= fp._T3):
                continue
            pose = fp.camera_pose_at(t, bbox_min, bbox_max)
            assert pose.pitch_deg == pytest.approx(fp.REEF_EYE_PITCH_DEG)
            reach = pose.height_above_top_m / math.tan(math.radians(pose.pitch_deg))
            # the camera's own along-track position, in metres from traverse_start
            along_m = math.hypot(pose.x - traverse_start[0], pose.y - traverse_start[1])
            gaze_m = along_m + reach
            assert -near_dist - 1e-6 <= gaze_m <= span + far_dist + 1e-6, (
                f"t={t}: gaze reaches {gaze_m:.3f}m along a {span:.3f}m traverse "
                f"(near margin {near_dist:.3f}m, far margin {far_dist:.3f}m)")


class TestInputValidation:
    """Adversarial inputs: a negative time, and a bounding box that is not really a box."""

    def test_negative_time_raises(self):
        with pytest.raises(ValueError):
            fp.camera_pose_at(-0.01, *COMPACT_BBOX)

    @pytest.mark.parametrize("axis", [0, 1, 2])
    def test_inverted_bbox_raises(self, axis):
        bbox_min = [0.0, 0.0, 0.0]
        bbox_max = [1.0, 1.0, 1.0]
        bbox_max[axis] = -1.0  # max below min on this one axis
        with pytest.raises(ValueError):
            fp.camera_pose_at(0.0, tuple(bbox_min), tuple(bbox_max))

    def test_a_single_point_bbox_never_raises_or_divides_by_zero(self):
        pose = fp.camera_pose_at(0.0, *POINT_BBOX)
        assert math.isfinite(pose.x) and math.isfinite(pose.y) and math.isfinite(pose.z)
        assert pose.z >= POINT_BBOX[1][2] + fp.MIN_HEIGHT_ABOVE_TOP_M - 1e-9

    def test_a_point_bbox_still_loops(self):
        start = fp.camera_pose_at(0.0, *POINT_BBOX)
        end = fp.camera_pose_at(fp.TOTAL_DURATION_S, *POINT_BBOX)
        assert start == end

    def test_every_frame_of_every_bbox_produces_finite_values(self):
        """A sweep across every named bbox and every frame index: nothing here may ever raise,
        return NaN, or return infinity, however the geometry is shaped."""
        for bbox_min, bbox_max in ALL_REAL_BBOXES:
            for t in fp.frame_times():
                pose = fp.camera_pose_at(t, bbox_min, bbox_max)
                for value in (pose.x, pose.y, pose.z, pose.yaw_deg, pose.pitch_deg,
                             pose.height_above_top_m):
                    assert math.isfinite(value)


class TestFrameTimes:
    """frame_times() is what the Blender driver iterates frame by frame."""

    def test_length_matches_total_frames(self):
        assert len(fp.frame_times()) == fp.TOTAL_FRAMES

    def test_starts_at_zero_and_is_evenly_spaced(self):
        times = fp.frame_times()
        assert times[0] == 0.0
        deltas = {round(b - a, 9) for a, b in zip(times, times[1:])}
        assert deltas == {round(1.0 / fp.FPS, 9)}

    def test_never_reaches_total_duration(self):
        assert fp.frame_times()[-1] < fp.TOTAL_DURATION_S


class TestBeatDurationsSumToTheRuling:
    """Lauren's ruling: "slow and eased throughout", close to the original "60 to 90 seconds"."""

    def test_total_duration_in_a_reasonable_range(self):
        assert 60.0 <= fp.TOTAL_DURATION_S <= 95.0

    def test_beats_sum_exactly_to_the_total(self):
        beats = (fp.TOPDOWN_START_S + fp.ORBIT_DOWN_S + fp.TRAVERSE_S + fp.FLY_UP_S
                + fp.TOPDOWN_PASS_S + fp.ORBIT_AROUND_S + fp.ZOOM_RETURN_S)
        assert beats == fp.TOTAL_DURATION_S


class TestOrbitAroundIsAFullCircle:
    """Beat 6: "one orbit around the whole model at an oblique angle looking down"."""

    @pytest.mark.parametrize("bbox", REALISTIC_BBOXES)
    def test_the_orbit_beat_returns_to_its_own_starting_angle(self, bbox):
        bbox_min, bbox_max = bbox
        geo = fp._Geometry(bbox_min, bbox_max)
        start_of_sweep = fp._T5 + fp.ORBIT_AROUND_EASE_FRACTION * fp.ORBIT_AROUND_S + 0.01
        end_of_sweep = fp._T6 - 0.01
        pose_start = fp.camera_pose_at(start_of_sweep, bbox_min, bbox_max)
        pose_end = fp.camera_pose_at(end_of_sweep, bbox_min, bbox_max)
        assert math.dist((pose_start.x, pose_start.y), (pose_end.x, pose_end.y)) < 0.5

    @pytest.mark.parametrize("bbox", REALISTIC_BBOXES)
    def test_the_orbit_sweeps_through_every_direction_not_just_back_and_forth(self, bbox):
        """A real orbit visits all four quadrants around the centre, not a narrow wobble."""
        bbox_min, bbox_max = bbox
        geo = fp._Geometry(bbox_min, bbox_max)
        angles = []
        for i in range(60):
            t = fp._T5 + fp.ORBIT_AROUND_EASE_FRACTION * fp.ORBIT_AROUND_S + i * (
                (fp.ORBIT_AROUND_S * (1 - fp.ORBIT_AROUND_EASE_FRACTION)) / 60)
            pose = fp.camera_pose_at(t, bbox_min, bbox_max)
            angles.append(math.degrees(math.atan2(pose.y - geo.center_world[1], pose.x - geo.center_world[0])))
        # every 90-degree quadrant (relative to the first sampled angle) should appear somewhere
        relative = sorted((a - angles[0]) % 360.0 for a in angles)
        quadrants_hit = {int(r // 90) for r in relative}
        assert quadrants_hit == {0, 1, 2, 3}
