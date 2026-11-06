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


class TestNadirYawReadsLeftToRight:
    """Lauren watched the first preview and called out the one thing wrong with it
    (T20261104-171356, 21:30 AST, round 4): "the top down pass should be from left to
    right.... not vertically." nadir_yaw_deg is the fix: the one yaw every straight-down
    moment uses, so the transect runs horizontally and the pass's own travel (traverse_end
    toward traverse_start, i.e. far_world toward near_world) reads left to right on screen."""

    @pytest.mark.parametrize("bbox", REALISTIC_BBOXES)
    def test_screen_right_at_nadir_matches_the_passs_own_travel_direction(self, bbox):
        """At pitch 90 there is no pitch rotation (blender_flyover_render._apply_pose rotates
        90 - pitch_deg about local X, zero here), so yaw alone sets screen orientation: the
        camera's own local +X (screen right), rotated by yaw about world Z, lands at world
        (cos(yaw), sin(yaw)). The top-down pass (beat 5) travels from traverse_end toward
        traverse_start, i.e. far_world toward near_world; for it to read left to right, that
        travel direction must equal screen-right, not point away from it."""
        bbox_min, bbox_max = bbox
        geo = fp._Geometry(bbox_min, bbox_max)
        yaw = geo.nadir_yaw_deg
        screen_right = (math.cos(math.radians(yaw)), math.sin(math.radians(yaw)))
        travel_x = geo.near_world[0] - geo.far_world[0]
        travel_y = geo.near_world[1] - geo.far_world[1]
        travel_len = math.hypot(travel_x, travel_y)
        travel_unit = (travel_x / travel_len, travel_y / travel_len)
        assert screen_right == pytest.approx(travel_unit, abs=1e-9)

    @pytest.mark.parametrize("bbox", REALISTIC_BBOXES)
    def test_the_actual_topdown_pass_pose_carries_this_yaw(self, bbox):
        """Not just the geometry property in isolation: the real pose beat 5 (the top-down
        pass itself) produces, at a time strictly inside it, carries nadir_yaw_deg. Calls
        _pose_in_beats directly (the beat's own raw shape), not camera_pose_at: round 7's
        continuous flight (T20261104-171356) re-times the whole path by arc length, so a raw
        beat-relative instant like this one is no longer the output time this shape appears at,
        only the input _pose_in_beats itself still uses to build the flight's own dense samples."""
        bbox_min, bbox_max = bbox
        geo = fp._Geometry(bbox_min, bbox_max)
        t_mid_pass = (fp._T4 + fp._T5) / 2.0
        (_, _), _, pitch_deg, yaw_deg = fp._pose_in_beats(t_mid_pass, geo)
        assert pitch_deg == pytest.approx(fp.TOPDOWN_PITCH_DEG)
        assert yaw_deg == pytest.approx(geo.nadir_yaw_deg)

    @pytest.mark.parametrize("bbox", REALISTIC_BBOXES)
    def test_start_and_loop_close_pose_also_carry_this_yaw(self, bbox):
        """Beat 1's opening whole-model frame and beat 7's closing one are nadir too, so they
        must already be horizontal, not just the pass partway through the loop."""
        bbox_min, bbox_max = bbox
        geo = fp._Geometry(bbox_min, bbox_max)
        start = fp.camera_pose_at(0.0, bbox_min, bbox_max)
        end = fp.camera_pose_at(fp.TOTAL_DURATION_S, bbox_min, bbox_max)
        assert start.yaw_deg == pytest.approx(geo.nadir_yaw_deg)
        assert end.yaw_deg == pytest.approx(geo.nadir_yaw_deg)

    def test_a_concrete_real_shaped_bbox_regression(self):
        """COMPACT_BBOX is shaped like the real MRS_T1_2023ann survey (long axis is X, near_world
        the lower-X end). Pin the actual number so a future change to nadir_yaw_deg's own formula
        has to fail a concrete assertion, not just an abstract property."""
        geo = fp._Geometry(*COMPACT_BBOX)
        assert geo.direction == pytest.approx((1.0, 0.0))
        assert geo.nadir_yaw_deg == pytest.approx(180.0)
        pose = fp.camera_pose_at(0.0, *COMPACT_BBOX)
        assert pose.yaw_deg == pytest.approx(180.0)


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
        assert pose.height_above_top_m == pytest.approx(geo.topdown_height_m())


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
        """Sweeps raw beat time directly via _pose_in_beats, not output frame_times() filtered by
        raw _T2/_T3: round 7's continuous flight re-times the whole path by arc length
        (T20261104-171356), so an output time between _T2 and _T3 is no longer guaranteed to be
        showing beat 3's own shape at all."""
        bbox_min, bbox_max = bbox
        geo = fp._Geometry(bbox_min, bbox_max)
        traverse_start, traverse_end = fp._traverse_ends(geo)
        span = math.hypot(traverse_end[0] - traverse_start[0], traverse_end[1] - traverse_start[1])
        near_dist = math.hypot(geo.near_world[0] - traverse_start[0], geo.near_world[1] - traverse_start[1])
        far_dist = math.hypot(geo.far_world[0] - traverse_end[0], geo.far_world[1] - traverse_end[1])
        n = 400
        for i in range(n + 1):
            t = fp._T2 + (fp._T3 - fp._T2) * i / n
            (x, y), height_above_top, pitch_deg, _ = fp._pose_in_beats(t, geo)
            assert pitch_deg == pytest.approx(fp.REEF_EYE_PITCH_DEG)
            reach = height_above_top / math.tan(math.radians(pitch_deg))
            # the camera's own along-track position, in metres from traverse_start
            along_m = math.hypot(x - traverse_start[0], y - traverse_start[1])
            gaze_m = along_m + reach
            assert -near_dist - 1e-6 <= gaze_m <= span + far_dist + 1e-6, (
                f"t={t}: gaze reaches {gaze_m:.3f}m along a {span:.3f}m traverse "
                f"(near margin {near_dist:.3f}m, far margin {far_dist:.3f}m)")


class TestViewReachAheadM:
    """_view_reach_ahead_m: the inverse of _climb_descent_height_cap_m's own reach-from-height
    relationship, which _traverse_ends uses to size the traverse's own inset from the real
    geometry (T20261104-171356 round 7, frame 522)."""

    def test_a_worked_example(self):
        # Hand-verified: CAMERA_FOV_DEG=62, ASPECT_HEIGHT_OVER_WIDTH=9/16 give a vertical half FOV
        # of about 18.677 degrees; at pitch 38, the shallow ray sits about 19.323 degrees above
        # horizontal, so a 1 m height reaches about 1 / tan(19.323 deg) =~ 2.851 m ahead.
        assert fp._view_reach_ahead_m(1.0, 38.0) == pytest.approx(2.8515, abs=1e-3)

    def test_reach_scales_linearly_with_height(self):
        assert fp._view_reach_ahead_m(2.0, 38.0) == pytest.approx(2.0 * fp._view_reach_ahead_m(1.0, 38.0))

    def test_a_near_zero_shallow_angle_is_effectively_unbounded(self):
        """At pitch 18 (below the vertical half FOV of about 18.68 degrees), the shallow ray
        points at or above the horizon: "how far it reaches" stops being a useful bound, the same
        edge case _climb_descent_height_cap_m already guards against."""
        assert fp._view_reach_ahead_m(1.0, 18.0) == math.inf

    def test_a_steeper_pitch_reaches_less_far(self):
        """Confirms the direction find_pitch_and_dolly_correction relies on: tilting toward
        straight down shortens the shallow ray's own reach."""
        assert fp._view_reach_ahead_m(1.0, 60.0) < fp._view_reach_ahead_m(1.0, 38.0)


class TestTraverseInsetUsesWhicheverMarginIsLarger:
    """_traverse_ends (T20261104-171356 round 7, frame 522): the traverse's own inset is now the
    larger of TRAVERSE_INSET_FRACTION and the reef-eye view's own real reach ahead, not the flat
    fraction alone."""

    def test_the_flat_fraction_still_governs_when_the_reach_is_smaller(self):
        """On MRS_T1_2023ann's own real, trimmed geometry, the reef-eye view's own reach (about a
        quarter of the trimmed long axis) is already smaller than TRAVERSE_INSET_FRACTION (0.30),
        so the inset is unchanged from the flat fraction alone: a regression guard that this fix
        does not silently shrink the margin an already-working real survey relies on."""
        bbox_min = (0.0657690018415451, 0.11382099986076355, -0.6132225394248962)
        bbox_max = (5.7770161628723145, 2.9918301105499268, 0.4323761463165283)
        geo = fp._Geometry(bbox_min, bbox_max, footprint_band=(0.175, 0.875))
        reach_m = fp._view_reach_ahead_m(geo.height_above_short(fp.REEF_EYE_HEIGHT_FRACTION),
                                         fp.REEF_EYE_PITCH_DEG)
        assert reach_m / geo.long_extent < fp.TRAVERSE_INSET_FRACTION  # confirms the premise
        flat_start = geo.along_world(geo.near_world, geo.far_world, fp.TRAVERSE_INSET_FRACTION)
        flat_end = geo.along_world(geo.near_world, geo.far_world, 1.0 - fp.TRAVERSE_INSET_FRACTION)
        start, end = fp._traverse_ends(geo)
        assert start == pytest.approx(flat_start) and end == pytest.approx(flat_end)

    def test_the_real_reach_governs_when_it_exceeds_the_flat_fraction(self):
        """A short, squat survey (long axis only twice the short axis) whose reef-eye view reach
        genuinely exceeds TRAVERSE_INSET_FRACTION: the inset must grow to match, or the traverse's
        far end still looks past the model's own real edge exactly as it did on MRS_T1_2023ann."""
        bbox_min, bbox_max = (0.0, 0.0, -0.5), (3.0, 1.5, 0.5)
        geo = fp._Geometry(bbox_min, bbox_max)
        reach_m = fp._view_reach_ahead_m(geo.height_above_short(fp.REEF_EYE_HEIGHT_FRACTION),
                                         fp.REEF_EYE_PITCH_DEG)
        reach_fraction = reach_m / geo.long_extent
        assert reach_fraction > fp.TRAVERSE_INSET_FRACTION  # confirms the premise
        expected_start = geo.along_world(geo.near_world, geo.far_world, reach_fraction)
        expected_end = geo.along_world(geo.near_world, geo.far_world, 1.0 - reach_fraction)
        start, end = fp._traverse_ends(geo)
        assert start == pytest.approx(expected_start) and end == pytest.approx(expected_end)

    def test_an_extreme_reach_never_inverts_start_and_end(self):
        """A tiny transect (one metre), where MIN_HEIGHT_ABOVE_TOP_M's own absolute floor makes
        the reef-eye height, and so the reach, comparable to the whole transect's own length (here
        a reach_fraction of about 0.998): the inset clamps to at most half of long_extent, so
        start and end meet at the midpoint rather than crossing."""
        bbox_min, bbox_max = (0.0, 0.0, -0.01), (1.0, 0.5, 0.01)
        geo = fp._Geometry(bbox_min, bbox_max)
        reach_m = fp._view_reach_ahead_m(geo.height_above_short(fp.REEF_EYE_HEIGHT_FRACTION),
                                         fp.REEF_EYE_PITCH_DEG)
        assert reach_m / geo.long_extent > 0.5  # confirms the premise: the clamp actually engages
        start, end = fp._traverse_ends(geo)
        midpoint = geo.along_world(geo.near_world, geo.far_world, 0.5)
        assert start == pytest.approx(midpoint, abs=1e-6)
        assert end == pytest.approx(midpoint, abs=1e-6)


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
        """Calls _pose_in_beats directly (raw beat time), not camera_pose_at: round 7's
        continuous flight re-times the whole path by arc length (T20261104-171356), so a raw
        beat-relative instant is no longer the output time this shape appears at."""
        bbox_min, bbox_max = bbox
        geo = fp._Geometry(bbox_min, bbox_max)
        start_of_sweep = fp._T5 + fp.ORBIT_AROUND_EASE_FRACTION * fp.ORBIT_AROUND_S + 0.01
        end_of_sweep = fp._T6 - 0.01
        (xs, ys), _, _, _ = fp._pose_in_beats(start_of_sweep, geo)
        (xe, ye), _, _, _ = fp._pose_in_beats(end_of_sweep, geo)
        assert math.dist((xs, ys), (xe, ye)) < 0.5

    @pytest.mark.parametrize("bbox", REALISTIC_BBOXES)
    def test_the_orbit_sweeps_through_every_direction_not_just_back_and_forth(self, bbox):
        """A real orbit visits all four quadrants around the centre, not a narrow wobble. Calls
        _pose_in_beats directly; see test_the_orbit_beat_returns_to_its_own_starting_angle."""
        bbox_min, bbox_max = bbox
        geo = fp._Geometry(bbox_min, bbox_max)
        angles = []
        for i in range(60):
            t = fp._T5 + fp.ORBIT_AROUND_EASE_FRACTION * fp.ORBIT_AROUND_S + i * (
                (fp.ORBIT_AROUND_S * (1 - fp.ORBIT_AROUND_EASE_FRACTION)) / 60)
            (x, y), _, _, _ = fp._pose_in_beats(t, geo)
            angles.append(math.degrees(math.atan2(y - geo.center_world[1], x - geo.center_world[0])))
        # every 90-degree quadrant (relative to the first sampled angle) should appear somewhere
        relative = sorted((a - angles[0]) % 360.0 for a in angles)
        quadrants_hit = {int(r // 90) for r in relative}
        assert quadrants_hit == {0, 1, 2, 3}


def _camera_basis(pose: fp.CameraPose3D) -> tuple:
    """(forward, right, up), each a world (x, y, z) unit-ish vector, matching
    blender_flyover_render._apply_pose's own convention exactly: pitch about local X by
    90 - pitch_deg (camera-default forward (0, 0, -1) and up (0, 1, 0), right (1, 0, 0), local X
    is the rotation axis so right is untouched by it), then yaw about world Z."""
    theta = math.radians(90.0 - pose.pitch_deg)
    yaw = math.radians(pose.yaw_deg)
    forward_pitched = (0.0, math.sin(theta), -math.cos(theta))
    up_pitched = (0.0, math.cos(theta), math.sin(theta))
    right_pitched = (1.0, 0.0, 0.0)

    def yaw_rotate(v):
        return (v[0] * math.cos(yaw) - v[1] * math.sin(yaw),
                v[0] * math.sin(yaw) + v[1] * math.cos(yaw), v[2])

    return yaw_rotate(forward_pitched), yaw_rotate(right_pitched), yaw_rotate(up_pitched)


def _target_in_view(pose: fp.CameraPose3D, target: tuple, width_px: int, height_px: int) -> bool:
    """Whether `target` (a world (x, y, z) point) falls inside `pose`'s own view frustum, at
    flyover3d_path.CAMERA_FOV_DEG on the wider (width_px) side, the same sensor-fit convention
    ground_sampling_distance_m already documents."""
    forward, right, up = _camera_basis(pose)
    d = (target[0] - pose.x, target[1] - pose.y, target[2] - pose.z)
    along_forward = d[0] * forward[0] + d[1] * forward[1] + d[2] * forward[2]
    if along_forward <= 0.0:
        return False
    along_right = d[0] * right[0] + d[1] * right[1] + d[2] * right[2]
    along_up = d[0] * up[0] + d[1] * up[1] + d[2] * up[2]
    half_h_fov_deg = fp.CAMERA_FOV_DEG / 2.0
    half_v_fov_deg = math.degrees(math.atan(math.tan(math.radians(half_h_fov_deg)) * height_px / width_px))
    right_off_deg = math.degrees(math.atan2(along_right, along_forward))
    up_off_deg = math.degrees(math.atan2(along_up, along_forward))
    return abs(right_off_deg) <= half_h_fov_deg and abs(up_off_deg) <= half_v_fov_deg


class TestOrbitAndZoomOutKeepTheModelCentred:
    """Lauren watched preview2 and called out the orbit and the zoom-out (T20261104-171356,
    round 6, after 8-second sampling): frames there were "black or nearly empty", the camera
    "looks past it or sits too far". The ruling: the model's own bounding-box centre stays in the
    frame centre, and the model fills at least half the frame, through the whole orbit (beat 6)
    and zoom-out (beat 7). Checked by projecting the real centre into the real camera frustum
    built the same way blender_flyover_render._apply_pose builds it (pitch about local X, then
    yaw about world Z), not by trusting the path geometry's own intent."""

    WIDTH_PX, HEIGHT_PX = 960, 540  # the preview's own resolution; the frustum's shape (the FOV
    # split between width and height) is the same at any resolution sharing this aspect ratio,
    # including the 1920x1080 production render.

    @pytest.mark.parametrize("bbox", REALISTIC_BBOXES)
    def test_every_sampled_pose_in_the_orbit_and_zoom_out_keeps_the_centre_in_view(self, bbox):
        """Starts a hair after _T5, not exactly at it: _T5 is the exact instant beat 5 (a
        translating top-down pass with no "look at centre" requirement of its own) hands off to
        beat 6, and beat 6's own ease-in reuses that exact pose for continuity; on a long, narrow
        survey centre_world can be many short_extents from that handoff point, which beat 5's own
        framing was never about showing. What actually matters there, zero black, is beat 5's own
        separately-verified property (REEF_EYE and topdown_height_m, both chosen so a
        locally-framed nadir shot has no background anywhere along the transect); this test's own
        "centre in view" proxy only has to hold once beat 6's own look-at behaviour takes over."""
        bbox_min, bbox_max = bbox
        geo = fp._Geometry(bbox_min, bbox_max)
        target = (geo.center_world[0], geo.center_world[1], (bbox_min[2] + bbox_max[2]) / 2.0)
        n_samples = 400  # about one sample per 33ms of real time across the two beats combined
        grace_s = 0.25
        failures = []
        for i in range(n_samples + 1):
            t = (fp._T5 + grace_s) + (fp.TOTAL_DURATION_S - fp._T5 - grace_s) * i / n_samples
            pose = fp.camera_pose_at(t, bbox_min, bbox_max)
            if not _target_in_view(pose, target, self.WIDTH_PX, self.HEIGHT_PX):
                failures.append(round(t, 2))
        assert not failures, f"centre_world left the frame at t={failures}"

    @pytest.mark.parametrize("bbox", REALISTIC_BBOXES)
    def test_the_model_fills_at_least_half_the_frame_through_the_orbit_and_zoom_out(self, bbox):
        """Half the frame's own width, in ground metres at the camera's own slant range, is the
        model's long_extent or more: the same "how big does the subject read" question as
        ground_sampling_distance_m answers for the top-down beats, asked here at an oblique angle
        too, where the slant range (not the vertical height alone) sets the scale."""
        bbox_min, bbox_max = bbox
        geo = fp._Geometry(bbox_min, bbox_max)
        half_h_fov = math.radians(fp.CAMERA_FOV_DEG) / 2.0
        n_samples = 400
        worst_fraction = math.inf
        for i in range(n_samples + 1):
            t = fp._T5 + (fp.TOTAL_DURATION_S - fp._T5) * i / n_samples
            pose = fp.camera_pose_at(t, bbox_min, bbox_max)
            dx, dy = geo.center_world[0] - pose.x, geo.center_world[1] - pose.y
            slant_range = math.hypot(math.hypot(dx, dy), pose.height_above_top_m)
            frame_width_m = 2.0 * slant_range * math.tan(half_h_fov)
            worst_fraction = min(worst_fraction, geo.long_extent / frame_width_m)
        assert worst_fraction >= 0.5, f"the model spans only {worst_fraction:.2f} of the frame width at its worst point"


class TestFlightHasNoBeatSeamStops:
    """Lauren watched the full-quality renders (T20261104-171356, round 7, 08:10 AST): "how are
    they so jerky?" Diagnosis, confirmed numerically by the coordinator on a synthetic 20 x 4m
    strip at the old 24fps: every one of the seven beats eased its own local progress
    independently, so the camera nearly stopped (under 2cm/s) at the beat seams at 5, 18, 38, 46
    and 72s, and the orbit entry's own short yaw blend produced a measured 373 degrees a second
    snap turn (confirmed here by the same raw-yaw-rate measurement, not the look-direction angle
    alone, which understates a near-nadir spin: at pitch 90 a changing yaw barely moves the look
    direction at all, yet the rendered image still visibly rotates about its own centre).

    This class is the regression this round's fix is pinned against: it fails on the pre-round-7
    path (commit 790c4c8) and passes on the continuous, speed-limited flight that replaced it."""

    STRIP_BBOX = ((0.0, 0.0, -0.5), (20.0, 4.0, 0.5))  # the coordinator's own synthetic shape
    NEAR_STOP_SPEED_M_S = 0.02  # the coordinator's own named threshold
    OLD_SEAMS_S = (18.0, 38.0, 46.0, 72.0)  # old-timeline seconds; excludes 5.0, the opening
                                            # hold's own end, a deliberate static pose in both the
                                            # old and new design, not a defect to regress against

    def _speeds_and_angular_rates(self, bbox_min, bbox_max):
        """(speeds_m_s, raw_yaw_rates_deg_s), one entry per consecutive output-frame pair, at
        this module's own current FPS and TOTAL_FRAMES."""
        frame_times = [i / fp.FPS for i in range(fp.TOTAL_FRAMES)]
        poses = [fp.camera_pose_at(t, bbox_min, bbox_max) for t in frame_times]
        speeds, yaw_rates = [], []
        for a, b in zip(poses, poses[1:]):
            speeds.append(math.dist((a.x, a.y, a.z), (b.x, b.y, b.z)) * fp.FPS)
            raw = abs(b.yaw_deg - a.yaw_deg)
            yaw_rates.append(min(raw, 360.0 - raw) * fp.FPS)
        return speeds, yaw_rates

    def test_no_near_stop_at_an_old_internal_beat_seam(self):
        speeds, _ = self._speeds_and_angular_rates(*self.STRIP_BBOX)
        speedup = getattr(fp, "SPEED_UP_FACTOR", 1.0)
        failures = []
        for seam in self.OLD_SEAMS_S:
            t = seam / speedup
            idx = max(1, min(round(t * fp.FPS), len(speeds) - 1))
            window = speeds[max(0, idx - 2):idx + 3]
            if min(window) < self.NEAR_STOP_SPEED_M_S:
                failures.append((seam, round(min(window), 4)))
        assert not failures, f"near-stop(s) at old seam(s): {failures}"

    def test_peak_translation_speed_respects_the_named_cap(self):
        speeds, _ = self._speeds_and_angular_rates(*self.STRIP_BBOX)
        long_extent = self.STRIP_BBOX[1][0] - self.STRIP_BBOX[0][0]
        cap = fp.MAX_TRANSLATION_SPEED_FRACTION_S * long_extent
        assert max(speeds) <= cap + 1e-6, f"peak speed {max(speeds):.2f} m/s exceeds the {cap:.2f} m/s cap"

    def test_peak_angular_rate_respects_the_named_cap(self):
        _, yaw_rates = self._speeds_and_angular_rates(*self.STRIP_BBOX)
        assert max(yaw_rates) <= fp.MAX_ANGULAR_SPEED_DEG_S + 1e-6, (
            f"peak raw yaw rate {max(yaw_rates):.1f} deg/s exceeds the {fp.MAX_ANGULAR_SPEED_DEG_S} deg/s cap")

    def test_frame_to_frame_speed_change_is_bounded_including_across_the_loop_seam(self):
        """No velocity jump anywhere, including the loop seam (t=TOTAL_DURATION_S wrapping back
        to t=0): consecutive frame-to-frame speeds never differ by more than a bounded step. The
        opening/closing hold's own speed is 0 throughout, so the one real step this checks at the
        seam is the hold's own still frame against the flight's own first moving frame, eased by
        FLIGHT_EASE_FLOOR, not an instant jump to full cruising speed."""
        bbox_min, bbox_max = self.STRIP_BBOX
        frame_times = [i / fp.FPS for i in range(fp.TOTAL_FRAMES)]
        poses = [fp.camera_pose_at(t, bbox_min, bbox_max) for t in frame_times]
        poses_including_wrap = poses + [poses[0]]  # the frame after the last one is the first again
        speeds = [math.dist((a.x, a.y, a.z), (b.x, b.y, b.z)) * fp.FPS
                 for a, b in zip(poses_including_wrap, poses_including_wrap[1:])]
        long_extent = bbox_max[0] - bbox_min[0]
        max_speed = fp.MAX_TRANSLATION_SPEED_FRACTION_S * long_extent
        max_step = max_speed  # a bounded step: speed itself never changes by more than its own
                              # cap in one frame, generous against this module's own real,
                              # measured behaviour (an eased flight changes gradually) while
                              # still catching a genuine instant-full-speed jump
        worst_step = max(abs(b - a) for a, b in zip(speeds, speeds[1:]))
        assert worst_step <= max_step + 1e-6, f"frame-to-frame speed changed by {worst_step:.3f} m/s"


class TestSmoothSafetyBound:
    """smooth_safety_bound: a running extreme then a moving average, proven (not just hoped) to
    never move a per-frame safety number back past what that specific frame needs."""

    def test_rejects_an_average_window_wider_than_the_extreme_window(self):
        with pytest.raises(ValueError):
            fp.smooth_safety_bound([1.0, 2.0, 3.0], extreme_window_frames=3,
                                   average_window_frames=5, take_min=True)

    def test_take_min_never_exceeds_that_frames_own_raw_value(self):
        """For dolly factors: the proof (see smooth_safety_bound's own docstring) guarantees
        smoothed[i] <= values[i] directly, for every i, which this checks on fixed data; a
        500-trial randomised version of the same check (varied lengths, windows, both directions)
        is what this module's own author actually trusted before committing to the technique."""
        values = [0.9, 0.3, 0.95, 0.4, 0.98, 0.2, 0.99, 0.5, 0.97]
        smoothed = fp.smooth_safety_bound(values, 3, 3, take_min=True)
        for raw, bound in zip(values, smoothed):
            assert bound <= raw + 1e-9

    def test_take_max_never_drops_below_that_frames_own_raw_value(self):
        """For terrain heights: smoothed[i] >= values[i] directly, for every i (the mirror image
        of the dolly-factor property above)."""
        values = [0.1, 0.8, 0.05, 0.9, 0.02, 0.7, 0.01, 0.6, 0.03]
        smoothed = fp.smooth_safety_bound(values, 3, 3, take_min=False)
        for raw, bound in zip(values, smoothed):
            assert bound >= raw - 1e-9

    def test_a_single_sharp_dip_never_leaks_past_its_own_window(self):
        """A regression a naive single-pass filter could miss: one frame needing a much smaller
        dolly factor than its neighbours must still force every frame within reach of it down to
        a safe value, but never affect a frame far enough away to be irrelevant to it."""
        values = [0.9] * 21
        values[10] = 0.1  # one sharp, isolated requirement in the middle
        smoothed = fp.smooth_safety_bound(values, extreme_window_frames=5, average_window_frames=5,
                                          take_min=True)
        assert smoothed[10] <= 0.1 + 1e-9
        assert smoothed[0] == pytest.approx(0.9)  # far enough away: untouched
        assert smoothed[20] == pytest.approx(0.9)

    def test_an_isolated_rise_pulls_in_nearby_terrain_heights_but_not_distant_ones(self):
        """The terrain case's own mirror of the sharp-dip test above: one frame needing much more
        clearance than its neighbours still forces every frame within reach of it up to a safe
        height, never a frame far enough away to be irrelevant to it."""
        values = [0.1] * 21
        values[10] = 0.9  # one sharp, isolated rise in the middle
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


class TestDollyTowardLookAt:
    """The pure-math half of the dolly correction: moving a pose toward its own look-at point.
    blender_flyover_render.find_look_at_point and find_dolly_factor (bpy, untestable outside
    Blender) supply the look_at_world point and the dolly_factor this function only applies."""

    POSE = fp.CameraPose3D(x=10.0, y=0.0, z=5.0, yaw_deg=12.0, pitch_deg=38.0, shift_y=0.0,
                           height_above_top_m=4.0)

    def test_a_dolly_factor_of_one_leaves_the_pose_unchanged(self):
        unchanged = fp.dolly_toward_look_at(self.POSE, (0.0, 0.0, 1.0), 1.0)
        assert unchanged.x == pytest.approx(self.POSE.x)
        assert unchanged.y == pytest.approx(self.POSE.y)
        assert unchanged.z == pytest.approx(self.POSE.z)
        assert unchanged.height_above_top_m == pytest.approx(self.POSE.height_above_top_m)

    def test_yaw_pitch_and_shift_never_change_only_position_does(self):
        """Dollying slides the camera along its own existing view ray; it never turns it."""
        dollied = fp.dolly_toward_look_at(self.POSE, (0.0, 0.0, 1.0), 0.3)
        assert dollied.yaw_deg == self.POSE.yaw_deg
        assert dollied.pitch_deg == self.POSE.pitch_deg
        assert dollied.shift_y == self.POSE.shift_y

    def test_a_small_dolly_factor_moves_close_to_the_look_at_point(self):
        look_at = (0.0, 0.0, 1.0)
        dollied = fp.dolly_toward_look_at(self.POSE, look_at, 0.01)
        assert math.dist((dollied.x, dollied.y, dollied.z), look_at) == pytest.approx(
            0.01 * math.dist((self.POSE.x, self.POSE.y, self.POSE.z), look_at))

    def test_height_above_top_m_stays_consistent_with_the_new_z(self):
        """top_z is recovered from the pose itself (z minus height_above_top_m), so it never
        drifts out of sync with the dollied z, whatever look_at_world or dolly_factor is passed."""
        top_z = self.POSE.z - self.POSE.height_above_top_m
        for factor in (1.0, 0.6, 0.1):
            dollied = fp.dolly_toward_look_at(self.POSE, (2.0, -3.0, 0.4), factor)
            assert dollied.height_above_top_m == pytest.approx(dollied.z - top_z)

    def test_the_exact_worked_example_in_the_function_docstring(self):
        pose = fp.CameraPose3D(x=10.0, y=0.0, z=5.0, yaw_deg=0.0, pitch_deg=90.0, shift_y=0.0,
                               height_above_top_m=4.0)
        dollied = fp.dolly_toward_look_at(pose, (0.0, 0.0, 1.0), 0.5)
        assert (dollied.x, dollied.y, dollied.z) == pytest.approx((5.0, 0.0, 3.0))
        assert dollied.height_above_top_m == pytest.approx(2.0)

    @pytest.mark.parametrize("bad_factor", [0.0, -0.1, 1.1, float("nan")])
    def test_rejects_a_dolly_factor_outside_the_open_closed_unit_interval(self, bad_factor):
        with pytest.raises(ValueError):
            fp.dolly_toward_look_at(self.POSE, (0.0, 0.0, 0.0), bad_factor)
