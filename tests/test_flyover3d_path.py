"""
Module: tests/test_flyover3d_path.py
Purpose: Unit tests for src/flyover3d_path.py's pure camera-path geometry:
    the properties CLAUDE.md's build discipline and this package's own
    brief name explicitly (always above the model, never behind it, the
    loop closes) plus the easing and bounding-box helpers underneath them.
    No bpy import anywhere in this file: flyover3d_path.py is plain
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
# Every real TCRMP transect is metres long; TINY_BBOX (centimetres) is excluded from framing-quality
# checks below, where the absolute MIN_HEIGHT_ABOVE_TOP_M/MIN_OUTSIDE_M floors (set for a real
# transect's scale) stop being proportionate to the subject itself and the geometry has no good
# answer (a floor camera height that alone exceeds the whole transect's own length cannot also look
# "close"). TINY_BBOX stays in ALL_REAL_BBOXES for the does-not-crash and stays-above/stays-near
# checks, which hold at any scale.
REALISTIC_BBOXES = (COMPACT_BBOX, LONG_X_BBOX, LONG_Y_BBOX)
SAMPLE_TIMES = [i * 0.37 for i in range(round(fp.TOTAL_DURATION_S / 0.37) + 2)]  # an irregular, dense sweep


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

    def test_zero_velocity_at_both_ends(self):
        # a central-difference slope near each end is much flatter than the slope at the middle
        eps = 1e-4
        slope_start = (fp.ease_in_out(eps) - fp.ease_in_out(0.0)) / eps
        slope_mid = (fp.ease_in_out(0.5 + eps) - fp.ease_in_out(0.5 - eps)) / (2 * eps)
        assert slope_start < slope_mid * 0.05


class TestLoopCloses:
    """The ruling's "loops smoothly": frame 0 and the final instant must be the identical pose."""

    @pytest.mark.parametrize("bbox", ALL_REAL_BBOXES)
    def test_pose_at_zero_equals_pose_at_total_duration(self, bbox):
        bbox_min, bbox_max = bbox
        start = fp.camera_pose_at(0.0, bbox_min, bbox_max)
        end = fp.camera_pose_at(fp.TOTAL_DURATION_S, bbox_min, bbox_max)
        assert start == end

    @pytest.mark.parametrize("bbox", ALL_REAL_BBOXES)
    def test_last_rendered_frame_is_close_to_the_closing_pose(self, bbox):
        # frame_times() never reaches TOTAL_DURATION_S itself (it is exclusive, like range()), so
        # the very last frame should already be most of the way back to the start pose.
        bbox_min, bbox_max = bbox
        start = fp.camera_pose_at(0.0, bbox_min, bbox_max)
        last_t = fp.frame_times()[-1]
        last = fp.camera_pose_at(last_t, bbox_min, bbox_max)
        assert last.z == pytest.approx(start.z, abs=0.05 * (bbox_max[2] - bbox_min[2] + 1.0))
        assert last.pitch_deg == pytest.approx(start.pitch_deg, abs=2.0)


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
        # frame_times() samples every 1/24 s; sweep off that grid too, since the close passes are
        # smooth sine lobes with no reason to dip lower between sample points, but this is the
        # exact property a reviewer would check by hand.
        bbox_min, bbox_max = bbox
        top_z = bbox_max[2]
        for t in SAMPLE_TIMES:
            assert fp.camera_pose_at(t, bbox_min, bbox_max).z >= top_z + fp.MIN_HEIGHT_ABOVE_TOP_M - 1e-9


class TestNeverBehind:
    """The brief: "never under or behind the model"; the camera stays near the transect's span."""

    @pytest.mark.parametrize("bbox", ALL_REAL_BBOXES)
    def test_along_axis_position_stays_within_the_behind_margin(self, bbox):
        # The schedule's own real ceiling is _Geometry.outside_distance(): the start/return pose
        # is the one point that sits outside [near_end, far_end], and it never overshoots further.
        bbox_min, bbox_max = bbox
        geo = fp._Geometry(bbox_min, bbox_max)
        margin = geo.outside_distance()
        lo = min(geo.near_end, geo.far_end) - margin
        hi = max(geo.near_end, geo.far_end) + margin
        long_axis_index = 0 if geo.long_axis_is_x else 1
        for t in fp.frame_times():
            pose = fp.camera_pose_at(t, bbox_min, bbox_max)
            coordinate = pose.x if long_axis_index == 0 else pose.y
            assert lo - 1e-9 <= coordinate <= hi + 1e-9

    @pytest.mark.parametrize("bbox", ALL_REAL_BBOXES)
    def test_cross_axis_position_never_drifts_off_centre(self, bbox):
        bbox_min, bbox_max = bbox
        geo = fp._Geometry(bbox_min, bbox_max)
        cross_index = 1 if geo.long_axis_is_x else 0
        expected = geo.center_cross
        for t in fp.frame_times():
            pose = fp.camera_pose_at(t, bbox_min, bbox_max)
            coordinate = pose.y if cross_index == 1 else pose.x
            assert coordinate == pytest.approx(expected)


class TestPitchAndYawBounds:
    """The camera only ever looks down, and only ever faces one way along the transect."""

    @pytest.mark.parametrize("bbox", ALL_REAL_BBOXES)
    def test_pitch_within_named_bounds(self, bbox):
        bbox_min, bbox_max = bbox
        for t in fp.frame_times():
            pitch = fp.camera_pose_at(t, bbox_min, bbox_max).pitch_deg
            assert fp.MIN_PITCH_DEG - 1e-9 <= pitch <= fp.TOPDOWN_PITCH_DEG + 1e-9

    @pytest.mark.parametrize("bbox", ALL_REAL_BBOXES)
    def test_yaw_never_changes_across_the_whole_flight(self, bbox):
        bbox_min, bbox_max = bbox
        yaws = {fp.camera_pose_at(t, bbox_min, bbox_max).yaw_deg for t in fp.frame_times()}
        assert len(yaws) == 1

    def test_yaw_faces_the_increasing_long_axis_direction(self):
        # LONG_X_BBOX's far end is at a larger x than its near end: yaw_deg=0 means "facing from
        # near to far", so this one must come back 0.0, not 180.0.
        pose = fp.camera_pose_at(0.0, *LONG_X_BBOX)
        assert pose.yaw_deg == 0.0


class TestObliqueGazeNeverOvershootsTheReef:
    """Regression: a real render at glide_frac about 0.9 showed reef only in one corner of the
    frame, the rest black, because the oblique camera's own position had already reached the
    transect's literal edge, so its forward-and-down gaze pointed past the reef into open water
    (T20261104-171356, this package's own trial). GLIDE_INSET_FRACTION fixes this by keeping the
    glide's own along-axis travel inset from both ends; this test recomputes the same forward-reach
    geometry an oblique frame's gaze uses and checks it never lands outside the transect's [0, 1]
    during the glide itself, the beat this guarantee is actually built for (every real TCRMP
    transect is metres long, never the TINY_BBOX/POINT_BBOX fixtures' own centimetre scale, where
    the absolute MIN_OUTSIDE_M/MIN_HEIGHT_ABOVE_TOP_M floors stop scaling proportionally and the
    brief, establishing DIVE_IN/RISE_TURN/RETURN transitions are not held to this same bound)."""

    @pytest.mark.parametrize("bbox", REALISTIC_BBOXES)
    def test_the_forward_gaze_point_stays_within_the_transect_during_the_glide(self, bbox):
        bbox_min, bbox_max = bbox
        geo = fp._Geometry(bbox_min, bbox_max)
        for t in fp.frame_times():
            if not (fp._T_DIVE_END <= t <= fp._T_GLIDE_END):
                continue
            along, _cross, height_above_top, pitch_deg, _shift_y = fp._pose_in_path_space(t, geo)
            assert pitch_deg < 90.0  # the glide beat is always oblique; a real "ahead" to check
            reach = height_above_top / math.tan(math.radians(pitch_deg))
            gaze_along = along + reach / geo.long_extent
            assert -1e-6 <= gaze_along <= 1.0 + 1e-6, (
                f"t={t}: along={along:.3f} height_above_top={height_above_top:.3f} "
                f"pitch={pitch_deg} gaze_along={gaze_along:.3f} overshoots the transect")


class TestShiftYRampsWithTheTopDownBeat:
    """"favoring the top of the frame" only applies while the camera is actually top-down."""

    def test_zero_at_the_start_and_return_pose(self):
        pose = fp.camera_pose_at(0.0, *COMPACT_BBOX)
        assert pose.shift_y == 0.0

    def test_reaches_the_named_constant_during_the_top_down_beat(self):
        mid_topdown_t = fp._T_RISE_END + fp.TOPDOWN_S / 2.0
        pose = fp.camera_pose_at(mid_topdown_t, *COMPACT_BBOX)
        assert pose.shift_y == pytest.approx(fp.TOPDOWN_FRAME_SHIFT_Y)

    @pytest.mark.parametrize("bbox", ALL_REAL_BBOXES)
    def test_never_negative_and_never_above_the_named_constant(self, bbox):
        bbox_min, bbox_max = bbox
        for t in fp.frame_times():
            shift = fp.camera_pose_at(t, bbox_min, bbox_max).shift_y
            assert -1e-9 <= shift <= fp.TOPDOWN_FRAME_SHIFT_Y + 1e-9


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
        # with no extent to scale from, the geometry constants fall back to their metre floors
        assert pose.z >= POINT_BBOX[1][2] + fp.MIN_HEIGHT_ABOVE_TOP_M - 1e-9

    def test_a_point_bbox_still_loops(self):
        start = fp.camera_pose_at(0.0, *POINT_BBOX)
        end = fp.camera_pose_at(fp.TOTAL_DURATION_S, *POINT_BBOX)
        assert start == end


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


class TestBeatDurationsSumToTheRuling(object):
    """Lauren's ruling: "about 60 to 90 seconds per survey"."""

    def test_total_duration_in_the_ruled_range(self):
        assert 60.0 <= fp.TOTAL_DURATION_S <= 90.0

    def test_beats_sum_exactly_to_the_total(self):
        beats = fp.DIVE_IN_S + fp.GLIDE_S + fp.RISE_TURN_S + fp.TOPDOWN_S + fp.RETURN_S
        assert beats == fp.TOTAL_DURATION_S


class TestWorldMapping:
    """_Geometry's axis bookkeeping: which world axis is "long", and which way is "forward"."""

    def test_long_axis_is_x_when_x_extent_is_larger(self):
        geo = fp._Geometry(*LONG_X_BBOX)
        assert geo.long_axis_is_x is True
        assert geo.long_extent == pytest.approx(10.0)
        assert geo.short_extent == pytest.approx(1.0)

    def test_long_axis_is_y_when_y_extent_is_larger(self):
        geo = fp._Geometry(*LONG_Y_BBOX)
        assert geo.long_axis_is_x is False
        assert geo.long_extent == pytest.approx(10.0)

    def test_to_world_round_trips_through_the_detected_long_axis(self):
        geo_x = fp._Geometry(*LONG_X_BBOX)
        assert geo_x.to_world(along=3.0, cross=0.5, z=0.0) == (3.0, 0.5, 0.0)
        geo_y = fp._Geometry(*LONG_Y_BBOX)
        assert geo_y.to_world(along=3.0, cross=0.5, z=0.0) == (0.5, 3.0, 0.0)

    def test_point_along_spans_near_to_far(self):
        geo = fp._Geometry(*LONG_X_BBOX)
        assert geo.point_along(0.0) == pytest.approx(geo.near_end)
        assert geo.point_along(1.0) == pytest.approx(geo.far_end)
        assert geo.point_along(0.5) == pytest.approx((geo.near_end + geo.far_end) / 2.0)
