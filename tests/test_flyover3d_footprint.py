"""
Module: tests/test_flyover3d_footprint.py
Purpose: Unit tests for src/flyover3d_footprint.py's pure footprint geometry: finding the
    solid long-axis band on synthetic occupancy grids (rectangle, ragged strip, strip with
    a hole, very long and thin, short and wide, per the coordinator's own test brief), and
    the ray-vs-heightfield view coverage check real poses are later checked against. No
    bpy import anywhere in this file: flyover3d_footprint.py is plain arithmetic.
"""
from __future__ import annotations

import math

import pytest

import flyover3d_footprint as fp


class FlatHeightfield:
    """A synthetic reef at one constant elevation, occupied wherever `occupied_fn(x, y)`
    says so; `max_z`/`min_z` let view_coverage probe a flat plane without a real raymarch."""

    def __init__(self, elevation, occupied_fn):
        self.elevation = elevation
        self.max_z = elevation
        self.min_z = elevation
        self._occupied_fn = occupied_fn

    def __call__(self, x, y):
        return self.elevation if self._occupied_fn(x, y) else None


class _Pose:
    """A minimal stand-in for CameraPose3D: view_coverage only reads these five fields."""

    def __init__(self, x, y, z, yaw_deg, pitch_deg):
        self.x, self.y, self.z = x, y, z
        self.yaw_deg, self.pitch_deg = yaw_deg, pitch_deg


class TestSolidLongAxisBand:
    """The coordinator's own named shapes: rectangle, ragged strip, strip with a hole,
    very long and thin, short and wide."""

    def test_a_perfect_rectangle_is_fully_solid(self):
        grid = fp.rectangular_occupancy_grid(4, 20, occupied=lambda c, r: True)
        assert fp.solid_long_axis_band(grid) == (0.0, 1.0)

    def test_a_ragged_strip_trims_its_own_tapered_ends(self):
        # occupied only where the row is within a shrinking half-width near each end,
        # so the first and last few columns are not fully covered on every row.
        n_cols = 40

        def occupied(c, r):
            taper = min(c, 1.0 - c) * 4.0  # 0 at the very ends, >=1 by 25% in
            half_width = min(0.5, taper / 2.0)
            return abs(r - 0.5) <= half_width

        grid = fp.rectangular_occupancy_grid(10, n_cols, occupied)
        start, end = fp.solid_long_axis_band(grid)
        assert start > 0.05  # the tapered start is excluded
        assert end < 0.95    # the tapered end is excluded
        assert end - start > 0.4  # most of the strip's own middle survives

    def test_a_hole_in_the_middle_splits_the_band_and_the_larger_side_wins(self):
        n_cols = 30
        hole_cols = {10, 11, 12}  # a hole left of centre: the left remainder (0 to 9, 10
                                  # columns) is smaller than the right (13 to 29, 17
                                  # columns), so the function must pick the right, larger one.

        def occupied(c, r):
            col = int(c * n_cols)
            return col not in hole_cols

        grid = fp.rectangular_occupancy_grid(6, n_cols, occupied)
        start, end = fp.solid_long_axis_band(grid)
        assert start == pytest.approx(13 / n_cols)
        assert end == pytest.approx(1.0)

    def test_very_long_and_thin_still_finds_the_whole_band(self):
        grid = fp.rectangular_occupancy_grid(2, 200, occupied=lambda c, r: True)
        assert fp.solid_long_axis_band(grid) == (0.0, 1.0)

    def test_short_and_wide_still_finds_the_whole_band(self):
        grid = fp.rectangular_occupancy_grid(40, 6, occupied=lambda c, r: True)
        assert fp.solid_long_axis_band(grid) == (0.0, 1.0)

    def test_a_footprint_with_no_fully_covered_column_raises(self):
        # a diagonal sliver: no single column is ever covered on every row.
        grid = fp.rectangular_occupancy_grid(10, 10, occupied=lambda c, r: abs(c - r) < 0.08)
        with pytest.raises(fp.FootprintTooRaggedError):
            fp.solid_long_axis_band(grid)

    def test_empty_grid_raises_value_error(self):
        with pytest.raises(ValueError):
            fp.solid_long_axis_band([])

    def test_ragged_rows_raise_value_error(self):
        with pytest.raises(ValueError):
            fp.solid_long_axis_band([[True, True], [True, True, True]])


class TestViewCoverage:
    """A camera looking straight down the centre of a fully occupied plane should see zero
    background; one looking far off to the side, or at a tiny island, should see mostly
    background; the grid resolution and FOV wiring should behave as documented."""

    def test_centred_nadir_view_of_a_huge_flat_reef_has_zero_background(self):
        heightfield = FlatHeightfield(0.0, occupied_fn=lambda x, y: True)  # reef everywhere
        pose = _Pose(x=0.0, y=0.0, z=10.0, yaw_deg=0.0, pitch_deg=90.0)
        coverage = fp.view_coverage(pose, heightfield, width_px=960, height_px=540, fov_deg=62.0)
        assert coverage == 0.0

    def test_a_camera_over_open_water_sees_only_background(self):
        heightfield = FlatHeightfield(0.0, occupied_fn=lambda x, y: math.hypot(x, y) < 1.0)
        pose = _Pose(x=100.0, y=100.0, z=10.0, yaw_deg=0.0, pitch_deg=90.0)  # far from the island
        coverage = fp.view_coverage(pose, heightfield, width_px=960, height_px=540, fov_deg=62.0)
        assert coverage == 1.0

    def test_a_small_island_centred_in_frame_gives_partial_coverage(self):
        heightfield = FlatHeightfield(0.0, occupied_fn=lambda x, y: math.hypot(x, y) < 1.0)
        pose = _Pose(x=0.0, y=0.0, z=5.0, yaw_deg=0.0, pitch_deg=90.0)
        coverage = fp.view_coverage(pose, heightfield, width_px=960, height_px=540, fov_deg=62.0)
        assert 0.0 < coverage < 1.0

    def test_a_finer_grid_still_agrees_in_sign_with_a_coarse_one(self):
        heightfield = FlatHeightfield(0.0, occupied_fn=lambda x, y: True)
        pose = _Pose(x=0.0, y=0.0, z=10.0, yaw_deg=0.0, pitch_deg=90.0)
        coarse = fp.view_coverage(pose, heightfield, 960, 540, 62.0, grid_n=5)
        fine = fp.view_coverage(pose, heightfield, 960, 540, 62.0, grid_n=17)
        assert coarse == 0.0
        assert fine == 0.0
