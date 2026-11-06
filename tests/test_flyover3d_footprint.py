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


class TestCloseOccupancy:
    """close_occupancy (T20261104-171356, round 9): dilate then erode fills a small hole or gap
    without growing the grid's own true outer edge."""

    def test_a_single_cell_hole_is_filled(self):
        grid = [[True] * 5 for _ in range(5)]
        grid[2][2] = False
        closed = fp.close_occupancy(grid, radius_cells=1)
        assert all(all(row) for row in closed)

    def test_a_hole_wider_than_the_radius_is_not_fully_filled(self):
        grid = [[True] * 9 for _ in range(9)]
        for r in range(9):
            for c in range(3, 6):  # a 9 x 3 gap, wider than a radius-1 closing can bridge
                grid[r][c] = False
        closed = fp.close_occupancy(grid, radius_cells=1)
        assert not all(closed[4][c] for c in range(3, 6))

    def test_the_true_outer_edge_does_not_grow_outward(self):
        """Closing fills gaps; it never adds area along a real, solid outer boundary."""
        grid = [[c < 5 for c in range(10)] for _ in range(10)]  # solid left half, open right half
        closed = fp.close_occupancy(grid, radius_cells=2)
        for r in range(10):
            assert closed[r][9] is False  # the open right edge stays open, not grown back in

    def test_zero_radius_is_a_no_op(self):
        grid = [[True, False], [False, True]]
        assert fp.close_occupancy(grid, radius_cells=0) == grid

    def test_rejects_a_negative_radius(self):
        with pytest.raises(ValueError):
            fp.close_occupancy([[True]], radius_cells=-1)

    def test_rejects_uneven_rows(self):
        with pytest.raises(ValueError):
            fp.close_occupancy([[True, True], [True]], radius_cells=1)

    def test_an_empty_grid_returns_empty(self):
        assert fp.close_occupancy([], radius_cells=1) == []


class TestLargestOccupiedRectangle:
    """largest_occupied_rectangle (T20261104-171356, round 9): the true two-dimensional maximal
    rectangle, not merely "every row fully solid" (solid_long_axis_band's own, stricter test)."""

    def test_a_fully_occupied_grid_is_the_whole_grid(self):
        grid = [[True] * 6 for _ in range(4)]
        assert fp.largest_occupied_rectangle(grid) == (0, 4, 0, 6)

    def test_an_empty_grid_returns_a_zero_area_rectangle(self):
        grid = [[False] * 5 for _ in range(5)]
        row_start, row_end, col_start, col_end = fp.largest_occupied_rectangle(grid)
        assert (row_end - row_start) * (col_end - col_start) == 0

    def test_the_hand_verified_worked_example(self):
        """heights per column, bottom row first: this exact grid's own largest rectangle is the
        3-wide, 1-tall strip across every column (area 3), not either 2-tall, 1-wide column
        (area 2): hand-verified via _largest_rectangle_in_histogram's own worked trace."""
        grid = [[True, True, True], [True, False, True]]  # row 0 (top): all True; row 1: T,F,T
        row_start, row_end, col_start, col_end = fp.largest_occupied_rectangle(grid)
        assert (row_end - row_start) * (col_end - col_start) == 3

    def test_a_rectangle_strictly_smaller_than_the_grid_is_found(self):
        n_rows, n_cols = 10, 20
        grid = [[4 <= c < 16 and 2 <= r < 8 for c in range(n_cols)] for r in range(n_rows)]
        assert fp.largest_occupied_rectangle(grid) == (2, 8, 4, 16)

    def test_two_separate_blocks_the_larger_one_wins(self):
        n_rows, n_cols = 10, 10
        grid = [[False] * n_cols for _ in range(n_rows)]
        for r in range(0, 2):       # a small 2 x 2 block (area 4)
            for c in range(0, 2):
                grid[r][c] = True
        for r in range(4, 9):       # a larger 5 x 4 block (area 20)
            for c in range(4, 8):
                grid[r][c] = True
        assert fp.largest_occupied_rectangle(grid) == (4, 9, 4, 8)

    def test_rejects_an_empty_grid_and_uneven_rows(self):
        with pytest.raises(ValueError):
            fp.largest_occupied_rectangle([])
        with pytest.raises(ValueError):
            fp.largest_occupied_rectangle([[True, True], [True]])

    def test_an_l_shaped_region_finds_the_larger_arm_not_the_corner(self):
        """An L shape has no rectangle covering the whole thing; the largest axis-aligned
        all-True rectangle is whichever arm is bigger, here the 3-tall left arm (area 9)."""
        grid = [
            [True,  True,  True,  False, False],
            [True,  True,  True,  False, False],
            [True,  True,  True,  True,  True],
        ]
        row_start, row_end, col_start, col_end = fp.largest_occupied_rectangle(grid)
        assert (row_end - row_start) * (col_end - col_start) == 9
        assert (row_start, row_end, col_start, col_end) == (0, 3, 0, 3)


class TestOccupancyBoundingBox:
    """occupancy_bounding_box (round 10, Lauren: "the entire length of the transect has to fit in
    the horizontal width of the frame... take that length from the occupancy extent, not the
    band"): the outer box of every True cell, unlike largest_occupied_rectangle a ragged edge or
    an internal hole stays inside it rather than excluding it."""

    def test_a_fully_occupied_grid_is_the_whole_grid(self):
        grid = [[True] * 6 for _ in range(4)]
        assert fp.occupancy_bounding_box(grid) == (0, 4, 0, 6)

    def test_an_empty_grid_returns_an_all_zero_box(self):
        grid = [[False] * 5 for _ in range(5)]
        assert fp.occupancy_bounding_box(grid) == (0, 0, 0, 0)

    def test_a_single_occupied_cell_is_a_one_by_one_box(self):
        grid = [[False, False, False], [False, True, False], [False, False, False]]
        assert fp.occupancy_bounding_box(grid) == (1, 2, 1, 2)

    def test_an_internal_hole_stays_inside_the_box_unlike_the_largest_rectangle(self):
        """A single False cell in the middle of an otherwise solid grid still leaves the bounding
        box as the whole grid (the hole is inside it, not excluded), where
        largest_occupied_rectangle would instead report a smaller, hole-free rectangle."""
        grid = [[True, True, True], [True, False, True], [True, True, True]]
        assert fp.occupancy_bounding_box(grid) == (0, 3, 0, 3)
        assert fp.largest_occupied_rectangle(grid) != (0, 3, 0, 3)

    def test_a_ragged_edge_is_included_unlike_the_largest_rectangle(self):
        """A single stray cell well outside an otherwise compact block still pulls the bounding
        box out to include it, where largest_occupied_rectangle would stay with the compact,
        fully-solid block alone."""
        n_rows, n_cols = 5, 10
        grid = [[False] * n_cols for _ in range(n_rows)]
        for r in range(1, 4):
            for c in range(1, 4):
                grid[r][c] = True
        grid[0][9] = True  # one stray cell, far from the solid block
        assert fp.occupancy_bounding_box(grid) == (0, 4, 1, 10)
        rect = fp.largest_occupied_rectangle(grid)
        assert rect == (1, 4, 1, 4)

    def test_two_separate_blocks_the_box_spans_both(self):
        n_rows, n_cols = 10, 10
        grid = [[False] * n_cols for _ in range(n_rows)]
        grid[0][0] = True
        grid[9][9] = True
        assert fp.occupancy_bounding_box(grid) == (0, 10, 0, 10)

    def test_rejects_an_empty_grid_and_uneven_rows(self):
        with pytest.raises(ValueError):
            fp.occupancy_bounding_box([])
        with pytest.raises(ValueError):
            fp.occupancy_bounding_box([[True, True], [True]])
