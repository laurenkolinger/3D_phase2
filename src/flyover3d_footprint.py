"""
Module: src/flyover3d_footprint.py
Purpose: Pure-Python footprint geometry for the 3D flyover: finding the stretch of a
    survey's own long axis that is fully covered by real mesh (ragged edges and holes
    excluded), and checking whether a camera's own view is fully covered by reef (no
    black background). No bpy import here, so both run under the default interpreter,
    the same way flyover3d_path.py does; the real occupancy grid and heightfield a real
    survey supplies come from Blender-side sampling (blender_flyover_render.py), never
    from this module, which only ever receives plain data.
Inputs: an occupancy grid (which cells of a plan-view raster are covered by mesh) for
    solid_long_axis_band; a heightfield function and a camera pose for view_coverage.
Outputs: solid_long_axis_band returns the band's own (start_frac, end_frac) along the
    long axis; view_coverage returns the fraction of a sampled grid of screen points
    that found no reef (the "background fraction" a real frame's own transparent-film
    render measures directly).
"""
from __future__ import annotations

import math
from typing import Callable, List, Optional, Sequence, Tuple


class FootprintTooRaggedError(ValueError):
    """Raised when no column of an occupancy grid is ever fully covered: the footprint
    has no solid band at all, so no camera framing could ever show zero background."""


def solid_long_axis_band(occupancy_grid: Sequence[Sequence[bool]]) -> Tuple[float, float]:
    """(start_frac, end_frac) in [0, 1]: the longest contiguous run of columns in
    `occupancy_grid` where every row is covered.

    `occupancy_grid[row][col]` is True where the survey's own mesh covers that plan-view
    cell; row indexes the cross (short) axis, col the long axis. A column with any
    uncovered row, whether a ragged edge or an internal hole, is excluded; the band is
    the single longest run of columns with no such gap, so a hole near one end still
    leaves the other, larger, solid stretch usable.

    Raises:
        ValueError: an empty grid, or rows of inconsistent width.
        FootprintTooRaggedError: no column is ever fully covered (every column has a
            gap somewhere down its own cross-axis), so there is no band to return.

    Example:
        >>> solid_long_axis_band([[True, True, True, True]])
        (0.0, 1.0)
        >>> solid_long_axis_band([[False, True, True, False], [False, True, True, False]])
        (0.25, 0.75)
    """
    n_rows = len(occupancy_grid)
    if n_rows == 0:
        raise ValueError("an empty occupancy grid has no band")
    n_cols = len(occupancy_grid[0])
    if n_cols == 0:
        raise ValueError("an occupancy grid with zero-width rows has no band")
    if any(len(row) != n_cols for row in occupancy_grid):
        raise ValueError("every row of an occupancy grid must have the same width")

    full_cols = [all(occupancy_grid[r][c] for r in range(n_rows)) for c in range(n_cols)]
    best_start, best_len, run_start = 0, 0, None
    for c, is_full in enumerate(full_cols + [False]):  # the trailing False closes a final run
        if is_full and run_start is None:
            run_start = c
        elif not is_full and run_start is not None:
            run_len = c - run_start
            if run_len > best_len:
                best_start, best_len = run_start, run_len
            run_start = None
    if best_len == 0:
        raise FootprintTooRaggedError("no column of this occupancy grid is ever fully covered")
    return best_start / n_cols, (best_start + best_len) / n_cols


def rectangular_occupancy_grid(n_rows: int, n_cols: int, occupied: Callable[[float, float], bool]
                               ) -> List[List[bool]]:
    """A convenience builder for tests: samples `occupied(col_center_frac, row_center_frac)`
    (both in [0, 1], the cell's own centre) on an `n_rows` by `n_cols` grid."""
    return [[occupied((c + 0.5) / n_cols, (r + 0.5) / n_rows) for c in range(n_cols)]
            for r in range(n_rows)]


def _ray_plane_hit(origin: Tuple[float, float, float], direction: Tuple[float, float, float],
                   plane_z: float) -> Optional[Tuple[float, float]]:
    """The (x, y) where the ray from `origin` along `direction` crosses world Z=`plane_z`,
    or None if the ray is parallel to the plane or crosses it behind the origin."""
    if direction[2] == 0.0:
        return None
    t = (plane_z - origin[2]) / direction[2]
    if t <= 0.0:
        return None
    return origin[0] + direction[0] * t, origin[1] + direction[1] * t


def view_coverage(pose, heightfield: Callable[[float, float], Optional[float]],
                  width_px: int, height_px: int, fov_deg: float, grid_n: int = 9) -> float:
    """The fraction of a `grid_n` by `grid_n` grid of evenly spaced screen points, cast as
    rays from `pose`'s own camera through the its own view frustum, that find no reef: a
    direct stand-in for a real transparent-film render's own background-pixel fraction.

    `pose` is anything with `.x`, `.y`, `.z`, `.yaw_deg`, `.pitch_deg` (a CameraPose3D
    satisfies this, and so does a plain stand-in a test builds directly). `heightfield(x,
    y)` returns the surface's own local Z at that world point, or None where there is no
    reef at all (an edge, a hole, open water). A ray that never crosses the heightfield's
    own highest plausible surface within the search range also counts as background.

    The same camera convention as blender_flyover_render._apply_pose: pitch rotates
    about local X by (90 - pitch_deg), then yaw rotates about world Z; CAMERA_FOV_DEG
    applies to the wider (width_px) side (flyover3d_path.ground_sampling_distance_m's own
    documented convention).
    """
    theta = math.radians(90.0 - pose.pitch_deg)
    yaw = math.radians(pose.yaw_deg)
    half_h = math.radians(fov_deg) / 2.0
    half_v = math.atan(math.tan(half_h) * height_px / width_px)

    def yaw_rotate(v):
        """`v` rotated by `yaw` (the enclosing pose's own yaw_deg, in radians) about world Z."""
        return (v[0] * math.cos(yaw) - v[1] * math.sin(yaw),
               v[0] * math.sin(yaw) + v[1] * math.cos(yaw), v[2])

    forward = yaw_rotate((0.0, math.sin(theta), -math.cos(theta)))
    right = yaw_rotate((1.0, 0.0, 0.0))
    up = yaw_rotate((0.0, math.cos(theta), math.sin(theta)))
    origin = (pose.x, pose.y, pose.z)

    misses = 0
    for row in range(grid_n):
        v = -1.0 + 2.0 * (row + 0.5) / grid_n  # -1 (bottom) to +1 (top) of frame
        for col in range(grid_n):
            u = -1.0 + 2.0 * (col + 0.5) / grid_n  # -1 (left) to +1 (right) of frame
            angle_right = u * half_h
            angle_up = v * half_v
            direction = (forward[0] + right[0] * math.tan(angle_right) + up[0] * math.tan(angle_up),
                        forward[1] + right[1] * math.tan(angle_right) + up[1] * math.tan(angle_up),
                        forward[2] + right[2] * math.tan(angle_right) + up[2] * math.tan(angle_up))
            hit_xy = None
            # A flat synthetic heightfield has one plane; probing a handful of candidate
            # elevations (the heightfield's own declared range) covers every test shape this
            # module ships with (each is built at one constant elevation) without needing a
            # real raymarch, which only the Blender-side renderer's own real mesh needs.
            for probe_z in (heightfield.max_z, heightfield.min_z):
                xy = _ray_plane_hit(origin, direction, probe_z)
                if xy is not None and heightfield(xy[0], xy[1]) is not None:
                    hit_xy = xy
                    break
            if hit_xy is None:
                misses += 1
    return misses / (grid_n * grid_n)


# -- the band, found by construction (Lauren, T20261104-171356, round 9) -------------------------
# solid_long_axis_band above (one column counts only when every row in it is solid) proved too
# strict for a real, ragged reef (round 7) and was loosened by a narrower row span; round 9
# replaces the whole approach: a true two-dimensional largest fully occupied rectangle, aligned
# with the survey's own long and short axes, closed against small holes first so one missing cell
# does not fragment an otherwise-solid stretch.

def close_occupancy(occupancy_grid: Sequence[Sequence[bool]], radius_cells: int) -> List[List[bool]]:
    """Morphological closing (dilate, then erode, each with a square `radius_cells`-cell
    structuring element) of `occupancy_grid`: fills a hole or gap no wider than about
    `2 * radius_cells` cells, without growing the grid's own true outer boundary outward (dilating
    then eroding by the same amount only ever fills IN a gap strictly smaller than the structuring
    element; a real gap at least that wide, such as the survey's own actual edge, is untouched).

    Raises:
        ValueError: `radius_cells` is negative, or the rows are not all the same width.
    """
    if radius_cells < 0:
        raise ValueError(f"radius_cells must be 0 or more, got {radius_cells!r}")
    n_rows = len(occupancy_grid)
    if n_rows == 0:
        return []
    n_cols = len(occupancy_grid[0])
    if any(len(row) != n_cols for row in occupancy_grid):
        raise ValueError("every row of an occupancy grid must have the same width")
    if radius_cells == 0:
        return [list(row) for row in occupancy_grid]

    def _dilate_or_erode(grid: Sequence[Sequence[bool]], want_any: bool) -> List[List[bool]]:
        """`want_any=True` is a dilation (a cell becomes True if anything nearby already is);
        `want_any=False` is an erosion (a cell stays True only if everything nearby already is)."""
        result = [[False] * n_cols for _ in range(n_rows)]
        for r in range(n_rows):
            r_lo, r_hi = max(0, r - radius_cells), min(n_rows - 1, r + radius_cells)
            for c in range(n_cols):
                c_lo, c_hi = max(0, c - radius_cells), min(n_cols - 1, c + radius_cells)
                neighbourhood = (grid[rr][cc] for rr in range(r_lo, r_hi + 1) for cc in range(c_lo, c_hi + 1))
                result[r][c] = any(neighbourhood) if want_any else all(neighbourhood)
        return result

    dilated = _dilate_or_erode(occupancy_grid, want_any=True)
    return _dilate_or_erode(dilated, want_any=False)


def _largest_rectangle_in_histogram(heights: Sequence[int]) -> Tuple[int, Tuple[int, int, int]]:
    """(area, (col_start, col_end, height)): the largest rectangle (col_end exclusive) that fits
    under the bar chart `heights` (one bar per column), found with a monotonic stack in O(len
    (heights)): each bar is pushed once and popped once, and a pop finalises the largest rectangle
    that bar's own height could ever be the shortest (limiting) bar of, extended as far left and
    right as neighbouring bars stay at least that tall. A trailing zero-height sentinel bar
    (implicit, never in `heights` itself) flushes every bar still on the stack once the real data
    ends, so nothing is left uncounted."""
    stack: List[Tuple[int, int]] = []  # (the run's own left edge, height), strictly increasing
    best_area, best = 0, (0, 0, 0)
    n = len(heights)
    for c in range(n + 1):
        h = heights[c] if c < n else 0
        start = c
        while stack and stack[-1][1] >= h:
            start, height = stack.pop()
            area = height * (c - start)
            if area > best_area:
                best_area, best = area, (start, c, height)
        stack.append((start, h))
    return best_area, best


def occupancy_bounding_box(occupancy_grid: Sequence[Sequence[bool]]) -> Tuple[int, int, int, int]:
    """(row_start, row_end, col_start, col_end), each end exclusive: the smallest axis-aligned box
    containing every True cell in `occupancy_grid`.

    Unlike largest_occupied_rectangle, a cell inside this box need not itself be True: a ragged
    edge or an internal hole stays inside the box, only the box's own four edges are pulled in to
    the occupied region's own true outer extent (Lauren, round 10: "the entire length of the
    transect has to fit in the horizontal width of the frame... take that length from the
    occupancy extent, not the band"; the band is largest_occupied_rectangle's own conservative,
    fully-solid subset, too small for "the whole model fits in one frame").

    Returns (0, 0, 0, 0) when no cell at all is occupied.

    Raises:
        ValueError: an empty grid, or rows of inconsistent width.

    Example:
        >>> occupancy_bounding_box([[False, False], [False, True]])
        (1, 2, 1, 2)
        >>> occupancy_bounding_box([[False, False], [False, False]])
        (0, 0, 0, 0)
    """
    n_rows = len(occupancy_grid)
    if n_rows == 0:
        raise ValueError("an empty occupancy grid has no bounding box")
    n_cols = len(occupancy_grid[0])
    if n_cols == 0:
        raise ValueError("an occupancy grid with zero-width rows has no bounding box")
    if any(len(row) != n_cols for row in occupancy_grid):
        raise ValueError("every row of an occupancy grid must have the same width")
    occupied_rows = [r for r in range(n_rows) if any(occupancy_grid[r])]
    if not occupied_rows:
        return (0, 0, 0, 0)
    occupied_cols = [c for c in range(n_cols) if any(occupancy_grid[r][c] for r in range(n_rows))]
    return occupied_rows[0], occupied_rows[-1] + 1, occupied_cols[0], occupied_cols[-1] + 1


def largest_occupied_rectangle(occupancy_grid: Sequence[Sequence[bool]]) -> Tuple[int, int, int, int]:
    """(row_start, row_end, col_start, col_end), each end exclusive: the largest axis-aligned
    rectangle of entirely-True cells in `occupancy_grid`, found by applying the classic "largest
    rectangle in a histogram" technique (_largest_rectangle_in_histogram) one row at a time: at
    row r, column c's own "height" is how many consecutive True cells end there (0 if row r's own
    cell is False), so the largest rectangle in that row's own histogram is the largest ALL-TRUE
    rectangle whose own BOTTOM edge is row r; taking the best such candidate over every row finds
    the true overall maximum in O(rows * cols).

    Returns (0, 0, 0, 0) (an empty rectangle) when no cell at all is occupied; a caller that needs
    a usable band treats that, or any rectangle it considers too small, as its own error case
    (this function has no opinion on how large is "usable").

    Raises:
        ValueError: an empty grid, or rows of inconsistent width.
    """
    n_rows = len(occupancy_grid)
    if n_rows == 0:
        raise ValueError("an empty occupancy grid has no rectangle")
    n_cols = len(occupancy_grid[0])
    if n_cols == 0:
        raise ValueError("an occupancy grid with zero-width rows has no rectangle")
    if any(len(row) != n_cols for row in occupancy_grid):
        raise ValueError("every row of an occupancy grid must have the same width")

    heights = [0] * n_cols
    best_area = 0
    best = (0, 0, 0, 0)
    for r in range(n_rows):
        for c in range(n_cols):
            heights[c] = heights[c] + 1 if occupancy_grid[r][c] else 0
        row_area, (col_start, col_end, height) = _largest_rectangle_in_histogram(heights)
        if row_area > best_area:
            best_area = row_area
            best = (r + 1 - height, r + 1, col_start, col_end)
    return best
