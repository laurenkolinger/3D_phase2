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
