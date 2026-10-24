"""
Module: grid.py
Purpose: The shared frame of a transect and the per-timepoint pixel grids on
    it, the scale class of a timepoint, and the alignment spread between
    timepoints. Pure arithmetic with no Metashape import, so it runs inside
    Metashape's Python 3.9 and in the test suite alike.
Inputs: extents in the chunk world frame (metres after the manual edit
    placement), resolutions in metres, scale and marker numbers.
Outputs: Frame and Grid values, class strings and spread tuples.

The frame is the union of every chunk's footprint seen from above (the XY
plane of the chunk world frame). Each timepoint is exported over that frame at
its own resolution, so every raster of a transect covers the same metres and
its world file places it; a positive fixed resolution gives every timepoint the
same pixel grid as well.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

# Refuse a raster larger than this many pixels: at 16-bit RGBA and the LZW
# ratio the spike measured (8.6 bytes per pixel with overviews) it would be
# about 170 GB, beyond anything a transect should produce.
MAX_GRID_PIXELS = 20_000_000_000

SCALE_WITHIN = "within_limits"
SCALE_OVER = "over_limits"
SCALE_SINGLE_BAR = "single_bar"
SCALE_NO_BARS = "no_bars"
SCALE_CLASSES = (SCALE_WITHIN, SCALE_OVER, SCALE_SINGLE_BAR, SCALE_NO_BARS)

MM_PER_M = 1000.0
# Snapping tolerance: a coordinate within this fraction of a pixel of a grid
# line counts as on it, so float noise never adds a whole row or column.
SNAP_EPSILON_PX = 1e-6


@dataclass(frozen=True)
class Frame:
    """A rectangle in the chunk world frame, metres; top is the larger y."""

    left: float
    bottom: float
    right: float
    top: float

    @property
    def width_m(self) -> float:
        """Width of the frame in metres."""
        return self.right - self.left

    @property
    def height_m(self) -> float:
        """Height of the frame in metres."""
        return self.top - self.bottom


@dataclass(frozen=True)
class Grid:
    """One raster's pixel grid: a frame snapped outward to `resolution_m`."""

    left: float
    top: float
    resolution_m: float
    width_px: int
    height_px: int

    @property
    def right(self) -> float:
        """Right edge in metres."""
        return self.left + self.width_px * self.resolution_m

    @property
    def bottom(self) -> float:
        """Bottom edge in metres."""
        return self.top - self.height_px * self.resolution_m

    @property
    def pixels(self) -> int:
        """Pixel count of the grid."""
        return self.width_px * self.height_px


def _finite(value, what: str) -> float:
    """Return `value` as a float, refusing a bool, a non-number or a non-finite value.

    Raises:
        TypeError: when the value is not an int or float (bool refused).
        ValueError: when it is NaN or infinite.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{what} must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{what} must be finite, got {value!r}")
    return number


def _positive(value, what: str) -> float:
    """Return `value` as a finite float above zero, else raise ValueError naming `what`."""
    number = _finite(value, what)
    if number <= 0:
        raise ValueError(f"{what} must be above zero, got {value!r}")
    return number


def frame_union(extents) -> Frame:
    """The union of chunk footprints, each (left, bottom, right, top) in metres.

    Parameters:
        extents: a non-empty list of 4-tuples; each must have left < right and
            bottom < top.

    Returns:
        The smallest Frame holding every extent.

    Raises:
        ValueError: for an empty list, a tuple of the wrong length, or an
            extent with no area. TypeError for a non-numeric value.

    Example:
        >>> frame_union([(0, 0, 1, 1), (0.5, -1, 2, 0.5)])
        Frame(left=0.0, bottom=-1.0, right=2.0, top=1.0)
    """
    if not extents:
        raise ValueError("the shared frame needs at least one chunk footprint")
    lefts, bottoms, rights, tops = [], [], [], []
    for index, extent in enumerate(extents):
        if len(extent) != 4:
            raise ValueError(f"footprint {index} must be (left, bottom, right, top), got {extent!r}")
        left, bottom, right, top = (_finite(v, f"footprint {index} coordinate") for v in extent)
        if left >= right or bottom >= top:
            raise ValueError(f"footprint {index} has no area: {extent!r}")
        lefts.append(left)
        bottoms.append(bottom)
        rights.append(right)
        tops.append(top)
    return Frame(min(lefts), min(bottoms), max(rights), max(tops))


def _floor_to(value: float, step: float) -> float:
    """`value` snapped down to a multiple of `step`, forgiving float noise."""
    return math.floor(value / step + SNAP_EPSILON_PX) * step


def _ceil_to(value: float, step: float) -> float:
    """`value` snapped up to a multiple of `step`, forgiving float noise."""
    return math.ceil(value / step - SNAP_EPSILON_PX) * step


def grid_on_frame(frame: Frame, resolution_m, max_pixels: int = MAX_GRID_PIXELS) -> Grid:
    """Snap `frame` outward to multiples of `resolution_m` and size the grid.

    Parameters:
        frame: the shared frame.
        resolution_m: pixel size in metres, above zero.
        max_pixels: refuse a grid with more pixels than this.

    Returns:
        A Grid whose left and top are multiples of the resolution and which
        covers the whole frame.

    Raises:
        ValueError: for a non-positive resolution, or a grid above max_pixels,
            with the size in the message.

    Example:
        >>> grid_on_frame(Frame(-0.15, 0.8, 5.85, 3.0), 0.005).width_px
        1200
    """
    step = _positive(resolution_m, "resolution")
    left = _floor_to(frame.left, step)
    top = _ceil_to(frame.top, step)
    right = _ceil_to(frame.right, step)
    bottom = _floor_to(frame.bottom, step)
    width = int(round((right - left) / step))
    height = int(round((top - bottom) / step))
    if width * height > max_pixels:
        raise ValueError(
            f"the shared grid would be {width} by {height} pixels at "
            f"{step * MM_PER_M:.4f} mm; set orthomosaic.resolution_mm in the Voyager 2 parameters")
    return Grid(left=left, top=top, resolution_m=step, width_px=width, height_px=height)


def scale_class(bars, error_mm, error_pct, limit_mm, limit_pct) -> str:
    """Classify a timepoint's re-measured scale against the limits in force.

    Parameters:
        bars: scale bars on the chunk (int, 0 or more).
        error_mm, error_pct: mean bar error in mm and as percent of the mean
            bar length; ignored when bars is under 2.
        limit_mm, limit_pct: the manual edit limits in force.

    Returns:
        "no_bars" with no bar, "single_bar" with one, "over_limits" when the
        error exceeds both limits, else "within_limits".

    Raises:
        TypeError, ValueError: for a negative or non-integer bar count, or a
            non-finite number.
    """
    if isinstance(bars, bool) or not isinstance(bars, int) or bars < 0:
        raise ValueError(f"bars must be a whole number of 0 or more, got {bars!r}")
    if bars == 0:
        return SCALE_NO_BARS
    if bars == 1:
        return SCALE_SINGLE_BAR
    mm = _finite(error_mm, "error_mm")
    pct = _finite(error_pct, "error_pct")
    if mm > _positive(limit_mm, "limit_mm") and pct > _positive(limit_pct, "limit_pct"):
        return SCALE_OVER
    return SCALE_WITHIN


def _distance(a, b) -> float:
    """Euclidean distance between two 3-tuples."""
    return math.sqrt(sum((a[i] - b[i]) ** 2 for i in range(3)))


def alignment_spread_mm(points, reference: str) -> dict:
    """Mean distance in mm from each chunk's alignment markers to the reference chunk's.

    Parameters:
        points: {chunk label: {marker label: (x, y, z)}} in world metres,
            alignment markers only.
        reference: the chunk label the others were placed onto.

    Returns:
        {chunk label: (spread_mm or None, markers matched)}; (None, 0) for the
        reference itself and for a chunk sharing no label with it.

    Raises:
        KeyError: when `reference` is not in `points`.
        ValueError, TypeError: for a coordinate that is not a finite number.

    Example:
        >>> alignment_spread_mm({"a": {"m": (0, 0, 0)}, "b": {"m": (0.003, 0.004, 0)}}, "a")
        {'a': (None, 0), 'b': (5.0, 1)}
    """
    if reference not in points:
        raise KeyError(f"reference chunk {reference!r} is not among the chunks")
    ref = points[reference]
    for label, markers in points.items():
        for name, xyz in markers.items():
            if len(xyz) != 3:
                raise ValueError(f"{label} marker {name!r} must have three coordinates")
            for value in xyz:
                _finite(value, f"{label} marker {name!r} coordinate")
    out = {}
    for label, markers in points.items():
        if label == reference:
            out[label] = (None, 0)
            continue
        shared = sorted(set(markers) & set(ref))
        if not shared:
            out[label] = (None, 0)
            continue
        mean_m = sum(_distance(markers[m], ref[m]) for m in shared) / len(shared)
        out[label] = (round(mean_m * MM_PER_M, 3), len(shared))
    return out
