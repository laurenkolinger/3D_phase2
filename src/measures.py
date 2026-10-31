"""
Module: measures.py
Purpose: The two judgements Voyager 2 records about a timepoint: the scale
    class of its re-measured scale bars against the manual edit limits, and
    the alignment spread between its alignment markers and the same markers
    on the reference timepoint. Pure arithmetic with no Metashape import, so
    it runs inside Metashape's Python 3.9 and in the test suite alike.
Inputs: scale bar counts and errors, the limits in force, and marker
    positions in the chunk world frame (metres after the manual edit
    placement).
Outputs: class strings and spread tuples.
"""
from __future__ import annotations

import math

SCALE_WITHIN = "within_limits"
SCALE_OVER = "over_limits"
SCALE_SINGLE_BAR = "single_bar"
SCALE_NO_BARS = "no_bars"
SCALE_CLASSES = (SCALE_WITHIN, SCALE_OVER, SCALE_SINGLE_BAR, SCALE_NO_BARS)

MM_PER_M = 1000.0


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
