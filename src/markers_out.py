"""
Module: markers_out.py
Purpose: The markers CSV for VIGIL: world files read, marker positions turned
    into orthomosaic pixels, marker kinds named, and the CSV written
    atomically with every text field quoted. Pure Python 3.9, no Metashape.
Inputs: a world file (.tfw or .jgw) beside a raster, and marker rows built
    inside Metashape (label, chunk and world coordinates).
Outputs: markers/<readable id>_markers.csv in the output folder.

A world file holds six numbers: A (pixel width), D and B (rotations, zero for
a north-up raster), E (pixel height, negative), and C, F (the centre of the
top-left pixel). The pixel origin used here is the top-left corner of the
top-left pixel, x to the right and y down, so ortho_x_px = (x - (C - A/2)) / A
and ortho_y_px = (y - (F - E/2)) / E.
"""
from __future__ import annotations

import csv
import io
import math
import re

from fileio import atomic_write_text

WORLD_FILE_VALUES = 6
SCALE_TARGET_LABEL = re.compile(r"^target \d+$")
KIND_SCALE = "scale"
KIND_ALIGNMENT = "alignment"
MARKER_COLUMNS = ("readable_id", "label", "kind", "ortho_x_px", "ortho_y_px",
                  "chunk_x", "chunk_y", "chunk_z", "world_x", "world_y", "world_z", "in_ortho")
PIXEL_DECIMALS = 3
COORD_DECIMALS = 6
HALF = 0.5


class MarkersError(ValueError):
    """A world file or a marker row that cannot be used, with the reason."""


def read_tfw(path) -> tuple:
    """Read the six numbers of a world file.

    Parameters:
        path: the world file path.

    Returns:
        (A, D, B, E, C, F) as floats.

    Raises:
        MarkersError: when the file cannot be read, holds anything but six
            numbers, or has a zero pixel size or a rotation (not north up).
    """
    try:
        with open(path, encoding="ascii") as handle:
            tokens = handle.read().split()
    except (OSError, UnicodeDecodeError) as exc:
        raise MarkersError(f"could not read the world file {path}: {exc}") from exc
    if len(tokens) != WORLD_FILE_VALUES:
        raise MarkersError(f"the world file {path} holds {len(tokens)} values, not {WORLD_FILE_VALUES}")
    try:
        values = tuple(float(t) for t in tokens)
    except ValueError as exc:
        raise MarkersError(f"the world file {path} holds text that is not a number: {exc}") from exc
    if not all(math.isfinite(v) for v in values):
        raise MarkersError(f"the world file {path} holds a value that is not finite")
    a, d, b, e = values[:4]
    if a == 0 or e == 0:
        raise MarkersError(f"the world file {path} has a zero pixel size")
    if d != 0 or b != 0:
        raise MarkersError(f"the world file {path} is rotated; Voyager 2 writes north-up rasters only")
    return values


def pixel_from_world(x, y, tfw) -> tuple:
    """The pixel position of world point (x, y) in the raster a world file describes.

    Parameters:
        x, y: world metres.
        tfw: the six values from read_tfw.

    Returns:
        (column, row) as floats, origin at the top-left corner of the
        top-left pixel.

    Example:
        >>> pixel_from_world(0.5, -0.5, (0.1, 0, 0, -0.1, 0.05, -0.05))
        (5.0, 5.0)
    """
    a, _d, _b, e, c, f = tfw
    return (x - (c - a * HALF)) / a, (y - (f - e * HALF)) / e


def marker_kind(label: str, scale_bar_labels=()) -> str:
    """"scale" for an end of one of the chunk's scale bars or a coded target ("target 1000"), else "alignment".

    The same rule as the manual edit's align_chunks.py, so the spread Voyager 2
    records is measured on the markers the manual edit aligned on: scale bar
    ends ("point 1" on the 2023 and 2024 spring bars) sit on different objects
    in each season and must never be matched across timepoints.
    """
    if label in set(scale_bar_labels) or SCALE_TARGET_LABEL.match(label or ""):
        return KIND_SCALE
    return KIND_ALIGNMENT


def _rounded(value, decimals: int) -> str:
    """A number rounded to `decimals` as text, or blank for None."""
    return "" if value is None else f"{round(float(value), decimals):.{decimals}f}"


def rows_with_pixels(readable_id: str, markers, tfw, width_px: int, height_px: int, scale_bar_labels=()) -> list:
    """Build the CSV rows of one chunk.

    Parameters:
        readable_id: the chunk label.
        markers: list of dicts with "label", "chunk" (x, y, z) or None and
            "world" (x, y, z) or None, as step2_export reads them.
        tfw: the orthomosaic world file values, or None when there is no
            orthomosaic (pixel columns then stay blank).
        width_px, height_px: the orthomosaic size for the in_ortho test.
        scale_bar_labels: labels of the markers that end the chunk's scale bars.

    Returns:
        A list of dicts keyed by MARKER_COLUMNS, text values.
    """
    rows = []
    for marker in markers:
        label = str(marker.get("label", ""))
        chunk_xyz = marker.get("chunk")
        world_xyz = marker.get("world")
        row = {"readable_id": readable_id, "label": label, "kind": marker_kind(label, scale_bar_labels),
               "ortho_x_px": "", "ortho_y_px": "", "in_ortho": "false"}
        for axis, index in (("x", 0), ("y", 1), ("z", 2)):
            row[f"chunk_{axis}"] = _rounded(chunk_xyz[index] if chunk_xyz else None, COORD_DECIMALS)
            row[f"world_{axis}"] = _rounded(world_xyz[index] if world_xyz else None, COORD_DECIMALS)
        if world_xyz and tfw:
            column, line = pixel_from_world(world_xyz[0], world_xyz[1], tfw)
            if 0 <= column < width_px and 0 <= line < height_px:
                row["ortho_x_px"] = _rounded(column, PIXEL_DECIMALS)
                row["ortho_y_px"] = _rounded(line, PIXEL_DECIMALS)
                row["in_ortho"] = "true"
        rows.append(row)
    return rows


def write_markers_csv(path, rows) -> int:
    """Write rows to `path` atomically, every field quoted, UTF-8.

    Parameters:
        path: destination CSV path; its folder is created.
        rows: dicts keyed by MARKER_COLUMNS.

    Returns:
        The number of rows written.

    Raises:
        MarkersError: when the folder or file cannot be written.
    """
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=MARKER_COLUMNS, quoting=csv.QUOTE_ALL)
    writer.writeheader()
    for row in rows:
        writer.writerow({k: row.get(k, "") for k in MARKER_COLUMNS})
    try:
        atomic_write_text(path, buffer.getvalue())
    except OSError as exc:
        raise MarkersError(f"could not write the markers CSV {path}: {exc}") from exc
    return len(rows)


def alignment_points(markers, scale_bar_labels=()) -> dict:
    """{marker label: world (x, y, z)} for the alignment markers with a position."""
    return {m["label"]: tuple(m["world"]) for m in markers
            if m.get("world") and marker_kind(m.get("label", ""), scale_bar_labels) == KIND_ALIGNMENT}
