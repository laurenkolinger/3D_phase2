"""
Module: raster_extent.py
Purpose: Where one exported raster sits in the chunk world frame, read from
    the world file the export wrote: its extent (left, top, right, bottom)
    and its pixel size. Voyager 2 exports every survey's DEM and
    orthomosaic on the grid Metashape built for that survey, with no region
    and no resolution of its own, so the world file the export wrote is the
    record of that grid; this module reads it and refuses one that is not a
    north-up grid of square pixels at the resolution Metashape built. Pure
    Python 3.9, no Metashape, so it runs inside Metashape and in the tests.
Inputs: the six world-file values (markers_out.read_tfw), the raster size in
    pixels (from the TIFF header, tiff_check), and the built asset's pixel
    size.
Outputs: Extent values, and plain dicts of them for the facts and the
    manifest.

A world file holds A (pixel width), D and B (rotations, zero for a north-up
raster), E (pixel height, negative) and C, F (the centre of the top-left
pixel). The extent's left and top are the top-left pixel's outer corner,
C - A/2 and F - E/2; right and bottom follow from the raster's size.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

# Refuse to export a raster larger than this many pixels: at 16-bit RGBA and
# the LZW ratio the spike measured (8.6 bytes per pixel with overviews) it
# would be about 170 GB, beyond anything a transect should produce. The
# largest MRS_T1 orthomosaic is 2.99 billion pixels.
MAX_RASTER_PIXELS = 20_000_000_000
# A world file whose pixel height differs from its width by more than this
# fraction is not a grid of square pixels.
SQUARE_PIXEL_REL_TOLERANCE = 1e-9
# The exported pixel size may differ from the built one by float noise only.
BUILT_RESOLUTION_REL_TOLERANCE = 1e-9
WORLD_FILE_VALUES = 6
HALF = 0.5
MM_PER_M = 1000.0


class ExtentError(ValueError):
    """A raster whose world file or size cannot be placed, with the reason."""


@dataclass(frozen=True)
class Extent:
    """One raster's footprint in the chunk world frame (metres when the survey is scaled).

    top is the larger y; pixel_size is the side of one square pixel.
    """

    left: float
    top: float
    right: float
    bottom: float
    pixel_size: float
    width_px: int
    height_px: int

    def as_dict(self) -> dict:
        """{left, top, right, bottom}, the shape the facts and the manifest carry."""
        return {"left": self.left, "top": self.top, "right": self.right, "bottom": self.bottom}


def _pixels(value, what: str) -> int:
    """`value` as a pixel count above zero; bool, float and text are refused."""
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ExtentError(f"{what} must be a whole number of pixels above zero, got {value!r}")
    return value


def extent_from_world(tfw, width_px, height_px) -> Extent:
    """The extent of a raster of `width_px` by `height_px` placed by world file values `tfw`.

    Parameters:
        tfw: (A, D, B, E, C, F) as floats, the order a world file holds them.
        width_px, height_px: the raster's size in pixels.

    Returns:
        The Extent, left and top at the top-left pixel's outer corner.

    Raises:
        ExtentError: for anything but six finite numbers, a rotation term, a
            pixel width that is not positive or a pixel height that is not
            negative, pixels that are not square, or a size that is not a
            positive whole number.

    Example:
        >>> extent_from_world((0.5, 0, 0, -0.5, 10.25, 20.75), 4, 2).as_dict()
        {'left': 10.0, 'top': 21.0, 'right': 12.0, 'bottom': 20.0}
    """
    if len(tfw) != WORLD_FILE_VALUES:
        raise ExtentError(f"a world file holds {WORLD_FILE_VALUES} values, got {len(tfw)}")
    values = []
    for value in tfw:
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ExtentError(f"a world file value must be a finite number, got {value!r}")
        values.append(float(value))
    a, d, b, e, c, f = values
    if d != 0 or b != 0:
        raise ExtentError(f"the world file is rotated (D {d}, B {b}); Voyager 2 exports north-up rasters only")
    if a <= 0 or e >= 0:
        raise ExtentError(f"the world file is not north up: pixel width {a} must be positive and height {e} negative")
    if abs(-e - a) > SQUARE_PIXEL_REL_TOLERANCE * a:
        raise ExtentError(f"the world file's pixels are not square ({a} by {-e})")
    width, height = _pixels(width_px, "the raster width"), _pixels(height_px, "the raster height")
    left, top = c - a * HALF, f - e * HALF
    return Extent(left=left, top=top, right=left + width * a, bottom=top + height * e, pixel_size=a,
                  width_px=width, height_px=height)


def check_built_resolution(exported_m: float, built_m: float, what: str) -> None:
    """Refuse an export whose pixel size is not the one Metashape built.

    Parameters:
        exported_m: the pixel size the export's world file gives, metres.
        built_m: the built asset's resolution, metres.
        what: the raster, for the sentence ("the orthomosaic of MRS_T1_2024ann").

    Raises:
        ExtentError: when either is not a positive number, or they differ by
            more than BUILT_RESOLUTION_REL_TOLERANCE of the built size.
    """
    for name, value in (("the exported pixel size", exported_m), ("the built resolution", built_m)):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ExtentError(f"{name} of {what} must be a positive number, got {value!r}")
    if abs(exported_m - built_m) > BUILT_RESOLUTION_REL_TOLERANCE * built_m:
        raise ExtentError(f"{what} was built at {built_m * MM_PER_M:.6f} mm per pixel but exported at "
                          f"{exported_m * MM_PER_M:.6f} mm; Voyager 2 exports at exactly the built resolution")


def check_raster_pixels(width_px, height_px, what: str) -> int:
    """The pixel count of a raster about to be exported, refused above MAX_RASTER_PIXELS.

    Raises:
        ExtentError: for a size that is not a positive whole number, or a
            raster over the cap, with its size in the sentence.
    """
    width, height = _pixels(width_px, f"the width of {what}"), _pixels(height_px, f"the height of {what}")
    if width * height > MAX_RASTER_PIXELS:
        raise ExtentError(f"{what} is {width} by {height} pixels, over the {MAX_RASTER_PIXELS:,} pixel limit; "
                          f"set orthomosaic.resolution_mm in the Voyager 2 parameters")
    return width * height
