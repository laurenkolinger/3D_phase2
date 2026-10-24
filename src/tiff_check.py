"""
Module: tiff_check.py
Purpose: Prove an exported orthomosaic or DEM is the one-file BigTIFF Voyager 2
    promises before it is recorded: read only the header and the first image
    file directory, never the pixels. Pure Python 3.9 (struct), so it runs
    inside Metashape and in the tests.
Inputs: a GeoTIFF path, or a product folder and the expected raster size.
Outputs: a summary dict; a TiffCheckError naming the rule that failed.
"""
from __future__ import annotations

import glob
import os
import struct

BYTE_ORDERS = {b"II": "<", b"MM": ">"}
CLASSIC_VERSION = 42
BIGTIFF_VERSION = 43
BIGTIFF_OFFSET_SIZE = 8
HEADER_BYTES = 16
# A first image file directory holding more entries than this is not a
# Metashape export; refusing it bounds the read on a hostile file.
MAX_IFD_ENTRIES = 4096

TAG_IMAGE_WIDTH = 256
TAG_IMAGE_LENGTH = 257
TAG_BITS_PER_SAMPLE = 258
TAG_SAMPLES_PER_PIXEL = 277
TAG_TILE_WIDTH = 322
TAG_TILE_LENGTH = 323
TAG_SAMPLE_FORMAT = 339
WANTED_TAGS = (TAG_IMAGE_WIDTH, TAG_IMAGE_LENGTH, TAG_BITS_PER_SAMPLE, TAG_SAMPLES_PER_PIXEL,
               TAG_TILE_WIDTH, TAG_TILE_LENGTH, TAG_SAMPLE_FORMAT)
# TIFF field types this reader understands: BYTE, SHORT, LONG, LONG8.
TYPE_FORMATS = {1: ("B", 1), 3: ("H", 2), 4: ("I", 4), 16: ("Q", 8)}
SAMPLE_FORMAT_UINT = 1
SAMPLE_FORMAT_FLOAT = 3

KIND_ORTHO = "ortho"
KIND_DEM = "dem"
ORTHO_SAMPLES = 4           # red, green, blue and the alpha mask
DEM_SAMPLES = 1
SIZE_TOLERANCE_PX = 1


class TiffCheckError(ValueError):
    """An exported raster broke one of the one-file BigTIFF rules; the message names it."""


def _read_exact(handle, count: int, what: str) -> bytes:
    """Read exactly `count` bytes or raise TiffCheckError naming `what`."""
    data = handle.read(count)
    if len(data) != count:
        raise TiffCheckError(f"the file ends inside the {what}")
    return data


def _entry_value(order: str, field_type: int, count: int, raw: bytes, handle, inline_size: int):
    """The first value of one IFD entry, following its offset when it does not fit inline."""
    if field_type not in TYPE_FORMATS or count < 1:
        return None
    code, size = TYPE_FORMATS[field_type]
    if count * size <= inline_size:
        return struct.unpack(order + code, raw[:size])[0]
    offset = struct.unpack(order + ("Q" if inline_size == 8 else "I"), raw[:inline_size])[0]
    here = handle.tell()
    handle.seek(offset)
    value = struct.unpack(order + code, _read_exact(handle, size, "a tag value"))[0]
    handle.seek(here)
    return value


def _read_ifd(handle, order: str, bigtiff: bool, offset: int) -> dict:
    """{tag: first value} for the wanted tags of the image file directory at `offset`."""
    count_code, count_size, entry_size, inline = ("Q", 8, 20, 8) if bigtiff else ("H", 2, 12, 4)
    handle.seek(offset)
    entries = struct.unpack(order + count_code, _read_exact(handle, count_size, "directory count"))[0]
    if entries < 1 or entries > MAX_IFD_ENTRIES:
        raise TiffCheckError(f"the first image directory claims {entries} entries")
    tags = {}
    for _ in range(entries):
        entry = _read_exact(handle, entry_size, "directory entry")
        if bigtiff:
            tag, field_type, count = struct.unpack(order + "HHQ", entry[:12])
            raw = entry[12:20]
        else:
            tag, field_type, count = struct.unpack(order + "HHI", entry[:8])
            raw = entry[8:12]
        if tag in WANTED_TAGS:
            tags[tag] = _entry_value(order, field_type, count, raw, handle, inline)
    return tags


def bigtiff_summary(path) -> dict:
    """Read a TIFF header and its first image directory.

    Parameters:
        path: the raster.

    Returns:
        {"path", "size_bytes", "byte_order", "bigtiff", "width", "height",
        "samples_per_pixel", "bits_per_sample", "sample_format", "tiled",
        "tile_width", "tile_height"}.

    Raises:
        TiffCheckError: for a missing or empty file, a file that is not a
            TIFF, or a header or directory that cannot be read.
    """
    try:
        size = os.path.getsize(path)
    except OSError as exc:
        raise TiffCheckError(f"{path} cannot be read: {exc}") from exc
    if size == 0:
        raise TiffCheckError(f"{path} is empty")
    try:
        with open(path, "rb") as handle:
            head = _read_exact(handle, min(HEADER_BYTES, size), "header")
            order = BYTE_ORDERS.get(head[:2])
            if order is None or len(head) < 8:
                raise TiffCheckError(f"{path} is not a TIFF (no II or MM byte order mark)")
            version = struct.unpack(order + "H", head[2:4])[0]
            if version == BIGTIFF_VERSION:
                if len(head) < HEADER_BYTES:
                    raise TiffCheckError(f"{path} ends inside the BigTIFF header")
                offset_size, _zero, first = struct.unpack(order + "HHQ", head[4:16])
                if offset_size != BIGTIFF_OFFSET_SIZE:
                    raise TiffCheckError(f"{path} has a BigTIFF offset size of {offset_size}")
            elif version == CLASSIC_VERSION:
                first = struct.unpack(order + "I", head[4:8])[0]
            else:
                raise TiffCheckError(f"{path} has TIFF version {version}, neither 42 nor 43")
            if first < 8 or first >= size:
                raise TiffCheckError(f"{path} points its first image directory outside the file")
            tags = _read_ifd(handle, order, version == BIGTIFF_VERSION, first)
    except OSError as exc:
        raise TiffCheckError(f"{path} cannot be read: {exc}") from exc
    except struct.error as exc:
        raise TiffCheckError(f"{path} has a header that cannot be decoded: {exc}") from exc
    return {
        "path": str(path), "size_bytes": size, "byte_order": head[:2].decode("ascii"),
        "bigtiff": version == BIGTIFF_VERSION, "width": tags.get(TAG_IMAGE_WIDTH),
        "height": tags.get(TAG_IMAGE_LENGTH), "samples_per_pixel": tags.get(TAG_SAMPLES_PER_PIXEL, 1),
        "bits_per_sample": tags.get(TAG_BITS_PER_SAMPLE),
        "sample_format": tags.get(TAG_SAMPLE_FORMAT, SAMPLE_FORMAT_UINT),
        "tiled": TAG_TILE_WIDTH in tags, "tile_width": tags.get(TAG_TILE_WIDTH),
        "tile_height": tags.get(TAG_TILE_LENGTH),
    }


def _near(actual, expected) -> bool:
    """True when two pixel counts differ by at most SIZE_TOLERANCE_PX."""
    return actual is not None and abs(int(actual) - int(expected)) <= SIZE_TOLERANCE_PX


def check_product(tif_path, kind: str, expected_width: int, expected_height: int) -> dict:
    """Apply every one-file BigTIFF rule to one exported product.

    Parameters:
        tif_path: the exported .tif; its folder must hold no other .tif.
        kind: "ortho" or "dem".
        expected_width, expected_height: the grid size in pixels.

    Returns:
        The bigtiff_summary of the file.

    Raises:
        TiffCheckError: naming the first rule that failed (one file, no block
            sibling, BigTIFF, size, tiled, samples, float DEM).
        ValueError: for an unknown kind.
    """
    if kind not in (KIND_ORTHO, KIND_DEM):
        raise ValueError(f"kind must be {KIND_ORTHO!r} or {KIND_DEM!r}, got {kind!r}")
    folder = os.path.dirname(os.path.abspath(tif_path))
    stem = os.path.splitext(os.path.basename(tif_path))[0]
    tifs = sorted(glob.glob(os.path.join(glob.escape(folder), "*.tif")))
    blocks = [t for t in tifs if os.path.basename(t).startswith(stem + "-")]
    if blocks:
        raise TiffCheckError(f"{tif_path} was split into blocks: {os.path.basename(blocks[0])} sits beside it")
    if tifs != [os.path.abspath(tif_path)]:
        raise TiffCheckError(f"{folder} must hold exactly one .tif, found {len(tifs)}")
    summary = bigtiff_summary(tif_path)
    if not summary["bigtiff"]:
        raise TiffCheckError(f"{tif_path} is a classic TIFF, not a BigTIFF")
    if not (_near(summary["width"], expected_width) and _near(summary["height"], expected_height)):
        raise TiffCheckError(f"{tif_path} is {summary['width']} by {summary['height']} pixels; "
                             f"the grid is {expected_width} by {expected_height}")
    if not summary["tiled"]:
        raise TiffCheckError(f"{tif_path} is not tiled")
    want = ORTHO_SAMPLES if kind == KIND_ORTHO else DEM_SAMPLES
    if summary["samples_per_pixel"] != want:
        raise TiffCheckError(f"{tif_path} has {summary['samples_per_pixel']} samples per pixel, not {want}")
    if kind == KIND_DEM and summary["sample_format"] != SAMPLE_FORMAT_FLOAT:
        raise TiffCheckError(f"{tif_path} does not hold floating point elevations")
    return summary
