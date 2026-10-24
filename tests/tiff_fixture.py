"""
Module: tests/tiff_fixture.py
Purpose: Write tiny TIFF and BigTIFF files with a real header and first image
    directory (and no pixel data), so tiff_check and the fake Metashape can be
    tested without GDAL or a real export.
Inputs: raster size, samples per pixel, sample format, tiling.
Outputs: the file at the given path.
"""
from __future__ import annotations

import struct

SHORT, LONG, LONG8 = 3, 4, 16


def write_tiff(path, width: int, height: int, samples: int = 4, bits: int = 16, sample_format: int = 1,
               tiled: bool = True, bigtiff: bool = True, order: str = "<") -> None:
    """Write a header plus one image directory describing a raster of the given shape.

    Parameters:
        path: destination.
        width, height: pixel size.
        samples: samples per pixel (4 for RGBA, 1 for a DEM).
        bits: bits per sample.
        sample_format: 1 unsigned integer, 3 floating point.
        tiled: write TileWidth and TileLength tags.
        bigtiff: BigTIFF (version 43) when True, classic TIFF (42) otherwise.
        order: "<" little endian (II) or ">" big endian (MM).
    """
    tags = [(256, LONG, width), (257, LONG, height), (258, SHORT, bits), (277, SHORT, samples),
            (339, SHORT, sample_format)]
    if tiled:
        tags += [(322, SHORT, 256), (323, SHORT, 256)]
    tags.sort()
    mark = b"II" if order == "<" else b"MM"
    if bigtiff:
        header = mark + struct.pack(order + "HHHQ", 43, 8, 0, 16)
        body = struct.pack(order + "Q", len(tags))
        for tag, kind, value in tags:
            code = "H" if kind == SHORT else "I"
            raw = struct.pack(order + code, value).ljust(8, b"\0")
            body += struct.pack(order + "HHQ", tag, kind, 1) + raw
        body += struct.pack(order + "Q", 0)
    else:
        header = mark + struct.pack(order + "HI", 42, 8)
        body = struct.pack(order + "H", len(tags))
        for tag, kind, value in tags:
            code = "H" if kind == SHORT else "I"
            raw = struct.pack(order + code, value).ljust(4, b"\0")
            body += struct.pack(order + "HHI", tag, kind, 1) + raw
        body += struct.pack(order + "I", 0)
    with open(path, "wb") as handle:
        handle.write(header + body)
