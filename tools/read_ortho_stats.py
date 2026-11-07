#!/usr/bin/env python3
"""
Module: tools/read_ortho_stats.py
Purpose: Plain-Python (no bpy) half of the colour-management verification alongside
    tools/ortho_render_stats.py (T20261106, round 12): per-channel mean and 5th/50th/95th
    percentiles of a delivered survey's own orthomosaic, over valid (alpha != 0) pixels only,
    read read-only and downsampled via the TIFF's own built-in overview to a target width
    comparable to ortho_render_stats.py's own render, so both sides are weighted by ground area
    at a similar sampling density, never by raw texture-atlas pixel count (which also holds
    shaded crevices and vertical faces at equal per-texel weight). Values are brought to 0-255
    terms the same way every other colour comparison in this package's own history does.
Inputs: <ortho.tif> (a delivered orthomosaic, RGBA, any integer bit depth; read-only, never
    written to), <target_width_px> (the width to downsample to, via the file's own overview).
Outputs: one "RESULT {json}" line: {"valid_fraction", "valid_px", "total_px", "channels_255":
    [{"mean", "p5", "p50", "p95"}, ...]}.
Environment: needs rasterio and numpy; run under an environment that has them (this package's
    own test suite already needs rasterio for its DEM/orthomosaic fallback path, so the same one
    works here, e.g. the vicarius-tagfab conda env on this box).
"""
from __future__ import annotations

import json
import sys

import numpy as np
import rasterio


def ortho_channel_stats(path: str, target_width_px: int) -> dict:
    """{"valid_fraction", "valid_px", "total_px", "channels_255"}: `path`'s own per-channel mean
    and 5th/50th/95th percentiles in 0-255 terms, over pixels whose own alpha band is not zero,
    read at `target_width_px` wide (height follows the source's own aspect ratio) via the file's
    own built-in overview (average-resampled, never nearest-neighbour, so the downsample itself
    does not bias the statistics toward whichever single pixel a coarser sampling happened to land
    on). Raises whatever rasterio itself raises on a path that is not a readable raster.
    """
    with rasterio.open(path) as src:
        scale = target_width_px / src.width
        out_height = max(1, round(src.height * scale))
        data = src.read(out_shape=(src.count, out_height, target_width_px),
                        resampling=rasterio.enums.Resampling.average)

    rgb = data[:3].astype(np.float64)
    alpha = data[3]
    valid = alpha != 0
    total_px = int(valid.size)
    valid_px = int(valid.sum())
    max_value = np.iinfo(data.dtype).max if np.issubdtype(data.dtype, np.integer) else 1.0
    rgb255 = rgb / float(max_value) * 255.0

    channel_stats = []
    for channel in range(3):
        values = rgb255[channel][valid]
        channel_stats.append({
            "mean": float(values.mean()),
            "p5": float(np.percentile(values, 5)),
            "p50": float(np.percentile(values, 50)),
            "p95": float(np.percentile(values, 95)),
        })
    return {"valid_fraction": valid_px / total_px, "valid_px": valid_px, "total_px": total_px,
           "channels_255": channel_stats}


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(f"usage: {sys.argv[0]} <ortho.tif> <target_width_px>")
    path, target_width = sys.argv[1], int(sys.argv[2])
    print("RESULT " + json.dumps(ortho_channel_stats(path, target_width)))


if __name__ == "__main__":
    main()
