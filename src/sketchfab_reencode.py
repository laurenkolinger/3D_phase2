#!/usr/bin/env python3
"""
Module: src/sketchfab_reencode.py
Purpose: Re-encode one JPEG texture with Pillow, baseline, quality 92, no chroma subsampling
    (4:4:4): the Sketchfab processing-failure recovery's own fix (review T20261107). A model
    Sketchfab's own pipeline fails to process ("localStorage is not defined", Sketchfab's own
    error, seen on BPT_T5_2025_pbl) was traced to Metashape's own JPEG encoder, which bakes the
    texture at 4:2:0 chroma subsampling; the identical pixels, re-encoded this way, processed
    successfully on a real PUT re-upload. Runs under a Pillow-carrying interpreter
    (sketchfab.reencode_interpreter in config/voyager2_defaults.yaml), never the interpreter that
    runs src/run_phase2.py or tools/sketchfab_publish.py (neither carries Pillow); spawned as its
    own subprocess by sketchfab_lookup.rebuild_zip_with_reencoded_texture.
Inputs: sys.argv[1] the source JPEG path, sys.argv[2] the destination path (a new file; an
    existing one there is overwritten).
Outputs: sys.argv[2], a JPEG of the identical pixels at JPEG_QUALITY and JPEG_SUBSAMPLING.
Environment: needs Pillow; this module's own top-level import does not, so a caller can still
    report "not installed" in plain words rather than an import crash (see main's own except).
"""
from __future__ import annotations

import sys

JPEG_QUALITY = 92
JPEG_SUBSAMPLING = 0  # 4:4:4, no chroma subsampling: Lauren's own verified recovery setting,
                      # confirmed against BPT_T5_2025_pbl's own retry (review T20261107)


def reencode(src_path: str, dst_path: str) -> None:
    """Open src_path and save it to dst_path as a baseline JPEG at JPEG_QUALITY and
    JPEG_SUBSAMPLING; RGBA or another mode is flattened to RGB first (a JPEG carries no alpha).

    Raises:
        OSError: src_path cannot be opened, or dst_path cannot be written.
        ValueError: src_path is not a readable image.
    """
    from PIL import Image  # lazy: this module's own top-level import must not need Pillow
    with Image.open(src_path) as image:
        rgb = image.convert("RGB")
        rgb.save(dst_path, format="JPEG", quality=JPEG_QUALITY, subsampling=JPEG_SUBSAMPLING)


def main(argv=None) -> int:
    """Parse argv, re-encode, print one checkpoint line; a failure prints one line on stderr
    and returns a non-zero exit code, never a raised traceback (this runs as a subprocess whose
    caller reads stderr for the reason, not a Python traceback)."""
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 2:
        print("usage: sketchfab_reencode.py <source.jpg> <destination.jpg>", file=sys.stderr)
        return 2
    src_path, dst_path = argv
    try:
        reencode(src_path, dst_path)
    except ImportError as exc:
        print(f"sketchfab_reencode.py: Pillow is not installed on this interpreter: {exc}", file=sys.stderr)
        return 1
    except (OSError, ValueError) as exc:
        print(f"sketchfab_reencode.py: {src_path} could not be re-encoded to {dst_path}: {exc}", file=sys.stderr)
        return 1
    print(f"Step complete: {src_path} re-encoded to {dst_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
