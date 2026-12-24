#!/usr/bin/env python3
"""
Module: tools/texture_tone_apply.py
Purpose: Apply one Voyager 2 survey's approved brightness and contrast
    correction (src/texture_tone.py) to its delivered texture pages and
    orthomosaic. Run as a subprocess under an interpreter that has numpy,
    tifffile and imagecodecs, because step2_export.py runs inside
    Metashape's own Python 3.9, which lacks tifffile. One curve is measured
    from the survey's texture pages (the orthomosaic is never measured; it
    only receives the same curve, so the two products of one survey keep one
    look) and applied, unchanged, to every texture page and to the
    orthomosaic. The file Metashape delivered is moved to
    _superseded/<stamp>/ under the output folder before the corrected copy
    is written at the original name, so the uncorrected original is kept
    (images are never deleted) and a reader of the output folder always
    finds the corrected file at the path the manifest and the registry
    record.
Inputs: --mtl (the survey's model .mtl, which names its texture pages in
    order), --ortho (the survey's delivered orthomosaic GeoTIFF; omitted
    when the survey has none, for example when Voyager 2 could not build
    one), --output-root (the Voyager 2 output folder the delivered files
    sit under, so a superseded file's position inside it can be kept),
    --tone-json (where to write the record), --threads (decoding and
    compression threads, 1 to texture_tone.MAX_THREADS).
Outputs: the adjusted texture pages and orthomosaic written over their
    delivered paths, with the originals moved under
    <output_root>/_superseded/<stamp>/ (same relative position); --tone-json
    written in every case the command line parses: {schema, written_at,
    mtl, ortho, tool, threads, before (the measured ToneStats), curve (the
    chosen ToneCurve), held_back (true when the curve changes nothing,
    which happens when a guard would otherwise be broken or the survey has
    no tonal range), pages (one record per corrected texture page), ortho
    (the corrected orthomosaic's record, or null when --ortho was not
    given), error (null on success, else the reason nothing more was
    corrected)}. Exit 0 when the survey was corrected start to finish
    (including a survey correctly held back by a guard, which still exits
    0: the curve was chosen, recorded and applied, even though applying it
    changes nothing); exit 1 when it could not be, with pages already
    corrected before the failure still listed in --tone-json, so a retry or
    a human can see exactly how far the survey got.
Environment: /home/bizon/anaconda3/envs/vicarius-vanguard/bin/python
    (numpy, tifffile, imagecodecs); run it at nice -n 19 beside other work.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional

import numpy as np

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import texture_tone as tt  # noqa: E402
from fileio import atomic_write_text  # noqa: E402

AST = timezone(timedelta(hours=-4))
EXIT_OK = 0
EXIT_FAILED = 1
TONE_SCHEMA = "voyager2-texture-tone/1"
SUPERSEDED_DIR = "_superseded"
STAMP_FORMAT = "%Y%m%d-%H%M%S"
CORRECTED_SUFFIX = ".colourcorrected.tmp"
GIT_REV_PARSE_TIMEOUT_S = 30

NOTE_WORDS = {
    "highlight_guard": "the brightest colours already reach white, so more brightness or contrast would clip them",
    "shadow_guard": "the darkest tones would be pushed to black",
    "no_flattening": "brightening the middle tones would have needed less contrast, which the correction never applies",
    "no_tonal_range": "the survey is one flat colour with no tonal range to correct",
    "exposure_minimum": f"the exposure sits at its lower limit of {tt.EXPOSURE_MIN_STOPS:+.0f} stops",
    "exposure_maximum": f"the exposure sits at its upper limit of {tt.EXPOSURE_MAX_STOPS:+.0f} stops",
    "contrast_minimum": f"the contrast sits at its lower limit of {tt.CONTRAST_MIN}",
    "contrast_maximum": f"the contrast sits at its upper limit of {tt.CONTRAST_MAX}",
}


def now_ast() -> str:
    """The current time as YYYY-MM-DD HH:MM AST."""
    return datetime.now(AST).strftime("%Y-%m-%d %H:%M AST")


def say(message: str) -> None:
    """Print one console line with the AST time first, flushed so a caller's log streams live."""
    print(f"{datetime.now(AST).strftime('%H:%M:%S')} AST {message}", flush=True)


def tool_commit() -> str:
    """The short commit of this clone, so tone.json says which code made it ("unknown" when git cannot say)."""
    try:
        done = subprocess.run(["git", "-C", str(SRC.parent), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True, timeout=GIT_REV_PARSE_TIMEOUT_S, check=False,
                              stdin=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return done.stdout.strip() if done.returncode == 0 and done.stdout.strip() else "unknown"


def correction_summary(curve: tt.ToneCurve) -> str:
    """One sentence on what the curve did, and what held it back, for the console."""
    reasons = [NOTE_WORDS[name] for name in curve.limited_by + curve.bounds_reached if name in NOTE_WORDS]
    if curve.is_identity:
        return "held back: " + ("; ".join(reasons) if reasons else "the survey already meets the targets")
    text = f"exposure {curve.exposure_stops:+.2f} stops, contrast {curve.contrast_factor:.3f}"
    return text + (f" (held back from fitting better because {'; '.join(reasons)})" if reasons else "")


def supersede(path: Path, output_root: Path, stamp: str) -> Path:
    """Move `path` to <output_root>/_superseded/<stamp>/<path's position under output_root>.

    Images are never deleted: a delivered file this tool replaces is moved
    here, in the same relative position, rather than removed.

    Returns:
        Where the file now lives.

    Raises:
        tt.ToneError: when `path` does not sit under `output_root`, or the
            move itself fails.
    """
    try:
        relative = path.resolve().relative_to(output_root.resolve())
    except ValueError as exc:
        raise tt.ToneError(f"{path} is not inside the output folder {output_root}, so it cannot be kept "
                           f"at _superseded/ there: {exc}") from exc
    destination = output_root / SUPERSEDED_DIR / stamp / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        shutil.move(str(path), str(destination))
    except OSError as exc:
        raise tt.ToneError(f"could not move {path} to {destination} to keep it: {exc}") from exc
    return destination


def correct_file(path: Path, lut: np.ndarray, output_root: Path, stamp: str, threads: int) -> dict:
    """Replace `path` with its curve-adjusted copy, keeping the delivered original under _superseded/.

    The adjusted copy is written to a temporary name beside `path` first
    (write_toned_tiff refuses to write over its own source), so a failure
    here leaves `path` exactly as Metashape delivered it: nothing is
    superseded and nothing at `path` changes unless the adjusted copy is
    already written whole and verified.

    Returns:
        {"path": the delivered path (unchanged), "superseded": where the
        original now lives, "bytes": the adjusted file's size}.

    Raises:
        tt.ToneError: when the adjusted copy cannot be written, or `path`
            cannot be moved aside.
    """
    temporary = path.with_name(path.name + CORRECTED_SUFFIX)
    written = tt.write_toned_tiff(path, temporary, lut, threads=threads)
    superseded = supersede(path, output_root, stamp)
    os.replace(temporary, path)
    return {"path": str(path), "superseded": str(superseded), "bytes": written["bytes"]}


def check_ortho_matches(ortho: Path, texture_full_scale: int, threads: int) -> None:
    """Refuse, before writing anything, an orthomosaic whose bit depth cannot share the texture pages' curve.

    Raises:
        tt.ToneError: naming both bit depths.
    """
    with tt.RasterReader(ortho, threads=threads) as reader:
        if reader.info.full_scale != texture_full_scale:
            texture_dtype = np.uint8 if texture_full_scale == tt.full_scale_of(np.uint8) else np.uint16
            raise tt.ToneError(f"the orthomosaic {ortho} holds {reader.info.dtype} samples but the texture "
                               f"pages hold {np.dtype(texture_dtype)}; a survey needs one bit depth to "
                               f"share one curve")


def write_tone_json(path: Path, record: dict) -> None:
    """Write `record` to `path` atomically, two-space indented."""
    atomic_write_text(path, json.dumps(record, indent=2) + "\n")


def build_parser() -> argparse.ArgumentParser:
    """The command line."""
    parser = argparse.ArgumentParser(description="Apply one Voyager 2 survey's approved brightness and "
                                                 "contrast correction to its delivered texture pages and, "
                                                 "when given, its orthomosaic, in place.")
    parser.add_argument("--mtl", required=True, help="the survey's model .mtl, naming its texture pages")
    parser.add_argument("--ortho", default="", help="the survey's delivered orthomosaic GeoTIFF; omitted "
                                                     "when the survey has none")
    parser.add_argument("--output-root", required=True, dest="output_root",
                        help="the Voyager 2 output folder the delivered files sit under")
    parser.add_argument("--tone-json", required=True, dest="tone_json",
                        help="where to write the correction record")
    parser.add_argument("--threads", type=int, default=tt.DEFAULT_THREADS,
                        help=f"decoding and compression threads, 1 to {tt.MAX_THREADS} "
                             f"(default {tt.DEFAULT_THREADS})")
    return parser


def run(mtl: Path, ortho: Optional[Path], output_root: Path, threads: int) -> dict:
    """Measure, choose and apply one survey's curve; the full tone.json record, error set on failure.

    Every step that already finished before a failure (pages already
    corrected) stays in the returned record's "pages" list.
    """
    record = {"schema": TONE_SCHEMA, "written_at": now_ast(), "mtl": str(mtl),
              "ortho": str(ortho) if ortho else None, "tool": {"file": str(Path(__file__).name),
              "commit": tool_commit()}, "threads": threads, "before": None, "curve": None,
              "held_back": None, "pages": [], "ortho_record": None, "error": None}
    try:
        if not mtl.is_file():
            raise tt.ToneError(f"the material file {mtl} is not there")
        if not output_root.is_dir():
            raise tt.ToneError(f"the output folder {output_root} is not there")
        pages = tt.texture_pages(mtl)
        say(f"measuring {len(pages)} texture pages")
        stats = tt.measure_pages(pages, threads=threads).stats()
        curve = tt.solve_tone(stats)
        record["before"], record["curve"], record["held_back"] = stats.as_dict(), curve.as_dict(), curve.is_identity
        say(correction_summary(curve))
        dtype = np.uint8 if stats.full_scale == tt.full_scale_of(np.uint8) else np.uint16
        lut = curve.lut(dtype)
        if ortho is not None:
            check_ortho_matches(ortho, stats.full_scale, threads)
        stamp = datetime.now(AST).strftime(STAMP_FORMAT)
        for page in pages:
            page_record = correct_file(page, lut, output_root, stamp, threads)
            record["pages"].append(page_record)
            say(f"corrected {page.name} ({page_record['bytes'] / 1e9:.2f} GB)")
        if ortho is not None:
            record["ortho_record"] = correct_file(ortho, lut, output_root, stamp, threads)
            say(f"corrected {ortho.name} ({record['ortho_record']['bytes'] / 1e9:.2f} GB)")
        else:
            say("no orthomosaic given; only the texture pages were corrected")
    except tt.ToneError as exc:
        record["error"] = str(exc)
        say(f"not corrected: {exc}")
    return record


def main(argv: Optional[list] = None) -> int:
    """Parse the command line, run the correction, always write --tone-json; return the exit code."""
    args = build_parser().parse_args(argv)
    mtl, output_root, tone_json = Path(args.mtl), Path(args.output_root), Path(args.tone_json)
    ortho = Path(args.ortho) if args.ortho else None
    try:
        threads = tt.check_threads(args.threads)
    except tt.ToneError as exc:
        write_tone_json(tone_json, {"schema": TONE_SCHEMA, "written_at": now_ast(), "mtl": str(mtl),
                                    "ortho": str(ortho) if ortho else None, "error": str(exc)})
        say(f"refused: {exc}")
        return EXIT_FAILED
    record = run(mtl, ortho, output_root, threads)
    write_tone_json(tone_json, record)
    return EXIT_OK if record["error"] is None else EXIT_FAILED


if __name__ == "__main__":
    sys.exit(main())
