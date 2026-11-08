"""
Module: sketchfab_copy.py
Purpose: Build a Sketchfab-ready copy of one Voyager 2 survey's delivered,
    colour-corrected textured OBJ, and publish it to Sketchfab. Runs inside
    Metashape's own Python 3.9, in a temporary chunk of an already-open
    document: importModel brings in the delivered OBJ as model A, carrying
    the survey's corrected texture pages unchanged; a copy, model B, is
    decimated to sketchfab.max_faces, given one UV page at
    sketchfab.texture_size_px, and textured by baking A's pixels onto that
    new layout (buildTexture's source_data=ModelData, source_asset=A's key,
    transfer_texture=True), never from the photos, which would rebuild the
    texture uncorrected and undo Voyager 2's one brightness and contrast
    correction. A and B are then rendered from three matching camera views
    (compare_rendered_views; docs/adr/0008) and compared as a viewer would
    see them, before anything is zipped or published; a fail writes the
    record and stops there. The earlier texel-weighted comparison
    (compare_exported_colour) is kept in the same record as information
    only: it is biased by how each UV layout spends its texels, which once
    produced a false refusal on a real survey whose rendered appearance in
    fact matched. The temporary chunk is removed before the caller saves
    the project either way.

    Two callers: step2_export.py's step_sketchfab imports this module
    directly and calls run_sketchfab_copy() on the document it already has
    open (no subprocess: Metashape's own Chunk, Model and Document objects
    cannot cross a process boundary); tools/sketchfab_publish.py (the
    retroactive tool, an ordinary Python process) instead launches this
    file's own main() under a fresh headless Metashape, passing a plan JSON
    naming an OBJ already on local disk, with no running document of its
    own to join.
Inputs: a plan dict (see PLAN_KEYS) carrying the delivered OBJ path, the
    output folder, the readable id, the validated sketchfab parameter block
    (config/voyager2_defaults.yaml's sketchfab: section, via params.py), a
    title/description/tags for Sketchfab, and whether to publish at all
    (the retroactive tool's --dry-run sets this false). The Sketchfab API
    token, when publishing, is read from the environment variable
    SKETCHFAB_TOKEN_ENV, never from the plan, a command line argument, or a
    log line (Lauren's rule: the token travels only in an environment
    variable).
Outputs: sketchfab/<readable_id>/<readable_id>_sketchfab.{obj,mtl,jpg} and
    a .zip of the three, plus <readable_id>_colour_check.json recording the
    comparison, all under the plan's output folder; the function's own
    return dict (see run_sketchfab_copy) carries everything a caller needs
    to record (faces, texture size, the colour check, and, once published,
    the upload time and the exact title published under). The Sketchfab
    uid and page URL are never resolved
    here: Metashape's own embedded Python has no ssl module, so no https://
    call can run inside it; the ordinary-Python caller resolves them with
    src/sketchfab_lookup.py once this process (or step2_export.py's own
    Metashape child) has exited. Never raises for an anticipated failure (a
    missing OBJ, a colour check failure, a missing or rejected token, a
    Sketchfab API error): every one becomes result["error"] or a
    non-publishing result["note"], so step2_export.py's caller can fold it
    into a note rather than failing the survey, and this file's own CLI can
    still always write its result JSON and report a plain exit code.

Verified against the real Metashape 2.2.2 Python API (introspection on this
machine, no project data needed; see this module's own call sites for the
exact signature pinned at each one). Three places where the brief's words
and the real API differ, found that way:
  - there is no Document.publishData; the real call is Chunk.publishData,
    with no way to name which of a chunk's several models to publish, so
    it (like buildUV and buildTexture below) acts on chunk.model, which
    this module always sets to B before calling any of the three.
  - buildTexture's source argument is named source_asset (an integer model
    key), not source_model, and takes DataSource.ModelData (not the
    ImagesData default) to source pixels from another model in the chunk
    rather than from the photos.
  - decimateModel, buildUV and buildTexture are Chunk methods, not Model
    methods even though Metashape.Model happens to expose attributes of
    the same names (unbound on that class); this module always calls them
    on the chunk.
"""
from __future__ import annotations

import argparse
import array
import json
import math
import os
import shutil
import sys
import zipfile
from datetime import datetime, timedelta, timezone
from typing import Optional

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from fileio import atomic_write_text  # noqa: E402

AST = timezone(timedelta(hours=-4))
EXIT_OK = 0
EXIT_FAILED = 1
PLAN_KEYS = ("readable_id", "obj_path", "output_folder", "settings", "publish", "title", "description", "tags")

# -- where the Sketchfab API token travels ---------------------------------------------------
# Lauren's rule: the token reaches this process only through this environment variable, never a
# command-line argument, a log line, or the plan JSON. Checked by grepping every file a build
# writes: tests/test_sketchfab_copy_pipeline.py's
# test_the_token_never_appears_in_any_file_this_module_writes and
# tests/test_sketchfab_publish_tool.py's test_the_token_never_appears_in_the_plan_or_the_log.
SKETCHFAB_TOKEN_ENV = "VICARIUS_SKETCHFAB_TOKEN"

# -- the colour check: pure Python, no numpy ---------------------------------------------------
# Metashape's own Image.open() decodes any TIFF or JPEG this module reads, at any bit depth or
# band count, so the Python side here only ever touches a flat byte buffer of known width,
# height, channel count and sample type; a single pass with the stdlib array module and a
# 256- or 65536-entry count table (the same cumulative-histogram percentile technique
# src/texture_tone.py uses with numpy, reimplemented here without it) computes the mean and
# percentiles with no sort and no numpy import, so this module stays importable, and testable,
# without numpy ever being installed.
COLOUR_SAMPLES = 3                       # red, green, blue
ALPHA_SAMPLES = 4                        # red, green, blue, alpha
SUPPORTED_CHANNEL_COUNTS = (COLOUR_SAMPLES, ALPHA_SAMPLES)
FULL_SCALE_U8 = 255
FULL_SCALE_U16 = 65535
SUPPORTED_FULL_SCALES = (FULL_SCALE_U8, FULL_SCALE_U16)
TYPECODE_OF_FULL_SCALE = {FULL_SCALE_U8: "B", FULL_SCALE_U16: "H"}
BYTES_PER_SAMPLE = {FULL_SCALE_U8: 1, FULL_SCALE_U16: 2}
# A texel is empty atlas padding when its brightest colour channel is at or below this fraction
# of full scale (texture_tone.py's own BACKGROUND_MAX_FRACTION, the same value, reimplemented
# here so this module never has to import texture_tone, which imports numpy unconditionally).
BACKGROUND_MAX_FRACTION = 2.0 / 255.0
# The comparison is always made on this common scale, so a 16-bit source and an 8-bit JPEG
# export can be held to one tolerance; the colour check record names which side was rescaled.
COMPARISON_FULL_SCALE = 255
PERCENTILES = (5, 50, 95)
# Lauren's tolerances: no channel's mean may differ by more than 2 of 255 levels, and no
# percentile by more than 4, between A's corrected pages and B's exported texture.
MEAN_TOLERANCE_LEVELS = 2.0
PERCENTILE_TOLERANCE_LEVELS = 4.0

# -- Metashape calls: constants pinned by introspection (see module docstring) -----------------
UV_PAGE_COUNT = 1                        # "one page" (the brief): buildUV's page_count
# A zip over sketchfab.max_upload_mb is rebuilt at a smaller face count, up to this many tries,
# before the survey is refused with a reason (the brief's "named step, at most 3 tries").
ZIP_SIZE_RETRY_MAX_TRIES = 3
ZIP_SIZE_RETRY_FACE_FACTOR = 0.6         # each retry's face target: 60 percent of the one before
MIN_RETRY_FACE_COUNT = 1000              # never retry down past a mesh this coarse
COLOUR_CHECK_SUFFIX = "_colour_check.json"  # review Note J: the promised record, beside the zip
SKETCHFAB_TOKEN_REDACTED = "<sketchfab-token-redacted>"  # review D6
# The REST lookup that once lived here (the Sketchfab API, urllib, SKETCHFAB_ME_MODELS_URL,
# SKETCHFAB_PAGE_URL, find_uploaded_model and its own constants) moved to src/sketchfab_lookup.py:
# Metashape's own embedded Python has no ssl module, so no https:// call can run from inside it
# ("unknown url type: https", found running this feature for real). This module, loaded by
# Metashape, must never import urllib for that reason
# (tests/test_sketchfab_copy_pipeline.py's own test_sketchfab_copy_never_imports_urllib guards
# it); sketchfab_lookup.py, loaded only by the ordinary-Python callers
# (tools/sketchfab_publish.py, src/run_phase2.py), does the lookup once
# Metashape has already exited.


class SketchfabCopyError(RuntimeError):
    """A step that cannot continue; the message says what and why."""


# == the colour check: pure Python, no numpy ====================================================

def background_threshold(full_scale: int) -> int:
    """The brightest-channel value at or below which a texel counts as empty atlas padding."""
    return int(round(full_scale * BACKGROUND_MAX_FRACTION))


def _check_full_scale(full_scale: int, where: str) -> None:
    """Raise SketchfabCopyError unless full_scale is 255 or 65535."""
    if full_scale not in SUPPORTED_FULL_SCALES:
        raise SketchfabCopyError(f"{where}: samples must be 8- or 16-bit (255 or 65535 full scale), "
                                  f"got full_scale {full_scale!r}")


def page_histograms(raw: bytes, width: int, height: int, channels: int, full_scale: int, where: str) -> dict:
    """Per-channel counts of every non-empty texel of one decoded image.

    Parameters:
        raw: the flat sample buffer (Metashape.Image.tostring(), or an
            equivalent bytes object in a test), row-major, channels
            interleaved, native byte order, full_scale's own width.
        width, height, channels: the image's own shape; channels must be 3
            (RGB) or 4 (RGBA).
        full_scale: 255 or 65535, the sample range raw is encoded at.
        where: the file or page name, for an error message.
    Returns:
        {"full_scale", "total", "valid", "r": [count per value], "g": [...],
        "b": [...]}; "total" is every texel read, "valid" the ones that are
        not empty background (background_threshold, plus alpha > 0 when
        channels is 4).
    Raises:
        SketchfabCopyError: for an unsupported full_scale or channel count,
            or a buffer whose length does not match width, height, channels
            and full_scale.
    """
    _check_full_scale(full_scale, where)
    if channels not in SUPPORTED_CHANNEL_COUNTS:
        raise SketchfabCopyError(f"{where}: {channels} channels; only RGB (3) or RGBA (4) are read")
    typecode = TYPECODE_OF_FULL_SCALE[full_scale]
    expected_bytes = width * height * channels * BYTES_PER_SAMPLE[full_scale]
    if len(raw) != expected_bytes:
        raise SketchfabCopyError(f"{where}: {len(raw)} bytes do not make a {width} by {height}, {channels}-channel "
                                  f"image at {full_scale + 1} levels (expected {expected_bytes} bytes)")
    samples = array.array(typecode)
    samples.frombytes(raw)
    red, green, blue = samples[0::channels], samples[1::channels], samples[2::channels]
    threshold = background_threshold(full_scale)
    bins = full_scale + 1
    red_hist, green_hist, blue_hist = [0] * bins, [0] * bins, [0] * bins
    valid = 0
    if channels == ALPHA_SAMPLES:
        alpha = samples[3::channels]
        for r, g, b, a in zip(red, green, blue, alpha):
            if a > 0 and (r > threshold or g > threshold or b > threshold):
                red_hist[r] += 1
                green_hist[g] += 1
                blue_hist[b] += 1
                valid += 1
    else:
        for r, g, b in zip(red, green, blue):
            if r > threshold or g > threshold or b > threshold:
                red_hist[r] += 1
                green_hist[g] += 1
                blue_hist[b] += 1
                valid += 1
    return {"full_scale": full_scale, "total": len(red), "valid": valid, "r": red_hist, "g": green_hist,
            "b": blue_hist}


def merge_histograms(pages: list, where: str) -> dict:
    """Sum a survey's per-page histograms into one, weighting each page by its own valid count.

    Summing the counts before computing the mean or a percentile is exactly
    "weighted by non-empty pixel count": a page with more valid texels
    naturally contributes more to the pooled total than a page with fewer,
    with no separate weighting formula needed.

    Raises:
        SketchfabCopyError: for an empty list, or pages that disagree on
            full_scale (a survey's texture pages share one bit depth).
    """
    if not pages:
        raise SketchfabCopyError(f"{where}: no page to measure")
    full_scale = pages[0]["full_scale"]
    merged = {"full_scale": full_scale, "total": 0, "valid": 0, "r": [0] * (full_scale + 1),
              "g": [0] * (full_scale + 1), "b": [0] * (full_scale + 1)}
    for index, page in enumerate(pages):
        if page["full_scale"] != full_scale:
            raise SketchfabCopyError(f"{where}: page {index} is {page['full_scale'] + 1}-level, page 0 is "
                                      f"{full_scale + 1}-level; a survey's pages must share one bit depth")
        merged["total"] += page["total"]
        merged["valid"] += page["valid"]
        for channel in ("r", "g", "b"):
            bucket = merged[channel]
            for value, count in enumerate(page[channel]):
                if count:
                    bucket[value] += count
    return merged


def channel_mean_255(histogram: list, full_scale: int) -> float:
    """The mean of one channel's histogram, rescaled to COMPARISON_FULL_SCALE (0 to 255).

    Raises:
        SketchfabCopyError: when the histogram holds no texel (every texel
            of every page was empty background).
    """
    total_count = sum(histogram)
    if total_count <= 0:
        raise SketchfabCopyError("no non-empty texel to measure a mean from")
    weighted_sum = sum(value * count for value, count in enumerate(histogram) if count)
    return (weighted_sum / total_count) * (COMPARISON_FULL_SCALE / full_scale)


def channel_percentile_255(histogram: list, full_scale: int, percentile: float) -> float:
    """The smallest value whose cumulative share reaches `percentile`, rescaled to 0 to 255.

    The same "inverted_cdf" rule texture_tone.histogram_percentile uses
    with numpy's cumsum and searchsorted, written here as one pass with a
    running total, so no numpy and no sort of the texels themselves is
    needed.

    Raises:
        SketchfabCopyError: for a percentile outside 0 to 100, or an empty histogram.
    """
    if not 0.0 <= percentile <= 100.0:
        raise SketchfabCopyError(f"percentile must be from 0 to 100, got {percentile!r}")
    total_count = sum(histogram)
    if total_count <= 0:
        raise SketchfabCopyError("no non-empty texel to measure a percentile from")
    rank = max(percentile / 100.0 * total_count, 1e-9)
    cumulative = 0
    for value, count in enumerate(histogram):
        cumulative += count
        if cumulative >= rank:
            return value * (COMPARISON_FULL_SCALE / full_scale)
    return (len(histogram) - 1) * (COMPARISON_FULL_SCALE / full_scale)


def _channel_comparison(a_hist: list, a_scale: int, b_hist: list, b_scale: int) -> dict:
    """One channel's mean and percentile comparison between A (pooled) and B, both on 0 to 255.

    Returns:
        {"mean_a", "mean_b", "mean_diff", "p5_a", "p5_b", "p5_diff", ... for
        every entry of PERCENTILES}, every value rounded to 3 decimals.
    """
    record = {}
    mean_a, mean_b = channel_mean_255(a_hist, a_scale), channel_mean_255(b_hist, b_scale)
    record.update(mean_a=round(mean_a, 3), mean_b=round(mean_b, 3), mean_diff=round(abs(mean_a - mean_b), 3))
    for pct in PERCENTILES:
        a_value = channel_percentile_255(a_hist, a_scale, pct)
        b_value = channel_percentile_255(b_hist, b_scale, pct)
        key = f"p{pct}"
        record[f"{key}_a"] = round(a_value, 3)
        record[f"{key}_b"] = round(b_value, 3)
        record[f"{key}_diff"] = round(abs(a_value - b_value), 3)
    return record


def compare_colour(a_pages: list, b_page: dict) -> dict:
    """Compare A's pooled texture statistics against B's single exported page.

    Parameters:
        a_pages: one page_histograms() dict per texture page of A, in any
            order (merge_histograms pools them, weighted by valid count).
        b_page: page_histograms() of B's one exported texture.
    Returns:
        {"passed", "reasons" (why, when not passed), "scale" (which side was
        rescaled, in words), "a_full_scale", "b_full_scale", "a_valid_texels",
        "b_valid_texels", "channels": {"r": {...}, "g": {...}, "b": {...}}}
        (see _channel_comparison for one channel's shape).
    Raises:
        SketchfabCopyError: see merge_histograms, channel_mean_255,
            channel_percentile_255.
    """
    merged_a = merge_histograms(a_pages, "A's texture pages")
    channels = {name: _channel_comparison(merged_a[name], merged_a["full_scale"], b_page[name],
                                          b_page["full_scale"]) for name in ("r", "g", "b")}
    reasons = []
    for name, record in channels.items():
        if record["mean_diff"] > MEAN_TOLERANCE_LEVELS:
            reasons.append(f"channel {name}: mean differs by {record['mean_diff']} levels (over "
                            f"{MEAN_TOLERANCE_LEVELS})")
        for pct in PERCENTILES:
            diff = record[f"p{pct}_diff"]
            if diff > PERCENTILE_TOLERANCE_LEVELS:
                reasons.append(f"channel {name}: the {pct}th percentile differs by {diff} levels (over "
                               f"{PERCENTILE_TOLERANCE_LEVELS})")
    scale = (f"both sides compared on a 0-255 scale; A read at {merged_a['full_scale'] + 1} levels, "
             f"B at {b_page['full_scale'] + 1} levels")
    return {"passed": not reasons, "reasons": reasons, "scale": scale, "a_full_scale": merged_a["full_scale"],
            "b_full_scale": b_page["full_scale"], "a_valid_texels": merged_a["valid"],
            "b_valid_texels": b_page["valid"], "channels": channels}


# == reading an image through Metashape (the only Metashape-touching part of the check) =========

def _image_raw(image, where: str) -> tuple:
    """(raw bytes, width, height, channels, full_scale) of an already-decoded Metashape.Image,
    file-read (Image.open) or rendered (Model.renderImage) alike.

    Raises:
        SketchfabCopyError: for a sample type other than 8- or 16-bit unsigned integer.
    """
    full_scale = {"U8": FULL_SCALE_U8, "U16": FULL_SCALE_U16}.get(image.data_type)
    if full_scale is None:
        raise SketchfabCopyError(f"{where}: samples are {image.data_type!r}; only U8 and U16 are read")
    return image.tostring(), int(image.width), int(image.height), int(image.cn), full_scale


def read_image_raw(ms, path: str) -> tuple:
    """(raw bytes, width, height, channels, full_scale) of an image file, decoded by Metashape.

    Metashape's own Image.open() reads any TIFF or JPEG this module needs
    (any bit depth, any band count, any compression), so no TIFF-decoding
    library of this module's own is ever needed.

    Raises:
        SketchfabCopyError: for a sample type other than 8- or 16-bit
            unsigned integer.
    """
    return _image_raw(ms.Image.open(path), path)


def page_histograms_of_file(ms, path: str) -> dict:
    """page_histograms() of one image file, read through Metashape."""
    raw, width, height, channels, full_scale = read_image_raw(ms, path)
    return page_histograms(raw, width, height, channels, full_scale, path)


def compare_exported_colour(ms, a_texture_paths: list, b_texture_path: str) -> dict:
    """compare_colour() of A's texture page files against B's one exported texture file.

    Kept as information only (review, docs/adr/0008): this texel-weighted comparison is biased
    by how each UV layout spends its texels, which produced a false refusal on a real survey;
    compare_rendered_views is the gate now.
    """
    a_pages = [page_histograms_of_file(ms, path) for path in a_texture_paths]
    b_page = page_histograms_of_file(ms, b_texture_path)
    return compare_colour(a_pages, b_page)


# == the render-based colour check: compares A and B as a viewer would see them (the gate) ======
#
# Review (docs/adr/0008): the texel-weighted histogram above is biased by how each UV layout
# spends its texels (B's decimated, re-baked layout packs the same surface into
# different-sized atlas regions than A's delivered layout), which produced a false refusal on a
# real survey (MRS_T1_2024ann) whose rendered appearance in fact matched to within a fraction of
# a level. This check instead renders both models from the same three camera views with
# Model.renderImage (verified by introspection against the real Metashape 2.2.2, like every
# other Metashape call in this module; see its own docstring) and compares those rendered
# pixels, which is what a viewer on Sketchfab actually sees.
RENDER_IMAGE_PX = 768               # one view's own resolution, a side; this check reads pixels, never displays them
# The three views' own distance or offset and height, each a multiple of the model's largest
# bounding-box extent, so every view clears the model regardless of its own proportions.
TOP_DOWN_DISTANCE_FACTOR = 1.6
OBLIQUE_ALONG_FACTOR = 1.1
OBLIQUE_UP_FACTOR = 0.7
RENDER_FRAMING_MARGIN = 1.3          # 30% padding so the model never touches a frame edge
# Evenly spaced vertex samples for a bounding box, not a full scan: a full scan of a
# multi-million-vertex survey model would cost real seconds in pure Python for no gain, since a
# photogrammetry mesh's extent is never held by an isolated spike only a sparse few vertices
# could hold; this many evenly spaced samples finds the same extent a full scan would.
BOUNDS_SAMPLE_TARGET = 20000
# Model.transform's own rotation, compared against the identity matrix entry by entry (real
# surveys hold exact float64 translations with no rounding at all, so a generous tolerance
# still refuses an actual rotation or scale, never a real recentring transform).
ROTATION_IDENTITY_TOLERANCE = 1e-6
# Lauren's tolerance for a per-pixel mean absolute difference (review's own named limit,
# justified from its own reproduction numbers): two real surveys this check replaces a false
# refusal for (MRS_T1_2024ann and MRS_T1_2025_pbl) rendered to a mean absolute difference of
# 2.9 to 3.2 levels between a correct copy and its original (channel means within 0.27 levels,
# every percentile within 1), entirely registration and anti-aliasing noise between two
# different meshes and UV layouts of the same surface, not a colour fault. Doubling that
# observed noise ceiling to 6.0 gives headroom for the same kind of noise on a different
# survey's own geometry, while still catching a real colour shift: the channel means the first
# of those two surveys' now-abandoned texel check read were already 4 to 5 levels off, which
# combined with a 2.9-level noise floor would clear 6.0 by a wide margin were it a render-level
# fault rather than a texel-layout one.
MAD_TOLERANCE_LEVELS = 6.0


def _vsub(a: tuple, b: tuple) -> tuple:
    """a minus b, both (x, y, z) tuples."""
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _vadd(a: tuple, b: tuple) -> tuple:
    """a plus b, both (x, y, z) tuples."""
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _vscale(a: tuple, factor: float) -> tuple:
    """a, an (x, y, z) tuple, scaled by factor."""
    return (a[0] * factor, a[1] * factor, a[2] * factor)


def _vcross(a: tuple, b: tuple) -> tuple:
    """The cross product of a and b, both (x, y, z) tuples."""
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _vnorm(a: tuple) -> float:
    """The length of a, an (x, y, z) tuple."""
    return math.sqrt(a[0] ** 2 + a[1] ** 2 + a[2] ** 2)


def _vnormalize(a: tuple, where: str) -> tuple:
    """a, an (x, y, z) tuple, scaled to unit length.

    Raises:
        SketchfabCopyError: when a has zero length.
    """
    length = _vnorm(a)
    if length <= 0:
        raise SketchfabCopyError(f"{where}: cannot normalise a zero-length vector")
    return (a[0] / length, a[1] / length, a[2] / length)


def _is_identity_rotation(rotation, tolerance: float) -> bool:
    """True when rotation, a 3 by 3 Metashape Matrix, is the identity within tolerance per entry."""
    for i in range(3):
        row = rotation.row(i)
        for j in range(3):
            if abs(row[j] - (1.0 if i == j else 0.0)) > tolerance:
                return False
    return True


def _model_bounds(model) -> tuple:
    """((min_x, min_y, min_z), (max_x, max_y, max_z)) of model's vertices, world axes.

    A stride-sampled scan (BOUNDS_SAMPLE_TARGET), not a full one: see its own comment.

    Review (the colour check refusing every BPT_T1 survey, T20261107 incident): Model.vertices[i].coord
    is Metashape's own precision-safe LOCAL storage, vertex 0 always at the local origin, not the frame
    Model.renderImage's camera transform expects; model.transform corrects it back. Confirmed by
    introspection against two real surveys: MRS_T1_2024ann's model.transform translates by (-4.78, 2.69,
    -0.43), BPT_T1_2025_pbl's by (-65.44, 3.39, 9.87), in both cases exactly that survey's own raw OBJ
    coordinate of its first vertex. Skipping this correction left MRS_T1 (a small offset against its own
    span) rendering close enough to pass the gate by coincidence, and BPT_T1 (an offset far larger than
    the camera's own framing distance) rendering nothing at all: "no pixel is valid in both A's and B's
    render" on every view, for every BPT_T1 survey in the batch.

    Raises:
        SketchfabCopyError: when the model has no vertex to measure, or its own transform rotates or
            scales rather than only translating (_render_views's world axes are plain x, y, z unit
            vectors, correct only when local and world share the same rotation).
    """
    count = len(model.vertices)
    if count == 0:
        raise SketchfabCopyError("the model has no vertex to compute a bounding box from")
    transform = model.transform
    if not _is_identity_rotation(transform.rotation(), ROTATION_IDENTITY_TOLERANCE):
        raise SketchfabCopyError("the model's own transform rotates or scales; _render_views's world "
                                  "axes assume it only translates (Metashape's own recentring on import)")
    stride = max(1, count // BOUNDS_SAMPLE_TARGET)
    min_x = min_y = min_z = None
    max_x = max_y = max_z = None
    for index in range(0, count, stride):
        world = transform.mulp(model.vertices[index].coord)
        x, y, z = world.x, world.y, world.z
        min_x = x if min_x is None else min(min_x, x)
        max_x = x if max_x is None else max(max_x, x)
        min_y = y if min_y is None else min(min_y, y)
        max_y = y if max_y is None else max(max_y, y)
        min_z = z if min_z is None else min(min_z, z)
        max_z = z if max_z is None else max(max_z, z)
    return (min_x, min_y, min_z), (max_x, max_y, max_z)


def _render_views(bounds: tuple) -> list:
    """Three camera views over a model's own bounding box, as plain numbers (no Metashape type):
    straight down over the whole model, plus two obliques looking along its length, one from
    each end.

    The model's own bounding box decides which axis is which: the smallest extent is its
    relief (up), the largest of the other two its length (a transect's own long axis), the
    remaining one its width. Verified against a real TCRMP survey (MRS_T1_2023ann): a 5.71 m by
    2.88 m by 1.04 m box, length by width by relief in that same order.

    Parameters:
        bounds: _model_bounds's own return shape.

    Returns:
        [{"name", "position", "right", "image_down", "forward", "f_px", "width_px",
        "height_px"}, ...], one per RENDER_VIEW_NAMES entry, position/right/image_down/forward
        each an (x, y, z) tuple in the model's own world axes.

    Raises:
        SketchfabCopyError: a degenerate (zero-volume) bounding box.
    """
    (min_x, min_y, min_z), (max_x, max_y, max_z) = bounds
    center = ((min_x + max_x) / 2.0, (min_y + max_y) / 2.0, (min_z + max_z) / 2.0)
    extents = {"x": max_x - min_x, "y": max_y - min_y, "z": max_z - min_z}
    span = max(extents.values())
    if span <= 0:
        raise SketchfabCopyError("the model's bounding box has no extent to frame a render from")
    axes_by_extent = sorted(extents, key=extents.get)
    unit = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
    up_axis = unit[axes_by_extent[0]]
    length_axis = unit[axes_by_extent[2]]

    def build(name: str, position: tuple, target: tuple, up_reference: tuple, distance: float) -> dict:
        """One view's camera basis (a look-at construction) and focal length, named `name`."""
        forward = _vnormalize(_vsub(target, position), f"{name} view")
        right = _vnormalize(_vcross(forward, up_reference), f"{name} view")
        image_down = _vcross(forward, right)
        f_px = RENDER_IMAGE_PX * distance / (span * RENDER_FRAMING_MARGIN)
        return {"name": name, "position": position, "right": right, "image_down": image_down,
                "forward": forward, "f_px": f_px, "width_px": RENDER_IMAGE_PX, "height_px": RENDER_IMAGE_PX}

    top_down_distance = span * TOP_DOWN_DISTANCE_FACTOR
    views = [build("top_down", _vadd(center, _vscale(up_axis, top_down_distance)), center, length_axis,
                   top_down_distance)]
    for name, sign in (("oblique_a", 1.0), ("oblique_b", -1.0)):
        offset = _vadd(_vscale(length_axis, span * OBLIQUE_ALONG_FACTOR * sign),
                       _vscale(up_axis, span * OBLIQUE_UP_FACTOR))
        position = _vadd(center, offset)
        views.append(build(name, position, center, up_axis, _vnorm(_vsub(position, center))))
    return views


def _render_view_image(ms, model, view: dict):
    """Model.renderImage of `model` from `view` (one of _render_views's own entries)."""
    right, image_down, forward = view["right"], view["image_down"], view["forward"]
    rotation = ms.Matrix([[right[0], image_down[0], forward[0]],
                          [right[1], image_down[1], forward[1]],
                          [right[2], image_down[2], forward[2]]])
    transform = ms.Matrix.Translation(ms.Vector(list(view["position"]))) * ms.Matrix.Rotation(rotation)
    calibration = ms.Calibration()
    calibration.width, calibration.height, calibration.f = view["width_px"], view["height_px"], view["f_px"]
    calibration.cx, calibration.cy = 0.0, 0.0
    return model.renderImage(transform, calibration, cull_faces=False, add_alpha=True)


def paired_render_histograms(a_raw: bytes, b_raw: bytes, width: int, height: int, a_channels: int,
                             b_channels: int, full_scale: int, where: str) -> dict:
    """Per-channel histograms of A's and B's render, one pair of values per pixel counted only
    where both are non-background, plus the summed per-pixel mean absolute difference (averaged
    over the three colour channels, then over every valid pixel) the review's own
    MAD_TOLERANCE_LEVELS gates.

    Coverage must never depend on the source texture's own band count (review, the colour check
    refusing every BPT_T1 survey: its delivered texture is 3-band RGB with no native alpha, unlike
    MRS_T1's 4-band one, and Model.renderImage's own add_alpha, requested for both regardless,
    still cannot promote a coverage band the texture never carried). Each side is read
    independently, exactly as page_histograms's own older, texel-based check already reads a
    page: a side with at least ALPHA_SAMPLES bands reads its own last one as alpha, present when
    over 0; a side with exactly COLOUR_SAMPLES bands and no alpha at all instead falls back to a
    background test, present when red, green or blue is over background_threshold. A render
    showing nothing at all (the T20261107 incident's real cause, fixed in _model_bounds) reads
    identically either way: still no valid pixel, never a false pass.

    Parameters:
        a_raw, b_raw: A.renderImage(...).tostring() and B's own, the same view's camera and
            calibration having rendered both, so they are pixel-aligned; no resampling or
            registration step is needed.
        a_channels, b_channels: each render's own band count, at least COLOUR_SAMPLES, but not
            always equal between the two: a freshly rebaked texture can carry its own extra band
            ahead of the render's own add_alpha one (a real survey's B came back 5-band against
            A's 4; Model.renderImage's add_alpha adds one band on top of whatever the model's own
            texture already carries, not always a fixed RGBA), and a texture with no native alpha
            at all can render at exactly COLOUR_SAMPLES (see above). Each side's own last band is
            read as its own alpha whenever it has one, the first three always red, green, blue.

    Returns:
        {"full_scale", "valid", "a": {"full_scale", "total", "valid", "r", "g", "b"},
        "b": {...} (both page_histograms()-shaped, so _channel_comparison reads them
        unchanged), "mad_sum"}.

    Raises:
        SketchfabCopyError: for an unsupported full_scale, a channel count under COLOUR_SAMPLES
            on either side, or a buffer whose length does not match width, height, its own
            channel count and full_scale.
    """
    _check_full_scale(full_scale, where)
    for label, channels in (("A", a_channels), ("B", b_channels)):
        if channels < COLOUR_SAMPLES:
            raise SketchfabCopyError(f"{where}: {label}'s render must carry at least colour "
                                      f"({COLOUR_SAMPLES} bands), got {channels}")
    typecode = TYPECODE_OF_FULL_SCALE[full_scale]
    for label, raw, channels in (("A", a_raw, a_channels), ("B", b_raw, b_channels)):
        expected_bytes = width * height * channels * BYTES_PER_SAMPLE[full_scale]
        if len(raw) != expected_bytes:
            raise SketchfabCopyError(f"{where}: {label}'s render is {len(raw)} bytes, not a {width} by "
                                      f"{height}, {channels}-band image at {full_scale + 1} levels "
                                      f"(expected {expected_bytes} bytes)")
    a_samples, b_samples = array.array(typecode), array.array(typecode)
    a_samples.frombytes(a_raw)
    b_samples.frombytes(b_raw)
    a_has_alpha, b_has_alpha = a_channels >= ALPHA_SAMPLES, b_channels >= ALPHA_SAMPLES
    a_alpha_offset, b_alpha_offset = a_channels - 1, b_channels - 1
    threshold = background_threshold(full_scale)
    bins = full_scale + 1
    a_hist = {"r": [0] * bins, "g": [0] * bins, "b": [0] * bins}
    b_hist = {"r": [0] * bins, "g": [0] * bins, "b": [0] * bins}
    mad_sum = 0.0
    valid = 0
    for pixel in range(width * height):
        a_base, b_base = pixel * a_channels, pixel * b_channels
        a_r, a_g, a_b = a_samples[a_base], a_samples[a_base + 1], a_samples[a_base + 2]
        b_r, b_g, b_b = b_samples[b_base], b_samples[b_base + 1], b_samples[b_base + 2]
        if a_has_alpha:
            a_present = a_samples[a_base + a_alpha_offset] > 0
        else:
            a_present = a_r > threshold or a_g > threshold or a_b > threshold
        if b_has_alpha:
            b_present = b_samples[b_base + b_alpha_offset] > 0
        else:
            b_present = b_r > threshold or b_g > threshold or b_b > threshold
        if not (a_present and b_present):
            continue
        valid += 1
        a_hist["r"][a_r] += 1
        a_hist["g"][a_g] += 1
        a_hist["b"][a_b] += 1
        b_hist["r"][b_r] += 1
        b_hist["g"][b_g] += 1
        b_hist["b"][b_b] += 1
        mad_sum += (abs(a_r - b_r) + abs(a_g - b_g) + abs(a_b - b_b)) / 3.0
    a_wrapped = {"full_scale": full_scale, "total": width * height, "valid": valid, **a_hist}
    b_wrapped = {"full_scale": full_scale, "total": width * height, "valid": valid, **b_hist}
    # Rescaled to the same 0-255 comparison scale channel_mean_255 and channel_percentile_255
    # already use (scaling commutes with both the absolute difference and the mean, so summing
    # the raw per-pixel differences first and rescaling once here, rather than on every sample,
    # gives the identical, correctly scaled result for far less work): a 16-bit render's raw
    # samples are 0-65535, and a mean absolute difference computed on them unscaled would read
    # about 257 times too large against the mean and percentile values beside it.
    mad_sum *= COMPARISON_FULL_SCALE / full_scale
    return {"full_scale": full_scale, "valid": valid, "a": a_wrapped, "b": b_wrapped, "mad_sum": mad_sum}


def compare_rendered_views(ms, model_a, model_b) -> dict:
    """Compare model A against model B across the three views _render_views builds from A's own
    bounding box (the gate; review, docs/adr/0008): a mismatch in any one view's per-channel
    mean, percentile or mean absolute difference refuses the whole copy.

    Returns:
        {"passed", "reasons", "views": [{"name", "valid_pixels", "mad", "channels": {"r", "g",
        "b": _channel_comparison's own shape}}, ...]}.
    """
    bounds = _model_bounds(model_a)
    views = _render_views(bounds)
    reasons = []
    per_view = []
    for view in views:
        image_a = _render_view_image(ms, model_a, view)
        image_b = _render_view_image(ms, model_b, view)
        a_raw, width, height, a_channels, full_scale = _image_raw(image_a, f"{view['name']} view of A")
        b_raw, b_width, b_height, b_channels, b_full_scale = _image_raw(image_b, f"{view['name']} view of B")
        if (b_width, b_height) != (width, height):
            raise SketchfabCopyError(f"{view['name']} view: A rendered {width} by {height}, B rendered "
                                      f"{b_width} by {b_height}, from the same calibration")
        if b_full_scale != full_scale:
            raise SketchfabCopyError(f"{view['name']} view: A rendered at {full_scale + 1} levels, B at "
                                      f"{b_full_scale + 1}")
        paired = paired_render_histograms(a_raw, b_raw, width, height, a_channels, b_channels, full_scale,
                                          f"{view['name']} view")
        if paired["valid"] <= 0:
            reasons.append(f"{view['name']} view: no pixel is valid in both A's and B's render")
            per_view.append({"name": view["name"], "valid_pixels": 0, "mad": None, "channels": {}})
            continue
        channels_cmp = {name: _channel_comparison(paired["a"][name], full_scale, paired["b"][name], full_scale)
                        for name in ("r", "g", "b")}
        mad = round(paired["mad_sum"] / paired["valid"], 3)
        for name, record in channels_cmp.items():
            if record["mean_diff"] > MEAN_TOLERANCE_LEVELS:
                reasons.append(f"{view['name']} view, channel {name}: mean differs by {record['mean_diff']} "
                              f"levels (over {MEAN_TOLERANCE_LEVELS})")
            for pct in PERCENTILES:
                diff = record[f"p{pct}_diff"]
                if diff > PERCENTILE_TOLERANCE_LEVELS:
                    reasons.append(f"{view['name']} view, channel {name}: the {pct}th percentile differs by "
                                  f"{diff} levels (over {PERCENTILE_TOLERANCE_LEVELS})")
        if mad > MAD_TOLERANCE_LEVELS:
            reasons.append(f"{view['name']} view: the mean absolute pixel difference is {mad} levels "
                          f"(over {MAD_TOLERANCE_LEVELS})")
        per_view.append({"name": view["name"], "valid_pixels": paired["valid"], "mad": mad,
                         "channels": channels_cmp})
    return {"passed": not reasons, "reasons": reasons, "views": per_view}


# == naming the delivered OBJ's own texture pages (no Metashape, no numpy) ======================

def texture_pages_from_mtl(mtl_path: str) -> list:
    """The texture pages a model's MTL file names (map_Kd lines), in order, each once.

    A small, self-contained reimplementation of texture_tone.texture_pages:
    that function cannot be imported here, because texture_tone.py imports
    numpy unconditionally at module load, which this module must never need.

    Raises:
        SketchfabCopyError: when the MTL cannot be read or names no page.
    """
    try:
        with open(mtl_path, encoding="utf-8") as handle:
            lines = handle.readlines()
    except OSError as exc:
        raise SketchfabCopyError(f"the material file {mtl_path} cannot be read: {exc}") from exc
    folder = os.path.dirname(os.path.abspath(mtl_path))
    pages = []
    for line_number, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped.lower().startswith("map_kd"):
            continue
        name = stripped.split(None, 1)[1].strip() if len(stripped.split(None, 1)) > 1 else ""
        if not name:
            continue
        page = os.path.normpath(os.path.join(folder, name))
        if not os.path.isfile(page):
            raise SketchfabCopyError(f"{mtl_path} line {line_number} names the texture page {name}, which is "
                                      f"missing")
        if page not in pages:
            pages.append(page)
    if not pages:
        raise SketchfabCopyError(f"the material file {mtl_path} names no texture page (no map_Kd line)")
    return pages


def mtl_beside_obj(obj_path: str) -> str:
    """The .mtl file an OBJ's own name implies (the same stem, beside it)."""
    return os.path.splitext(obj_path)[0] + ".mtl"


# == the registry facts, shared by the live step and the retroactive tool (review D1, D4) =======

def registry_facts(outcome: dict) -> dict:
    """The sketchfab_* registry facts of one run_sketchfab_copy outcome.

    Called only when the step actually ran this turn (a caller checks that
    first: tally.py's row_facts only calls this when "sketchfab" is in the
    chunk's own steps, and tools/sketchfab_publish.py only calls this once
    Metashape has returned a result at all), so a turn or a retroactive run
    where the step never ran adds nothing here at all.

    sketchfab_url and sketchfab_uid are written only when this attempt
    resolved a real link, and are explicitly cleared (written None, not
    omitted) whenever this attempt published but the link is still pending
    (review N2): a pending publish's own sketchfab_uploaded_at names a
    genuinely new event, and must never be paired with an older link beside
    it, which would show as a current-looking Open control pointing at a
    stale model. sketchfab_uploaded_at is included whenever this attempt
    published, link pending or not. sketchfab_faces, sketchfab_texture_px
    and sketchfab_colour_check are included whenever the step actually built
    something this attempt (they describe this attempt, not an external
    link that could be mistakenly erased), but omitted entirely on an
    outcome carrying an "error" (review R1, N2): a crash run_sketchfab_copy
    did not foresee has no build data of its own, and writing None over
    them would blank an earlier successful attempt's recorded faces and
    verdict for a reason that has nothing to do with that attempt.

    Returns:
        A dict of only the keys that should actually be written; a caller
        passes it straight to registry_client.facts() without filtering.
    """
    facts = {}
    if not outcome.get("error"):
        check = outcome.get("colour_check") if isinstance(outcome.get("colour_check"), dict) else None
        facts["sketchfab_faces"] = outcome.get("faces")
        facts["sketchfab_texture_px"] = outcome.get("texture_px")
        facts["sketchfab_colour_check"] = ("pass" if check["passed"] else "fail") if check else None
    if outcome.get("published"):
        facts["sketchfab_uploaded_at"] = outcome.get("sketchfab_uploaded_at")
        facts["sketchfab_title"] = outcome.get("sketchfab_title")
        if outcome.get("sketchfab_url"):
            facts["sketchfab_url"] = outcome["sketchfab_url"]
            facts["sketchfab_uid"] = outcome.get("sketchfab_uid")
        else:
            facts["sketchfab_url"] = None
            facts["sketchfab_uid"] = None
    return facts


# == the Metashape pipeline ======================================================================

def now_ast_iso() -> str:
    """The current time in Atlantic Standard Time, ISO 8601 with the offset (2026-04-22T14:35:02-04:00).

    The same format run_phase2.py's own psx_saved_at fact uses, so
    sketchfab_uploaded_at reads the same way every other *_at registry
    fact does. sketchfab_lookup.now_utc_iso() is the UTC counterpart a
    link lookup floors on; it does not belong here, since that lookup
    never runs inside Metashape (see this module's own SKETCHFAB_TOKEN_REDACTED
    comment).
    """
    return datetime.now(AST).isoformat(timespec="seconds")


def _retry_face_counts(start: int) -> list:
    """Up to ZIP_SIZE_RETRY_MAX_TRIES face-count targets for the zip-too-big retry, strictly decreasing.

    The first try is `start` itself (sketchfab.max_faces); each later try is
    ZIP_SIZE_RETRY_FACE_FACTOR of the one before, never below
    MIN_RETRY_FACE_COUNT, and a target no smaller than (or equal to) the one
    before it is dropped, so a tiny model is never asked to retry on itself.
    """
    counts = [start]
    while len(counts) < ZIP_SIZE_RETRY_MAX_TRIES:
        candidate = max(MIN_RETRY_FACE_COUNT, int(counts[-1] * ZIP_SIZE_RETRY_FACE_FACTOR))
        if candidate >= counts[-1]:
            break
        counts.append(candidate)
    return counts


def _single_texture_path(mtl_path: str) -> str:
    """The one texture page an exported MTL names (buildUV's page_count=1 guarantees exactly one)."""
    pages = texture_pages_from_mtl(mtl_path)
    if len(pages) != 1:
        raise SketchfabCopyError(f"{mtl_path} names {len(pages)} texture pages; the Sketchfab copy builds "
                                  f"exactly one (sketchfab.texture_size_px, page_count=1)")
    return pages[0]


def _build_variant(ms, chunk, model_a, settings: dict, face_count: int, folder: str, readable_id: str) -> dict:
    """Decimate a fresh copy of A to face_count, texture it from A, export it; one build try.

    Builds and exports only: no zip is written here (review D2 - the colour
    check must pass before anything is zipped; a failed check must leave
    no deliverable zip on disk). Call _zip_variant on the result only
    after compare_exported_colour has confirmed it passed.

    Returns:
        {"model_b", "faces", "obj", "mtl", "jpg", "files", "stem"}.
    """
    stem = os.path.join(folder, readable_id + "_sketchfab")
    zip_path = stem + ".zip"
    if os.path.isfile(zip_path):
        # Review N1: a zip from an earlier passing build (this survey's own prior run, or an
        # earlier, larger attempt within this same run's own retry loop) must never survive a
        # later failed check in the same folder; removing it before this attempt's own work even
        # starts means the only way a zip exists here afterward is _zip_variant having written it
        # for what this attempt actually built and passed.
        os.remove(zip_path)
    model_b = model_a.copy()
    chunk.model = model_b
    chunk.decimateModel(face_count=face_count, model=model_b.key, replace_asset=True)
    chunk.buildUV(mapping_mode=ms.MappingMode.GenericMapping, page_count=UV_PAGE_COUNT,
                 texture_size=settings["texture_size_px"])
    chunk.buildTexture(texture_size=settings["texture_size_px"], source_data=ms.DataSource.ModelData,
                       source_asset=model_a.key, transfer_texture=True)
    obj_path = stem + ".obj"
    chunk.exportModel(path=obj_path, model=model_b.key, format=ms.ModelFormat.ModelFormatOBJ, binary=False,
                      texture_format=ms.ImageFormat.ImageFormatJPEG, save_texture=True, save_uv=True,
                      save_normals=True, save_colors=False, save_cameras=False, save_markers=False)
    mtl_path = mtl_beside_obj(obj_path)
    jpg_path = _single_texture_path(mtl_path)
    files = {obj_path: os.path.getsize(obj_path), mtl_path: os.path.getsize(mtl_path),
             jpg_path: os.path.getsize(jpg_path)}
    return {"model_b": model_b, "faces": len(model_b.faces), "obj": obj_path, "mtl": mtl_path, "jpg": jpg_path,
            "files": files, "stem": stem}


def _zip_variant(variant: dict) -> tuple:
    """Zip a built variant's OBJ, MTL and JPEG at <stem>.zip.

    Called only after the colour check has passed (review D2): a zip at
    the deliverable path is proof the survey it is beside was approved,
    never a byproduct of a build whose check failed.

    Returns:
        (zip_path, zip_bytes).
    """
    zip_path = variant["stem"] + ".zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as archive:
        for key in ("obj", "mtl", "jpg"):
            archive.write(variant[key], arcname=os.path.basename(variant[key]))
    return zip_path, os.path.getsize(zip_path)


def _tags_string(tags) -> str:
    """Metashape's publishData wants one space-separated string, where each space separates two
    different tags; a tag that carries its own space (for example "coral reef") is hyphenated
    first, so Sketchfab is never handed two one-word tags instead of the one intended (review
    Note H).
    """
    items = [tags] if isinstance(tags, str) else list(tags or [])
    return " ".join(str(item).strip().replace(" ", "-") for item in items if str(item).strip())


def redact_token(text: str, token: Optional[str]) -> str:
    """`text` with every occurrence of `token` replaced by SKETCHFAB_TOKEN_REDACTED.

    Metashape prints one line per call naming its own arguments (an actual
    dry-run line read "ImportModel: path = ..., format = ModelFormatOBJ"),
    and publishData's own arguments include the token; both parents that
    launch Metashape as a child process (run_phase2.Run.run_child and
    sketchfab_publish.process_survey) already hold the token they handed
    that child, so each calls this on every line of its output before any
    of it is said, written to a console log, or quoted in a reason (review
    D6). A no-op when there is no token: --dry-run, the step switched off,
    or a caller that never read one.
    """
    if not token:
        return text
    return text.replace(token, SKETCHFAB_TOKEN_REDACTED)


def skipped_result(settings: dict, note: str) -> dict:
    """The result shape run_sketchfab_copy always returns, for a caller that must skip a survey
    before run_sketchfab_copy is even called (step_sketchfab's own season exclusion,
    flyover.SKETCHFAB_EXCLUDED_SEASONS): every field false, empty or None except "enabled" (true; the
    feature itself is switched on for this run) and "texture_px" (settings's own target, so a
    result that was never attempted still names what would have been asked for), with `note`
    explaining why.

    Parameters:
        settings: the validated sketchfab: block (params.py), read only for texture_size_px.
        note: the reason shown on the chunk's own notes and the atlas; never blank.

    Returns:
        The same keys run_sketchfab_copy's own result dict carries (see its docstring).
    """
    return {"enabled": True, "published": False, "note": note, "error": None, "files": {},
            "faces": None, "texture_px": settings.get("texture_size_px"), "colour_check": None,
            "zip_path": None, "zip_bytes": None, "retries": 0, "sketchfab_uid": None,
            "sketchfab_url": None, "sketchfab_uploaded_at": None, "sketchfab_title": None}


def run_sketchfab_copy(ms, doc, plan: dict) -> dict:
    """Build and (unless told not to) publish one survey's Sketchfab copy.

    Parameters:
        ms: the Metashape module (real, or the fake in tests).
        doc: the already-open Document to add the temporary chunk to.
        plan: PLAN_KEYS; "settings" is the validated sketchfab: block
            (params.py); "publish" false skips publishData.

    Returns:
        {"enabled", "published", "note", "error", "files", "faces",
        "texture_px", "colour_check", "zip_path", "zip_bytes",
        "retries", "sketchfab_uid", "sketchfab_url", "sketchfab_uploaded_at",
        "sketchfab_title"}. sketchfab_title is the exact title just published under (plan["title"]),
        set only once "published" is true, so a later link lookup never has to guess which title
        to search Sketchfab for.
        "error" is set only for a problem this function could not have
        anticipated (a bug, not a normal refusal); every normal stop (the
        colour check failing, every zip-size retry failing, no token, a
        Sketchfab API error) is instead a "note" with "published" false, so
        a caller never has to distinguish exception types to decide whether
        a survey failed.

    Raises:
        Nothing: every exception this function can foresee is caught and
        folded into the returned dict.
    """
    missing = [k for k in PLAN_KEYS if k not in plan]
    if missing:
        raise SketchfabCopyError(f"the sketchfab plan is missing {', '.join(missing)}")
    settings = plan["settings"]
    result = {"enabled": True, "published": False, "note": None, "error": None, "files": {}, "faces": None,
              "texture_px": settings.get("texture_size_px"), "colour_check": None, "zip_path": None,
              "zip_bytes": None, "retries": 0, "sketchfab_uid": None, "sketchfab_url": None,
              "sketchfab_uploaded_at": None, "sketchfab_title": None}
    if not settings.get("enabled"):
        return {**result, "enabled": False, "note": "the Sketchfab copy is switched off (sketchfab.enabled is "
                                                     "false)"}
    readable_id, obj_path = plan["readable_id"], plan["obj_path"]
    if not os.path.isfile(obj_path):
        return {**result, "note": f"the delivered OBJ {obj_path} does not exist; the Sketchfab copy was skipped"}
    folder = os.path.join(plan["output_folder"], "sketchfab", readable_id)
    os.makedirs(folder, exist_ok=True)
    chunk = doc.addChunk()
    try:
        try:
            return _build_check_zip_and_publish(ms, chunk, doc, plan, settings, readable_id, obj_path, folder,
                                                result)
        except Exception as exc:  # review D3: every exception this function can foresee is caught above;
            # this is the backstop for one that was not, so main() and process_survey always see a result.
            return {**result, "error": f"{type(exc).__name__}: {exc}"}
    finally:
        doc.remove([chunk])


def _build_check_zip_and_publish(ms, chunk, doc, plan: dict, settings: dict, readable_id: str, obj_path: str,
                                 folder: str, result: dict) -> dict:
    """The body of run_sketchfab_copy once a temporary chunk exists; split out only so the
    broad backstop in run_sketchfab_copy has one call to wrap, not a second copy of this logic.
    """
    chunk.importModel(path=obj_path, format=ms.ModelFormat.ModelFormatOBJ, replace_asset=True)
    model_a = chunk.model
    if model_a is None:
        return {**result, "note": f"importModel of {obj_path} produced no model"}
    a_texture_paths = texture_pages_from_mtl(mtl_beside_obj(obj_path))
    max_mb_bytes = settings["max_upload_mb"] * 1_000_000
    face_counts = _retry_face_counts(settings["max_faces"])
    check_path = os.path.join(folder, f"{readable_id}{COLOUR_CHECK_SUFFIX}")
    variant, check, zip_path, zip_bytes = None, None, None, None
    for attempt, face_count in enumerate(face_counts):
        variant = _build_variant(ms, chunk, model_a, settings, face_count, folder, readable_id)
        result["retries"] = attempt
        # Review D2: the colour check runs, and is written to disk (review Note J), before
        # anything is zipped, so a failed check leaves no deliverable zip at the path the
        # descriptor and the registry treat as the checked artifact. compare_rendered_views is
        # the gate (docs/adr/0008: the texel-weighted histogram is biased by how each UV layout
        # spends its texels, which produced a false refusal on a real survey); the texel
        # histogram is kept as information only, recorded beside it, never gating.
        texel_histogram = compare_exported_colour(ms, a_texture_paths, variant["jpg"])
        render_check = compare_rendered_views(ms, model_a, variant["model_b"])
        check = {"passed": render_check["passed"], "reasons": render_check["reasons"],
                "render_check": render_check, "texel_histogram": texel_histogram}
        result["colour_check"] = check
        atomic_write_text(check_path, json.dumps(check, indent=2) + "\n")
        if not check["passed"]:
            return {**result, "faces": variant["faces"], "files": variant["files"],
                    "note": "the colour check failed, so nothing was zipped or published: "
                            + "; ".join(check["reasons"])}
        zip_path, zip_bytes = _zip_variant(variant)
        if zip_bytes <= max_mb_bytes:
            break
        if attempt < len(face_counts) - 1:
            continue
        return {**result, "faces": variant["faces"], "files": variant["files"], "zip_path": zip_path,
                "zip_bytes": zip_bytes,
                "note": f"the zip is {zip_bytes / 1_000_000:.1f} MB, over the "
                        f"{settings['max_upload_mb']} MB limit (sketchfab.max_upload_mb), after "
                        f"{attempt + 1} decimation {'try' if attempt == 0 else 'tries'}; nothing was "
                        f"published"}
    result.update(faces=variant["faces"], files=variant["files"], zip_path=zip_path, zip_bytes=zip_bytes)
    if not plan["publish"]:
        result["note"] = "built and checked; not published (--dry-run or the caller asked not to publish)"
        return result
    token = os.environ.get(SKETCHFAB_TOKEN_ENV, "").strip()
    if not token:
        result["note"] = (f"no Sketchfab token in the environment ({SKETCHFAB_TOKEN_ENV}); built and "
                           f"checked, not published")
        return result
    chunk.model = variant["model_b"]
    publish_started = now_ast_iso()
    chunk.publishData(service=ms.ServiceType.ServiceSketchfab, source_data=ms.DataSource.ModelData,
                      title=plan["title"], description=plan["description"], tags=_tags_string(plan["tags"]),
                      token=token, is_private=settings["is_private"], is_draft=settings["is_draft"])
    # Review D4: publishData already returned without raising, so the model exists on Sketchfab
    # from here on; "published" and "sketchfab_uploaded_at" are set now. sketchfab_uid and
    # sketchfab_url are left unset here (never None written over an earlier value;
    # registry_facts below omits them on a pending link, exactly as it already does): the link
    # lookup that used to run right here cannot, inside Metashape, which has no ssl module for
    # an https:// call. The ordinary-Python caller (tools/sketchfab_publish.py, right after this
    # process exits, or src/run_phase2.py's own tally step, best effort) resolves it instead,
    # with src/sketchfab_lookup.py's find_uploaded_model. sketchfab_title records the exact title
    # just published under (review, T20261107: a lookup that always searched by readable_id never
    # found a survey published under its own human title instead), so that caller never has to
    # guess which title to search for.
    result.update(published=True, sketchfab_uploaded_at=publish_started, sketchfab_title=plan["title"])
    return result


# == the standalone CLI (the retroactive tool launches this under headless Metashape) ============

def load_plan(path: str) -> dict:
    """Read and check the plan JSON written by tools/sketchfab_publish.py.

    Raises:
        SketchfabCopyError: when the file cannot be read or a key is missing.
    """
    try:
        with open(path, encoding="utf-8") as handle:
            plan = json.load(handle)
    except (OSError, ValueError) as exc:
        raise SketchfabCopyError(f"the plan {path} cannot be read: {exc}") from exc
    missing = [k for k in PLAN_KEYS if k not in plan]
    if missing:
        raise SketchfabCopyError(f"the plan {path} is missing {', '.join(missing)}")
    return plan


def build_parser() -> argparse.ArgumentParser:
    """The standalone CLI's one positional argument."""
    parser = argparse.ArgumentParser(description="Build (and, unless told not to, publish) one survey's "
                                                 "Sketchfab copy, standalone under headless Metashape.")
    parser.add_argument("plan", help="path to the plan JSON (see PLAN_KEYS)")
    parser.add_argument("--result-json", required=True, dest="result_json", help="where to write the outcome")
    return parser


def main(argv: Optional[list] = None) -> int:
    """Parse argv, run, always write --result-json; return the exit code.

    Sets Metashape.app.gpu_mask = 0 before anything else: this script never
    touches a graphics card (GPU right of way), matching the retroactive
    tool's own launch (tools/sketchfab_publish.py always passes gpu_mask 0).
    """
    args = build_parser().parse_args(argv)
    import Metashape  # imported here, not at module load: this file is also imported by tests
    Metashape.app.gpu_mask = 0
    Metashape.app.cpu_enable = True
    try:
        plan = load_plan(args.plan)
    except SketchfabCopyError as exc:
        atomic_write_text(args.result_json, json.dumps({"error": str(exc)}, indent=2) + "\n")
        print(f"sketchfab_copy refused: {exc}", file=sys.stderr)
        return EXIT_FAILED
    doc = Metashape.Document()
    result = run_sketchfab_copy(Metashape, doc, plan)
    atomic_write_text(args.result_json, json.dumps(result, indent=2) + "\n")
    if result.get("error"):
        print(f"sketchfab_copy of {plan['readable_id']} failed: {result['error']}", file=sys.stderr)
        return EXIT_FAILED
    if result.get("note"):
        print(f"sketchfab_copy of {plan['readable_id']}: {result['note']}")
    if result.get("published"):
        print(f"sketchfab_copy of {plan['readable_id']} published: {result['sketchfab_url']}")
    return EXIT_OK


if __name__ == "__main__" or os.path.basename(sys.argv[0] if sys.argv else "") == "sketchfab_copy.py":
    sys.exit(main(sys.argv[1:]))
