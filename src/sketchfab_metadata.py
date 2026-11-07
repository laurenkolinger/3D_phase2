"""
Module: src/sketchfab_metadata.py
Purpose: Build the title and description VICARIUS gives a survey's Sketchfab model: the title
    from the site's full name, transect and TCRMP period in words (flyover.py's own naming
    rules, reused here rather than duplicated); the description from the 3D registry's own
    facts and run records, one line per fact, a unit and its full name on every number, never
    the string "UVI". Pure Python, no Metashape and no network, so it is safe to import from
    Metashape's own embedded Python (src/step2_export.py, by way of src/sketchfab_copy.py) and
    from ordinary Python alike (tools/sketchfab_publish.py); the facts themselves are read by
    whichever caller already has them (the registry, for a finished survey, or the run's own
    in-memory result, mid-run), never by this module.
Inputs: a readable id, the platform's site name table (flyover.read_site_names's own shape),
    and the individual facts a description names, each optional; a fact the caller could not
    find is passed as None and is simply left out of the description, never shown as blank or
    "unknown" (Lauren's own ruling).
Outputs: build_title and build_description each return a plain string; neither writes a file
    or calls a network.
Environment: runs under Metashape's own Python 3.9 and under the default test Python
    (/mnt/rip/vicarius_drive/vicarius_ui_os/.venv/bin/python) alike.
"""
from __future__ import annotations

import math
import re
from typing import Optional

import flyover
from sketchfab_copy import SketchfabCopyError

TITLE_MAX_CHARS = 48  # Sketchfab's own cap
DESCRIPTION_MAX_CHARS = 1024  # Sketchfab's own cap

# Title case for a full title ("Meri Shoal T1 TCRMP, 2024 Annual"); flyover.SEASON_WORDS itself
# stays sentence case ("Post bleaching"), correct for its own label line, where it is never the
# first word of a title.
SEASON_WORDS_TITLE = {"ann": "Annual", "_pbl": "Post Bleaching"}
# Lauren's own examples: "2025 PBL" (the registry's own season token, upper-cased) and "2024 Ann"
# (no three-letter acronym for "annual" reads as naturally), not a single shared abbreviation rule.
SEASON_WORDS_SHORT = {"ann": "Ann", "_pbl": "PBL"}

PROGRAM_LINE = "Territorial Coral Reef Monitoring Program, US Virgin Islands."
ATTRIBUTION_LINE = "Made with VICARIUS, VICAR Lab."
COLOUR_CORRECTION_LINE = "The texture carries this survey's own brightness and contrast correction."

# The Ten Commandments' own naming law: TCRMP{YYYYMMDD}_video_{SITECODE}_T{N}.{ext}; the filmed
# date is read from here, never from a separate field, because the registry keeps none.
_FILENAME_DATE = re.compile(r"TCRMP(?P<date>\d{8})")
_MONTH_NAMES = ("January", "February", "March", "April", "May", "June", "July", "August",
               "September", "October", "November", "December")


COVERAGE_DECIMALS = 2  # centimetre precision, the same rounding tally._coverage_dimensions uses


def coverage_length_and_width(scan_extent) -> tuple:
    """(length, width) of a chunk's own footprint: the larger and smaller horizontal span of
    scan_extent, [min_x, min_y, min_z, max_x, max_y, max_z] in world metres (only x and y are
    horizontal; z, vertical, takes no part). (None, None) when there is nothing to measure.

    The same derivation tally._coverage_dimensions uses for the identical registry fact,
    duplicated here (not imported) because tally.py also imports yaml, unconfirmed inside
    Metashape's own embedded Python (step2_export.py's own live path calls this one; the
    retroactive tool, in ordinary Python, reads the registry's own coverage_length_m and
    coverage_width_m facts directly instead, falling back to this only when a survey predates
    them, see tools/sketchfab_publish.py's own _coverage_facts).
    """
    if not isinstance(scan_extent, (list, tuple)) or len(scan_extent) != 6:
        return None, None
    try:
        min_x, min_y, _min_z, max_x, max_y, _max_z = scan_extent
        spans = sorted((round(max_x - min_x, COVERAGE_DECIMALS), round(max_y - min_y, COVERAGE_DECIMALS)),
                       reverse=True)
    except TypeError:
        return None, None
    return spans[0], spans[1]


def build_title(readable_id: str, site_names: dict) -> str:
    """"<site full name> T<n> TCRMP, <season in words>", Sketchfab's own 48-character cap honoured
    by shortening the season first, then falling back to the bare site code.

    Example:
        >>> build_title("MRS_T1_2024ann", {"MRS": "Meri Shoal"})
        'Meri Shoal T1 TCRMP, 2024 Annual'
        >>> build_title("MRS_T1_2025_pbl", {"MRS": "Meri Shoal"})
        'Meri Shoal T1 TCRMP, 2025 Post Bleaching'

    An id that is not a readable id (site, transect, year and season) is returned unchanged, so
    a caller never sees a title-building failure.
    """
    parsed = flyover.parse_readable_id(readable_id)
    if parsed is None:
        return readable_id
    site_name = site_names.get(parsed.site_code)
    full_name = site_name or parsed.site_code
    season_title = SEASON_WORDS_TITLE[parsed.season_token]
    candidate = f"{full_name} T{parsed.transect} TCRMP, {parsed.year} {season_title}"
    if len(candidate) <= TITLE_MAX_CHARS:
        return candidate
    season_short = SEASON_WORDS_SHORT[parsed.season_token]
    candidate = f"{full_name} T{parsed.transect} TCRMP, {parsed.year} {season_short}"
    if len(candidate) <= TITLE_MAX_CHARS or site_name is None:
        return candidate
    return f"{parsed.site_code} T{parsed.transect} TCRMP, {parsed.year} {season_short}"


def filmed_date_words(original_videos: Optional[str]) -> Optional[str]:
    """"22 November 2024" parsed from the first name in original_videos (a ; separated list,
    tally.py's own convention), by the platform's own TCRMP{YYYYMMDD} naming law. None when
    original_videos is empty, or its first name carries no such date.

    Example:
        >>> filmed_date_words("TCRMP20241122_3D_MRS_T1_Proxy.MOV")
        '22 November 2024'
        >>> filmed_date_words(None) is None
        True
    """
    if not original_videos:
        return None
    first = original_videos.split(";")[0].strip()
    found = _FILENAME_DATE.search(first)
    if not found:
        return None
    digits = found.group("date")
    year, month, day = int(digits[0:4]), int(digits[4:6]), int(digits[6:8])
    if not (1 <= month <= 12):
        return None
    return f"{day} {_MONTH_NAMES[month - 1]} {year}"


def _area_words(area_m2: Optional[float], length_m: Optional[float], width_m: Optional[float]) -> Optional[str]:
    """"12.3 square metres (5.7 by 2.9 m)" when every figure is known, "12.3 square metres" when
    only the area is, or None when even that is missing."""
    if area_m2 is None:
        return None
    if length_m is not None and width_m is not None:
        return f"{area_m2:.1f} square metres ({length_m:.1f} by {width_m:.1f} m)"
    return f"{area_m2:.1f} square metres"


def _scale_error_words(scale_error_pct: Optional[float], scale_error_mm: Optional[float]) -> Optional[str]:
    """"0.6% (4.5 mm)" when both figures are known, whichever one alone when only it is, or None."""
    if scale_error_pct is not None and scale_error_mm is not None:
        return f"{scale_error_pct:.1f}% ({scale_error_mm:.1f} mm)"
    if scale_error_pct is not None:
        return f"{scale_error_pct:.1f}%"
    if scale_error_mm is not None:
        return f"{scale_error_mm:.1f} mm"
    return None


def build_description(*, date_filmed: Optional[str] = None, coverage_area_m2: Optional[float] = None,
                      coverage_length_m: Optional[float] = None, coverage_width_m: Optional[float] = None,
                      scale_error_pct: Optional[float] = None, scale_error_mm: Optional[float] = None,
                      target_faces: Optional[int] = None, texture_size_px: Optional[int] = None) -> str:
    """The Sketchfab description: one fact per line, a unit and its full name on every number,
    within Sketchfab's own DESCRIPTION_MAX_CHARS. A fact the caller could not find is passed as
    None and is left out entirely, never shown blank or "unknown" (Lauren's own ruling); the
    program and attribution lines always appear. Never writes the string "UVI".

    Parameters:
        date_filmed: "22 November 2024" (filmed_date_words's own shape), the survey's own date.
        coverage_area_m2, coverage_length_m, coverage_width_m: the chunk's own footprint; length
            and width are shown only alongside the area, never alone.
        scale_error_pct, scale_error_mm: the registry's own scale_error_pct and scale_error_mm
            facts.
        target_faces, texture_size_px: sketchfab.max_faces and sketchfab.texture_size_px, the
            decimation and texture settings this copy was built to: the actual delivered face
            count can be smaller on a survey a zip-size retry decimated further (review,
            tools/sketchfab_publish.py's own docstring), so this names the target, not a promise
            about the exact final count.

    Returns:
        The description text, never over DESCRIPTION_MAX_CHARS (every optional fact present at
        once still leaves headroom under it; see tests/test_sketchfab_metadata.py).
    """
    lines = []
    if date_filmed:
        lines.append(f"Filmed {date_filmed}.")
    area_words = _area_words(coverage_area_m2, coverage_length_m, coverage_width_m)
    if area_words:
        lines.append(f"Covers about {area_words}.")
    scale_words = _scale_error_words(scale_error_pct, scale_error_mm)
    if scale_words:
        lines.append(f"Scale measured to within {scale_words} of true.")
    if target_faces is not None and texture_size_px is not None:
        lines.append(f"Simplified to a target of {target_faces:,} faces with a {texture_size_px}px texture.")
    elif target_faces is not None:
        lines.append(f"Simplified to a target of {target_faces:,} faces.")
    elif texture_size_px is not None:
        lines.append(f"Textured at {texture_size_px}px.")
    lines.append(COLOUR_CORRECTION_LINE)
    lines.append(PROGRAM_LINE)
    lines.append(ATTRIBUTION_LINE)
    description = "\n".join(lines)
    if len(description) > DESCRIPTION_MAX_CHARS:
        raise ValueError(f"the Sketchfab description is {len(description)} characters, over the "
                          f"{DESCRIPTION_MAX_CHARS}-character limit")
    return description


# == matching every model's angle to MRS_T1_2024ann's, under Sketchfab's own fixed camera =======
#
# Review (Lauren's screenshot of MRS_T1_2024ann, seen top-down and oblique, long axis running
# from upper left to lower right, unlit, on black): Sketchfab's own PATCH /v3/models/{uid}/options
# has no camera field, so the apparent angle under its one fixed default camera can only come from
# rotating the model itself (the orientation option). MRS_T1_2024ann's own screenshot is treated
# as its native, unrotated orientation (the reference, angle 0); every other model's own long
# axis, measured from its own local OBJ, is compared against it, and only rotated when the two
# differ by more than ORIENTATION_TOLERANCE_DEGREES.
#
# What was confirmed, and what was not: the vertical axis is found the same validated way
# sketchfab_copy._render_views already does (the bounding box's own smallest extent; verified
# there against a real survey, a 5.71 by 2.88 by 1.04 m box, length by width by relief in that
# order), applied here to the raw OBJ directly rather than a Metashape Model, which needs no
# Metashape at all. Sketchfab's own exact mapping from an OBJ's raw axes to its viewer's own up
# and camera axes is not published in a form this review could find (its help centre documents
# only a manual straighten tool, arrows that nudge a model 90 degrees at a time after upload, not
# an automatic per-model detection); the only way Sketchfab's own importer could still show every
# model consistently, with no per-model guesswork of its own, is a single, fixed mapping applied
# to every OBJ alike, in which case comparing each model's own raw-OBJ long axis against the
# reference's own raw-OBJ long axis is correct regardless of what that fixed mapping actually is,
# since the same fixed transform applied to both sides of a comparison cannot change its answer.
#
# A second, separate limit, found working through the maths rather than assumed: PCA finds the
# long axis as a LINE, which has no inherent direction, only two opposite ones; canonicalising its
# sign (the larger horizontal component positive, below) picks a reproducible choice, not a
# physically meaningful one (which end a transect's own marker 1 sits at, say), and nothing in a
# raw vertex cloud carries that information at all. Two models whose chunks happened to align in
# opposite senses can therefore still compute a correct axis 180 degrees out of phase: the right
# axis, the wrong end. The coordinator's own staged rollout (MRS_T1_2025_pbl first, Lauren's own
# look, before the rest) is what actually catches both this and the fixed-mapping assumption
# above; a survey that comes up backwards needs 180 degrees added to its own computed angle, and
# no rule found here predicts in advance which ones, since each chunk's own alignment is
# independent of every other's.

ORIENTATION_TOLERANCE_DEGREES = 5.0
UNIT_AXIS = {0: (1.0, 0.0, 0.0), 1: (0.0, 1.0, 0.0), 2: (0.0, 0.0, 1.0)}


def read_obj_vertices(obj_path: str) -> list:
    """Every "v x y z" line of a real OBJ file, as (x, y, z) float tuples.

    Stops as soon as a line that is not "v " follows at least one that was: every vertex line in
    a VICARIUS-delivered OBJ comes before any vt, vn or f line (confirmed against a real survey's
    own file), so a multi-gigabyte model's own, much larger face block is never read just to find
    its vertices.

    Raises:
        SketchfabCopyError: the file cannot be opened or read.
    """
    coords = []
    try:
        with open(obj_path, encoding="utf-8") as handle:
            for line in handle:
                if line.startswith("v "):
                    parts = line.split()
                    if len(parts) >= 4:
                        coords.append((float(parts[1]), float(parts[2]), float(parts[3])))
                elif coords:
                    break
    except OSError as exc:
        raise SketchfabCopyError(f"{obj_path}: cannot be read for its own vertices: {exc}") from exc
    return coords


def vertical_axis_index(vertices: list) -> int:
    """0, 1 or 2: the raw OBJ axis (x, y or z) that is vertical, the bounding box's own smallest
    extent (sketchfab_copy._render_views's own validated rule, reused here for a raw OBJ rather
    than a Metashape Model: verified there against a real survey's own 5.71 by 2.88 by 1.04 m
    box, length by width by relief in that order).

    Raises:
        SketchfabCopyError: fewer than 2 vertices (no extent to measure).
    """
    if len(vertices) < 2:
        raise SketchfabCopyError("at least two vertices are needed to find which axis is vertical")
    extents = [max(v[axis] for v in vertices) - min(v[axis] for v in vertices) for axis in range(3)]
    return extents.index(min(extents))


def _wrap_degrees(angle: float) -> float:
    """angle wrapped to (-180, 180]."""
    wrapped = angle % 360.0
    return wrapped - 360.0 if wrapped > 180.0 else wrapped


def long_axis_angle_degrees(vertices: list) -> tuple:
    """(angle, vertical_axis_index): the model's own long axis direction in its horizontal
    plane (the two axes vertical_axis_index does not name), as a signed angle in degrees, and
    which raw axis is vertical.

    The direction comes from PCA (the horizontal covariance matrix's own dominant eigenvector,
    closed form for 2 by 2), not sketchfab_copy._render_views's own simpler length-vs-width
    bounding-box comparison, because a transect that runs diagonally in its own chunk's
    horizontal plane needs a real angle, not a choice between two axis-aligned extents.

    A PCA eigenvector has no inherent sign (a line, not an arrow): canonicalised here so the
    same physical line always reads the same angle, by making its larger-magnitude horizontal
    component positive. The angle itself is atan2 of the (canonicalised) second horizontal
    component over the first, so it is 0 when the long axis runs exactly along the first
    horizontal axis, positive turning toward the second.

    Raises:
        SketchfabCopyError: fewer than 2 vertices.
    """
    up = vertical_axis_index(vertices)
    first_axis, second_axis = [axis for axis in range(3) if axis != up]
    first = [v[first_axis] for v in vertices]
    second = [v[second_axis] for v in vertices]
    count = len(vertices)
    mean_first, mean_second = sum(first) / count, sum(second) / count
    cov_first = sum((value - mean_first) ** 2 for value in first) / count
    cov_second = sum((value - mean_second) ** 2 for value in second) / count
    cov_cross = sum((first[i] - mean_first) * (second[i] - mean_second) for i in range(count)) / count
    # The dominant eigenvector angle of a 2 by 2 symmetric matrix [[cov_first, cov_cross],
    # [cov_cross, cov_second]], a standard closed form (half the angle that diagonalises it).
    theta = 0.5 * math.atan2(2.0 * cov_cross, cov_first - cov_second)
    vec_first, vec_second = math.cos(theta), math.sin(theta)
    if abs(vec_first) >= abs(vec_second):
        if vec_first < 0:
            vec_first, vec_second = -vec_first, -vec_second
    elif vec_second < 0:
        vec_first, vec_second = -vec_first, -vec_second
    return math.degrees(math.atan2(vec_second, vec_first)), up


def orientation_option(reference_angle_degrees: float, reference_axis: int, model_angle_degrees: float,
                       model_axis: int) -> Optional[dict]:
    """{"axis": [x, y, z], "angle": degrees} to PATCH onto a model so its own long axis matches
    reference_angle_degrees's, about model's own vertical axis; None when the two already agree
    within ORIENTATION_TOLERANCE_DEGREES (no PATCH call needed at all).

    The angle is reference minus model (wrapped to -180 to 180): the rotation that, applied to
    model's own current direction (about its own vertical axis, the standard right-hand sense
    Metashape's own Matrix.Rotation and Sketchfab's own WebGL viewer both use), turns it to match
    the reference's.

    Raises:
        SketchfabCopyError: reference_axis and model_axis differ (every real survey checked so
            far shares the same vertical axis letter; a model whose own does not match cannot be
            compared this way at all).
    """
    if reference_axis != model_axis:
        raise SketchfabCopyError(f"the reference's own vertical axis ({reference_axis}) and this "
                                  f"model's own ({model_axis}) differ; cannot compare their angles")
    rotation = _wrap_degrees(reference_angle_degrees - model_angle_degrees)
    if abs(rotation) <= ORIENTATION_TOLERANCE_DEGREES:
        return None
    return {"axis": list(UNIT_AXIS[model_axis]), "angle": round(rotation, 2)}
