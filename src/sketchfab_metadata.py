"""
Module: src/sketchfab_metadata.py
Purpose: Build the title and description VICARIUS gives a survey's Sketchfab model: the title
    from the site's full name, transect and TCRMP period in words (flyover.py's own naming
    rules, reused here rather than duplicated); the description from a one-paragraph template
    (sketchfab.description_template, "{variable}" substitution and nestable "[optional text]",
    the Voyager 2 setup window's own per-batch edit, review T20261107) filled from the 3D
    registry's own facts and run records, a unit and its full name on every number, never the
    string "UVI". Pure Python, no Metashape and no network, so it is safe to import from
    Metashape's own embedded Python (src/step2_export.py, by way of src/sketchfab_copy.py) and
    from ordinary Python alike (tools/sketchfab_publish.py); the facts themselves are read by
    whichever caller already has them (the registry, for a finished survey, or the run's own
    in-memory result, mid-run), never by this module.
Inputs: a readable id, the platform's site name table (flyover.read_site_names's own shape),
    and the individual facts a description names, each optional; a fact the caller could not
    find is passed as None and drops its own [optional] part of the template, never shown as
    blank or "unknown" (Lauren's own ruling).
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

PROGRAM_NAME_PROSE = "The Territorial Coral Reef Monitoring Program (TCRMP), US Virgin Islands,"
# Lowercase, hyphenated: the description's own prose (flyover.SEASON_WORDS stays sentence case,
# unhyphenated, for its own label line, a different context with a different house rule).
SEASON_WORDS_PROSE = {"ann": "annual", "_pbl": "post-bleaching"}
LINKS_LINE = "See https://vitcrmp.org and https://vicarlab.org for more."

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


def _significant_figures(value: float) -> str:
    """value (assumed zero or positive) formatted to at least 2 significant figures: 1 decimal
    already gives that once value is 1 or more, but a smaller one needs more (0.046 keeps 3
    decimals, "0.046", never the misleading "0.0" a flat 1 decimal would give; review, the fault
    BPT_T2_2025_pbl's own 0.046 read as before this fix).

    The shared core of _significant_percent, factored out (review T20261107) so a description
    template's own scale_error_pct variable can reuse the identical rounding without the
    trailing "%" the template's own literal text already supplies.
    """
    if value <= 0:
        return "0"
    decimals = 1
    if value < 1:
        leading_zeros = -math.floor(math.log10(value)) - 1
        decimals = max(1, leading_zeros + 2)
    return f"{value:.{decimals}f}"


def _significant_percent(pct: float) -> str:
    """pct as a percentage with at least 2 significant figures (see _significant_figures):
    "0.046%", never rounded to the misleading "0.0%" a flat 1 decimal would show."""
    return f"{_significant_figures(pct)}%"


# == the description template: {variable} substitution and nestable [optional text] ==============
#
# Review T20261107 (Lauren adds: the Voyager 2 setup window shows this template, "the default
# version populated with variables", so she can edit it per batch): sketchfab.description_template
# in config/voyager2_defaults.yaml carries the text below as its default, reproducing the wording
# her five writing skills already approved (nov07-sketchfab-description-fixes) exactly. A run can
# carry its own template instead (run_phase2.py's own --sketchfab-description-template), parsed
# and rendered the same way.
#
# A "[...]" span is dropped to nothing when a bare "{variable}" directly inside it (not inside a
# nested "[...]" of its own, which resolves independently first) has no value; nesting lets the
# area and scale parentheticals each drop on their own without taking the whole dimensions
# sentence with them, the way the hand-written code this template replaces already did. A bare
# "{variable}" outside every "[...]" (site, transect, season from the readable id itself, always
# known once it parses; faces and texture_px, sketchfab.max_faces and sketchfab.texture_size_px,
# always a real validated number in practice, never actually missing for a real publish) is
# required: build_description refuses rather than quietly print a broken sentence around a blank.

DEFAULT_DESCRIPTION_TEMPLATE = (
    "The Territorial Coral Reef Monitoring Program (TCRMP), US Virgin Islands, filmed transect "
    "{transect} at {site}[ on {date_filmed}] during its {season} survey.[ The model is about "
    "{length_m} m long and {width_m} m wide[ ({area_m2} m² of reef surface)][, with a scale "
    "error of {scale_error_mm} mm ({scale_error_pct}% of scale-bar length)].] This web version "
    "has {faces} faces and one {texture_px} px texture. See https://vitcrmp.org and "
    "https://vicarlab.org for more.")

KNOWN_DESCRIPTION_VARIABLES = frozenset({
    "site", "transect", "date_filmed", "season", "length_m", "width_m", "area_m2",
    "scale_error_mm", "scale_error_pct", "faces", "texture_px"})


class TemplateError(ValueError):
    """A description template that cannot be used: an unknown variable or an unmatched bracket or
    brace. The message names the problem in plain words; raised by parse_description_template,
    never silently swallowed, so a broken custom template (the Voyager 2 setup window's own
    per-batch edit, review T20261107) is refused before anything is built from it."""


class _TemplateText:
    """A literal run of characters, copied into the rendered description unchanged."""

    def __init__(self, text: str) -> None:
        """Store text exactly as parsed, no further processing."""
        self.text = text


class _TemplateVar:
    """A "{name}" placeholder, substituted for values[name] at render time."""

    def __init__(self, name: str) -> None:
        """Store the variable's own name, the text between the "{" and "}" that named it."""
        self.name = name


class _TemplateOptional:
    """A "[...]" span: rendered as its own children joined, or dropped to nothing when a bare
    "{variable}" directly inside it (not inside a nested "[...]" of its own) has no value."""

    def __init__(self, children: list) -> None:
        """Store the parsed nodes between this span's own "[" and "]"."""
        self.children = children


def parse_description_template(text: str) -> list:
    """text parsed into a list of _TemplateText/_TemplateVar/_TemplateOptional nodes, every
    _TemplateVar name already checked against KNOWN_DESCRIPTION_VARIABLES.

    Example: "a{site}[ b{transect}]" parses to [_TemplateText("a"), _TemplateVar("site"),
    _TemplateOptional([_TemplateText(" b"), _TemplateVar("transect")])].

    Raises:
        TemplateError: an unmatched "[", "]" or "{" (the message names which), or a "{name}"
            outside KNOWN_DESCRIPTION_VARIABLES (the message names it).
    """
    nodes, pos = _parse_template_nodes(text, 0, top_level=True)
    assert pos == len(text)  # top_level=True only returns early on "]", refused inside instead
    _check_known_variables(nodes)
    return nodes


def _parse_template_nodes(text: str, pos: int, top_level: bool) -> tuple:
    """One bracket level's own nodes, from text[pos:]: (nodes, the position just past this
    level's content). A nested call (top_level=False) stops at, and consumes, the "]" that
    closes it; the top-level call never expects one, and raises if it meets one anyway."""
    nodes: list = []
    buffer: list = []

    def flush() -> None:
        """Close out the literal text collected in buffer so far as one _TemplateText node."""
        if buffer:
            nodes.append(_TemplateText("".join(buffer)))
            buffer.clear()

    while pos < len(text):
        char = text[pos]
        if char == "{":
            end = text.find("}", pos + 1)
            if end == -1:
                raise TemplateError("the description template has an unmatched '{' with no closing '}'")
            flush()
            nodes.append(_TemplateVar(text[pos + 1:end]))
            pos = end + 1
        elif char == "[":
            flush()
            children, pos = _parse_template_nodes(text, pos + 1, top_level=False)
            nodes.append(_TemplateOptional(children))
        elif char == "]":
            if top_level:
                raise TemplateError("the description template has an unmatched ']' with no opening '['")
            flush()
            return nodes, pos + 1
        else:
            buffer.append(char)
            pos += 1
    if not top_level:
        raise TemplateError("the description template has an unmatched '[' with no closing ']'")
    flush()
    return nodes, pos


def _check_known_variables(nodes: list) -> None:
    """Raises TemplateError naming the first "{variable}" outside KNOWN_DESCRIPTION_VARIABLES, at
    any nesting depth."""
    for node in nodes:
        if isinstance(node, _TemplateVar) and node.name not in KNOWN_DESCRIPTION_VARIABLES:
            raise TemplateError(f"the description template names an unknown variable {{{node.name}}}; "
                               f"expected one of {', '.join(sorted(KNOWN_DESCRIPTION_VARIABLES))}")
        if isinstance(node, _TemplateOptional):
            _check_known_variables(node.children)


class _MissingTemplateValue(Exception):
    """Raised while rendering a bare "{variable}" with no value; caught by the nearest enclosing
    _TemplateOptional (which drops itself and contributes nothing), or escapes
    render_description_template entirely when nothing encloses the variable that raised it."""

    def __init__(self, name: str) -> None:
        """Store the missing variable's own name, for render_description_template's own message."""
        self.name = name
        super().__init__(name)


def _render_template_nodes(nodes: list, values: dict, suppressed: set) -> str:
    """nodes rendered against values (every KNOWN_DESCRIPTION_VARIABLES key present, each a real
    string or None); a _TemplateOptional whose id() is in `suppressed` drops without even
    visiting its own children (render_description_template's own character-limit fallback).

    Raises:
        _MissingTemplateValue: a bare "{variable}" (outside any _TemplateOptional that would
            otherwise catch this itself) has no value.
    """
    parts = []
    for node in nodes:
        if isinstance(node, _TemplateText):
            parts.append(node.text)
        elif isinstance(node, _TemplateVar):
            value = values[node.name]
            if value is None:
                raise _MissingTemplateValue(node.name)
            parts.append(value)
        elif id(node) not in suppressed:
            try:
                parts.append(_render_template_nodes(node.children, values, suppressed))
            except _MissingTemplateValue:
                pass  # this optional part drops; its own variable is not "missing" above it
    return "".join(parts)


def render_description_template(nodes: list, values: dict, max_chars: int = DESCRIPTION_MAX_CHARS) -> str:
    """The rendered text, within max_chars: every "[optional part]" kept first; over the limit,
    the template's own top-level optional parts drop one at a time, last to first (each drop
    kept for the next attempt too), until it fits.

    Example: nodes from "{site}[ long][ longer]" with every variable known renders whole first;
    over max_chars it retries with "[ longer]" dropped, then with "[ long]" dropped too.

    Raises:
        ValueError: a bare "{variable}" outside every "[...]" has no value (the template's own
            author left it unbracketed, so it is required, never silently blank); or the text is
            still over max_chars with every top-level optional part dropped.
    """
    top_level_optionals = [node for node in nodes if isinstance(node, _TemplateOptional)]
    suppressed: set = set()

    def render() -> str:
        """One render attempt against the current `suppressed` set, as a ValueError rather
        than the internal _MissingTemplateValue a caller of this module should never see."""
        try:
            return _render_template_nodes(nodes, values, suppressed)
        except _MissingTemplateValue as exc:
            raise ValueError(f"the description template needs {{{exc.name}}}, which has no value "
                             f"here and is not inside [optional brackets]") from exc

    text = render()
    if len(text) <= max_chars:
        return text
    for node in reversed(top_level_optionals):
        suppressed.add(id(node))
        text = render()
        if len(text) <= max_chars:
            return text
    raise ValueError(f"the description is {len(text)} characters, over the {max_chars}-character "
                     f"limit even with every optional part of the template dropped")


def build_description(readable_id: str, site_names: dict, *, date_filmed: Optional[str] = None,
                      coverage_area_m2: Optional[float] = None, coverage_length_m: Optional[float] = None,
                      coverage_width_m: Optional[float] = None, scale_error_pct: Optional[float] = None,
                      scale_error_mm: Optional[float] = None, target_faces: Optional[int] = None,
                      texture_size_px: Optional[int] = None, description_template: Optional[str] = None) -> str:
    """The Sketchfab description: description_template (DEFAULT_DESCRIPTION_TEMPLATE when None)
    filled with this survey's own values, within Sketchfab's own DESCRIPTION_MAX_CHARS. A fact
    the caller could not find drops its own part of the template, never leaving a fragment;
    never writes "UVI".

    Parameters:
        readable_id, site_names: the survey's own site, transect, year and season, and the
            platform's own site name table (flyover.read_site_names's own shape), for the site,
            transect and season template variables. An id that does not parse as a readable id
            returns a short, fixed sentence instead of filling the template at all (every other
            parameter is then ignored), naming no survey specifics this function was not given.
        date_filmed: "22 November 2024" (filmed_date_words's own shape).
        coverage_area_m2: the chunk's own 3 by 3 mesh surface area (Metashape's Model.area(), not
            a planar footprint; confirmed by introspection, src/step2_export.py's own
            `area = round(model.area(), 4)`), worded "m2 of reef surface" for that reason.
        coverage_length_m, coverage_width_m: the chunk's own planar footprint (its bounding box's
            own larger and smaller horizontal span), shown alongside the area, or alone.
        scale_error_pct, scale_error_mm: the registry's own scale_error_pct and scale_error_mm,
            each the mean absolute scale-bar error (confirmed by introspection,
            3D_phase_1's scale_utils.mean_scale_bar_error: "sum(errors) / len(errors)"), worded
            as a plain "scale error" here, short, for a public page, not a methods section.
        target_faces, texture_size_px: sketchfab.max_faces and sketchfab.texture_size_px, the
            decimation and texture settings this copy was built to: the actual delivered face
            count can be smaller on a survey a zip-size retry decimated further (review,
            tools/sketchfab_publish.py's own docstring), so this names the target, not a promise
            about the exact final count. The default template names both outside any [optional]
            bracket (review T20261107): always a real number in practice, never actually missing.
        description_template: sketchfab.description_template's own text (DEFAULT_DESCRIPTION_TEMPLATE
            when None), parse_description_template's own syntax.

    Returns:
        The description text.

    Raises:
        TemplateError: description_template (or the default) has an unknown variable or an
            unmatched bracket or brace.
        ValueError: a required (unbracketed) variable has no value, or the text is still over
            DESCRIPTION_MAX_CHARS with every optional part of the template dropped.
    """
    parsed = flyover.parse_readable_id(readable_id)
    if parsed is None:
        return f"{PROGRAM_NAME_PROSE} built this 3D model. {LINKS_LINE}"
    site_name = site_names.get(parsed.site_code) or parsed.site_code
    season_word = SEASON_WORDS_PROSE[parsed.season_token]
    values = {
        "site": site_name,
        "transect": str(parsed.transect),
        "season": f"{parsed.year} {season_word}",
        "date_filmed": date_filmed,
        "length_m": None if coverage_length_m is None else f"{coverage_length_m:.1f}",
        "width_m": None if coverage_width_m is None else f"{coverage_width_m:.1f}",
        "area_m2": None if coverage_area_m2 is None else f"{coverage_area_m2:.1f}",
        "scale_error_mm": None if scale_error_mm is None else f"{scale_error_mm:.1f}",
        "scale_error_pct": None if scale_error_pct is None else _significant_figures(scale_error_pct),
        "faces": None if target_faces is None else f"{target_faces:,}",
        "texture_px": None if texture_size_px is None else str(texture_size_px),
    }
    nodes = parse_description_template(description_template or DEFAULT_DESCRIPTION_TEMPLATE)
    return render_description_template(nodes, values)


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
