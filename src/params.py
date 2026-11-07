"""
Module: params.py
Purpose: Load and validate Voyager 2's parameters: the module defaults in
    config/voyager2_defaults.yaml, overlaid by the `voyager2:` block of a
    voyagerparams version file when one is given.
Inputs: the defaults file and an optional params file path.
Outputs: one plain dict with every key validated, plus the version string the
    params file declares in its header comment.
"""
from __future__ import annotations

import re
from pathlib import Path

import yaml

MODULE_ROOT = Path(__file__).resolve().parents[1]
DEFAULTS_PATH = MODULE_ROOT / "config" / "voyager2_defaults.yaml"
BLOCK = "voyager2"
VERSION_LINE = re.compile(r"^#\s*params_version:\s*(\S+)\s*$", re.MULTILINE)
MAX_PREVIEW_SIDE_PX = 16384
MIN_PREVIEW_SIDE_PX = 64
MAX_GPU_MASK = 2 ** 16 - 1
# sketchfab.max_faces and sketchfab.texture_size_px: the same order of magnitude as preview's own
# pixel bounds, wide enough for a real survey (the brief's default is 1,000,000 faces and an 8192
# texture page) while still refusing an obvious typo (0, or a texture far past what Sketchfab or
# a browser GPU can hold).
MIN_SKETCHFAB_FACES = 1000
MAX_SKETCHFAB_FACES = 10_000_000
MIN_SKETCHFAB_TEXTURE_PX = 64
MAX_SKETCHFAB_TEXTURE_PX = 16384
# sketchfab.skip_seasons lists tokens in this exact shape: a survey year immediately followed by
# its season (flyover.parse_readable_id's own "ann" or "_pbl"), for example "2023ann" or
# "2024_pbl". The year is part of the token because the exclusion is Lauren's own ruling by year,
# never a season excluded in every year it occurs.
SKETCHFAB_SEASON_TOKEN = re.compile(r"^\d{4}(?:ann|_pbl)\Z")
# The DEM source Voyager 2 rebuilds itself; any other source is exported as built.
DEM_REBUILT = "model"
# texture_tone.MAX_THREADS, copied rather than imported: this file is also loaded under the UI venv
# (tests, run_phase2.py's own launch), which has no numpy, and texture_tone.py imports numpy unconditionally.
MIN_COLOUR_THREADS = 1
MAX_COLOUR_THREADS = 16

CHOICES = {
    ("dem", "source"): ("model", "step1_elevation"),
    ("orthomosaic", "surface"): ("model", "elevation"),
    ("orthomosaic", "blending_mode"): ("MosaicBlending", "AverageBlending", "DisabledBlending"),
    ("model_export", "texture_format"): ("TIFF", "PNG", "JPEG"),
}
NON_NEGATIVE = {("min_free_disk_gb",), ("compute", "min_available_gb"), ("dem", "resolution_mm"),
                ("orthomosaic", "resolution_mm")}
POSITIVE = {("output_estimate_gb_per_timepoint",), ("working_estimate_gb_per_timepoint",), ("psx", "upload_cap_gb"),
           ("colour_correction", "timeout_s"), ("flyover", "timeout_s"), ("sketchfab", "max_upload_mb")}
GB = 1_000_000_000


class ParamsError(ValueError):
    """A parameter file that cannot be used; the message names the key and the file."""


def _load_yaml(path: Path) -> dict:
    """Parse a YAML file into a dict, raising ParamsError with the path on any failure."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise ParamsError(f"the parameter file {path} cannot be read: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get(BLOCK), dict):
        raise ParamsError(f"the parameter file {path} has no `{BLOCK}:` block")
    return data[BLOCK]


def _overlay(base: dict, override: dict, where: str, path: Path) -> dict:
    """Copy `base` with every key of `override` applied; an unknown key or a type change is refused."""
    merged = dict(base)
    for key, value in override.items():
        dotted = f"{where}{key}"
        if key not in base:
            raise ParamsError(f"{path}: unknown Voyager 2 parameter {dotted}")
        if isinstance(base[key], dict):
            if not isinstance(value, dict):
                raise ParamsError(f"{path}: {dotted} must be a block of keys")
            merged[key] = _overlay(base[key], value, dotted + ".", path)
            continue
        if isinstance(base[key], bool) != isinstance(value, bool):
            raise ParamsError(f"{path}: {dotted} must be true or false like its default")
        if not isinstance(value, type(base[key])) and not (
                isinstance(base[key], (int, float)) and isinstance(value, (int, float))):
            raise ParamsError(f"{path}: {dotted} must be a {type(base[key]).__name__}")
        merged[key] = value
    return merged


def _get(params: dict, keys: tuple):
    """The value at a key path."""
    value = params
    for key in keys:
        value = value[key]
    return value


def _validate(params: dict, path: Path) -> None:
    """Range and choice checks on the merged parameters."""
    for keys, allowed in CHOICES.items():
        if _get(params, keys) not in allowed:
            raise ParamsError(f"{path}: {'.'.join(keys)} must be one of {', '.join(allowed)}")
    for keys in NON_NEGATIVE | POSITIVE:
        value = _get(params, keys)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0 or (
                keys in POSITIVE and value == 0):
            rule = "above zero" if keys in POSITIVE else "zero or more"
            raise ParamsError(f"{path}: {'.'.join(keys)} must be a number {rule}, got {value!r}")
    mask = params["compute"]["gpu_mask"]
    if isinstance(mask, bool) or not isinstance(mask, int) or not 0 <= mask <= MAX_GPU_MASK:
        raise ParamsError(f"{path}: compute.gpu_mask must be a whole number from 0 to {MAX_GPU_MASK}")
    side = params["preview"]["max_side_px"]
    if isinstance(side, bool) or not isinstance(side, int) or not MIN_PREVIEW_SIDE_PX <= side <= MAX_PREVIEW_SIDE_PX:
        raise ParamsError(f"{path}: preview.max_side_px must be a whole number from "
                          f"{MIN_PREVIEW_SIDE_PX} to {MAX_PREVIEW_SIDE_PX}")
    dem = params["dem"]
    if dem["source"] != DEM_REBUILT and dem["resolution_mm"]:
        raise ParamsError(f"{path}: dem.resolution_mm sets the pixel size of the DEM Voyager 2 rebuilds; with "
                          f"dem.source {dem['source']} the DEM is exported exactly as Voyager 1 built it, so "
                          f"dem.resolution_mm must stay 0")
    colour = params["colour_correction"]
    threads = colour["threads"]
    if isinstance(threads, bool) or not isinstance(threads, int) or not MIN_COLOUR_THREADS <= threads <= MAX_COLOUR_THREADS:
        raise ParamsError(f"{path}: colour_correction.threads must be a whole number from "
                          f"{MIN_COLOUR_THREADS} to {MAX_COLOUR_THREADS}")
    if not isinstance(colour["interpreter"], str) or not colour["interpreter"].strip():
        raise ParamsError(f"{path}: colour_correction.interpreter must be the path of a python interpreter")
    flyover = params["flyover"]
    if not isinstance(flyover["interpreter"], str) or not flyover["interpreter"].strip():
        raise ParamsError(f"{path}: flyover.interpreter must be the path of a python interpreter")
    if not isinstance(flyover["blender"], str) or not flyover["blender"].strip():
        raise ParamsError(f"{path}: flyover.blender must be the path of a Blender executable")
    _validate_sketchfab(params["sketchfab"], path)


def _validate_sketchfab(sketchfab: dict, path: Path) -> None:
    """Range and type checks on the sketchfab: block, split out of _validate for its own clarity."""
    faces = sketchfab["max_faces"]
    if isinstance(faces, bool) or not isinstance(faces, int) or not MIN_SKETCHFAB_FACES <= faces <= MAX_SKETCHFAB_FACES:
        raise ParamsError(f"{path}: sketchfab.max_faces must be a whole number from "
                          f"{MIN_SKETCHFAB_FACES} to {MAX_SKETCHFAB_FACES}")
    texture_px = sketchfab["texture_size_px"]
    if isinstance(texture_px, bool) or not isinstance(texture_px, int) or not (
            MIN_SKETCHFAB_TEXTURE_PX <= texture_px <= MAX_SKETCHFAB_TEXTURE_PX):
        raise ParamsError(f"{path}: sketchfab.texture_size_px must be a whole number from "
                          f"{MIN_SKETCHFAB_TEXTURE_PX} to {MAX_SKETCHFAB_TEXTURE_PX}")
    if not isinstance(sketchfab["keyring_entry"], str) or not sketchfab["keyring_entry"].strip():
        raise ParamsError(f"{path}: sketchfab.keyring_entry must be the keyring entry name")
    tags = sketchfab["tags"]
    if not isinstance(tags, list) or not all(isinstance(t, str) and t.strip() for t in tags):
        raise ParamsError(f"{path}: sketchfab.tags must be a list of non-empty strings")
    skip_seasons = sketchfab["skip_seasons"]
    if not isinstance(skip_seasons, list) or not all(
            isinstance(s, str) and SKETCHFAB_SEASON_TOKEN.match(s) for s in skip_seasons):
        raise ParamsError(f"{path}: sketchfab.skip_seasons must be a list of year-plus-season tokens "
                          f"like '2023ann' or '2024_pbl' (a survey year immediately followed by ann or _pbl)")
    for flag in ("enabled", "is_private", "is_draft"):
        if not isinstance(sketchfab[flag], bool):
            raise ParamsError(f"{path}: sketchfab.{flag} must be true or false")


def run_estimate_bytes(params: dict, timepoints: int) -> int:
    """The free space a run over `timepoints` needs before it starts, in bytes.

    Each timepoint needs room for its products and its share of the saved
    psx (output_estimate_gb_per_timepoint) plus the orthomosaic asset its
    build adds to the working copy on the stage
    (working_estimate_gb_per_timepoint).

    Raises:
        ValueError: for a timepoint count that is not a whole number 0 or more.
    """
    if isinstance(timepoints, bool) or not isinstance(timepoints, int) or timepoints < 0:
        raise ValueError(f"the timepoint count must be a whole number 0 or more, got {timepoints!r}")
    per_timepoint = params["output_estimate_gb_per_timepoint"] + params["working_estimate_gb_per_timepoint"]
    return int(timepoints * per_timepoint * GB)


def load(params_file=None, defaults_path: Path = DEFAULTS_PATH) -> tuple:
    """The validated parameters and the version they came from.

    Parameters:
        params_file: a voyagerparams version file, or None for the defaults.
        defaults_path: the module defaults (tests pass another).

    Returns:
        (params dict, version string): the version is the file's
        `# params_version:` header, "module-defaults" without a file, or
        "custom" when the file carries no header.

    Raises:
        ParamsError: for an unreadable file, a missing block, an unknown key,
            a wrong type, or a value out of range.
    """
    defaults = _load_yaml(Path(defaults_path))
    if params_file is None:
        _validate(defaults, Path(defaults_path))
        return defaults, "module-defaults"
    path = Path(params_file)
    merged = _overlay(defaults, _load_yaml(path), "", path)
    _validate(merged, path)
    match = VERSION_LINE.search(path.read_text(encoding="utf-8"))
    return merged, (match.group(1) if match else "custom")
