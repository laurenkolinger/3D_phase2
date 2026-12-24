"""
Module: locations.py
Purpose: Every folder Voyager 2 reads or writes, resolved from configuration
    and validated: the Voyager 2 stage root, the Edit bench it must never
    open, the module's run root, a run folder, a test copy, a driver turn
    copy, the processing folder's psx and the output folder beside it.
Inputs: VICARIUS_ROOT, the driver's config/nas.yaml, the manual edit settings,
    the GPU ladder and claims registry, and the paths given on the command line.
Outputs: resolved pathlib paths, or a LocationError whose message is the
    refusal a person reads.
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import yaml

DEFAULT_VICARIUS_ROOT = "/mnt/rip/vicarius_drive/vicarius"
MODULE_NAME = "3D_phase2"
RUNS_SUBDIR = "inprocess"
RUN_PREFIX = "run_"
PROJECT_JSON = "project.json"
NAS_YAML_REL = ("modules", "driver", "github_repo", "config", "nas.yaml")
LADDER_REL = ("_METADATA", "gpu_ladder.yaml")
STAGE_ENV = "VOYAGER2_STAGE_ROOT"
# The module's scratch folder (platform rule "One version of record, three places"): experiments
# and throwaway copies only, each in its own <YYYYMMDD>-<slug>/ folder with a CARD.md. The default
# equals module.yaml locations.scratch.default (tests/test_locations_resolve.py).
SCRATCH_ENV = "VICARIUS_3D_PHASE2_SCRATCH"
DEFAULT_SCRATCH_ROOT = "/mnt/rip/vicarius_scratch/3D_phase2"
STAGE_KEY = "voyager2_stage_root"
WORKBENCH_KEY = "workbench_root"
STAGE_SUBFOLDER = "voyager2_stage"      # the default stage folder under the Workbench (spec A1.1)
TEST_FOLDER = re.compile(r"^test_\d{8}-\d{6}\Z")
# A driver turn copy: <stage>/batch_v2_<stamp>[-2 to -9]/turn<NNN>/<SITE>_<T#>_3D (spec 4.13 and 5.7).
BATCH_FOLDER = re.compile(r"^batch_v2_\d{8}-\d{6}(-[2-9])?\Z")
TURN_FOLDER = re.compile(r"^turn\d{3}\Z")
REGISTRY_ROOT_ENV = "VICARIUS_3D_REGISTRY_ROOT"
REGISTRY_REL = ("_METADATA", "3d")
MANUAL_EDIT_SETTINGS_REL = ("manual_edit", "settings.json")
EDIT_BENCH_KEY = "edit_bench_default"
EDIT_BENCH_FOLDER = "editbench"         # the manual edit default under the Workbench when no setting is saved
PROCESSING_FOLDER = re.compile(r"^(?P<site>[A-Za-z0-9]+)_(?P<transect>T[0-9]+)_3D\Z")
OUTPUT_SUFFIX = "_3doutput"
METASHAPE_LOCK = "lock"
FILES_SUFFIX = ".files"
LADDER_TIER = "voyager"
LADDER_MEMORY_KEY = "beside_editor_min_available_gb"
# The GPU claims registry the desktop UI writes (read only here). It is this
# machine's live process state, meaningless on any other computer, so its
# default home is the signed-in user's own state folder, never the synced
# drive. CLAIMS_REL is the legacy location under VICARIUS_ROOT: a desktop
# not yet restarted onto the new default, or another box still running
# older desktop code, may still write there, so it is read when the new
# default is absent. CLAIMS_ENV, the same variable vicarius_ui_os/gpu_claims.py
# honours, overrides both.
CLAIMS_DEFAULT = Path.home() / ".local" / "state" / "vicarius" / "gpu_claims.json"
CLAIMS_REL = ("_METADATA", "gpu_claims.json")
CLAIMS_ENV = "VICARIUS_GPU_CLAIMS_PATH"
EDITOR_KIND = "editor"


class LocationError(ValueError):
    """A folder that Voyager 2 must refuse; the message is the sentence a person reads."""


def vicarius_root() -> Path:
    """VICARIUS_ROOT from the environment, or the drive default."""
    return Path(os.environ.get("VICARIUS_ROOT") or DEFAULT_VICARIUS_ROOT)


def scratch_root() -> Path:
    """The module's scratch folder: VICARIUS_3D_PHASE2_SCRATCH from the environment, or the default."""
    return Path(os.environ.get(SCRATCH_ENV) or DEFAULT_SCRATCH_ROOT)


def _read_yaml(path: Path, what: str) -> dict:
    """Parse a YAML mapping, raising LocationError naming `what` and the path."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, yaml.YAMLError) as exc:
        raise LocationError(f"the {what} at {path} cannot be read: {exc}") from exc
    if not isinstance(data, dict):
        raise LocationError(f"the {what} at {path} is not a mapping")
    return data


def stage_root(root: Path | None = None) -> Path:
    """The Voyager 2 stage root.

    Resolution order: the VOYAGER2_STAGE_ROOT environment variable; nas.yaml
    defaults.voyager2_stage_root; else <defaults.workbench_root>/voyager2_stage.

    Raises:
        LocationError: when nas.yaml cannot be read or the value is not an
            absolute path.
    """
    from_env = os.environ.get(STAGE_ENV)
    if from_env:
        value = from_env
    else:
        nas = _read_yaml((root or vicarius_root()).joinpath(*NAS_YAML_REL), "driver configuration")
        defaults = nas.get("defaults") or {}
        value = defaults.get(STAGE_KEY)
        if not value:
            workbench = defaults.get(WORKBENCH_KEY)
            if not workbench:
                raise LocationError("nas.yaml names neither defaults.voyager2_stage_root nor defaults.workbench_root")
            value = os.path.join(workbench, STAGE_SUBFOLDER)
    if not isinstance(value, str) or not os.path.isabs(value):
        raise LocationError(f"the Voyager 2 stage root must be an absolute path, got {value!r}")
    return Path(os.path.normpath(value))


def edit_bench(root: Path | None = None):
    """The manual edit Edit bench folder Voyager 2 must never open, or None when no source names one.

    Resolution order, the same as the manual edit module's: the saved
    setting edit_bench_default in <registry root>/manual_edit/settings.json;
    else <nas.yaml defaults.workbench_root>/editbench. An unreadable source
    is skipped, never guessed.
    """
    base = root or vicarius_root()
    registry_root = Path(os.environ.get(REGISTRY_ROOT_ENV) or base.joinpath(*REGISTRY_REL))
    try:
        value = _read_yaml(registry_root.joinpath(*MANUAL_EDIT_SETTINGS_REL), "manual edit settings").get(EDIT_BENCH_KEY)
    except LocationError:
        value = None
    if not value:
        try:
            workbench = (_read_yaml(base.joinpath(*NAS_YAML_REL), "driver configuration").get("defaults") or {}).get(
                WORKBENCH_KEY)
        except LocationError:
            workbench = None
        value = os.path.join(workbench, EDIT_BENCH_FOLDER) if workbench else None
    if not isinstance(value, str) or not os.path.isabs(value):
        return None
    return Path(os.path.normpath(value))


def _inside(path: Path, folder: Path) -> bool:
    """True when `path` is `folder` or lies below it (both already normalised)."""
    return path == folder or folder in path.parents


def validate_turn_folder(value: str, stage: Path, bench) -> Path:
    """A driver turn copy: <stage>/batch_v2_<stamp>/turn<NNN>/<SITE>_<T#>_3D, never on the Edit bench.

    Parameters:
        value: the rows' processing_location.
        stage: the Voyager 2 stage root.
        bench: the Edit bench folder from edit_bench(), or None.

    Raises:
        LocationError: for a folder on the Edit bench, outside the stage,
            without the batch_v2_<stamp>/turn<NNN> parents, not named as a
            processing folder, reached through a symbolic link, or missing.
    """
    path = Path(os.path.normpath(os.path.abspath(value)))
    if bench is not None and (_inside(path, bench) or _inside(bench, path)):
        raise LocationError(f"{path} is on the Edit bench ({bench}); Voyager 2 never opens, locks or writes an "
                            f"Edit bench folder, and a real run works only on the copy the driver pulls into "
                            f"the Voyager 2 stage")
    turn, batch = path.parent, path.parent.parent
    if batch.parent != stage or not BATCH_FOLDER.match(batch.name) or not TURN_FOLDER.match(turn.name):
        raise LocationError(f"a real run works only on a driver copy at {stage}/batch_v2_<YYYYMMDD-HHMMSS>/"
                            f"turn<NNN>/<SITE>_<T#>_3D; the rows point at {path}")
    if not PROCESSING_FOLDER.match(path.name):
        raise LocationError(f"{path.name} is not a processing folder name ({{SITE}}_{{T#}}_3D)")
    _no_symlink_below(path, stage)
    if not path.is_dir():
        raise LocationError(f"the processing folder {path} is not there; the atlas row may point at an old location")
    return path


def run_root(root: Path | None = None) -> Path:
    """<VICARIUS_ROOT>/modules/3D_phase2/inprocess, where run folders live."""
    return (root or vicarius_root()) / "modules" / MODULE_NAME / RUNS_SUBDIR


def _no_symlink_below(path: Path, anchor: Path) -> None:
    """Refuse `path` when any component between `anchor` and it is a symlink."""
    current = path
    while current != anchor and current != current.parent:
        if current.is_symlink():
            raise LocationError(f"{current} is a symbolic link; Voyager 2 refuses linked folders")
        current = current.parent


def validate_run_dir(value: str, root: Path | None = None) -> Path:
    """The run folder, refused unless it is an existing run_* folder directly in the run root with a project.json.

    Raises:
        LocationError: naming the rule broken.
    """
    runs = run_root(root)
    path = Path(os.path.normpath(os.path.abspath(value)))
    if path.parent != runs or not path.name.startswith(RUN_PREFIX):
        raise LocationError(f"--run-dir must be a run_* folder directly inside {runs}, got {value}")
    _no_symlink_below(path, runs)
    if not path.is_dir() or not (path / PROJECT_JSON).is_file():
        raise LocationError(f"--run-dir {path} is not a minted run folder holding {PROJECT_JSON}")
    return path


def validate_test_source(value: str, stage: Path) -> Path:
    """A test copy: <stage root>/test_<YYYYMMDD-HHMMSS>/<SITE>_<T#>_3D, no link anywhere below the root.

    Raises:
        LocationError: for a folder outside the stage root, a parent not
            named test_<stamp>, a name that is not a processing folder, a
            symbolic link, or a folder that does not exist.
    """
    path = Path(os.path.normpath(os.path.abspath(value)))
    if path.parent.parent != stage:
        raise LocationError(f"--test-run needs --source-folder at {stage}/test_<YYYYMMDD-HHMMSS>/"
                            f"<SITE>_<T#>_3D, got {value}")
    if not TEST_FOLDER.match(path.parent.name):
        raise LocationError(f"the test copy's parent must be named test_<YYYYMMDD-HHMMSS>, got {path.parent.name}")
    if not PROCESSING_FOLDER.match(path.name):
        raise LocationError(f"{path.name} is not a processing folder name ({{SITE}}_{{T#}}_3D)")
    _no_symlink_below(path, stage)
    if not path.is_dir():
        raise LocationError(f"the test copy {path} does not exist")
    return path


def site_transect(folder: Path) -> tuple:
    """(site, transect) from a processing folder name, or LocationError."""
    match = PROCESSING_FOLDER.match(folder.name)
    if not match:
        raise LocationError(f"{folder.name} is not a processing folder name ({{SITE}}_{{T#}}_3D)")
    return match.group("site"), match.group("transect")


def output_folder(processing: Path) -> Path:
    """The output folder beside a processing folder: <SITE>_<T#>_3doutput."""
    site, transect = site_transect(processing)
    return processing.parent / f"{site.upper()}_{transect.upper()}{OUTPUT_SUFFIX}"


def the_psx(processing: Path, expected_name: str | None = None) -> Path:
    """The one top-level psx of a processing folder.

    Parameters:
        processing: the folder.
        expected_name: when given (the registry's psx_file basename), the psx
            must carry this name.

    Raises:
        LocationError: for no psx, more than one, or a different name.
    """
    found = sorted(p for p in processing.glob("*.psx") if p.is_file())
    if len(found) != 1:
        raise LocationError(f"{processing} must hold exactly one top-level psx, found {len(found)}")
    if expected_name and found[0].name != expected_name:
        raise LocationError(f"{processing} holds {found[0].name}, but the registry names {expected_name}")
    return found[0]


def metashape_lock(psx: Path) -> Path:
    """The lock file Metashape keeps while a window has the project open: <stem>.files/lock."""
    return psx.with_name(psx.stem + FILES_SUFFIX) / METASHAPE_LOCK


def ladder_min_available_gb(root: Path | None = None):
    """The VOYAGER tier's beside_editor_min_available_gb from the GPU ladder, or None when absent.

    Raises:
        LocationError: when the ladder exists but cannot be parsed, or the
            value is not a positive number.
    """
    path = (root or vicarius_root()).joinpath(*LADDER_REL)
    if not path.exists():
        return None
    ladder = _read_yaml(path, "GPU ladder")
    for tier in ladder.get("tiers") or []:
        if isinstance(tier, dict) and tier.get("name") == LADDER_TIER and LADDER_MEMORY_KEY in tier:
            value = tier[LADDER_MEMORY_KEY]
            if isinstance(value, bool) or not isinstance(value, (int, float)) or value <= 0:
                raise LocationError(f"{path}: {LADDER_MEMORY_KEY} must be a positive number")
            return float(value)
    return None


def claims_file(base: Path) -> Path:
    """The GPU claims registry path to read, in priority order.

    Order: the VICARIUS_GPU_CLAIMS_PATH environment variable when set; else
    CLAIMS_DEFAULT (the desktop's machine-local state folder) when a file
    exists there; else <base>/_METADATA/gpu_claims.json (CLAIMS_REL, the
    legacy location on the synced drive) when a file exists there; else
    CLAIMS_DEFAULT again, which then reads as absent to the caller, the same
    as before the registry moved off the synced drive.

    Parameters:
        base: the VICARIUS root, used only to find the legacy file.
    """
    from_env = os.environ.get(CLAIMS_ENV)
    if from_env:
        return Path(from_env)
    if CLAIMS_DEFAULT.exists():
        return CLAIMS_DEFAULT
    legacy = base.joinpath(*CLAIMS_REL)
    if legacy.exists():
        return legacy
    return CLAIMS_DEFAULT


def editor_claim_active(root: Path | None = None) -> bool:
    """Say whether a manual edit window holds a GPU claim right now.

    A tier whose ladder kind is "editor" is a manual edit window's Metashape
    (spec D 4.16). Voyager 2 reads the claims registry only; the desktop UI on
    port 5090 is its one writer.

    Parameters:
        root: the VICARIUS root, VICARIUS_ROOT by default, used only to find
            the legacy claims file. See claims_file() for how the path to
            read is chosen among the environment override, the desktop's
            machine-local default, and that legacy location.
    Returns:
        True when a claim names an editor tier, and also when the claims file
        exists but cannot be read or is not the registry's shape (never fail
        open: the stricter memory figure then applies); False when the ladder
        names no editor tier, the claims file is absent, or no claim is an editor.
    Raises:
        LocationError: when the ladder exists but cannot be parsed.
    """
    base = root or vicarius_root()
    ladder_path = base.joinpath(*LADDER_REL)
    if not ladder_path.exists():
        return False
    editor_tiers = {tier.get("name") for tier in _read_yaml(ladder_path, "GPU ladder").get("tiers") or []
                    if isinstance(tier, dict) and tier.get("kind") == EDITOR_KIND}
    if not editor_tiers:
        return False
    claims_path = claims_file(base)
    if not claims_path.exists():
        return False
    try:
        claims = json.loads(claims_path.read_text(encoding="utf-8")).get("claims")
    except (OSError, ValueError, AttributeError):
        return True
    if not isinstance(claims, dict) or not all(isinstance(c, dict) for c in claims.values()):
        return True
    return any(claim.get("tier") in editor_tiers for claim in claims.values())
