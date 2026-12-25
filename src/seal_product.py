"""
Module: seal_product.py
Purpose: The seal step of Voyager 2 on the new places: one season's products
    are cut out of a Voyager 2 output folder (<SITE>_<T#>_3doutput) into a
    flat product folder, <product root>/<short id>/, which is then sealed with
    MANIFEST.sha256 and never written into again. The plan of the seal (which
    file becomes which product file, the material files' new text, README.txt,
    product.json with the code of every step) is the shared seal plan of the
    3D library, re-exported here (SealPlan, plan_seal), so a seal on this
    machine and the move tool's seal in place on the server do the same thing.
    This file carries out a plan (execute_seal) and writes the transect
    manifest VIGIL and VANGUARD read over sealed folders (transect_vigil_manifest).
Inputs: a SealPlan; the output folder; the product root (the folder that
    holds product folders: layout3d.local_product_folder(settings, short id)
    names <tear processing>/product/<short id>, whose parent is the root).
Outputs: <product root>/<short id>/ holding the product files, README.txt,
    product.json and MANIFEST.sha256; while it is written it is named
    <short id>.partial-<YYYYMMDD-HHMMSS>, which no reader takes for a product.
    transect_vigil_manifest writes vigil_manifest.json in the folder it is given.

How a seal moves bytes ("never multiply storage"): every product file that is
a file of the output folder unchanged (orthomosaic, elevation, preview,
texture pages, markers, reports) is renamed into the product folder on the
same disk, never copied; a seal across two disks is refused. A model (.obj)
names its material file on one line, so it is written anew with that one line
changed (seal_plan.relink_obj_lines) and its source stays in the output
folder; a material file is written from the plan's text. Nothing is deleted:
leftovers and every source the seal does not rename stay where they are.

Python 3.9 and the standard library only, so the move tool imports this file
under /usr/bin/python3 and Metashape's own interpreter could too.
"""

# Annotations are lazy so this file imports on Python 3.9 (see above).
from __future__ import annotations

import datetime
import errno
import fcntl
import hashlib
import json
import os
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterator, List, Mapping, Optional, Sequence, Tuple

DEFAULT_VICARIUS_ROOT = "/mnt/rip/vicarius_drive/vicarius"
LIBRARY_REL = ("_METADATA", "3d")


def _library_dir() -> str:
    """The shared 3D library folder, <VICARIUS_ROOT>/_METADATA/3d."""
    return os.path.join(os.environ.get("VICARIUS_ROOT") or DEFAULT_VICARIUS_ROOT, *LIBRARY_REL)


def _import_library():
    """(layout3d, naming3d, seal_plan) of the shared 3D library; ImportError naming the folder when absent."""
    lib = _library_dir()
    if lib not in sys.path:
        sys.path.append(lib)        # last, so no library file shadows a module of the caller
    try:
        import layout3d
        import naming3d
        import seal_plan
    except ImportError as exc:
        raise ImportError(f"The 3D library at {lib} could not be imported for the seal step: {exc}") from exc
    return layout3d, naming3d, seal_plan


layout3d, naming3d, seal_plan = _import_library()

# The shared seal plan, re-exported: one plan, one version of record (the 3D library's seal_plan.py).
SealPlan = seal_plan.SealPlan
SealPlanError = seal_plan.SealPlanError
plan_seal = seal_plan.plan_seal
relink_obj_lines = seal_plan.relink_obj_lines
MTLLIB = seal_plan.MTLLIB

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MANIFEST_NAME = layout3d.MANIFEST_NAME
README_NAME = layout3d.README_NAME
PRODUCT_JSON_NAME = "product.json"
PARTIAL_MARK = layout3d.PARTIAL_MARK
STAMP_FORMAT = "%Y%m%d-%H%M%S"
AST = datetime.timezone(datetime.timedelta(hours=-4))
TEXT_ENCODING = "utf-8"
MODEL_ERRORS = "surrogateescape"     # a model's bytes come back exactly, whatever they hold
OWN_TMP_PREFIX = ".seal-tmp-"        # a file this step writes here first, renamed once whole
# layout3d.seal writes its manifest through ".MANIFEST.sha256.tmp<pid>"; one left by a stop is its own.
_LIBRARY_TMP = re.compile(r"^\." + re.escape(MANIFEST_NAME) + r"\.tmp[0-9]+\Z")
PLAN_FIELDS = ("short_id", "renames", "rewrites", "readme_text", "product_json", "leftovers", "relinks")
VIGIL_MANIFEST_NAME = "vigil_manifest.json"
# The manifest's own version, VIGIL's reading contract: major 2 (VIGIL reads majors 1 and 2, tagfab
# vigil_manifest.py SUPPORTED_MAJORS), minor 1 for the two keys a sealed timepoint adds
# (product_folder, manifest_sha256) to the run's own entry (manifest_out.SCHEMA_VERSION 2.0.0).
VIGIL_SCHEMA = "2.1.0"
VIGIL_MAJOR = "2"
RUN_MANIFEST_MAX_BYTES = 1_000_000   # tagfab vigil_manifest.py MANIFEST_MAX_BYTES
RUN_HEADER_KEYS = ("pixel_origin", "markers_pixels")   # the run header keys a transect manifest keeps
VIGIL_RUN_KIND = "driver"            # sealed products come of a real turn only
VIGIL_RUN_ID = "sealed products"
ORTHO_WORD = "orthomosaic"
# vigil_manifest.json path key (manifest_out.PATH_KEYS, psx aside) -> (product word, extension) of the
# sealed folder's file; a run entry's other keys are facts of the survey and are kept as they are.
VIGIL_PATHS = {"ortho": ("orthomosaic", ".tif"), "ortho_world": ("orthomosaic", ".tfw"),
               "dem": ("elevation", ".tif"),
               "model": ("model_high", ".obj"), "markers": ("markers", ".csv"),
               "preview": ("preview", ".jpg"), "report": ("voyager2", ".pdf"),
               "manual_edit_report": ("manual-edit", ".pdf")}
JSON_INDENT = 2


class SealError(layout3d.LayoutError):
    """Every refusal of the seal step; the message is one sentence naming what, where and why."""


# ---------------------------------------------------------------------------
# Checking the plan and the folders
# ---------------------------------------------------------------------------

def _check_text_name(value, what: str) -> str:
    """One plain file name: text, no slash, no control character, not hidden, not '.' or '..'."""
    if not isinstance(value, str) or not value or "/" in value or "\\" in value or value.startswith("."):
        raise SealError(f"The seal plan names the {what} {value!r}, which is not one plain file name.")
    if any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise SealError(f"The seal plan names the {what} {value!r}, which holds a control character.")
    return value


def _check_relative(value, what: str) -> str:
    """One plain path inside the output folder: no '.', '..' or empty part, no control character."""
    if not isinstance(value, str) or not value or value.startswith("/") or "\\" in value:
        raise SealError(f"The seal plan names the {what} {value!r}, which is not a path inside the output folder.")
    if any(part in ("", ".", "..") for part in value.split("/")) or any(ord(c) < 32 or ord(c) == 127 for c in value):
        raise SealError(f"The seal plan names the {what} {value!r}, which is not a plain path inside the output folder.")
    return value


def _check_plan(plan) -> Dict[str, int]:
    """Check a plan's fields and names; the bytes product.json gives each product file.

    Read by attribute, never by class, so a plan made by the move tool's own
    import of the seal plan is taken as well.
    """
    missing = [name for name in PLAN_FIELDS if not hasattr(plan, name)]
    if missing:
        raise SealError(f"The seal plan lacks {missing}, so it is not a plan of the shared seal plan.")
    if not isinstance(plan.short_id, str) or not naming3d.ID_PATTERN.match(plan.short_id):
        raise SealError(f"The seal plan's short id {plan.short_id!r} is not a registry id such as SCP_T2_2023ann.")
    if not isinstance(plan.readme_text, str) or not isinstance(plan.product_json, str):
        raise SealError(f"The seal plan of {plan.short_id} carries a README or product.json that is not text.")
    names: List[str] = []
    for rel, name in plan.renames:
        _check_relative(rel, "renamed file")
        names.append(_check_text_name(name, "product file"))
    for rel, name, _old, _new in plan.relinks:
        _check_relative(rel, "model")
        names.append(_check_text_name(name, "model product"))
    for name, text in plan.rewrites:
        names.append(_check_text_name(name, "material product"))
        if not isinstance(text, str):
            raise SealError(f"The seal plan gives the material file {name} a text that is not text.")
    foreign = [n for n in names if not n.startswith(plan.short_id + "_")]
    if foreign or len(names) != len(set(names)):
        raise SealError(f"The seal plan of {plan.short_id} names files not of its short id or one name twice: "
                        f"{sorted(foreign) or sorted(n for n in names if names.count(n) > 1)}.")
    return _planned_sizes(plan, set(names))


def _planned_sizes(plan, names: set) -> Dict[str, int]:
    """{file name: bytes} of every file of the sealed folder, from product.json and the small texts."""
    try:
        record = json.loads(plan.product_json)
        sizes = {str(p["name"]): int(p["bytes"]) for p in record["products"]}
        same = record["short_id"] == plan.short_id
    except (ValueError, KeyError, TypeError) as exc:
        raise SealError(f"The product.json of the seal plan of {plan.short_id} cannot be read: {exc}.") from exc
    if not same or set(sizes) != names:
        raise SealError(f"The product.json of the seal plan of {plan.short_id} does not list exactly the plan's "
                        f"product files.")
    sizes[README_NAME] = len(plan.readme_text.encode(TEXT_ENCODING))
    sizes[PRODUCT_JSON_NAME] = len(plan.product_json.encode(TEXT_ENCODING))
    return sizes


def _plain_folder(folder: Path, what: str) -> Path:
    """`folder` when it is an existing folder and no link; SealError otherwise."""
    if folder.is_symlink() or not folder.is_dir():
        raise SealError(f"The {what} folder {folder} does not exist or is a link, so nothing was sealed.")
    return folder


def _product_root(root: Path, short_id: str, output: Path) -> Path:
    """The folder that holds product folders: made (one level) when its parent exists; refused otherwise.

    A path named for the short id is the product folder itself
    (layout3d.local_product_folder(...).path, as the driver gives it), and its
    parent is the root; any other path is the root (as the move tool gives
    it). Refused when the root sits inside the output folder.
    """
    if root.name == short_id:
        root = root.parent
    real_root, real_output = os.path.realpath(root), os.path.realpath(output)
    if real_root == real_output or real_root.startswith(real_output + os.sep):
        raise SealError(f"The product root {root} is inside the output folder {output}; a product folder sits apart.")
    if not root.exists() and not root.is_symlink():
        if not root.parent.is_dir():
            raise SealError(f"The product root {root} does not exist and neither does its parent, so nothing was sealed.")
        try:
            root.mkdir()
        except FileExistsError:
            pass
        except OSError as exc:
            raise SealError(f"The product root {root} could not be made: {exc.strerror}.") from exc
    return _plain_folder(root, "product root")


def _same_disk(output: Path, root: Path) -> None:
    """Refuse a seal whose output folder and product root are on two disks: a rename there would copy."""
    if os.stat(output).st_dev != os.stat(root).st_dev:
        raise SealError(f"The output folder {output} and the product root {root} are on two disks; the seal renames "
                        f"files and never copies them, so nothing was sealed.")


@contextmanager
def _seal_lock(root: Path) -> Iterator[None]:
    """Hold the product root for one seal at a time; a second seal meanwhile is refused and changes nothing."""
    fd = os.open(str(root), os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SealError(f"Another seal is writing in {root}; this one was refused and changed nothing.") from None
        yield
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------
# The partial folder
# ---------------------------------------------------------------------------

def _stopped_partial(root: Path, short_id: str) -> Optional[Path]:
    """The partial folder a stopped seal of this season left, or None; refuses two."""
    mark = short_id + PARTIAL_MARK
    found = sorted(p for p in root.iterdir() if p.name.startswith(mark))
    if len(found) > 1:
        raise SealError(f"{root} holds {len(found)} partial folders of {short_id}; a person looks before a seal "
                        f"goes on.")
    return _plain_folder(found[0], "partial product") if found else None


def _new_partial(root: Path, short_id: str) -> Path:
    """A new, empty partial folder <short id>.partial-<stamp> in `root`."""
    stamp = datetime.datetime.now(AST).strftime(STAMP_FORMAT)
    partial = root / layout3d.partial_name(short_id, stamp)
    try:
        partial.mkdir()
    except OSError as exc:
        raise SealError(f"The partial product folder {partial} could not be made: {exc.strerror}.") from exc
    return partial


def _clear_own_temporaries(partial: Path) -> None:
    """Remove the temporary files a stopped seal of this step (or layout3d.seal) left in its own partial folder."""
    for entry in partial.iterdir():
        if entry.name.startswith(OWN_TMP_PREFIX) or _LIBRARY_TMP.match(entry.name):
            entry.unlink()


def _relinked_source_size(planned: int, old: str, new: str) -> int:
    """The bytes a model must have in the output folder for its relinked copy to be `planned` bytes."""
    return planned - len(new.encode(TEXT_ENCODING)) + len(old.encode(TEXT_ENCODING))


def _where_now(plan, output: Path, partial: Optional[Path], rel: str, name: str) -> Path:
    """Where one planned product file is now: in the output folder, or already in the partial folder."""
    src = output / rel
    dst = partial / name if partial is not None else None
    if os.path.lexists(src) and dst is not None and os.path.lexists(dst):
        raise SealError(f"Both {src} and {dst} exist, so the seal of {plan.short_id} stops for a look.")
    if os.path.lexists(src):
        return src
    if dst is not None and os.path.lexists(dst):
        return dst
    raise SealError(f"{src} is gone and is not in a partial folder of {plan.short_id}, so the seal stops for a look.")


def _size_differences(plan, output: Path, partial: Optional[Path], sizes: Mapping[str, int]) -> List[str]:
    """Check every planned source before anything moves; one sentence per file whose size is not the plan's.

    Raises:
        SealError: a planned file that is gone, in two places, a link or not a plain file.
    """
    found = [(_where_now(plan, output, partial, rel, name), sizes[name]) for rel, name in plan.renames]
    found += [(output / rel, _relinked_source_size(sizes[name], old, new)) for rel, name, old, new in plan.relinks]
    differences = []
    for path, planned in found:
        if path.is_symlink() or not path.is_file():
            raise SealError(f"{path} is a link or not a file, so it is not sealed.")
        actual = os.lstat(path).st_size
        if actual != planned:
            differences.append(f"{path} is {actual} bytes where the seal plan of {plan.short_id} gives {planned}")
    return differences


def _put_back(plan, output: Path, partial: Path) -> None:
    """Undo a stopped seal: rename its products back where the plan found them; remove only the seal's own files.

    A seal of an earlier order renamed the products before it checked their
    sizes, so a refusal left them in the partial folder; this returns them,
    removes the files the seal wrote itself (models it relinked, material
    files, README.txt, product.json, temporaries) and the emptied folder.
    """
    for rel, name in plan.renames:
        moved, home = partial / name, output / rel
        if os.path.lexists(moved) and not os.path.lexists(home):
            home.parent.mkdir(parents=True, exist_ok=True)
            os.rename(moved, home)
    own = {name for _rel, name, _o, _n in plan.relinks} | {name for name, _t in plan.rewrites}
    own |= {README_NAME, PRODUCT_JSON_NAME}
    for entry in partial.iterdir():
        if entry.name in own or entry.name.startswith(OWN_TMP_PREFIX) or _LIBRARY_TMP.match(entry.name):
            entry.unlink()
    if not any(partial.iterdir()):
        partial.rmdir()


def _refuse_differences(plan, output: Path, partial: Optional[Path], differences: Sequence[str]) -> None:
    """Refuse a plan whose sources differ in size, every product back in the output folder first."""
    if partial is not None:
        _put_back(plan, output, partial)
    more = f" ({len(differences) - 1} more files differ)" if len(differences) > 1 else ""
    raise SealError(f"{differences[0]}{more}, so nothing was sealed and every product of {plan.short_id} is in "
                    f"the output folder {output}.")


def _place_renames(plan, output: Path, partial: Path) -> None:
    """Rename each unchanged product file into the partial folder; one already there (a resume) is kept."""
    for rel, name in plan.renames:
        src, dst = output / rel, partial / name
        if os.path.lexists(src) and os.path.lexists(dst):
            raise SealError(f"Both {src} and {dst} exist, so the seal of {plan.short_id} stops for a look.")
        if os.path.lexists(src):
            if src.is_symlink() or not src.is_file():
                raise SealError(f"{src} is a link or not a file, so it is not sealed.")
            before = os.lstat(src)
            try:
                os.rename(src, dst)
            except OSError as exc:
                why = "they are on two disks" if exc.errno == errno.EXDEV else exc.strerror
                raise SealError(f"{src} could not be renamed to {dst}: {why}.") from exc
            after = os.lstat(dst)
            if (after.st_dev, after.st_ino) != (before.st_dev, before.st_ino):
                raise SealError(f"The rename of {src} to {dst} made a new file, so its bytes were copied.")
        elif not os.path.lexists(dst):
            raise SealError(f"{src} is gone and {dst} is not there, so the seal of {plan.short_id} stops for a look.")


def _write_own(target: Path, write) -> None:
    """Write one file through a temporary name beside it, fsync, rename; the temporary removed on failure."""
    tmp = target.with_name(OWN_TMP_PREFIX + target.name)
    try:
        with open(tmp, "w", encoding=TEXT_ENCODING, errors=MODEL_ERRORS, newline="") as fh:
            write(fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
    except BaseException:
        if os.path.lexists(tmp):
            tmp.unlink()
        raise


def _write_relinks(plan, output: Path, partial: Path) -> None:
    """Write each model with its one material line naming the material product; the source stays."""
    for rel, name, old, new in plan.relinks:
        src = output / rel
        if src.is_symlink() or not src.is_file():
            raise SealError(f"The model {src} is a link or not a file, so it is not sealed.")

        def copy(fh, src=src, old=old, new=new):
            """Stream the source model into `fh` through relink_obj_lines."""
            with open(src, "r", encoding=TEXT_ENCODING, errors=MODEL_ERRORS, newline="") as source:
                for line in relink_obj_lines(source, old, new, str(src)):
                    fh.write(line)
        try:
            _write_own(partial / name, copy)
        except OSError as exc:
            raise SealError(f"The model {src} could not be written into {partial}: {exc.strerror}.") from exc


def _write_small_files(plan, partial: Path) -> None:
    """Write the material files, README.txt and product.json from the plan's texts."""
    small = list(plan.rewrites) + [(README_NAME, plan.readme_text), (PRODUCT_JSON_NAME, plan.product_json)]
    for name, text in small:
        try:
            _write_own(partial / name, lambda fh, text=text: fh.write(text))
        except OSError as exc:
            raise SealError(f"The file {name} could not be written into {partial}: {exc.strerror}.") from exc


def _check_contents(plan, partial: Path, sizes: Mapping[str, int]) -> None:
    """The partial folder holds exactly the planned files, each of its planned size, and no folder."""
    present = {entry.name: entry for entry in partial.iterdir()}
    folders = sorted(n for n, e in present.items() if e.is_symlink() or not e.is_file())
    if folders:
        raise SealError(f"The product folder {partial} holds {folders}, which are not plain files; it is flat.")
    extra, missing = sorted(set(present) - set(sizes)), sorted(set(sizes) - set(present))
    wrong = sorted(n for n in sizes if n in present and present[n].stat().st_size != sizes[n])
    if extra or missing or wrong:
        raise SealError(f"The product folder {partial} of {plan.short_id} does not match its plan: extra {extra}, "
                        f"missing {missing}, of another size {wrong}.")


def _finish(partial: Path, final: Path) -> None:
    """Rename the sealed partial folder to its final name and make the rename durable."""
    if os.path.lexists(final):
        raise SealError(f"{final} appeared while its seal ran, so the sealed copy stays at {partial}.")
    os.rename(partial, final)
    fd = os.open(str(final.parent), os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


# ---------------------------------------------------------------------------
# The executor
# ---------------------------------------------------------------------------

def execute_seal(plan, output_folder: Path, product_root: Path) -> Path:
    """Carry out one season's seal plan: <product_root>/<short id>/, sealed; returns that folder.

    Before anything moves, every planned source (in the output folder, or
    already in the partial folder of a stopped seal) must be a plain file of
    the size the plan gives; a difference refuses, naming the file and both
    sizes, with every product in the output folder (a stopped seal's
    products are renamed back first). Then, each step safe to run again
    after a stop: the unchanged product files
    are renamed from the output folder into <short id>.partial-<stamp>/ (on one
    disk; a file already renamed is kept), each model is written with its
    material line relinked, the material files, README.txt and product.json
    are written, the folder is checked file by file against the plan, sealed
    (layout3d.seal) and renamed to <short id>/. A partial folder already sealed
    by a stopped run is checked against its manifest and renamed.

    Parameters:
        plan: a SealPlan of plan_seal (from the listing kept before the first
            seal of the season, so a run started again plans the same files).
        output_folder: the Voyager 2 output folder the plan's listing was read from.
        product_root: the folder that holds product folders, such as
            <tear processing>/product, or the product folder itself
            (layout3d.local_product_folder(...).path, named for the short id);
            both name the same sealed folder.

    Returns:
        the sealed product folder, <product_root>/<short id>.

    Raises:
        SealError: a plan that is not a seal plan or names unsafe files; a
            product folder already there (sealed or not: a sealed folder is
            never written into again); output and root on two disks or one
            inside the other; a renamed source gone; a folder that differs
            from its plan or its manifest; another seal running in the root.
        SealPlanError: a model whose material line the plan cannot relink.

    Example:
        execute_seal(plan_seal(listing, "SCP_T2_2023ann", texts, {"seal": code}),
                     Path(".../voyager2/<batch>/SCP_T2/SCP_T2_3doutput"), Path(".../processing/product"))
        == Path(".../processing/product/SCP_T2_2023ann")
    """
    sizes = _check_plan(plan)
    output = _plain_folder(Path(output_folder), "output")
    root = _product_root(Path(product_root), plan.short_id, output)
    _same_disk(output, root)
    final = root / plan.short_id
    with _seal_lock(root):
        if os.path.lexists(final):
            sealed = os.path.lexists(final / MANIFEST_NAME)
            raise SealError(f"The product folder {final} is already there{' and sealed' if sealed else ''}; a "
                            f"product folder is never written into again, so nothing was changed.")
        partial = _stopped_partial(root, plan.short_id)
        if partial is None or not (partial / MANIFEST_NAME).exists():
            differences = _size_differences(plan, output, partial, sizes)
            if differences:
                _refuse_differences(plan, output, partial, differences)
            partial = partial or _new_partial(root, plan.short_id)
            _clear_own_temporaries(partial)
            _place_renames(plan, output, partial)
            _write_relinks(plan, output, partial)
            _write_small_files(plan, partial)
            _check_contents(plan, partial, sizes)
            layout3d.seal(str(partial))
        check = layout3d.check_seal(str(partial))
        if not check.passed:
            raise SealError(f"The sealed folder {partial} does not match its manifest ({len(check.missing)} missing, "
                            f"{len(check.added)} added, {len(check.changed)} changed); it is left for a look.")
        _finish(partial, final)
    return final


# ---------------------------------------------------------------------------
# The transect manifest over sealed folders
# ---------------------------------------------------------------------------

def _manifest_lines(folder: Path) -> Dict[str, str]:
    """{file name: sha256} of a sealed folder's MANIFEST.sha256, after layout3d.check_seal passed."""
    try:
        check = layout3d.check_seal(str(folder))
    except layout3d.LayoutError as exc:
        raise SealError(f"The product folder {folder} cannot be listed for VIGIL: {exc}") from exc
    if not check.passed:
        raise SealError(f"The product folder {folder} does not match its manifest ({len(check.missing)} missing, "
                        f"{len(check.added)} added, {len(check.changed)} changed); no transect manifest is written.")
    out = {}
    with open(folder / MANIFEST_NAME, encoding=TEXT_ENCODING) as fh:
        for line in fh.read().splitlines():
            sha, name = line.split("  ", 1)
            out[name] = sha
    return out


def _run_entries(run_manifests: Sequence[Path]) -> Tuple[Dict[str, dict], dict]:
    """({label: timepoint}, {kept header keys}) of the runs' own vigil_manifest.json files.

    Only a manifest of schema major 2 written by a real (driver) run is read;
    a label in two of them, or a timepoint of another run kind, is refused.
    """
    entries: Dict[str, dict] = {}
    header: dict = {}
    for path in (Path(p) for p in run_manifests):
        try:
            if path.is_symlink() or not path.is_file() or path.stat().st_size > RUN_MANIFEST_MAX_BYTES:
                raise SealError(f"The run manifest {path} is not a plain file of at most {RUN_MANIFEST_MAX_BYTES} "
                                f"bytes, so no transect manifest is written.")
            data = json.loads(path.read_text(encoding=TEXT_ENCODING))
        except (OSError, ValueError) as exc:
            raise SealError(f"The run manifest {path} cannot be read as JSON: {exc}.") from exc
        version = data.get("schema_version") if isinstance(data, dict) else None
        if not isinstance(version, str) or version.split(".")[0] != VIGIL_MAJOR or data.get("run_kind") != VIGIL_RUN_KIND:
            raise SealError(f"The run manifest {path} is not one of schema {VIGIL_MAJOR} written by a "
                            f"{VIGIL_RUN_KIND} run, so its timepoints are not listed for sealed products.")
        for entry in data.get("timepoints") or []:
            label = entry.get("label") if isinstance(entry, dict) else None
            if label in entries or entry.get("run_kind", VIGIL_RUN_KIND) != VIGIL_RUN_KIND:
                raise SealError(f"The run manifest {path} lists {label!r} a second time or of another run kind.")
            entries[label] = entry
        for key in RUN_HEADER_KEYS:
            if key in data and header.setdefault(key, data[key]) != data[key]:
                raise SealError(f"The run manifests disagree on {key}, so no transect manifest is written.")
    return entries, header


def _timepoint(folder: Path, dest: Path, run_entry: Optional[Mapping]) -> dict:
    """The run's own timepoint of a sealed folder, its paths pointed at the sealed files relative to `dest`.

    The orthomosaic must be the very file the run described: its SHA-256 in
    the folder's manifest and its bytes equal the run entry's, so the run's
    facts (date, scale, pixel size, extent, BigTIFF, raster size) still hold.
    """
    sid = folder.name
    digests = _manifest_lines(folder)
    ortho = layout3d.product_file_name(sid, ORTHO_WORD, ".tif")
    if ortho not in digests:
        raise SealError(f"The product folder {folder} holds no orthomosaic, so it cannot be listed for VIGIL.")
    if run_entry is None:
        raise SealError(f"No run manifest given lists {sid}; a sealed folder does not record the survey's date or "
                        f"scale, so no transect manifest is written.")
    size = (folder / ortho).stat().st_size
    if run_entry.get("ortho_sha256") != digests[ortho] or run_entry.get("ortho_bytes") != size:
        raise SealError(f"The run manifest's {sid} describes another orthomosaic than {folder / ortho} (its "
                        f"checksum or bytes differ), so no transect manifest is written.")
    rel = os.path.relpath(folder, dest).replace(os.sep, "/")
    if rel.split("/")[0] in ("..", "."):
        raise SealError(f"The product folder {folder} is not inside {dest}, where the transect manifest is written.")
    entry = dict(run_entry)
    for key, (word, ext) in VIGIL_PATHS.items():
        name = layout3d.product_file_name(sid, word, ext)
        entry[key] = f"{rel}/{name}" if name in digests else None
    entry.update({"product_folder": rel, "run_kind": VIGIL_RUN_KIND,
                  "manifest_sha256": hashlib.sha256((folder / MANIFEST_NAME).read_bytes()).hexdigest()})
    return entry


def transect_vigil_manifest(product_folders: Sequence[Path], dest_folder: Path, *,
                            run_manifests: Sequence[Path]) -> Path:
    """Write vigil_manifest.json in `dest_folder` over the sealed product folders of one transect.

    Each timepoint is the run's own entry (from the output folder's
    vigil_manifest.json the run wrote, kept beside the leftovers), its
    orthomosaic proven the same file by checksum and bytes, with every path
    pointed at the sealed folder's file relative to `dest_folder`, plus
    product_folder and manifest_sha256. Each folder is checked against its
    manifest first. The result is read by VIGIL like a run's own manifest.

    Parameters:
        product_folders: sealed <short id> folders, all of one transect.
        dest_folder: an existing folder above them all (the transect folder, as a rule).
        run_manifests: the vigil_manifest.json files of the driver runs that
            built those seasons.

    Returns:
        the manifest written.

    Raises:
        SealError: no folder, folders of two transects or one short id twice, a
            folder not sealed or not matching its manifest, a folder without an
            orthomosaic or outside the destination, a destination that is not a
            plain folder, a run manifest that is unreadable, not schema 2, of a
            test run, or that lacks a season or describes another orthomosaic.
    """
    dest = _plain_folder(Path(dest_folder), "transect manifest")
    folders = [_plain_folder(Path(f), "product") for f in product_folders]
    if not folders:
        raise SealError("No product folder was given, so no transect manifest is written.")
    parts = []
    for folder in folders:
        if not naming3d.ID_PATTERN.match(folder.name):
            raise SealError(f"{folder} is not named for a short id, so it is not a product folder.")
        parts.append(naming3d.id_parts(folder.name))
    transects = {(p["site"], p["transect"]) for p in parts}
    labels = [f.name for f in folders]
    if len(transects) != 1 or len(set(labels)) != len(labels):
        raise SealError(f"The product folders {sorted(labels)} are not of one transect, each once.")
    site, transect = transects.pop()
    runs, header = _run_entries(run_manifests)
    entries = sorted((_timepoint(f, dest, runs.get(f.name)) for f in folders),
                     key=lambda e: naming3d.sort_key(e["label"]))
    manifest = dict(header)
    manifest.update({"schema_version": VIGIL_SCHEMA, "name": f"{site}_{transect}", "site": site,
                     "transect": transect, "written_at": datetime.datetime.now(AST).isoformat(timespec="seconds"),
                     "run_id": VIGIL_RUN_ID, "run_kind": VIGIL_RUN_KIND, "timepoints": entries})
    target = dest / VIGIL_MANIFEST_NAME
    try:
        _write_own(target, lambda fh: fh.write(json.dumps(manifest, indent=JSON_INDENT, sort_keys=True) + "\n"))
    except OSError as exc:
        raise SealError(f"The transect manifest {target} could not be written: {exc.strerror}.") from exc
    return target
