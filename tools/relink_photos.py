#!/usr/bin/env python3
"""
Module: tools/relink_photos.py
Purpose: Point a Metashape project's photo paths at its frames folder, so a
    fetched copy whose photos no longer resolve opens again. Each chunk whose
    role is not "reference" is relinked by the shared season helper
    psx_seasons.relink_chunk to frames/<chunk label>/<the photo's own file
    name>; a reference chunk (its photos stay on the finished store) is left
    as it is. Only a frame of the same file name counts: when one photo has
    none, nothing is written. The project's own files are read and written,
    never Metashape: the new paths are stored relative to each frame.zip's
    folder, as Metashape stores them. A dry run is the default and writes
    nothing. --apply works only on a project under the local analysis place
    (the place tear_analysis of the 3D places settings, read through the path
    library layout3d). The check is part of apply_relink itself, so no caller
    skips it: every path it will write (the kept .psx and folder, the
    bundle, each frame.zip and its temporary file) must lie inside the
    analysis place with links followed and be reached through no link, and
    nothing is written before every path has passed. It refuses while
    Metashape's lock file is in the bundle, and first keeps the untouched
    files beside the project: a copy of the .psx as <name>.pre-relink.psx and
    a copy of every frame.zip it rewrites under <name>.pre-relink.files/. It
    refuses when either already exists, so a second --apply never writes over
    what the first kept. Temporary files are named <file>.relink-tmp<process
    number>; every failure removes this run's own, and a later --apply
    reports and removes one whose process has ended, after the project read
    whole.
Inputs: --psx <file> (the project), --frames <folder> (the folder named
    frames inside the project folder, holding one folder per season), --apply.
Outputs: the plan on standard output; with --apply, the rewritten frame.zip
    files and the kept copies. Exit 0 when the plan was printed or written,
    1 when it was refused (one sentence on standard error), 2 for bad arguments.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import os
import re
import shutil
import sys
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
from xml.etree import ElementTree

SRC = Path(__file__).resolve().parents[1] / "src"
TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(TOOLS))

import locations  # noqa: E402
import project_open_check as poc  # noqa: E402

psx_seasons = poc.psx_seasons
FRAMES_DIR = psx_seasons.FRAMES_DIR
KEPT_MARK = ".pre-relink"
TEMP_MARK = ".relink-tmp"
TEMP_NAME = re.compile(r"(?P<base>.+)" + re.escape(TEMP_MARK) + r"(?P<pid>[0-9]{1,10})")
LOCK_NAME = locations.METASHAPE_LOCK
EXIT_OK, EXIT_REFUSED = 0, 1


class RelinkError(ValueError):
    """The relink refused; the message says what and why, and that nothing was written."""


@dataclass
class FrameChange:
    """The new stored photo paths of one frame.zip: {camera id: path relative to its folder}."""

    frame: poc.FrameDoc
    paths: Dict[str, str] = field(default_factory=dict)


@dataclass
class ChunkPlan:
    """What the relink does to one chunk: how many cameras, how many change, the first change."""

    label: str
    reference: bool
    cameras: int
    changed: int = 0
    unchanged: int = 0
    first: Optional[Tuple[str, str]] = None


@dataclass
class RelinkPlan:
    """The whole relink of one project: the project, its frames folder, each chunk and each file's change."""

    project: poc.Project
    frames: Path
    chunks: List[ChunkPlan]
    changes: List[FrameChange]

    @property
    def photo_paths(self) -> int:
        """How many stored photo paths the relink rewrites."""
        return sum(len(change.paths) for change in self.changes)


def analysis_root() -> Path:
    """The local analysis place's root, from the 3D places settings through the path library.

    Raises:
        RelinkError: when the library or the settings cannot be read or name no such local place.
    """
    try:
        lay = locations.layout_library()
        place = lay.place_named(locations.places_settings(), lay.LOCAL_ANALYSIS)
    except (locations.LocationError, ValueError) as exc:
        raise RelinkError(f"The local analysis place could not be read from the 3D places settings: {exc}") from exc
    if place.group != lay.LOCAL_SECTION or not place.root:
        raise RelinkError(f"The place {lay.LOCAL_ANALYSIS} of the 3D places settings is not a local folder.")
    return Path(place.root)


def kept_paths(psx: Path) -> Tuple[Path, Path]:
    """<name>.pre-relink.psx and <name>.pre-relink.files beside the project."""
    return (psx.with_name(psx.stem + KEPT_MARK + poc.PSX_SUFFIX),
            psx.with_name(psx.stem + KEPT_MARK + poc.FILES_SUFFIX))


def check_apply_place(psx: Path, root: Path) -> None:
    """Refuse --apply unless the project is under `root` (links followed), nothing is kept yet and no lock is held.

    Raises:
        RelinkError: naming the rule broken; nothing has been written.
    """
    real_folder, real_root = os.path.realpath(psx.parent), os.path.realpath(root)
    if not poc.is_within(real_folder, real_root) or not poc.is_within(str(psx.parent), os.path.normpath(root)):
        raise RelinkError(f"--apply writes only to a project under the local analysis place {root}; {psx} is "
                          f"not there (its folder is {real_folder}), so nothing is written.")
    for kept in kept_paths(psx):
        if os.path.lexists(kept):
            raise RelinkError(f"{kept} already exists: an earlier relink kept the untouched files there. Nothing is "
                              f"written over it; move it away first if the project is to be relinked again.")
    check_apply_place_lock(psx)


def check_apply_place_lock(psx: Path) -> None:
    """Refuse while Metashape's lock file is in the project bundle.

    Raises:
        RelinkError: naming the lock file.
    """
    lock = psx.with_name(psx.stem + poc.FILES_SUFFIX) / LOCK_NAME
    if os.path.lexists(lock):
        raise RelinkError(f"Metashape's lock file {lock} is in the project bundle: the project is open in "
                          f"Metashape, or a crash left the lock. Nothing is written.")


def first_link(path: str, root: str) -> Optional[str]:
    """The first part of `path` at or below `root` that is a link, or None (lexical paths, `path` inside `root`)."""
    here = os.path.normpath(root)
    for part in os.path.relpath(os.path.normpath(path), here).split(os.sep):
        here = os.path.join(here, part)
        if os.path.islink(here):
            return here
    return None


def temp_path(frame_zip: Path) -> Path:
    """The temporary name this process writes a frame.zip under, beside it."""
    return frame_zip.with_name(f"{frame_zip.name}{TEMP_MARK}{os.getpid()}")


def write_paths(plan: RelinkPlan) -> List[Path]:
    """Every path --apply writes: the kept .psx and folder and copies, the bundle, each frame.zip and its temp."""
    kept_psx, kept_files = kept_paths(plan.project.psx)
    bundle = plan.project.project_zip.parent
    paths = [kept_psx, kept_files, bundle]
    for change in plan.changes:
        paths += [change.frame.zip_path, temp_path(change.frame.zip_path),
                  kept_files / change.frame.zip_path.relative_to(bundle)]
    paths += [leftover for leftover, _pid in find_leftovers(plan)]
    return paths


def check_write_paths(plan: RelinkPlan, root: Path) -> None:
    """Refuse unless every path --apply writes is inside `root`, with links followed, and reached through no link.

    Raises:
        RelinkError: naming the first path that fails; nothing has been written.
    """
    lexical_root, real_root = os.path.normpath(str(root)), os.path.realpath(str(root))
    for path in write_paths(plan):
        text = os.path.normpath(str(path))
        if not poc.is_within(text, lexical_root) or not poc.is_within(os.path.realpath(text), real_root):
            raise RelinkError(f"{path} lies outside the local analysis place {root} once links are followed; "
                              f"--apply writes only there, so nothing is written.")
        link = first_link(text, lexical_root)
        if link is not None:
            raise RelinkError(f"{path} is reached through the link {link}; --apply writes nothing through a link, "
                              f"so nothing is written.")


def _process_running(pid: int) -> bool:
    """True when process `pid` exists (one of another user counts); never true for 0, below or this process."""
    if pid <= 0 or pid == os.getpid():
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except (OverflowError, OSError):
        return False
    return True


def find_leftovers(plan: RelinkPlan) -> List[Tuple[Path, int]]:
    """(path, process number) of every temporary file of this tool's name beside a frame.zip of the project."""
    folders = sorted({frame.folder for chunk in plan.project.chunks for frame in chunk.frames})
    found = []
    for folder in folders:
        try:
            names = sorted(entry.name for entry in os.scandir(folder))
        except OSError as exc:
            raise RelinkError(f"The frame folder {folder} could not be listed: {exc.strerror or exc}.") from exc
        for name in names:
            match = TEMP_NAME.fullmatch(name)
            if match and (folder / match.group("base")).name.endswith(".zip"):
                found.append((folder / name, int(match.group("pid"))))
    return found


def leftover_lines(plan: RelinkPlan) -> List[str]:
    """What a dry run says about temporary files of this tool beside the project's frame files."""
    lines = []
    for path, pid in find_leftovers(plan):
        if _process_running(pid):
            lines.append(f"Temporary file of a running relink (process {pid}): {path}")
        else:
            lines.append(f"Leftover of a stopped relink: {path}; --apply removes it.")
    return lines


def clear_leftovers(plan: RelinkPlan) -> List[str]:
    """Remove this tool's temporary files whose process has ended; refuse while one is still running.

    Called only after the project read whole (plan_relink) and every write
    path passed, so only a file of this tool's own name is ever removed.

    Raises:
        RelinkError: when another relink's process is still running; nothing is written.
    """
    found = find_leftovers(plan)
    for path, pid in found:
        if _process_running(pid):
            raise RelinkError(f"{path} is being written by another relink (process {pid}); nothing is written.")
    for path, _pid in found:
        _remove(path)
    return [f"Removed the leftover of a stopped relink: {path}" for path, _pid in found]


def check_frames(frames, project: poc.Project) -> Path:
    """The frames folder: a folder named frames inside the project folder and outside its bundle.

    Raises:
        RelinkError: naming the folder and the rule it breaks.
    """
    if not isinstance(frames, (str, Path)) or not str(frames).strip():
        raise RelinkError(f"--frames must name the project's {FRAMES_DIR} folder, got {frames!r}.")
    path = Path(os.path.normpath(os.path.abspath(str(frames))))
    bundle = str(project.project_zip.parent)
    if path.name != FRAMES_DIR:
        raise RelinkError(f"{path} is not a folder named {FRAMES_DIR}: --frames names the folder holding one folder "
                          f"per season ({FRAMES_DIR}/<chunk label>/).")
    if not poc.is_within(str(path), str(project.folder)) or poc.is_within(str(path), bundle):
        raise RelinkError(f"{path} is not inside the project folder {project.folder} (outside its bundle "
                          f"{bundle}), so photo paths into it would not travel with the project.")
    if not path.is_dir():
        raise RelinkError(f"The frames folder {path} does not exist.")
    return path


def _relink_chunk(chunk: poc.Chunk, frames: Path, changes: Dict[Path, FrameChange], missing: List[str]) -> ChunkPlan:
    """Relink one chunk through the shared helper; record each changed stored path and each missing frame."""
    plan = ChunkPlan(label=chunk.label, reference=False, cameras=len(chunk.cameras))
    psx_seasons.relink_chunk(chunk, str(frames.parent), chunk.label)
    for camera in chunk.cameras:
        if camera.photo is None or camera.frame is None:
            continue
        if not os.path.isfile(camera.photo.path):
            missing.append(camera.photo.path)
        stored = os.path.relpath(camera.photo.path, str(camera.frame.folder)).replace(os.sep, "/")
        if stored == camera.stored:
            plan.unchanged += 1
            continue
        change = changes.setdefault(camera.frame.zip_path, FrameChange(frame=camera.frame))
        change.paths[camera.camera_id] = stored
        plan.changed += 1
        plan.first = plan.first or (camera.stored, stored)
    return plan


def plan_relink(psx, frames) -> RelinkPlan:
    """What the relink would write: every own chunk relinked, every frame of the same name present.

    Raises:
        RelinkError: for an unreadable project, a bad frames folder, a chunk
            the shared helper refuses, or a photo without a frame of the same
            file name; nothing has been written.
    """
    try:
        project = poc.read_project(psx)
    except poc.OpenCheckError as exc:
        raise RelinkError(f"{exc} Nothing is written.") from exc
    folder = check_frames(frames, project)
    chunks, changes, missing = [], {}, []
    for chunk in project.chunks:
        if poc.chunk_role(chunk) == psx_seasons.REFERENCE_ROLE:
            chunks.append(ChunkPlan(label=chunk.label, reference=True, cameras=len(chunk.cameras)))
            continue
        try:
            chunks.append(_relink_chunk(chunk, folder, changes, missing))
        except psx_seasons.PsxSeasonError as exc:
            raise RelinkError(f"{exc} Nothing is written.") from exc
    if missing:
        raise RelinkError(f"{len(missing)} of the photos to relink have no frame of the same file name in {folder}, "
                          f"the first {missing[0]}; nothing is written.")
    return RelinkPlan(project=project, frames=folder, chunks=chunks, changes=list(changes.values()))


def describe(plan: RelinkPlan) -> str:
    """The plan as lines a person reads."""
    lines = [f"Project: {plan.project.psx}", f"Frames: {plan.frames}"]
    for chunk in plan.chunks:
        if chunk.reference:
            lines.append(f"  chunk {chunk.label}: a reference chunk, left as it is")
            continue
        line = f"  chunk {chunk.label}: {chunk.cameras} cameras, {chunk.changed} to relink, {chunk.unchanged} already there"
        lines.append(line + (f"; first {chunk.first[0]} -> {chunk.first[1]}" if chunk.first else ""))
    return "\n".join(lines)


def _rewritten_root(change: FrameChange) -> ElementTree.Element:
    """A copy of the frame document with each changed camera's photo path set."""
    root = copy.deepcopy(change.frame.root)
    listed = root.find("cameras")
    for index, element in enumerate([] if listed is None else listed.findall("camera")):
        camera_id = element.get("camera_id") or f"#{index}"
        photo = element.find("photo")
        if camera_id in change.paths and photo is not None:
            photo.set("path", change.paths[camera_id])
    return root


def _members(zip_path: Path) -> Dict[str, bytes]:
    """{member name: bytes} of every member of a zip except doc.xml, read through the open check's one zip reader."""
    return {info.filename: data for info, data in poc.read_zip_members(zip_path, poc.MAX_DOC_BYTES)
            if info.filename != poc.DOC_XML}


def _verify_temp(temp: Path, change: FrameChange, expected: bytes) -> None:
    """Refuse a rewritten frame.zip whose document is not the intended one or whose other members differ."""
    written = ElementTree.tostring(poc.read_zip_doc(temp), encoding="unicode")
    if written != ElementTree.tostring(ElementTree.fromstring(expected), encoding="unicode"):
        raise RelinkError(f"The rewritten {temp} does not read back as intended.")
    if _members(temp) != _members(change.frame.zip_path):
        raise RelinkError(f"The rewritten {temp} does not carry the other files of {change.frame.zip_path} unchanged.")


def _create_exclusive(path: Path):
    """Open a new file at `path` for writing; RelinkError when the name is taken (it is never written over)."""
    try:
        return open(path, "xb")
    except FileExistsError:
        raise RelinkError(f"{path} already exists and was not made by this relink; nothing is written over it.") \
            from None


def write_temp(change: FrameChange) -> Path:
    """Write the changed frame.zip beside the original under a temporary name, read it back; its path.

    Raises:
        OSError, poc.OpenCheckError, RelinkError: the read, the write or its
            read back failed; a temporary file this call made is removed first.
    """
    source = change.frame.zip_path
    temp = temp_path(source)
    expected = ElementTree.tostring(_rewritten_root(change), encoding="UTF-8", xml_declaration=True)
    members = poc.read_zip_members(source, poc.MAX_DOC_BYTES)
    handle = _create_exclusive(temp)
    try:
        with handle, zipfile.ZipFile(handle, "w") as new:
            for info, data in members:
                new.writestr(info, expected if info.filename == poc.DOC_XML else data)
        with open(temp, "rb") as written:
            os.fsync(written.fileno())
        _verify_temp(temp, change, expected)
    except BaseException:
        _remove(temp)
        raise
    return temp


def _remove(path: Path) -> None:
    """Remove a file this run made, if it is there."""
    try:
        path.unlink()
    except FileNotFoundError:
        pass


def _copy_exclusive(source: Path, dest: Path) -> None:
    """Copy `source` to a new file `dest` (refused when the name is taken) and prove the bytes are equal."""
    data = source.read_bytes()
    handle = _create_exclusive(dest)
    try:
        with handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        if hashlib.sha256(dest.read_bytes()).digest() != hashlib.sha256(data).digest():
            raise RelinkError(f"The kept copy {dest} does not match {source}.")
    except BaseException:
        _remove(dest)
        raise


def keep_untouched(plan: RelinkPlan, made: List[Path]) -> None:
    """Copy the .psx and every frame.zip the relink rewrites into the kept names, adding each to `made`.

    The kept folder is made first and exclusively, so a second relink of the
    same project stops there and never removes what the first one kept.
    """
    kept_psx, kept_files = kept_paths(plan.project.psx)
    try:
        os.mkdir(kept_files)
    except FileExistsError:
        raise RelinkError(f"{kept_files} already exists and was not made by this relink; nothing is written.") \
            from None
    made.append(kept_files)
    _copy_exclusive(plan.project.psx, kept_psx)
    made.append(kept_psx)
    bundle = plan.project.project_zip.parent
    for change in plan.changes:
        dest = kept_files / change.frame.zip_path.relative_to(bundle)
        dest.parent.mkdir(parents=True, exist_ok=True)
        _copy_exclusive(change.frame.zip_path, dest)


def _remove_made(made: Sequence[Path]) -> None:
    """Remove what this run made before anything in the project changed: its kept folder and files, its temps."""
    for path in reversed(made):
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path)
        else:
            _remove(path)


def _check_written(plan: RelinkPlan) -> None:
    """Read the project back and refuse when a changed camera does not read its new stored path."""
    stored = {(Path(c.frame.zip_path), c.camera_id): c.stored
              for chunk in poc.read_project(plan.project.psx).chunks for c in chunk.cameras if c.frame}
    for change in plan.changes:
        for camera_id, path in change.paths.items():
            if stored.get((change.frame.zip_path, camera_id)) != path:
                raise RelinkError(f"After the relink, camera {camera_id} of {change.frame.zip_path} does not read "
                                  f"{path}; the untouched files are kept beside the project.")


def _undo_sentence(plan: RelinkPlan) -> str:
    """How to restore the project from the kept files, in one sentence."""
    kept_psx, kept_files = kept_paths(plan.project.psx)
    return (f"To restore it, copy each file under {kept_files} to the same place under "
            f"{plan.project.project_zip.parent} and {kept_psx} over {plan.project.psx}.")


def _replace_all(plan: RelinkPlan, temps: Sequence[Path]) -> None:
    """Move each checked temporary file over its frame.zip; on a failure remove the rest and say what changed.

    Raises:
        RelinkError: naming the frame files rewritten and not rewritten, and how to restore.
    """
    for done, (temp, change) in enumerate(zip(temps, plan.changes)):
        try:
            os.replace(temp, change.frame.zip_path)
        except OSError as exc:
            for left in temps[done:]:
                _remove(left)
            rewritten = ", ".join(str(c.frame.zip_path) for c in plan.changes[:done]) or "none"
            untouched = ", ".join(str(c.frame.zip_path) for c in plan.changes[done:])
            raise RelinkError(f"A frame file could not be replaced ({exc}); rewritten: {rewritten}; not rewritten: "
                              f"{untouched}. {_undo_sentence(plan)}") from exc


def _abandon(made: Sequence[Path], temps: Sequence[Path], exc: BaseException) -> RelinkError:
    """Remove what this run made before the project changed; the refusal to raise."""
    _remove_made(list(made) + list(temps))
    return RelinkError(f"The relink could not be written ({exc}); the project is unchanged.")


def apply_relink(plan: RelinkPlan) -> Tuple[int, List[str]]:
    """Check every write path, clear stopped leftovers, keep the untouched files, write, read back.

    The place check is here, not in the command line, so no caller can skip
    it. Returns (photo paths rewritten, lines about leftovers removed).

    Raises:
        RelinkError: a path outside the analysis place or through a link, a
            kept name or lock present, a running relink's file, a write that
            failed before the project changed (what this run made is removed
            again), a replace that failed part way (named, with how to restore),
            or a read back that failed.
    """
    root = analysis_root()
    check_apply_place(plan.project.psx, root)
    check_write_paths(plan, root)
    notes = clear_leftovers(plan)
    if not plan.changes:
        return 0, notes
    made: List[Path] = []
    temps: List[Path] = []
    try:
        keep_untouched(plan, made)
        for change in plan.changes:
            temps.append(write_temp(change))
        check_apply_place_lock(plan.project.psx)
    except BaseException as exc:      # a stop (Ctrl-C) too: nothing of this run stays behind
        refusal = _abandon(made, temps, exc)
        if not isinstance(exc, (OSError, zipfile.BadZipFile, RelinkError, poc.OpenCheckError)):
            raise
        raise refusal from exc
    _replace_all(plan, temps)
    _check_written(plan)
    return plan.photo_paths, notes


def build_parser() -> argparse.ArgumentParser:
    """The command line: --psx, --frames, --apply."""
    parser = argparse.ArgumentParser(description="Point a Metashape project's photo paths at its frames folder.")
    parser.add_argument("--psx", required=True, help="the project's .psx file")
    parser.add_argument("--frames", required=True, help="the folder named frames inside the project folder")
    parser.add_argument("--apply", action="store_true", help="write the change (local analysis place only); "
                                                             "without it the plan is printed and nothing written")
    return parser


def run(args: argparse.Namespace) -> str:
    """Plan, and with --apply write, the relink; the lines to print. RelinkError when refused."""
    plan = plan_relink(args.psx, args.frames)
    text = describe(plan)
    if args.apply:
        count, notes = apply_relink(plan)
    else:
        count, notes = 0, leftover_lines(plan)
    text = "\n".join([text] + notes)
    if not plan.changes:
        return text + "\nEvery photo already points at its frame: nothing to change, nothing written."
    if not args.apply:
        return text + "\nDry run: nothing was written. Add --apply to write it (local analysis place only)."
    kept_psx, kept_files = kept_paths(plan.project.psx)
    return (text + f"\nKept the untouched files as {kept_psx} and {kept_files}."
            f"\nRewrote {count} photo paths in {len(plan.changes)} frame files.")


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Parse, run, print; return the exit code."""
    args = build_parser().parse_args(argv)
    try:
        print(run(args))
    except (RelinkError, poc.OpenCheckError, psx_seasons.PsxSeasonError) as exc:
        print(f"Refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    return EXIT_OK


if __name__ == "__main__":
    sys.exit(main())
