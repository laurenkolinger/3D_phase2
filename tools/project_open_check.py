#!/usr/bin/env python3
"""
Module: tools/project_open_check.py
Purpose: Answer one question about a Metashape project: would it open with
    every photo found? The project's own files are read, never Metashape:
    the .psx names its bundle (<name>.files/project.zip), project.zip lists
    the chunks, each chunk.zip carries the chunk's label, metadata, cameras
    and frames, and each frame.zip carries every camera's stored photo path
    (relative to the folder holding that frame.zip) and the chunk's model.
    Every camera of every chunk is checked, not a sample. A photo counts as
    found only when its path stays inside the project folder (the folder
    holding the .psx) and names a file there, so the answer is the same
    whether the folder is read on this disk or from a listing of a copy on
    the storage server (--listing). A chunk's role comes from the shared
    season helper psx_seasons.chunk_role: a reference chunk (an earlier
    season appended for alignment, whose photos stay on the finished store)
    is read and counted but does not decide the answer, as in Voyager 2's
    save check. Nothing is written: every file is opened for reading only.
Inputs: --psx <file> (the project), --json (print the report as JSON),
    --listing <file> (optional: one path per line, relative to the project
    folder, checked instead of the disk for the photos; the project's own
    files and its models are read from the disk in both modes).
Outputs: the report on standard output. Exit 0 when every photo of every
    chunk whose role is not "reference" is found and each such chunk has its
    model; 1 when one is not; 2 when the question cannot be answered (a bad
    argument, a project file or listing that cannot be read).
"""
from __future__ import annotations

import argparse
import json
import os
import posixpath
import sys
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, FrozenSet, List, Optional, Sequence, Tuple
from xml.etree import ElementTree

DEFAULT_VICARIUS_ROOT = "/mnt/rip/vicarius_drive/vicarius"
LIBRARY_REL = ("_METADATA", "3d")       # the 3D library folder; its seasons/ package holds psx_seasons
PSX_SUFFIX = ".psx"
FILES_SUFFIX = ".files"
DOC_XML = "doc.xml"
PROJECT_NAME_TOKEN = "{projectname}"    # Metashape writes the bundle path in the .psx with this token
MAX_PSX_BYTES = 1024 * 1024             # a .psx is one line naming its bundle
MAX_DOC_BYTES = 256 * 1024 * 1024       # one doc.xml inside a project zip, read whole
MAX_LISTING_BYTES = 1024 * 1024 * 1024  # a listing of a few million frames still fits
MAX_LISTED_PROBLEMS = 20                # problems named per chunk; the counts are always complete
EXIT_OPENS, EXIT_NOT_FOUND, EXIT_REFUSED = 0, 1, 2
FOUND, MISSING, OUTSIDE = "found", "missing", "outside"
PARENT_PART = ".."


class OpenCheckError(ValueError):
    """The question could not be answered; the message names the file and the reason."""


def _seasons_library():
    """The shared season helpers (psx_seasons), imported from <VICARIUS_ROOT>/_METADATA/3d/seasons.

    Raises:
        ImportError: naming the folder, when the library is not there.
    """
    lib = os.path.join(os.environ.get("VICARIUS_ROOT") or DEFAULT_VICARIUS_ROOT, *LIBRARY_REL)
    if lib not in sys.path:
        sys.path.append(lib)        # last, so no library file shadows a module of the caller
    try:
        from seasons import psx_seasons
    except ImportError as exc:
        raise ImportError(f"The shared season library at {lib}/seasons could not be imported: {exc}") from exc
    return psx_seasons


psx_seasons = _seasons_library()


@dataclass
class Photo:
    """camera.photo as the season helpers read it: the resolved absolute path, and copy()."""

    path: str

    def copy(self) -> "Photo":
        """A separate Photo with the same path (relink_chunk assigns a changed copy)."""
        return Photo(self.path)


@dataclass
class FrameDoc:
    """One frame.zip of a chunk: where it is, its parsed doc.xml and the model paths it names."""

    zip_path: Path
    root: ElementTree.Element
    models: List[str]

    @property
    def folder(self) -> Path:
        """The folder stored photo and model paths are relative to: the one holding frame.zip."""
        return self.zip_path.parent


@dataclass
class Camera:
    """One camera: its label, the frame document holding its photo, its id there and the stored path."""

    label: str
    frame: Optional[FrameDoc]
    camera_id: str
    stored: Optional[str]
    photo: Optional[Photo] = None


@dataclass
class Chunk:
    """One chunk as the season helpers read it: key, label, meta (keys() first), cameras and frames."""

    key: str
    label: str
    meta: Dict[str, str]
    cameras: List[Camera] = field(default_factory=list)
    frames: List[FrameDoc] = field(default_factory=list)


@dataclass
class Project:
    """A project read from its files: the .psx, the project folder, the bundle's project.zip and the chunks."""

    psx: Path
    folder: Path
    project_zip: Path
    chunks: List[Chunk]


def is_within(path: str, folder: str) -> bool:
    """True when the normalised `path` is `folder` or lies below it (a lexical test, no link followed)."""
    folder = os.path.normpath(folder)
    return path == folder or path.startswith(folder.rstrip(os.sep) + os.sep)


def read_bounded(path: Path, limit: int, what: str) -> bytes:
    """The whole file at `path`, refused when missing, unreadable or over `limit` bytes.

    Raises:
        OpenCheckError: naming the file and what went wrong.
    """
    try:
        with open(path, "rb") as handle:
            data = handle.read(limit + 1)
    except FileNotFoundError:
        raise OpenCheckError(f"The {what} {path} does not exist.") from None
    except OSError as exc:
        raise OpenCheckError(f"The {what} {path} could not be read: {exc.strerror or exc}.") from exc
    if len(data) > limit:
        raise OpenCheckError(f"The {what} {path} holds more than {limit} bytes, so it was not read.")
    return data


def _parse_xml(data: bytes, what: str) -> ElementTree.Element:
    """The parsed XML of `data`; OpenCheckError naming `what` when it is not XML."""
    try:
        return ElementTree.fromstring(data)
    except ElementTree.ParseError as exc:
        raise OpenCheckError(f"{what} is not readable XML ({exc}); Metashape would not open it.") from exc


def read_zip_doc(zip_path: Path) -> ElementTree.Element:
    """The parsed doc.xml inside the project zip at `zip_path`.

    Raises:
        OpenCheckError: for a missing file, one that is not a zip or is cut
            short, a zip without doc.xml, or a doc.xml over MAX_DOC_BYTES.
    """
    try:
        with zipfile.ZipFile(zip_path) as archive:
            info = archive.getinfo(DOC_XML)
            if info.file_size > MAX_DOC_BYTES:
                raise OpenCheckError(f"The {DOC_XML} inside {zip_path} holds {info.file_size} bytes, more than the "
                                     f"{MAX_DOC_BYTES} bytes a project document may hold, so it was not read.")
            data = archive.read(info)
    except FileNotFoundError:
        raise OpenCheckError(f"The project file {zip_path} does not exist; Metashape would not open the project.") \
            from None
    except KeyError:
        raise OpenCheckError(f"The project file {zip_path} holds no {DOC_XML}; Metashape would not open it.") from None
    except (zipfile.BadZipFile, zipfile.LargeZipFile, zlib.error, EOFError, OSError) as exc:
        raise OpenCheckError(f"The project file {zip_path} could not be read as a zip ({exc}); it is not a zip "
                             f"or it is cut short.") from exc
    return _parse_xml(data, f"The {DOC_XML} inside {zip_path}")


def inside(folder: Path, relative: Optional[str], what: str) -> Path:
    """`folder`/`relative`, refused when `relative` is empty, absolute or climbs out of `folder`.

    Raises:
        OpenCheckError: naming `what`, the path and the folder.
    """
    if not relative or os.path.isabs(relative):
        raise OpenCheckError(f"{what} names {relative!r}, not a path relative to {folder}.")
    joined = os.path.normpath(os.path.join(str(folder), relative))
    if not is_within(joined, str(folder)):
        raise OpenCheckError(f"{what} names {relative!r}, outside {folder}; the project is not read.")
    return Path(joined)


def check_psx_path(psx) -> Path:
    """The absolute, normalised path of an existing .psx file.

    Raises:
        OpenCheckError: for an empty value, a name not ending in .psx, or a missing file.
    """
    if not isinstance(psx, (str, Path)) or not str(psx).strip():
        raise OpenCheckError(f"The project must be a path to a .psx file, got {psx!r}.")
    path = Path(os.path.normpath(os.path.abspath(str(psx))))
    if path.suffix.lower() != PSX_SUFFIX:
        raise OpenCheckError(f"{path} is not a Metashape project: its name must end in {PSX_SUFFIX}.")
    if not path.is_file():
        raise OpenCheckError(f"The project {path} does not exist.")
    return path


def _project_zip(psx: Path) -> Path:
    """The bundle's project.zip that the .psx names, inside the project folder."""
    root = _parse_xml(read_bounded(psx, MAX_PSX_BYTES, "project file"), f"The project file {psx}")
    target = root.get("path") if root.tag == "document" else None
    if not target:
        raise OpenCheckError(f"The project file {psx} names no project bundle (a document element with a path); "
                             f"Metashape would not open it.")
    return inside(psx.parent, target.replace(PROJECT_NAME_TOKEN, psx.stem), f"The project file {psx}")


def _chunk_zips(project_zip: Path) -> List[Tuple[str, Path]]:
    """(key, chunk.zip path) of every chunk project.zip lists, in its order."""
    root = read_zip_doc(project_zip)
    listed = root.find("chunks")
    out = []
    for index, entry in enumerate([] if listed is None else listed.findall("chunk")):
        key = entry.get("id") or str(index)
        out.append((key, inside(project_zip.parent, entry.get("path"), f"The chunk list of {project_zip}")))
    return out


def _frame_doc(zip_path: Path) -> FrameDoc:
    """One frame.zip read: its root and the model paths it names."""
    root = read_zip_doc(zip_path)
    models = [element.get("path") for element in root.iter("model") if element.get("path")]
    return FrameDoc(zip_path=zip_path, root=root, models=models)


def resolve_stored(stored: str, frame_folder: Path) -> str:
    """The absolute, normalised path a stored photo path names (relative ones from the frame.zip folder)."""
    if os.path.isabs(stored):
        return os.path.normpath(stored)
    return os.path.normpath(os.path.join(str(frame_folder), stored))


def _frame_cameras(frame: FrameDoc, labels: Dict[str, str]) -> List[Camera]:
    """Every camera entry of one frame document, with its stored photo path (None without a photo)."""
    listed = frame.root.find("cameras")
    out = []
    for index, element in enumerate([] if listed is None else listed.findall("camera")):
        camera_id = element.get("camera_id") or f"#{index}"
        photo = element.find("photo")
        stored = photo.get("path") if photo is not None else None
        camera = Camera(label=labels.get(camera_id, camera_id), frame=frame, camera_id=camera_id,
                        stored=stored or None)
        if camera.stored:
            camera.photo = Photo(resolve_stored(camera.stored, frame.folder))
        out.append(camera)
    return out


def _read_chunk(key: str, chunk_zip: Path) -> Chunk:
    """One chunk read from its chunk.zip and every frame.zip it lists."""
    root = read_zip_doc(chunk_zip)
    meta_element = root.find("meta")
    meta = {} if meta_element is None else {
        prop.get("name"): prop.get("value", "") for prop in meta_element.findall("property") if prop.get("name")}
    listed = root.find("cameras")
    labels = {} if listed is None else {
        cam.get("id"): cam.get("label") or cam.get("id") for cam in listed.iter("camera") if cam.get("id")}
    chunk = Chunk(key=key, label=root.get("label", ""), meta=meta)
    frames = root.find("frames")
    for entry in [] if frames is None else frames.findall("frame"):
        frame = _frame_doc(inside(chunk_zip.parent, entry.get("path"), f"The frame list of {chunk_zip}"))
        chunk.frames.append(frame)
        chunk.cameras.extend(_frame_cameras(frame, labels))
    seen = {camera.camera_id for camera in chunk.cameras}
    chunk.cameras.extend(Camera(label=label, frame=None, camera_id=cid, stored=None)
                         for cid, label in labels.items() if cid not in seen)
    return chunk


def read_project(psx) -> Project:
    """Read a project's own files: the .psx, project.zip, each chunk.zip and frame.zip.

    Example:
        read_project("/mnt/tear/3d/analysis/projects/TCRMP/x/SCP_T2_3D/SCP_T2_2023_2025.psx").chunks[0].label

    Raises:
        OpenCheckError: when any of them is missing, unreadable or names a path outside its folder.
    """
    path = check_psx_path(psx)
    project_zip = _project_zip(path)
    chunks = [_read_chunk(key, chunk_zip) for key, chunk_zip in _chunk_zips(project_zip)]
    return Project(psx=path, folder=path.parent, project_zip=project_zip, chunks=chunks)


def tree_name(camera: Camera, folder: Path) -> Optional[str]:
    """The camera's photo as a path relative to the project folder (posix form), or None when it leaves it."""
    resolved = camera.photo.path if camera.photo is not None else ""
    if not resolved or resolved == str(folder) or not is_within(resolved, str(folder)):
        return None
    return os.path.relpath(resolved, str(folder)).replace(os.sep, "/")


def chunk_role(chunk: Chunk) -> str:
    """The chunk's role from the shared helper; an unknown role is a refusal naming the chunk."""
    try:
        return psx_seasons.chunk_role(chunk)
    except psx_seasons.PsxSeasonError as exc:
        raise OpenCheckError(str(exc)) from exc


def _has_model(chunk: Chunk) -> bool:
    """True when a frame document of the chunk names a model file that is on the disk inside its frame folder."""
    for frame in chunk.frames:
        for stored in frame.models:
            resolved = resolve_stored(stored, frame.folder)
            if is_within(resolved, str(frame.folder)) and os.path.isfile(resolved):
                return True
    return False


def _chunk_report(project: Project, chunk: Chunk, exists: Callable[[str], bool]) -> dict:
    """Every camera of one chunk counted as found, missing, outside the folder or without a photo."""
    role = chunk_role(chunk)
    counts = {FOUND: 0, MISSING: 0, OUTSIDE: 0}
    no_photo, problems = 0, []
    for camera in chunk.cameras:
        if camera.photo is None:
            no_photo += 1
            continue
        name = tree_name(camera, project.folder)
        state = OUTSIDE if name is None else (FOUND if exists(name) else MISSING)
        counts[state] += 1
        if state != FOUND and len(problems) < MAX_LISTED_PROBLEMS:
            problems.append({"camera": camera.label, "stored": camera.stored, "state": state})
    return {"key": chunk.key, "label": chunk.label, "role": role, "judged": role != psx_seasons.REFERENCE_ROLE,
            "cameras": len(chunk.cameras), "photos": sum(counts.values()), "found": counts[FOUND],
            "missing": counts[MISSING], "outside": counts[OUTSIDE], "no_photo": no_photo,
            "has_model": _has_model(chunk), "problems": problems}


def _totals(chunks: Sequence[dict]) -> dict:
    """The counts over every chunk, plus what the chunks that decide the answer lack."""
    totals = {key: sum(c[key] for c in chunks) for key in ("cameras", "photos", "found", "missing", "outside",
                                                           "no_photo")}
    judged = [c for c in chunks if c["judged"]]
    totals.update(chunks=len(chunks), judged_chunks=len(judged),
                  judged_missing=sum(c["missing"] + c["outside"] for c in judged),
                  chunks_without_model=sum(1 for c in judged if not c["has_model"]))
    return totals


def _verdict(chunks: Sequence[dict]) -> Optional[str]:
    """None when the project opens with every photo found; otherwise the sentences that say why not."""
    if not chunks:
        return "The project holds no chunk."
    reasons = []
    for chunk in (c for c in chunks if c["judged"]):
        lost = chunk["missing"] + chunk["outside"]
        if chunk["photos"] == 0:
            reasons.append(f"Chunk {chunk['label']} has no camera with a photo.")
        elif lost:
            first = chunk["problems"][0]
            reasons.append(f"Chunk {chunk['label']}: {lost} of {chunk['photos']} photos are not found "
                           f"({chunk['missing']} missing, {chunk['outside']} outside the project folder; first "
                           f"{first['camera']} at {first['stored']}).")
        if not chunk["has_model"]:
            reasons.append(f"Chunk {chunk['label']} has no model.")
    return " ".join(reasons) or None


def on_disk(folder: Path) -> Callable[[str], bool]:
    """The disk's answer to "is this path, relative to `folder`, a file?" (a link to a file counts)."""
    def exists(name: str) -> bool:
        """True when <folder>/<name> is a file."""
        return (folder / name).is_file()
    return exists


def check_project(psx, listing: Optional[FrozenSet[str]] = None) -> dict:
    """The open check of one project: every camera of every chunk, and each judged chunk's model.

    Parameters:
        psx: the project's .psx path.
        listing: paths relative to the project folder to check the photos
            against instead of the disk (read_listing), or None for the disk.

    Raises:
        OpenCheckError: when the project's files cannot be read.
    """
    project = read_project(psx)
    exists = on_disk(project.folder) if listing is None else listing.__contains__
    chunks = [_chunk_report(project, chunk, exists) for chunk in project.chunks]
    reason = _verdict(chunks)
    return {"psx": str(project.psx), "mode": "disk" if listing is None else "listing", "ok": reason is None,
            "exit": EXIT_OPENS if reason is None else EXIT_NOT_FOUND,
            "reason": reason or "Every photo of the project's own chunks is found and each has its model.",
            "totals": _totals(chunks), "chunks": chunks}


def _listing_name(line: str, number: int, path: Path) -> str:
    """One listing line as a normalised path relative to the project folder; refused when it leaves it."""
    if "\x00" in line:
        raise OpenCheckError(f"Line {number} of the listing {path} holds a NUL character; line {number} is refused.")
    if line.startswith("/"):
        raise OpenCheckError(f"Line {number} of the listing {path} is an absolute path; a listing names files "
                             f"relative to the project folder (line {number}).")
    name = posixpath.normpath(line)
    if name in (".", PARENT_PART) or name.startswith(PARENT_PART + "/"):
        raise OpenCheckError(f"Line {number} of the listing {path} climbs out of the project folder "
                             f"(line {number}: {line!r}).")
    return name


def read_listing(path) -> FrozenSet[str]:
    """Every file a listing names, one path per line relative to the project folder; blank lines ignored.

    Raises:
        OpenCheckError: for a missing, oversized or non UTF-8 file, or a line that leaves its folder.
    """
    listing = Path(str(path))
    data = read_bounded(listing, MAX_LISTING_BYTES, "listing")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise OpenCheckError(f"The listing {listing} is not UTF-8 text ({exc.reason} at byte {exc.start}).") from exc
    names = set()
    for number, line in enumerate(text.split("\n"), start=1):
        line = line[:-1] if line.endswith("\r") else line
        if line:
            names.add(_listing_name(line, number, listing))
    return frozenset(names)


def run(psx, listing_path=None) -> Tuple[int, dict]:
    """(exit code, report) of the open check; a refusal is a report with ok false and the error."""
    try:
        listing = read_listing(listing_path) if listing_path else None
        report = check_project(psx, listing)
    except (OpenCheckError, psx_seasons.PsxSeasonError) as exc:
        return EXIT_REFUSED, {"psx": str(psx), "ok": False, "exit": EXIT_REFUSED, "error": str(exc)}
    report["listing"] = str(listing_path) if listing_path else None
    return report["exit"], report


def plain_text(report: dict) -> str:
    """The report as a few lines a person reads."""
    if "error" in report:
        return f"Refused: {report['error']}"
    lines = [f"{report['psx']} ({report['mode']})"]
    for chunk in report["chunks"]:
        role = " (reference, not judged)" if not chunk["judged"] else ""
        lines.append(f"  chunk {chunk['label']}{role}: {chunk['cameras']} cameras, {chunk['found']} found, "
                     f"{chunk['missing']} missing, {chunk['outside']} outside, model "
                     f"{'yes' if chunk['has_model'] else 'no'}")
    verdict = "opens with every photo found" if report["ok"] else "would not open with every photo found"
    lines.append(f"Result: {verdict}. {report['reason']}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """The command line: --psx, --json, --listing."""
    parser = argparse.ArgumentParser(description="Would this Metashape project open with every photo found?")
    parser.add_argument("--psx", required=True, help="the project's .psx file")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    parser.add_argument("--listing", help="a file listing the project folder's files, one relative path a line, "
                                          "checked instead of the disk for the photos")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Parse, check, print the report; return the exit code."""
    args = build_parser().parse_args(argv)
    code, report = run(args.psx, args.listing)
    print(json.dumps(report, indent=2) if args.json else plain_text(report))
    return code


if __name__ == "__main__":
    sys.exit(main())
