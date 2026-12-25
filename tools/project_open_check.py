#!/usr/bin/env python3
"""
Module: tools/project_open_check.py
Purpose: Answer, from a Metashape project's own files and never from
    Metashape, whether every stored photo path names a photo inside the
    project folder (the folder holding the .psx, beside which the project's
    frames sit) and every season chunk has its model. The .psx names its
    bundle (<name>.files/project.zip), project.zip lists the chunks, each
    chunk.zip carries the chunk's label, metadata, cameras and frames, and
    each frame.zip carries every camera's stored photo path (relative to the
    folder holding that frame.zip) and the chunk's model. Every camera of
    every chunk is checked, not a sample. One rule decides "found" in both
    modes: the photo's path stays inside the project folder and names a
    regular file of more than 0 bytes reached through no link, with names
    compared after Unicode normalisation (NFC); on the disk the folder is
    walked without following links, and a listing (--listing) is the output
    of find -type f -printf '%s\\t%P\\0' run on the folder (records ended by
    NUL, which no name can hold), so both modes give the same answer for the
    same folder. A camera without a photo path, or missing from its frame
    file, is not found. A chunk's role comes only from the shared season
    helper psx_seasons.chunk_role: a reference chunk (an earlier season
    appended for alignment, whose photos stay on the finished store) is
    counted but does not decide the answer, as in Voyager 2's save check. The
    caller names the own seasons with --own; without it, the project states
    them itself: a chunk is a reference only when it carries both marks
    psx_seasons.mark_reference writes (the role and a label ending in
    " reference"), and a chunk carrying one mark without the other leaves the
    answer not proven. A zip that cannot be read (damaged, cut short, of an
    unknown version, with an encrypted member, or a member over its size
    limit) is refused, named, before any member is read whole. Whether
    Metashape accepts the pixels is not checked here. Nothing is written:
    every file is opened for reading only.
Inputs: --psx <file> (the project), --json (print the report as JSON),
    --listing <file> (optional: the folder's files in the shape above,
    checked instead of the disk for the photos; the project's own files and
    its models are read from the disk in both modes), --own <label>
    (optional, repeatable: the project's own seasons, as the caller expects
    them; any other own chunk, a named chunk marked as a reference, or a
    named chunk not in the project fails the check).
Outputs: the report on standard output. Exit 0 when every photo of every
    judged chunk is found and each judged chunk has its model; 1 when one is
    not, when no season chunk decides the answer, when the roles differ
    from --own, or when the project does not prove which chunks are its own
    seasons; 2 when the question cannot be answered (a bad argument, a
    project file or listing that cannot be read).
"""
from __future__ import annotations

import argparse
import json
import os
import posixpath
import re
import stat
import sys
import unicodedata
import zipfile
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple, TypeVar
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
NO_PHOTO, NOT_IN_FRAME = "no photo", "not in frame file"
PARENT_PART = ".."
UNICODE_FORM = "NFC"                    # names on both sides are compared in this normal form
LISTING_RECORD = re.compile(r"(?P<size>[0-9]+)\t(?P<path>.+)", re.DOTALL)   # a name may hold a newline or a tab
LISTING_END = "\0"                      # find -type f -printf '%s\t%P\0' ends every record so
LISTING_COMMAND = "find <project folder> -type f -printf '%s\\t%P\\0' > listing.txt"
MIN_MODEL_BYTES = 23                    # an empty zip is 22 bytes; a model archive holds at least one member
ENCRYPTED_FLAG = 0x1                    # bit 0 of a zip member's general purpose flags
ZIP_READ_ERRORS = (zipfile.BadZipFile, zipfile.LargeZipFile, NotImplementedError, RuntimeError, zlib.error,
                   EOFError, OSError, ValueError)   # what zipfile raises for a damaged or unsupported archive


T = TypeVar("T")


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
    in_frame: bool = True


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


def use_zip(zip_path: Path, action: Callable[[zipfile.ZipFile], T]) -> T:
    """The result of `action` on the zip at `zip_path`: the one place a zip is opened.

    Every member is listed first, and one marked as encrypted is refused, so
    `action` never meets one. Every error zipfile raises for a damaged or
    unsupported archive becomes an OpenCheckError naming the file.

    Raises:
        OpenCheckError: for a missing file, a zip that cannot be read, an encrypted member, or what `action` refuses.
    """
    try:
        with zipfile.ZipFile(zip_path) as archive:
            for info in archive.infolist():
                if info.flag_bits & ENCRYPTED_FLAG:
                    raise OpenCheckError(f"The project file {zip_path} holds the encrypted member {info.filename}; "
                                         f"Metashape writes none, so the file is not read.")
            return action(archive)
    except FileNotFoundError:
        raise OpenCheckError(f"The project file {zip_path} does not exist; Metashape would not open the project.") \
            from None
    except ZIP_READ_ERRORS as exc:
        raise OpenCheckError(f"The project file {zip_path} could not be read as a zip ({type(exc).__name__}: "
                             f"{exc}); it is damaged, cut short or not a zip.") from exc


def member_bytes(archive: zipfile.ZipFile, zip_path: Path, info: zipfile.ZipInfo, limit: int) -> bytes:
    """The bytes of one member, refused before it is read when it says it holds more than `limit` bytes.

    The read itself stops at `limit` + 1 bytes, so a member whose header
    lies about its size is refused too.

    Raises:
        OpenCheckError: for a member over `limit`.
    """
    too_large = (f"The member {info.filename} inside {zip_path} holds more than the {limit} bytes a project "
                 f"document may hold, so it was not read")
    if info.file_size > limit:
        raise OpenCheckError(f"{too_large} (its header says {info.file_size} bytes).")
    with archive.open(info) as handle:
        data = handle.read(limit + 1)
    if len(data) > limit:
        raise OpenCheckError(f"{too_large}.")
    return data


def read_zip_members(zip_path: Path, limit: int) -> List[Tuple[zipfile.ZipInfo, bytes]]:
    """(entry, bytes) of every member of the zip at `zip_path`, each refused over `limit` before it is read.

    Raises:
        OpenCheckError: as use_zip and member_bytes do.
    """
    return use_zip(zip_path, lambda archive: [(info, member_bytes(archive, zip_path, info, limit))
                                              for info in archive.infolist()])


def read_zip_doc(zip_path: Path) -> ElementTree.Element:
    """The parsed doc.xml inside the project zip at `zip_path`.

    Raises:
        OpenCheckError: for a missing file, a zip that cannot be read (use_zip),
            a zip without doc.xml, or a doc.xml over MAX_DOC_BYTES.
    """
    def doc(archive: zipfile.ZipFile) -> bytes:
        """The doc.xml member's bytes; refused when the zip holds none."""
        try:
            info = archive.getinfo(DOC_XML)
        except KeyError:
            raise OpenCheckError(f"The project file {zip_path} holds no {DOC_XML}; Metashape would not open it.") \
                from None
        return member_bytes(archive, zip_path, info, MAX_DOC_BYTES)

    return _parse_xml(use_zip(zip_path, doc), f"The {DOC_XML} inside {zip_path}")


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
    chunk.cameras.extend(Camera(label=label, frame=None, camera_id=cid, stored=None, in_frame=False)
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


def no_link_below(path: str, folder: str) -> bool:
    """True when no part of `path` below `folder` is a link (both normalised, `path` inside `folder`)."""
    parts = os.path.relpath(path, folder).split(os.sep)
    here = folder
    for part in parts:
        here = os.path.join(here, part)
        if os.path.islink(here):
            return False
    return True


def is_model_file(path: str, project_folder: Path) -> bool:
    """True when `path` is a model archive: a regular file reached through no link, of plausible size, a readable zip.

    Only the zip's directory is read (use_zip): at least one member, members
    whose sizes are not 0 in total and whose stored bytes fit in the file.
    A missing, empty or linked file is no model; a zip that cannot be read
    is refused.

    Raises:
        OpenCheckError: for a model file that exists but cannot be read.
    """
    if not no_link_below(path, str(project_folder)):
        return False
    try:
        info = os.lstat(path)
    except FileNotFoundError:
        return False
    except OSError as exc:
        raise OpenCheckError(f"The model file {path} could not be read: {exc.strerror or exc}.") from exc
    if not stat.S_ISREG(info.st_mode) or info.st_size < MIN_MODEL_BYTES:
        return False
    members = use_zip(Path(path), lambda archive: archive.infolist())
    stored = sum(member.compress_size for member in members)
    return bool(members) and sum(member.file_size for member in members) > 0 and stored <= info.st_size


def _has_model(chunk: Chunk, project_folder: Path) -> bool:
    """True when a frame document of the chunk names a model archive inside its frame folder."""
    for frame in chunk.frames:
        for stored in frame.models:
            resolved = resolve_stored(stored, frame.folder)
            if is_within(resolved, str(frame.folder)) and is_model_file(resolved, project_folder):
                return True
    return False


def photo_found(name: str, files: Mapping[str, int]) -> bool:
    """The one rule of both modes: `name` is a listed regular file of more than 0 bytes, compared in NFC."""
    return files.get(unicodedata.normalize(UNICODE_FORM, name), 0) > 0


def _camera_state(camera: Camera, project: Project, files: Mapping[str, int]) -> str:
    """found, missing, outside, no photo or not in frame file, for one camera."""
    if not camera.in_frame:
        return NOT_IN_FRAME
    if camera.photo is None:
        return NO_PHOTO
    name = tree_name(camera, project.folder)
    if name is None:
        return OUTSIDE
    return FOUND if photo_found(name, files) else MISSING


def _chunk_report(project: Project, chunk: Chunk, files: Mapping[str, int], judged: bool) -> dict:
    """Every camera of one chunk counted by its state; the first problems named."""
    counts = {FOUND: 0, MISSING: 0, OUTSIDE: 0, NO_PHOTO: 0, NOT_IN_FRAME: 0}
    problems = []
    for camera in chunk.cameras:
        state = _camera_state(camera, project, files)
        counts[state] += 1
        if state != FOUND and len(problems) < MAX_LISTED_PROBLEMS:
            problems.append({"camera": camera.label, "stored": camera.stored, "state": state})
    return {"key": chunk.key, "label": chunk.label, "role": chunk_role(chunk), "judged": judged,
            "cameras": len(chunk.cameras), "photos": counts[FOUND] + counts[MISSING] + counts[OUTSIDE],
            "found": counts[FOUND], "missing": counts[MISSING], "outside": counts[OUTSIDE],
            "no_photo": counts[NO_PHOTO], "not_in_frame": counts[NOT_IN_FRAME],
            "has_model": _has_model(chunk, project.folder), "problems": problems}


def _not_found(chunk: dict) -> int:
    """How many cameras of a chunk report do not find their photo, whatever the reason."""
    return chunk["missing"] + chunk["outside"] + chunk["no_photo"] + chunk["not_in_frame"]


def _totals(chunks: Sequence[dict]) -> dict:
    """The counts over every chunk, plus what the chunks that decide the answer lack."""
    totals = {key: sum(c[key] for c in chunks) for key in ("cameras", "photos", "found", "missing", "outside",
                                                           "no_photo", "not_in_frame")}
    judged = [c for c in chunks if c["judged"]]
    totals.update(chunks=len(chunks), judged_chunks=len(judged), judged_missing=sum(_not_found(c) for c in judged),
                  chunks_without_model=sum(1 for c in judged if not c["has_model"]))
    return totals


def _chunk_reasons(chunk: dict) -> List[str]:
    """Why one judged chunk does not pass, as sentences (empty when it passes)."""
    reasons = []
    lost = chunk["missing"] + chunk["outside"]
    absent = chunk["no_photo"] + chunk["not_in_frame"]
    if chunk["photos"] == 0:
        reasons.append(f"Chunk {chunk['label']} has no camera with a photo.")
    elif lost:
        first = next(p for p in chunk["problems"] if p["state"] in (MISSING, OUTSIDE))
        reasons.append(f"Chunk {chunk['label']}: {lost} of {chunk['photos']} photos are not found "
                       f"({chunk['missing']} missing, {chunk['outside']} outside the project folder; first "
                       f"{first['camera']} at {first['stored']}).")
    if absent:
        first = next(p for p in chunk["problems"] if p["state"] in (NO_PHOTO, NOT_IN_FRAME))
        reasons.append(f"Chunk {chunk['label']}: {absent} cameras without a photo ({chunk['no_photo']} with no "
                       f"photo path, {chunk['not_in_frame']} missing from the frame file; first {first['camera']}).")
    if not chunk["has_model"]:
        reasons.append(f"Chunk {chunk['label']} has no model.")
    return reasons


def _role_reasons(chunks: Sequence[dict], own: Optional[Sequence[str]]) -> List[str]:
    """Where the roles in the project differ from the own seasons the caller expects (none without --own)."""
    if own is None:
        return []
    reasons, labels = [], {c["label"] for c in chunks}
    for chunk in chunks:
        reference = chunk["role"] == psx_seasons.REFERENCE_ROLE
        if chunk["label"] in own and reference:
            reasons.append(f"{chunk['label']}, named as an own season, is marked as a reference in the project.")
        elif chunk["label"] not in own and not reference:
            reasons.append(f"{chunk['label']} is an own season the caller did not name.")
    reasons.extend(f"{label} is not in the project, though named as an own season." for label in own
                   if label not in labels)
    return reasons


def _verdict(chunks: Sequence[dict], own: Optional[Sequence[str]]) -> Optional[str]:
    """None when every judged chunk passes and the roles match; otherwise the sentences that say why not."""
    reasons = _role_reasons(chunks, own)
    if not any(c["judged"] for c in chunks):
        reasons.append("The project holds no own season chunk: no season chunk decides the answer.")
    for chunk in (c for c in chunks if c["judged"]):
        reasons.extend(_chunk_reasons(chunk))
    return " ".join(reasons) or None


def disk_files(folder: Path) -> Dict[str, int]:
    """{name in NFC: size} of every regular file below `folder`, walked without following links.

    This is what find -type f -printf '%s\\t%P\\0' prints for the folder, so
    the disk and a listing are read by one rule (photo_found).

    Raises:
        OpenCheckError: when a folder below cannot be read.
    """
    def refuse(exc: OSError) -> None:
        """Turn a folder that cannot be read into a refusal naming it."""
        raise OpenCheckError(f"The folder {exc.filename} could not be read: {exc.strerror or exc}.") from exc

    files = {}
    for here, _dirs, names in os.walk(folder, onerror=refuse, followlinks=False):
        for name in names:
            path = os.path.join(here, name)
            try:
                info = os.lstat(path)
            except OSError as exc:
                raise OpenCheckError(f"The file {path} could not be read: {exc.strerror or exc}.") from exc
            if stat.S_ISREG(info.st_mode):
                rel = os.path.relpath(path, folder).replace(os.sep, "/")
                files[unicodedata.normalize(UNICODE_FORM, rel)] = info.st_size
    return files


def _check_own(own) -> Optional[Tuple[str, ...]]:
    """The own season labels as a tuple, None when not given; refused when one is not a label."""
    if own is None:
        return None
    labels = tuple(own) if isinstance(own, (list, tuple, set, frozenset)) else None
    if not labels or not all(isinstance(label, str) and label.strip() for label in labels):
        raise OpenCheckError(f"The own seasons must be one or more chunk labels, got {own!r}.")
    return labels


def stated_own(chunks: Sequence[Chunk]) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """(own season labels, labels not proven) as the project states them, without --own.

    A chunk is a reference only when it carries both marks
    psx_seasons.mark_reference writes: the role, read through chunk_role, and
    a label ending in psx_seasons.REFERENCE_LABEL_SUFFIX. It is an own season
    when it carries neither. One mark without the other proves neither.
    """
    own, unproven = [], []
    for chunk in chunks:
        marked = chunk_role(chunk) == psx_seasons.REFERENCE_ROLE
        labelled = chunk.label.endswith(psx_seasons.REFERENCE_LABEL_SUFFIX)
        if marked != labelled:
            unproven.append(chunk.label)
        elif not marked:
            own.append(chunk.label)
    return tuple(own), tuple(unproven)


def _unproven_reason(unproven: Sequence[str]) -> List[str]:
    """The one sentence for chunks whose reference marks disagree (none when every chunk is proven)."""
    if not unproven:
        return []
    return [f"Not proven: {', '.join(unproven)} carries the reference role or the label ending "
            f"{psx_seasons.REFERENCE_LABEL_SUFFIX.strip()!r} without the other, so the project does not say whether "
            f"it is an own season; name the own seasons with --own."]


def check_project(psx, listing: Optional[Mapping[str, int]] = None, own: Optional[Iterable[str]] = None) -> dict:
    """The open check of one project: every camera of every chunk, and each judged chunk's model.

    Parameters:
        psx: the project's .psx path.
        listing: {name: size} of the project folder's files (read_listing)
            to check the photos against instead of the disk, or None.
        own: the labels of the project's own seasons as the caller expects
            them; None takes them from the project (stated_own), and a chunk
            whose marks disagree is judged and leaves the answer not proven.

    Raises:
        OpenCheckError: when the project's files or folder cannot be read, or `own` is not a list of labels.
    """
    labels = _check_own(list(own) if own is not None and not isinstance(own, str) else own)
    project = read_project(psx)
    files = disk_files(project.folder) if listing is None else listing
    stated, unproven = stated_own(project.chunks) if labels is None else (labels, ())
    chunks = [_chunk_report(project, chunk, files, chunk.label in stated or chunk.label in unproven)
              for chunk in project.chunks]
    reason = " ".join(_unproven_reason(unproven) + [_verdict(chunks, labels) or ""]).strip() or None
    return {"psx": str(project.psx), "mode": "disk" if listing is None else "listing", "ok": reason is None,
            "exit": EXIT_OPENS if reason is None else EXIT_NOT_FOUND,
            "own": sorted(stated), "own_from": "project" if labels is None else "caller",
            "not_proven": list(unproven),
            "reason": reason or "Every photo of the project's own chunks is found and each has its model.",
            "totals": _totals(chunks), "chunks": chunks}


def _listing_entry(record: str, number: int, path: Path) -> Tuple[str, int]:
    """(name in NFC, size) of one listing record; refused when it is not in the documented shape or leaves its folder."""
    match = LISTING_RECORD.fullmatch(record)
    if match is None:
        raise OpenCheckError(f"Record {number} of the listing {path} is not of the shape <size><tab><path>, as "
                             f"{LISTING_COMMAND} writes it (record {number}: {record!r}).")
    name = match.group("path")
    if name.startswith("/"):
        raise OpenCheckError(f"Record {number} of the listing {path} names an absolute path; a listing names files "
                             f"relative to the project folder (record {number}).")
    name = posixpath.normpath(name)
    if name in (".", PARENT_PART) or name.startswith(PARENT_PART + "/"):
        raise OpenCheckError(f"Record {number} of the listing {path} climbs out of the project folder "
                             f"(record {number}: {record!r}).")
    return unicodedata.normalize(UNICODE_FORM, name), int(match.group("size"))


def read_listing(path) -> Dict[str, int]:
    """{name in NFC: size} of a listing: find -type f -printf '%s\\t%P\\0' run on the project folder.

    Every record has the shape <size><tab><path relative to the folder> and
    ends with a NUL, the one character no file name can hold, so a name
    holding a newline cannot forge a record. A listing that does not end with
    a NUL (an empty one, or one of newline-ended lines) is refused.

    Raises:
        OpenCheckError: for a missing, oversized or non UTF-8 file, one not ended by NUL, or a record of any other shape.
    """
    listing = Path(str(path))
    data = read_bounded(listing, MAX_LISTING_BYTES, "listing")
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise OpenCheckError(f"The listing {listing} is not UTF-8 text ({exc.reason} at byte {exc.start}).") from exc
    if not text.endswith(LISTING_END):
        raise OpenCheckError(f"The listing {listing} does not end each record with a NUL; make it with "
                             f"{LISTING_COMMAND}.")
    records = text[:-len(LISTING_END)].split(LISTING_END)
    return dict(_listing_entry(record, number, listing) for number, record in enumerate(records, start=1))


def run(psx, listing_path=None, own=None) -> Tuple[int, dict]:
    """(exit code, report) of the open check; a refusal is a report with ok false and the error."""
    try:
        listing = read_listing(listing_path) if listing_path else None
        report = check_project(psx, listing, own)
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
        role = " (not judged)" if not chunk["judged"] else ""
        lines.append(f"  chunk {chunk['label']}{role}: {chunk['cameras']} cameras, {chunk['found']} found, "
                     f"{chunk['missing']} missing, {chunk['outside']} outside, "
                     f"{chunk['no_photo'] + chunk['not_in_frame']} without a photo, model "
                     f"{'yes' if chunk['has_model'] else 'no'}")
    verdict = "opens with every photo found" if report["ok"] else "would not open with every photo found"
    lines.append(f"Result: {verdict}. {report['reason']}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """The command line: --psx, --json, --listing."""
    parser = argparse.ArgumentParser(description="Would this Metashape project open with every photo found?")
    parser.add_argument("--psx", required=True, help="the project's .psx file")
    parser.add_argument("--json", action="store_true", help="print the report as JSON")
    parser.add_argument("--listing", help="the project folder's files as find -type f -printf '%%s\\t%%P\\0' "
                                          "lists them, checked instead of the disk for the photos")
    parser.add_argument("--own", action="append", metavar="LABEL",
                        help="an own season of the project, as expected (repeatable)")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Parse, check, print the report; return the exit code."""
    args = build_parser().parse_args(argv)
    code, report = run(args.psx, args.listing, args.own)
    print(json.dumps(report, indent=2) if args.json else plain_text(report))
    return code


if __name__ == "__main__":
    sys.exit(main())
