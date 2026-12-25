"""
Module: tests/test_project_open_check.py
Purpose: The project open check (tools/project_open_check.py) answers whether
    a Metashape project would open with every photo found: every camera of
    every chunk is read from the project's own files (the .psx, project.zip,
    each chunk.zip and frame.zip), a chunk whose role is not "reference" must
    have its model, the listing mode gives the same answer as the disk mode
    for the same tree, and the check writes nothing. Hostile inputs (a zip
    that is not one or is cut short, a path that climbs out, an empty or a
    100,000 line listing) are refused or reported, never guessed.
Inputs: tiny made-up projects written by write_project() under pytest's tmp_path.
Outputs: none outside tmp_path.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import unicodedata
import zipfile
from pathlib import Path
from xml.sax.saxutils import quoteattr

import pytest

TESTS = Path(__file__).resolve().parent
TOOLS = TESTS.parent / "tools"
sys.path.insert(0, str(TOOLS))
import project_open_check as poc  # noqa: E402

OWN_A, OWN_B = "MRS_T1_2023ann", "MRS_T1_2024_pbl"
REFERENCE = "MRS_T1_2022ann reference"
NAME = "MRS_T1_2023_2024"
FRAMES_UP = "../../../frames"       # a stored photo path climbs from <name>.files/<key>/0/ to the project folder
INTERPRETER = sys.executable
FIND = "/usr/bin/find"


def frame_names(label: str, count: int = 3) -> list:
    """The file names of `count` frames of a season, as Voyager 1 names them."""
    return [f"{label}_{index:05d}.tiff" for index in range(1, count + 1)]


def stored_paths(label: str, names) -> list:
    """The photo paths a project stores for frames/<label>/<name>, relative to its frame.zip folder."""
    return [f"{FRAMES_UP}/{label}/{name}" for name in names]


def make_frames(folder: Path, label: str, names) -> None:
    """Write one small file per frame name under <folder>/frames/<label>/."""
    season = folder / "frames" / label
    season.mkdir(parents=True, exist_ok=True)
    for name in names:
        (season / name).write_bytes(b"frame " + name.encode("utf-8"))


def _zip_doc(path: Path, xml: str, extra=None) -> None:
    """Write a zip at `path` holding doc.xml (and any extra members)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("doc.xml", xml)
        for member, data in (extra or {}).items():
            archive.writestr(member, data)


def _meta_xml(meta) -> str:
    """A <meta> block of <property name value> lines, as Metashape writes metadata."""
    props = "".join(f"<property name={quoteattr(k)} value={quoteattr(v)}/>" for k, v in (meta or {}).items())
    return f"<meta>{props}</meta>"


def _chunk_docs(files: Path, key: int, spec: dict) -> None:
    """Write <files>/<key>/chunk.zip and <files>/<key>/0/frame.zip for one chunk spec."""
    photos = spec.get("photos", [])
    cameras = "".join(f'<camera id="{i}" sensor_id="0" label={quoteattr(spec["label"] + f"_{i:05d}")}/>'
                      for i in range(len(photos)))
    chunk_xml = (f'<?xml version="1.0" encoding="UTF-8"?>\n<chunk version="2.0.0" label={quoteattr(spec["label"])} '
                 f'enabled="true"><sensors next_id="1"><sensor id="0" label="cam" type="frame"/></sensors>'
                 f'<cameras next_id="{len(photos)}" next_group_id="0">{cameras}</cameras>'
                 f'<frames next_id="1" active_id="0"><frame id="0" path="0/frame.zip"/></frames>'
                 f'{_meta_xml(spec.get("meta"))}</chunk>')
    _zip_doc(files / str(key) / "chunk.zip", chunk_xml)
    entries = "".join(
        f'<camera camera_id="{i}">' + (f'<photo path={quoteattr(p)}><meta><property name="Exif/Make" value="Sony"/>'
                                       f'</meta></photo>' if p is not None else "") + "</camera>"
        for i, p in enumerate(photos) if i not in spec.get("omit_from_frame", ()))
    model = '<model id="0" path="model/model.zip"/>' if spec.get("model", True) else ""
    frame_xml = (f'<?xml version="1.0" encoding="UTF-8"?>\n<frame version="2.0.0"><cameras>{entries}</cameras>'
                 f'<markers/>{model}<thumbnails path="thumbnails/thumbnails.zip"/></frame>')
    _zip_doc(files / str(key) / "0" / "frame.zip", frame_xml, extra={"thumbs.bin": b"t" * 64})
    if spec.get("model", True):
        _zip_doc(files / str(key) / "0" / "model" / "model.zip", "<model/>", extra={"mesh.ply": b"ply"})


def write_project(folder: Path, chunks: list, name: str = NAME) -> Path:
    """Write a tiny Metashape project <folder>/<name>.psx with its <name>.files/ bundle; returns the psx.

    Args:
        folder: the project folder (made when absent).
        chunks: one dict per chunk: label (str), photos (stored photo paths,
            None for a camera without a photo element), meta (dict), model
            (bool, default True), omit_from_frame (camera indices the chunk
            names but its frame.zip leaves out).
        name: the project's file name without .psx.
    """
    folder.mkdir(parents=True, exist_ok=True)
    files = folder / (name + ".files")
    psx = folder / (name + ".psx")
    psx.write_text('<?xml version="1.0" encoding="UTF-8"?>\n'
                   '<document version="2.0.0" path="{projectname}.files/project.zip"/>\n', encoding="utf-8")
    listed = "".join(f'<chunk id="{key}" path="{key}/chunk.zip"/>' for key in range(len(chunks)))
    _zip_doc(files / "project.zip", f'<?xml version="1.0" encoding="UTF-8"?>\n<document version="2.0.0">'
                                     f'<chunks next_id="{len(chunks)}" active_id="0">{listed}</chunks>'
                                     f'<meta/></document>')
    for key, spec in enumerate(chunks):
        _chunk_docs(files, key, spec)
    return psx


def two_season_project(folder: Path) -> Path:
    """A two-chunk project whose every frame sits under frames/<label>/ beside it."""
    specs = []
    for label in (OWN_A, OWN_B):
        names = frame_names(label)
        make_frames(folder, label, names)
        specs.append({"label": label, "photos": stored_paths(label, names)})
    return write_project(folder, specs)


def listing_of(folder: Path) -> bytes:
    """The listing of `folder` made with the command the README documents: find -type f -printf '%s\\t%P\\0'."""
    done = subprocess.run([FIND, str(folder), "-type", "f", "-printf", "%s\\t%P\\0"], capture_output=True,
                          timeout=60, check=True, stdin=subprocess.DEVNULL)
    return done.stdout


def listing_line(name: str, size: int = 12) -> str:
    """One listing record in the documented shape: the size, a tab, the path relative to the project folder."""
    return f"{size}\t{name}"


def write_listing(path: Path, lines) -> Path:
    """Write a listing file: bytes as given, or each record followed by a NUL."""
    if isinstance(lines, bytes):
        path.write_bytes(lines)
    else:
        path.write_bytes("".join(line + "\0" for line in lines).encode("utf-8"))
    return path


def records_of(listing: bytes) -> list:
    """The records of a documented listing, without their NUL ends."""
    return listing.decode("utf-8").split("\0")[:-1]


def run_check(capsys, psx: Path, listing: Path = None, own=()) -> tuple:
    """(exit code, parsed JSON) of the check run through its own main(); `own` names the expected own seasons."""
    argv = ["--psx", str(psx), "--json"] + (["--listing", str(listing)] if listing else [])
    argv += [part for label in own for part in ("--own", label)]
    code = poc.main(argv)
    return code, json.loads(capsys.readouterr().out)


def snapshot(folder: Path) -> dict:
    """{relative path: (sha256, mtime_ns)} of every file below `folder`."""
    out = {}
    for here, _dirs, files in os.walk(folder):
        for name in files:
            path = os.path.join(here, name)
            with open(path, "rb") as handle:
                digest = hashlib.sha256(handle.read()).hexdigest()
            out[os.path.relpath(path, folder)] = (digest, os.stat(path).st_mtime_ns)
    return out


def without_mode(report: dict) -> dict:
    """The report without the two keys that name how it was asked (disk or listing)."""
    return {k: v for k, v in report.items() if k not in ("mode", "listing")}


# -- the plan's tests ---------------------------------------------------------------------------

def test_all_relative_paths_resolve(tmp_path, capsys):
    psx = two_season_project(tmp_path / "MRS_T1_3D")
    code, report = run_check(capsys, psx)
    assert code == poc.EXIT_OPENS
    assert report["ok"] is True and report["mode"] == "disk"
    assert report["totals"]["photos"] == 6 and report["totals"]["found"] == 6
    assert [c["label"] for c in report["chunks"]] == [OWN_A, OWN_B]
    assert all(c["has_model"] and c["judged"] for c in report["chunks"])


@pytest.mark.parametrize("damage", ["none", "one frame gone", "climbs out", "absolute"])
def test_listing_mode_matches_relative_paths(tmp_path, capsys, damage):
    folder = tmp_path / "MRS_T1_3D"
    names = frame_names(OWN_A, 4)
    make_frames(folder, OWN_A, names)
    photos = stored_paths(OWN_A, names)
    if damage == "one frame gone":
        (folder / "frames" / OWN_A / names[2]).unlink()
    elif damage == "climbs out":
        photos[1] = "../../../../elsewhere/frames/" + names[1]
    elif damage == "absolute":
        photos[3] = str(folder / "frames" / OWN_A / names[3])
    psx = write_project(folder, [{"label": OWN_A, "photos": photos}])
    disk_code, disk = run_check(capsys, psx)
    listing = write_listing(tmp_path / "listing.txt", listing_of(folder))
    list_code, listed = run_check(capsys, psx, listing)
    assert listed["mode"] == "listing" and disk["mode"] == "disk"
    assert (disk_code, without_mode(disk)) == (list_code, without_mode(listed))
    assert disk_code == (poc.EXIT_OPENS if damage in ("none", "absolute") else poc.EXIT_NOT_FOUND)


def test_absolute_missing_path_reported(tmp_path, capsys):
    folder = tmp_path / "MRS_T1_3D"
    names = frame_names(OWN_A)
    make_frames(folder, OWN_A, names)
    photos = stored_paths(OWN_A, names)
    gone_inside = str(folder / "frames" / OWN_A / "not_extracted.tiff")
    gone_elsewhere = "/nonexistent/place/frames/x.tiff"
    psx = write_project(folder, [{"label": OWN_A, "photos": photos + [gone_inside, gone_elsewhere]}])
    code, report = run_check(capsys, psx)
    assert code == poc.EXIT_NOT_FOUND and report["ok"] is False
    chunk = report["chunks"][0]
    assert (chunk["found"], chunk["missing"], chunk["outside"]) == (3, 1, 1)
    problems = {p["stored"]: p["state"] for p in chunk["problems"]}
    assert problems == {gone_inside: poc.MISSING, gone_elsewhere: poc.OUTSIDE}


def test_reference_chunks_skipped(tmp_path, capsys):
    folder = tmp_path / "MRS_T1_3D"
    names = frame_names(OWN_A)
    make_frames(folder, OWN_A, names)
    reference = {"label": REFERENCE, "photos": stored_paths("MRS_T1_2022ann", frame_names("MRS_T1_2022ann")),
                 "model": False, "meta": {"vicarius_role": "reference", "vicarius_reference_of": "copy-7"}}
    psx = write_project(folder, [{"label": OWN_A, "photos": stored_paths(OWN_A, names)}, reference])
    code, report = run_check(capsys, psx)
    assert code == poc.EXIT_OPENS and report["ok"] is True
    ref = report["chunks"][1]
    assert ref["role"] == "reference" and ref["judged"] is False
    assert (ref["cameras"], ref["missing"], ref["has_model"]) == (3, 3, False)
    assert report["totals"]["judged_missing"] == 0


def test_open_check_never_saves(tmp_path, capsys):
    folder = tmp_path / "MRS_T1_3D"
    psx = two_season_project(folder)
    (folder / "frames" / OWN_B / frame_names(OWN_B)[0]).unlink()
    before = snapshot(tmp_path)
    run_check(capsys, psx)
    run_check(capsys, psx, write_listing(tmp_path / "listing.txt", listing_of(folder)))
    after = snapshot(tmp_path)
    assert {k: v for k, v in after.items() if k != "listing.txt"} == before


# -- every camera, models, roles ---------------------------------------------------------------

def test_every_camera_checked_not_a_sample(tmp_path, capsys):
    folder = tmp_path / "MRS_T1_3D"
    names = frame_names(OWN_A, 60)
    make_frames(folder, OWN_A, names)
    (folder / "frames" / OWN_A / names[47]).unlink()
    psx = write_project(folder, [{"label": OWN_A, "photos": stored_paths(OWN_A, names)}])
    code, report = run_check(capsys, psx)
    assert code == poc.EXIT_NOT_FOUND
    assert report["chunks"][0]["missing"] == 1 and report["chunks"][0]["found"] == 59
    assert report["chunks"][0]["problems"][0]["camera"] == f"{OWN_A}_00047"


def test_own_chunk_without_model_fails(tmp_path, capsys):
    folder = tmp_path / "MRS_T1_3D"
    names = frame_names(OWN_A)
    make_frames(folder, OWN_A, names)
    psx = write_project(folder, [{"label": OWN_A, "photos": stored_paths(OWN_A, names), "model": False}])
    code, report = run_check(capsys, psx)
    assert code == poc.EXIT_NOT_FOUND
    assert report["totals"]["chunks_without_model"] == 1 and "model" in report["reason"]


def test_model_named_but_file_gone_fails(tmp_path, capsys):
    folder = tmp_path / "MRS_T1_3D"
    psx = two_season_project(folder)
    (folder / (NAME + ".files") / "1" / "0" / "model" / "model.zip").unlink()
    code, report = run_check(capsys, psx)
    assert code == poc.EXIT_NOT_FOUND and report["chunks"][1]["has_model"] is False


@pytest.mark.parametrize("stored", [None, ""])
def test_camera_without_photo_fails(tmp_path, capsys, stored):
    folder = tmp_path / "MRS_T1_3D"
    names = frame_names(OWN_A)
    make_frames(folder, OWN_A, names)
    psx = write_project(folder, [{"label": OWN_A, "photos": stored_paths(OWN_A, names) + [stored]}])
    code, report = run_check(capsys, psx)
    assert code == poc.EXIT_NOT_FOUND and report["ok"] is False
    chunk = report["chunks"][0]
    assert (chunk["cameras"], chunk["no_photo"]) == (4, 1)
    assert chunk["problems"] == [{"camera": f"{OWN_A}_00003", "stored": None, "state": poc.NO_PHOTO}]
    assert "without a photo" in report["reason"]


def test_camera_missing_from_its_frame_file_fails(tmp_path, capsys):
    folder = tmp_path / "MRS_T1_3D"
    names = frame_names(OWN_A, 4)
    make_frames(folder, OWN_A, names)
    psx = write_project(folder, [{"label": OWN_A, "photos": stored_paths(OWN_A, names), "omit_from_frame": {1, 3}}])
    code, report = run_check(capsys, psx)
    assert code == poc.EXIT_NOT_FOUND
    chunk = report["chunks"][0]
    assert (chunk["cameras"], chunk["found"], chunk["not_in_frame"]) == (4, 2, 2)
    assert [p["camera"] for p in chunk["problems"]] == [f"{OWN_A}_00001", f"{OWN_A}_00003"]
    assert {p["state"] for p in chunk["problems"]} == {poc.NOT_IN_FRAME}


def test_only_reference_chunks_decide_nothing(tmp_path, capsys):
    reference = {"label": REFERENCE, "photos": stored_paths("MRS_T1_2022ann", frame_names("MRS_T1_2022ann")),
                 "meta": {"vicarius_role": "reference"}}
    psx = write_project(tmp_path / "MRS_T1_3D", [reference])
    code, report = run_check(capsys, psx)
    assert code == poc.EXIT_NOT_FOUND and report["totals"]["judged_chunks"] == 0
    assert "no season chunk decides the answer" in report["reason"]


def _own_and_marked(folder: Path) -> Path:
    """A good own chunk beside a chunk labelled as an own season but marked as a reference, photos missing."""
    names = frame_names(OWN_A)
    make_frames(folder, OWN_A, names)
    marked = {"label": OWN_B, "photos": stored_paths(OWN_B, frame_names(OWN_B)), "meta": {"vicarius_role": "reference"}}
    return write_project(folder, [{"label": OWN_A, "photos": stored_paths(OWN_A, names)}, marked])


def test_a_reference_role_without_the_reference_label_is_not_proven(tmp_path, capsys):
    psx = _own_and_marked(tmp_path / "MRS_T1_3D")
    for listing in (None, write_listing(tmp_path / "listing.txt", listing_of(psx.parent))):
        code, report = run_check(capsys, psx, listing)
        assert code == poc.EXIT_NOT_FOUND and report["ok"] is False
        assert f"Not proven: {OWN_B}" in report["reason"]


def test_a_reference_label_without_the_reference_role_is_not_proven(tmp_path, capsys):
    folder = tmp_path / "MRS_T1_3D"
    names = frame_names(OWN_A)
    make_frames(folder, OWN_A, names)
    unmarked = {"label": REFERENCE, "photos": stored_paths("MRS_T1_2022ann", frame_names("MRS_T1_2022ann"))}
    psx = write_project(folder, [{"label": OWN_A, "photos": stored_paths(OWN_A, names)}, unmarked])
    code, report = run_check(capsys, psx)
    assert code == poc.EXIT_NOT_FOUND and f"Not proven: {REFERENCE}" in report["reason"]


def test_a_season_the_caller_names_is_judged_whatever_its_role(tmp_path, capsys):
    psx = _own_and_marked(tmp_path / "MRS_T1_3D")
    code, report = run_check(capsys, psx, own=(OWN_A, OWN_B))
    assert code == poc.EXIT_NOT_FOUND
    assert report["chunks"][1]["judged"] is True and report["chunks"][1]["role"] == "reference"
    assert report["own"] == [OWN_A, OWN_B]
    assert f"{OWN_B}, named as an own season, is marked as a reference" in report["reason"]


@pytest.mark.parametrize("own, expected", [((OWN_A,), "MRS_T1_2024_pbl is an own season the caller did not name"),
                                           ((OWN_A, OWN_B, "MRS_T1_2025ann"), "MRS_T1_2025ann is not in the project")])
def test_roles_that_differ_from_the_expected_seasons_fail(tmp_path, capsys, own, expected):
    psx = two_season_project(tmp_path / "MRS_T1_3D")
    code, report = run_check(capsys, psx, own=own)
    assert code == poc.EXIT_NOT_FOUND and expected in report["reason"]


def test_expected_seasons_that_match_pass(tmp_path, capsys):
    psx = two_season_project(tmp_path / "MRS_T1_3D")
    assert run_check(capsys, psx, own=(OWN_B, OWN_A))[0] == poc.EXIT_OPENS
    report = poc.check_project(psx, own=[OWN_A, OWN_B])
    assert report["ok"] is True


@pytest.mark.parametrize("model", ["empty", "a zip with no member", "a link"])
def test_a_model_file_that_is_no_model_fails(tmp_path, capsys, model):
    folder = tmp_path / "MRS_T1_3D"
    psx = two_season_project(folder)
    path = folder / (NAME + ".files") / "1" / "0" / "model" / "model.zip"
    if model == "empty":
        path.write_bytes(b"")
    elif model == "not a zip":
        path.write_bytes(b"x" * 4096)
    elif model == "a zip with no member":
        zipfile.ZipFile(path, "w").close()
    else:
        real = tmp_path / "elsewhere_model.zip"
        path.rename(real)
        path.symlink_to(real)
    code, report = run_check(capsys, psx)
    assert code == poc.EXIT_NOT_FOUND and report["chunks"][1]["has_model"] is False


def test_unknown_role_refused(tmp_path, capsys):
    folder = tmp_path / "MRS_T1_3D"
    names = frame_names(OWN_A)
    make_frames(folder, OWN_A, names)
    psx = write_project(folder, [{"label": OWN_A, "photos": stored_paths(OWN_A, names),
                                  "meta": {"vicarius_role": "mystery"}}])
    code, report = run_check(capsys, psx)
    assert code == poc.EXIT_REFUSED and "mystery" in report["error"]


# -- adversarial ---------------------------------------------------------------------------------

def test_chunk_with_zero_cameras_fails(tmp_path, capsys):
    psx = write_project(tmp_path / "MRS_T1_3D", [{"label": OWN_A, "photos": []}])
    code, report = run_check(capsys, psx)
    assert code == poc.EXIT_NOT_FOUND and "no camera with a photo" in report["reason"]


def test_project_with_no_chunk_fails(tmp_path, capsys):
    psx = write_project(tmp_path / "MRS_T1_3D", [])
    code, report = run_check(capsys, psx)
    assert code == poc.EXIT_NOT_FOUND and "no season chunk decides the answer" in report["reason"]


@pytest.mark.parametrize("damage", ["not a zip", "cut short"])
def test_damaged_frame_zip_refused(tmp_path, capsys, damage):
    psx = two_season_project(tmp_path / "MRS_T1_3D")
    frame_zip = tmp_path / "MRS_T1_3D" / (NAME + ".files") / "1" / "0" / "frame.zip"
    data = frame_zip.read_bytes()
    frame_zip.write_bytes(b"this is plain text, not a zip" if damage == "not a zip" else data[:len(data) // 2])
    code, report = run_check(capsys, psx)
    assert code == poc.EXIT_REFUSED and report["ok"] is False
    assert str(frame_zip) in report["error"]


def damage_zip(path: Path, damage: str) -> None:
    """Damage a zip in place: not a zip, cut short, a version byte no reader knows, or an encrypted member."""
    data = bytearray(path.read_bytes())
    with zipfile.ZipFile(path) as archive:
        central, local = archive.start_dir, archive.infolist()[0].header_offset
    if damage == "not a zip":
        data = bytearray(b"x" * 4096)
    elif damage == "cut short":
        data = data[:len(data) // 2]
    elif damage == "version byte":
        data[central + 6] = 0xFF          # "version needed to extract" in the central directory
    elif damage == "encrypted member":
        data[central + 8] |= 0x01         # general purpose flag bit 0, in the central directory
        data[local + 6] |= 0x01           # and in the member's local header
    path.write_bytes(bytes(data))


def bomb_zip(path: Path) -> None:
    """Rewrite a frame.zip so its doc.xml unpacks to 1,000,000 bytes from a few kilobytes."""
    with zipfile.ZipFile(path) as archive:
        doc = archive.read("doc.xml")
    _zip_doc(path, doc.decode("utf-8") + " " * 1_000_000, extra={"thumbs.bin": b"t" * 64})


ZIP_DAMAGES = ["not a zip", "cut short", "version byte", "encrypted member"]


@pytest.mark.parametrize("target", ["frame", "model"])
@pytest.mark.parametrize("damage", ZIP_DAMAGES)
def test_a_damaged_zip_is_refused_in_the_report(tmp_path, capsys, damage, target):
    folder = tmp_path / "MRS_T1_3D"
    psx = two_season_project(folder)
    path = folder / (NAME + ".files") / "1" / "0" / ("frame.zip" if target == "frame" else "model/model.zip")
    damage_zip(path, damage)
    code, report = run_check(capsys, psx)
    assert code == poc.EXIT_REFUSED and report["ok"] is False and str(path) in report["error"]


def test_a_zip_bomb_member_is_refused_before_it_is_read(tmp_path, capsys, monkeypatch):
    folder = tmp_path / "MRS_T1_3D"
    psx = two_season_project(folder)
    path = folder / (NAME + ".files") / "1" / "0" / "frame.zip"
    bomb_zip(path)
    assert path.stat().st_size < 20_000
    monkeypatch.setattr(poc, "MAX_DOC_BYTES", 100_000)
    code, report = run_check(capsys, psx)
    assert code == poc.EXIT_REFUSED and str(path) in report["error"] and "100000 bytes" in report["error"]


def test_a_damaged_version_byte_gives_json_and_exit_2_on_the_command_line(tmp_path):
    folder = tmp_path / "MRS_T1_3D"
    psx = two_season_project(folder)
    damage_zip(folder / (NAME + ".files") / "1" / "0" / "model" / "model.zip", "version byte")
    done = subprocess.run([INTERPRETER, "-B", str(TOOLS / "project_open_check.py"), "--psx", str(psx), "--json"],
                          capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == poc.EXIT_REFUSED and "Traceback" not in done.stderr
    assert json.loads(done.stdout)["ok"] is False


@pytest.mark.parametrize("content", [b"", b"not xml at all <", b"<document version='2.0.0'/>", b"\x00\xff" * 50])
def test_damaged_psx_refused(tmp_path, capsys, content):
    psx = two_season_project(tmp_path / "MRS_T1_3D")
    psx.write_bytes(content)
    code, report = run_check(capsys, psx)
    assert code == poc.EXIT_REFUSED and str(psx) in report["error"]


def test_missing_psx_and_wrong_suffix_refused(tmp_path, capsys):
    code, report = run_check(capsys, tmp_path / "gone.psx")
    assert code == poc.EXIT_REFUSED and "does not exist" in report["error"]
    other = tmp_path / "notes.txt"
    other.write_text("x", encoding="utf-8")
    code, report = run_check(capsys, other)
    assert code == poc.EXIT_REFUSED and ".psx" in report["error"]


def test_chunk_path_climbing_out_of_bundle_refused(tmp_path, capsys):
    folder = tmp_path / "MRS_T1_3D"
    psx = two_season_project(folder)
    _zip_doc(folder / (NAME + ".files") / "project.zip",
             '<document version="2.0.0"><chunks><chunk id="0" path="../../../outside/chunk.zip"/></chunks></document>')
    code, report = run_check(capsys, psx)
    assert code == poc.EXIT_REFUSED and "outside" in report["error"]


def test_doc_too_large_refused(tmp_path, capsys, monkeypatch):
    psx = two_season_project(tmp_path / "MRS_T1_3D")
    monkeypatch.setattr(poc, "MAX_DOC_BYTES", 100)
    code, report = run_check(capsys, psx)
    assert code == poc.EXIT_REFUSED and "bytes" in report["error"]


def test_spaces_and_non_ascii_names_resolve(tmp_path, capsys):
    folder = tmp_path / "Bahía de los Corales" / "MRS_T1_3D"
    names = ["frame one ñandú.tiff", "Ålesund & co 002.tiff", "コーラル 003.tiff"]
    make_frames(folder, OWN_A, names)
    psx = write_project(folder, [{"label": OWN_A, "photos": stored_paths(OWN_A, names)}])
    code, report = run_check(capsys, psx)
    assert code == poc.EXIT_OPENS and report["totals"]["found"] == 3
    listing = write_listing(tmp_path / "listing.txt", listing_of(folder))
    list_code, listed = run_check(capsys, psx, listing)
    assert list_code == poc.EXIT_OPENS and without_mode(listed) == without_mode(report)


def test_path_climbing_out_reported_outside(tmp_path, capsys):
    folder = tmp_path / "MRS_T1_3D"
    names = frame_names(OWN_A)
    make_frames(folder, OWN_A, names)
    # The file exists, but outside the project folder: a copy of the folder would lose it.
    make_frames(tmp_path / "old_place", OWN_A, names)
    photos = stored_paths(OWN_A, names[:2]) + [f"../../../../old_place/frames/{OWN_A}/{names[2]}"]
    psx = write_project(folder, [{"label": OWN_A, "photos": photos}])
    code, report = run_check(capsys, psx)
    assert code == poc.EXIT_NOT_FOUND
    assert report["chunks"][0]["outside"] == 1 and report["chunks"][0]["problems"][0]["state"] == poc.OUTSIDE


@pytest.mark.parametrize("content", [b"", "12\tframes/a.tiff\n12\tframes/b.tiff\n".encode("utf-8"),
                                     "12\tframes/a.tiff\x0012\tframes/b.tiff\n".encode("utf-8")])
def test_a_listing_not_ended_by_nul_is_refused_with_the_right_command(tmp_path, capsys, content):
    psx = two_season_project(tmp_path / "MRS_T1_3D")
    code, report = run_check(capsys, psx, write_listing(tmp_path / "listing.txt", content))
    assert code == poc.EXIT_REFUSED and "find <project folder> -type f -printf '%s\\t%P\\0'" in report["error"]


def test_huge_listing_of_100000_lines(tmp_path, capsys):
    folder = tmp_path / "MRS_T1_3D"
    psx = two_season_project(folder)
    lines = [listing_line(f"frames/other_season/frame_{i:06d}.tiff") for i in range(100_000 - 6)]
    lines += [line for line in records_of(listing_of(folder)) if "\tframes/" in line]
    listing = write_listing(tmp_path / "listing.txt", lines)
    assert listing.read_bytes().count(b"\0") == 100_000
    code, report = run_check(capsys, psx, listing)
    assert code == poc.EXIT_OPENS and report["totals"]["found"] == 6


@pytest.mark.parametrize("bad_line", ["12\t/volume1/made_up_share/frames/x.tiff", "12\t../sibling/frames/x.tiff",
                                      "frames/x.tiff", "twelve\tframes/x.tiff", "12 frames/x.tiff",
                                      "12\t", "-1\tframes/x.tiff", ""])
def test_a_listing_record_of_any_other_shape_refused(tmp_path, capsys, bad_line):
    psx = two_season_project(tmp_path / "MRS_T1_3D")
    listing = write_listing(tmp_path / "listing.txt", [listing_line("frames/x.tiff"), bad_line, listing_line("y")])
    code, report = run_check(capsys, psx, listing)
    assert code == poc.EXIT_REFUSED and "record 2" in report["error"]


def test_listing_missing_or_not_text_refused(tmp_path, capsys):
    psx = two_season_project(tmp_path / "MRS_T1_3D")
    code, report = run_check(capsys, psx, tmp_path / "no_listing.txt")
    assert code == poc.EXIT_REFUSED and "listing" in report["error"]
    binary = tmp_path / "binary.txt"
    binary.write_bytes(b"\xff\xfe\xfa frames")
    code, report = run_check(capsys, psx, binary)
    assert code == poc.EXIT_REFUSED and "UTF-8" in report["error"]


def _tree(tmp_path: Path, case: str) -> Path:
    """A one-chunk project folder for one row of the parity table; returns its psx."""
    folder = tmp_path / "MRS_T1_3D"
    season = folder / "frames" / OWN_A
    names = frame_names(OWN_A)
    stored_names = list(names)
    make_frames(folder, OWN_A, names)
    if case == "a photo that is a link inside the folder":
        (season / names[0]).unlink()
        (season / names[0]).symlink_to(season / names[1])
    elif case == "a photo that is a link out of the folder":
        outside = tmp_path / "outside.tiff"
        outside.write_bytes(b"pixels")
        (season / names[0]).unlink()
        (season / names[0]).symlink_to(outside)
    elif case == "a season folder that is a link":
        real = tmp_path / "real_season"
        season.rename(real)
        season.symlink_to(real)
    elif case == "a folder named like a photo":
        (season / names[2]).unlink()
        (season / names[2]).mkdir()
        (season / names[2] / "inner.tiff").write_bytes(b"pixels")
    elif case == "an empty photo":
        (season / names[1]).write_bytes(b"")
    elif case == "a folder whose name forges a listing record":
        (season / names[0]).unlink()
        forged = folder / "x\n6\tframes" / OWN_A
        forged.mkdir(parents=True)
        (forged / names[0]).write_bytes(b"pixels")
    elif case in ("a photo name holding a tab", "a photo name holding a newline"):
        odd = f"{OWN_A}_00009{chr(9) if case.endswith('tab') else chr(10)}odd.tiff"
        (season / odd).write_bytes(b"pixels")
        stored_names.append(odd)
    elif case in ("stored composed, on disk decomposed", "stored decomposed, on disk composed"):
        composed = "Bah\u00eda_00009.tiff"
        decomposed = unicodedata.normalize("NFD", composed)
        assert composed != decomposed
        on_disk, stored = (decomposed, composed) if case.startswith("stored composed") else (composed, decomposed)
        (season / on_disk).write_bytes(b"pixels")
        stored_names.append(stored)
    return write_project(folder, [{"label": OWN_A, "photos": stored_paths(OWN_A, stored_names)}])


PARITY_TABLE = {"plain files": poc.EXIT_OPENS, "a photo that is a link inside the folder": poc.EXIT_NOT_FOUND,
                "a photo that is a link out of the folder": poc.EXIT_NOT_FOUND,
                "a season folder that is a link": poc.EXIT_NOT_FOUND,
                "a folder named like a photo": poc.EXIT_NOT_FOUND, "an empty photo": poc.EXIT_NOT_FOUND,
                "a folder whose name forges a listing record": poc.EXIT_NOT_FOUND,
                "a photo name holding a tab": poc.EXIT_OPENS, "a photo name holding a newline": poc.EXIT_OPENS,
                "stored composed, on disk decomposed": poc.EXIT_OPENS,
                "stored decomposed, on disk composed": poc.EXIT_OPENS}


@pytest.mark.parametrize("case", sorted(PARITY_TABLE))
def test_disk_and_documented_listing_agree_over_a_table_of_trees(tmp_path, capsys, case):
    psx = _tree(tmp_path, case)
    disk_code, disk = run_check(capsys, psx)
    listing = write_listing(tmp_path / "listing.txt", listing_of(psx.parent))
    list_code, listed = run_check(capsys, psx, listing)
    assert (disk_code, without_mode(disk)) == (list_code, without_mode(listed))
    assert disk_code == PARITY_TABLE[case]


def test_a_listing_with_dot_slash_paths_reads_as_the_disk(tmp_path, capsys):
    folder = tmp_path / "MRS_T1_3D"
    psx = two_season_project(folder)
    lines = [size + "\t./" + rel for size, rel in (line.split("\t", 1) for line in records_of(listing_of(folder)))]
    code, _report = run_check(capsys, psx, write_listing(tmp_path / "listing.txt", lines))
    assert code == poc.EXIT_OPENS


def test_library_root_default_matches_the_module_default():
    sys.path.insert(0, str(TESTS.parent / "src"))
    import locations
    assert poc.DEFAULT_VICARIUS_ROOT == locations.DEFAULT_VICARIUS_ROOT
    assert poc.psx_seasons.__file__.endswith(os.path.join("seasons", "psx_seasons.py"))


def test_command_line_prints_json_and_exit_code(tmp_path):
    folder = tmp_path / "MRS_T1_3D"
    psx = two_season_project(folder)
    (folder / "frames" / OWN_A / frame_names(OWN_A)[1]).unlink()
    done = subprocess.run([INTERPRETER, "-B", str(TOOLS / "project_open_check.py"), "--psx", str(psx), "--json"],
                          capture_output=True, text=True, timeout=60, check=False)
    assert done.returncode == poc.EXIT_NOT_FOUND, done.stderr
    report = json.loads(done.stdout)
    assert report["totals"]["missing"] == 1
    plain = subprocess.run([INTERPRETER, "-B", str(TOOLS / "project_open_check.py"), "--psx", str(psx)],
                           capture_output=True, text=True, timeout=60, check=False)
    assert plain.returncode == poc.EXIT_NOT_FOUND and "1 missing" in plain.stdout
