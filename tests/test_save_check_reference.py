"""
Module: tests/test_save_check_reference.py
Purpose: Voyager 2's save check on a project of the new places skips a
    reference chunk (an earlier season appended for alignment, whose photos
    stay on the finished store) and still checks every chunk of the run's own;
    on the old places every chunk is checked as before.
Inputs: a fake psx under tmp_path, read by the fake Metashape module.
Outputs: none outside tmp_path.
"""
from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fake_project  # noqa: E402

sys.path.insert(0, str(fake_project.SRC))
sys.path.insert(0, str(fake_project.TESTS / "fake_metashape"))
import Metashape  # noqa: E402
import step2_export  # noqa: E402

OWN, REFERENCE = "MRS_T1_2025ann", "MRS_T1_2024ann reference"
SEASONS_LIB = str(fake_project.LIB / "seasons")


def _project(tmp_path, reference_meta, own_photo_present=True):
    """A saved psx with one own chunk and one reference chunk whose photos are not on this machine."""
    frames = tmp_path / "frames"
    frames.mkdir()
    present = frames / "own.tiff"
    if own_photo_present:
        present.write_bytes(b"frame")
    chunks = [{"label": OWN, "cameras": [str(present)]},
              {"label": REFERENCE, "cameras": [str(tmp_path / "gone" / "ref.tiff")], "meta": reference_meta}]
    psx = tmp_path / "MRS_T1_voyager2.psx"
    psx.write_text(json.dumps({"chunks": chunks}), encoding="utf-8")
    return psx


def _exporter(new_places: bool):
    plan = {"output_folder": "/nonexistent", "ids": [OWN], "params": {"min_free_disk_gb": 0}}
    if new_places:
        plan["seasons_lib_dir"] = SEASONS_LIB
    return step2_export.Exporter(Metashape, plan)


def test_save_check_skips_reference_chunks(tmp_path):
    psx = _project(tmp_path, {"vicarius_role": "reference", "vicarius_reference_of": "copy-1"})
    assert _exporter(new_places=True).verify_saved_psx(str(psx)) == 0


def test_save_check_still_checks_own_chunks(tmp_path):
    psx = _project(tmp_path, {"vicarius_role": "reference"}, own_photo_present=False)
    with pytest.raises(RuntimeError, match=f"points {OWN} at a missing photo"):
        _exporter(new_places=True).verify_saved_psx(str(psx))


def test_own_season_marked_reference_refused(tmp_path):
    """A chunk of this run's own seasons never counts as a reference, whatever its mark says."""
    psx = _project(tmp_path, {"vicarius_role": "reference"})
    data = json.loads(psx.read_text(encoding="utf-8"))
    data["chunks"][0]["meta"] = {"vicarius_role": "reference"}
    psx.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(RuntimeError, match=f"marks {OWN}, a season of this run, as a reference"):
        _exporter(new_places=True).verify_saved_psx(str(psx))


def test_old_places_check_every_chunk_as_before(tmp_path):
    """Without the season library named (a run on the old places) a reference mark changes nothing."""
    psx = _project(tmp_path, {"vicarius_role": "reference"})
    with pytest.raises(RuntimeError, match="missing photo"):
        _exporter(new_places=False).verify_saved_psx(str(psx))


def test_unknown_role_refused(tmp_path):
    psx = _project(tmp_path, {"vicarius_role": "oops"})
    with pytest.raises(RuntimeError, match="VICARIUS writes only 'reference'"):
        _exporter(new_places=True).verify_saved_psx(str(psx))


def test_missing_season_library_refused(tmp_path):
    psx = _project(tmp_path, {"vicarius_role": "reference"})
    exporter = _exporter(new_places=True)
    exporter.plan["seasons_lib_dir"] = str(tmp_path / "no_library")
    sys.modules.pop("psx_seasons", None)
    saved = list(sys.path)
    sys.path[:] = [p for p in sys.path if p != SEASONS_LIB]
    try:
        with pytest.raises(RuntimeError, match="season library .* could not be imported"):
            exporter.verify_saved_psx(str(psx))
    finally:
        sys.path[:] = saved
        sys.modules.pop("psx_seasons", None)


def test_fake_metadata_and_photo_copy():
    """The fake's MetaData reads through keys() and stores text; a photo copy keeps its path."""
    chunk = Metashape.Chunk({"label": OWN, "cameras": ["a.tiff"]}, None)
    assert chunk.meta.keys() == [] and chunk.meta["vicarius_role"] is None
    chunk.meta["vicarius_role"] = "reference"
    assert chunk.meta.keys() == ["vicarius_role"] and chunk.spec["meta"] == {"vicarius_role": "reference"}
    photo = chunk.cameras[0].photo.copy()
    assert photo.path == "a.tiff" and photo is not chunk.cameras[0].photo
