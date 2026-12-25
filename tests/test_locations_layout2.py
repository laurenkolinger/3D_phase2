"""
Module: tests/test_locations_layout2.py
Purpose: Voyager 2 accepts a driver copy on the new places
    (<voyager2 stage folder>/<batch folder>/<SITE>_<T#>/<SITE>_<T#>_3D, the
    stage folder named by the 3D path library) and reads a psx_file in any
    form through the library, while a copy on the old places is checked
    exactly as before; plus the hostile paths a real run must refuse.
Inputs: made-up places settings (tests/fake_places.py) under tmp_path.
Outputs: none outside tmp_path.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fake_places  # noqa: E402
import fake_project  # noqa: E402

sys.path.insert(0, str(fake_project.SRC))
import locations  # noqa: E402

TRANSECT_NAME = f"{fake_project.SITE}_{fake_project.TRANSECT}"


@pytest.fixture
def places(tmp_path, monkeypatch):
    """(the places settings, the local processing root, the old stage root) for one test."""
    monkeypatch.setenv("VICARIUS_ROOT", str(fake_project.REAL_ROOT))
    root = fake_places.write_places(tmp_path / "places", monkeypatch)
    stage = tmp_path / "old_stage"
    stage.mkdir()
    return locations.places_settings(), root, stage


def _old_copy(stage: Path) -> Path:
    folder = stage.joinpath(*fake_project.TURN_FOLDER) / f"{TRANSECT_NAME}_3D"
    folder.mkdir(parents=True)
    return folder


# -- the two shapes ----------------------------------------------------------------------------------


def test_layout2_turn_folder_accepted(places):
    settings, root, stage = places
    folder = fake_places.new_turn_copy(root)
    assert locations.validate_turn_folder(str(folder), stage, None, settings) == folder
    assert locations.turn_folder_layout(folder, stage) == locations.LAYOUT_NEW


def test_layout2_turn_folder_read_without_settings_given(places):
    """settings=None reads the places settings the library is pointed at."""
    _settings, root, stage = places
    folder = fake_places.new_turn_copy(root)
    assert locations.validate_turn_folder(str(folder), stage, None) == folder


def test_old_turn_folder_still_accepted(places, monkeypatch):
    """The old shape reads nothing of the new places: it passes with the settings unreadable."""
    _settings, _root, stage = places
    folder = _old_copy(stage)
    monkeypatch.setenv(fake_places.PLACES_ENV, str(stage / "no_such_places.json"))
    assert locations.validate_turn_folder(str(folder), stage, None) == folder
    assert locations.turn_folder_layout(folder, stage) == locations.LAYOUT_OLD


def test_old_turn_folder_refusals_unchanged(places):
    _settings, _root, stage = places
    folder = stage.joinpath(*fake_project.TURN_FOLDER) / "not_a_processing_folder"
    folder.mkdir(parents=True)
    with pytest.raises(locations.LocationError, match="is not a processing folder name"):
        locations.validate_turn_folder(str(folder), stage, None)
    missing = stage.joinpath(*fake_project.TURN_FOLDER) / "MRS_T2_3D"
    with pytest.raises(locations.LocationError, match="is not there"):
        locations.validate_turn_folder(str(missing), stage, None)


def test_bench_folder_refused_old_and_new(places, tmp_path):
    settings, root, stage = places
    bench = tmp_path / "editbench"
    old = bench / "job1" / f"{TRANSECT_NAME}_3D"
    old.mkdir(parents=True)
    with pytest.raises(locations.LocationError, match="Edit bench"):
        locations.validate_turn_folder(str(old), stage, bench, settings)
    new = root / "manual_edit" / "20261225-0900_MRS_T1_LO" / f"{TRANSECT_NAME}_3D"
    new.mkdir(parents=True)
    with pytest.raises(locations.LocationError, match="Edit bench of the new places"):
        locations.validate_turn_folder(str(new), stage, None, settings)


# -- hostile and malformed folders ----------------------------------------------------------------------


def test_turn_folder_outside_every_root_refused(places, tmp_path):
    settings, _root, stage = places
    elsewhere = tmp_path / "elsewhere" / fake_places.BATCH_FOLDER / TRANSECT_NAME / f"{TRANSECT_NAME}_3D"
    elsewhere.mkdir(parents=True)
    with pytest.raises(locations.LocationError, match="a real run works only on a driver copy at .*voyager2"):
        locations.validate_turn_folder(str(elsewhere), stage, None, settings)


def test_dotdot_path_refused(places):
    settings, root, stage = places
    folder = fake_places.new_turn_copy(root)
    sneaky = f"{folder.parent}/../{TRANSECT_NAME}/{folder.name}"
    with pytest.raises(locations.LocationError, match=r"'\.\.' part"):
        locations.validate_turn_folder(sneaky, stage, None, settings)


def test_link_as_stage_folder_refused(places, tmp_path):
    """The voyager2 stage folder itself a link to a folder elsewhere: refused, though the shape matches."""
    settings, root, stage = places
    real = tmp_path / "real_voyager2"
    folder = real / fake_places.BATCH_FOLDER / TRANSECT_NAME / f"{TRANSECT_NAME}_3D"
    folder.mkdir(parents=True)
    root.mkdir(parents=True, exist_ok=True)
    (root / "voyager2").symlink_to(real)
    linked = root / "voyager2" / fake_places.BATCH_FOLDER / TRANSECT_NAME / f"{TRANSECT_NAME}_3D"
    with pytest.raises(locations.LocationError, match="link out of its root"):
        locations.validate_turn_folder(str(linked), stage, None, settings)


def test_link_as_processing_folder_refused(places, tmp_path):
    settings, root, stage = places
    target = tmp_path / "target_3D"
    target.mkdir()
    parent = root / "voyager2" / fake_places.BATCH_FOLDER / TRANSECT_NAME
    parent.mkdir(parents=True)
    (parent / f"{TRANSECT_NAME}_3D").symlink_to(target)
    with pytest.raises(locations.LocationError, match="symbolic link"):
        locations.validate_turn_folder(str(parent / f"{TRANSECT_NAME}_3D"), stage, None, settings)


def test_transect_folder_must_match_processing_folder(places):
    settings, root, stage = places
    folder = root / "voyager2" / fake_places.BATCH_FOLDER / "MRS_T2" / f"{TRANSECT_NAME}_3D"
    folder.mkdir(parents=True)
    with pytest.raises(locations.LocationError, match="does not hold the processing folder"):
        locations.validate_turn_folder(str(folder), stage, None, settings)


@pytest.mark.parametrize("batch", ["batch_v2_20260927-010000", "not a batch",
                                   "20261225-0800_MRS_T1_2023ann_to_2024_pbl_L'O"])
def test_batch_folder_that_is_no_batch_refused(places, batch):
    settings, root, stage = places
    folder = fake_places.new_turn_copy(root, batch=batch)
    with pytest.raises(locations.LocationError, match="is not a batch folder of the new places"):
        locations.validate_turn_folder(str(folder), stage, None, settings)


def test_batch_folder_with_a_newline_refused(places):
    settings, root, stage = places
    folder = fake_places.new_turn_copy(root, batch="20261225-0800_MRS_T1_2023ann_LO\n")
    with pytest.raises(locations.LocationError, match="control character"):
        locations.validate_turn_folder(str(folder), stage, None, settings)


def test_batch_folder_of_other_transects_refused(places):
    settings, root, stage = places
    folder = fake_places.new_turn_copy(root, batch="20261225-0800_SCP_T2-T3_2023ann_to_2025_pbl_LO")
    with pytest.raises(locations.LocationError, match="does not name MRS_T1"):
        locations.validate_turn_folder(str(folder), stage, None, settings)


def test_missing_new_folder_refused(places):
    settings, root, stage = places
    folder = root / "voyager2" / fake_places.BATCH_FOLDER / TRANSECT_NAME / f"{TRANSECT_NAME}_3D"
    with pytest.raises(locations.LocationError, match="is not there"):
        locations.validate_turn_folder(str(folder), stage, None, settings)


def test_unreadable_settings_refused_for_new_shape(places, monkeypatch):
    _settings, root, stage = places
    folder = fake_places.new_turn_copy(root)
    monkeypatch.setenv(fake_places.PLACES_ENV, str(stage / "no_such_places.json"))
    with pytest.raises(locations.LocationError, match="places settings could not be read"):
        locations.validate_turn_folder(str(folder), stage, None)


# -- psx_file in every form ------------------------------------------------------------------------------


def test_working_copy_psx_file_read(places):
    settings, _root, _stage = places
    value = f"{fake_places.WORKING_SHARE_ROOT}/{TRANSECT_NAME}/{TRANSECT_NAME}_3D/{fake_project.PSX_NAME}"
    assert locations.expected_psx_name(value, TRANSECT_NAME, settings) == fake_project.PSX_NAME


def test_season_folder_psx_file_read(places):
    settings, _root, _stage = places
    sid = fake_project.IDS[0]
    value = f"{fake_places.FINISHED_TREE}/2023ann/{sid}/{sid}.psx"
    assert locations.expected_psx_name(value, TRANSECT_NAME, settings) == f"{sid}.psx"


def test_server_form_psx_file_read(places):
    settings, _root, _stage = places
    value = (f"{fake_places.SERVER_HOST}:{fake_places.WORKING_SHARE_ROOT}/{TRANSECT_NAME}/{TRANSECT_NAME}_3D/"
             f"{fake_project.PSX_NAME}")
    assert locations.expected_psx_name(value, TRANSECT_NAME, settings) == fake_project.PSX_NAME
    shelf = f"{fake_project.SHELF_SOURCE}/{fake_project.PSX_NAME}"
    assert locations.expected_psx_name(shelf, TRANSECT_NAME, settings) == fake_project.PSX_NAME


def test_old_run_psx_file_read_as_before(places):
    """Without settings the base name is taken exactly as before, whatever the text."""
    assert locations.expected_psx_name("/x/../y/A.psx", TRANSECT_NAME) == "A.psx"
    assert locations.expected_psx_name("", TRANSECT_NAME) is None


@pytest.mark.parametrize("value, why", [
    (f"{fake_places.WORKING_SHARE_ROOT}/MRS_T2/MRS_T2_3D/{fake_project.PSX_NAME}", "is of MRS_T2"),
    (f"{fake_places.WORKING_SHARE_ROOT}/{TRANSECT_NAME}/{TRANSECT_NAME}_3D/sub/{fake_project.PSX_NAME}",
     "not where the working store keeps"),
    (f"{fake_places.WORKING_SHARE_ROOT}/{TRANSECT_NAME}/../{TRANSECT_NAME}_3D/{fake_project.PSX_NAME}", "cannot be read"),
    (f"{fake_places.WORKING_SHARE_ROOT}/{TRANSECT_NAME}/{TRANSECT_NAME}_3D/notes.txt", "does not name a psx"),
    (f"{fake_places.FINISHED_TREE}/2023ann/{fake_project.IDS[0]}/other.psx", "not where the finished store keeps"),
    ("/x/A\nB.psx", "cannot be read"),
])
def test_hostile_psx_file_refused(places, value, why):
    settings, _root, _stage = places
    with pytest.raises(locations.LocationError, match=why):
        locations.expected_psx_name(value, TRANSECT_NAME, settings)


# -- review notes: pinned refusals and the old reading ------------------------------------------------


def test_prefix_of_the_stage_folder_refused(places):
    """A folder beside the Voyager 2 stage folder whose name only begins like it is not a stage folder."""
    settings, root, stage = places
    folder = root / "voyager2_evil" / fake_places.BATCH_FOLDER / TRANSECT_NAME / f"{TRANSECT_NAME}_3D"
    folder.mkdir(parents=True)
    with pytest.raises(locations.LocationError):
        locations.validate_turn_folder(str(folder), stage, None, settings)


def test_path_library_absent_refused(tmp_path, monkeypatch):
    monkeypatch.delitem(sys.modules, "layout3d", raising=False)
    monkeypatch.setattr(sys, "path", [p for p in sys.path if not p.endswith("/_METADATA/3d")])
    with pytest.raises(locations.LocationError, match="3D path library at .* could not be imported"):
        locations.layout_library(tmp_path / "no_platform")


def test_old_places_psx_name_is_the_raw_base_name(places):
    """On the old places the cell's base name is taken as it stands, outer spaces included, as before."""
    assert locations.expected_psx_name(" /a/MRS_T1.psx ", TRANSECT_NAME) == "MRS_T1.psx "
    assert locations.expected_psx_name("", TRANSECT_NAME) is None
