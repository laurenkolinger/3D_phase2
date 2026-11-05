"""
Module: tests/test_progress_state.py
Purpose: progress_state.py, the per-turn progress file kept off the synced
    drive (survey-4 T20261103-212535; ADR-0014's rule generalised to
    Voyager 2; round 2, D3): path resolution (the default under
    ~/.local/state/vicarius, the env var override, a hostile run id or
    transect), the write throttle and its force override, surviving an
    unwritable folder and a corrupt existing file, two turns of one driver
    batch (which share one --run-id, D3's own bug) never sharing a file,
    and the same turn reopened by a fresh process picking up where it left
    off.
Inputs: tmp_path only; no real file under ~/.local/state is ever touched
    (every test sets VOYAGER2_PROGRESS_STATE_DIR first; tests/conftest.py's
    autouse fixture also does this suite-wide, D4).
Outputs: none outside tmp_path.
"""
from __future__ import annotations

import json
import os
import stat
import sys
from pathlib import Path
from unittest import mock

import pytest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import progress_state  # noqa: E402

RUN_ID = "TCRMP_V2_3nov26_LO_MRS2+FLC1_23ann-25pbl"   # one driver batch's shared run id, as logged for real


@pytest.fixture
def state_root(tmp_path, monkeypatch):
    """VOYAGER2_PROGRESS_STATE_DIR pointed at a fresh folder under tmp_path for this test only."""
    root = tmp_path / "state"
    monkeypatch.setenv(progress_state.STATE_DIR_ENV, str(root))
    return root


# -- path resolution ----------------------------------------------------------------------------


def test_state_dir_defaults_under_home_when_the_env_var_is_absent(monkeypatch):
    monkeypatch.delenv(progress_state.STATE_DIR_ENV, raising=False)
    assert progress_state.state_dir() == progress_state.STATE_DIR_DEFAULT
    assert str(progress_state.STATE_DIR_DEFAULT).startswith(str(Path.home()))
    assert "vicarius" in progress_state.STATE_DIR_DEFAULT.parts
    assert "voyager2" in progress_state.STATE_DIR_DEFAULT.parts


def test_state_dir_honours_the_override(state_root):
    assert progress_state.state_dir() == state_root


def test_path_for_names_the_run_id_and_the_transect(state_root):
    assert (progress_state.path_for("run_20261105-030000", "MRS_T1")
           == state_root / "run_20261105-030000__MRS_T1.progress.json")


@pytest.mark.parametrize("run_id", ["", "../escape", "a/b", None])
def test_path_for_refuses_a_hostile_or_empty_run_id(state_root, run_id):
    with pytest.raises((ValueError, TypeError)):
        progress_state.path_for(run_id, "MRS_T1")


@pytest.mark.parametrize("transect", ["", "../escape", "a/b", None])
def test_path_for_refuses_a_hostile_or_empty_transect(state_root, transect):
    with pytest.raises((ValueError, TypeError)):
        progress_state.path_for("run_a", transect)


# -- the write throttle and its force override ---------------------------------------------------


def test_the_first_update_writes_at_once(state_root):
    pf = progress_state.ProgressFile("run_a", "MRS_T1")
    with mock.patch("time.monotonic", return_value=0.0):
        pf.update("MRS_T1_2023ann", 1, 2, "orthomosaic", 10)
    assert pf.path.exists()
    body = json.loads(pf.path.read_text())
    assert body["transect"] == "MRS_T1"
    assert body["chunks"]["MRS_T1_2023ann"] == {"index": 1, "count": 2, "stage": "orthomosaic", "pct": 10}


def test_a_second_update_inside_the_interval_does_not_rewrite(state_root):
    pf = progress_state.ProgressFile("run_a", "MRS_T1", min_interval_s=30)
    with mock.patch("time.monotonic", side_effect=[0.0, 1.0]):
        pf.update("MRS_T1_2023ann", 1, 2, "orthomosaic", 10)
        written_at = pf.path.stat().st_mtime_ns
        pf.update("MRS_T1_2023ann", 1, 2, "orthomosaic", 20)
    assert pf.path.stat().st_mtime_ns == written_at
    # In-memory state still tracks the latest percent even when the file was not rewritten.
    assert pf.chunks["MRS_T1_2023ann"]["pct"] == 20


def test_an_update_past_the_interval_rewrites(state_root):
    pf = progress_state.ProgressFile("run_a", "MRS_T1", min_interval_s=30)
    with mock.patch("time.monotonic", side_effect=[0.0, 31.0]):
        pf.update("MRS_T1_2023ann", 1, 2, "orthomosaic", 10)
        pf.update("MRS_T1_2023ann", 1, 2, "orthomosaic", 45)
    body = json.loads(pf.path.read_text())
    assert body["chunks"]["MRS_T1_2023ann"]["pct"] == 45


def test_force_writes_at_once_even_inside_the_interval(state_root):
    pf = progress_state.ProgressFile("run_a", "MRS_T1", min_interval_s=30)
    with mock.patch("time.monotonic", side_effect=[0.0, 1.0]):
        pf.update("MRS_T1_2023ann", 1, 2, "orthomosaic", 10)
        pf.update("MRS_T1_2023ann", 1, 2, "orthomosaic", 100, force=True)
    body = json.loads(pf.path.read_text())
    assert body["chunks"]["MRS_T1_2023ann"]["pct"] == 100


def test_a_second_chunk_is_added_beside_the_first_not_replacing_it(state_root):
    pf = progress_state.ProgressFile("run_a", "MRS_T1")
    with mock.patch("time.monotonic", side_effect=[0.0, 1.0]):
        pf.update("MRS_T1_2023ann", 1, 2, "orthomosaic", 10)
        pf.update("MRS_T1_2024_pbl", 2, 2, "elevation model", 5, force=True)
    body = json.loads(pf.path.read_text())
    assert set(body["chunks"]) == {"MRS_T1_2023ann", "MRS_T1_2024_pbl"}


# -- adversarial: an unwritable folder --------------------------------------------------------


def test_an_unwritable_folder_never_raises_and_warns_once(tmp_path, monkeypatch, capsys):
    parent = tmp_path / "locked"
    parent.mkdir()
    parent.chmod(stat.S_IRUSR | stat.S_IXUSR)  # read and traverse, no write: a new child cannot be created
    monkeypatch.setenv(progress_state.STATE_DIR_ENV, str(parent / "voyager2"))
    try:
        pf = progress_state.ProgressFile("run_a", "MRS_T1")
        with mock.patch("time.monotonic", side_effect=[0.0, 1.0, 2.0]):
            pf.update("MRS_T1_2023ann", 1, 2, "orthomosaic", 10, force=True)
            pf.update("MRS_T1_2023ann", 1, 2, "orthomosaic", 20, force=True)
        err = capsys.readouterr().err
        assert err.count("could not be written") == 1   # logged once, not once per failed write
        assert not pf.path.exists()
    finally:
        parent.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IXUSR)  # tmp_path cleanup needs write back


# -- adversarial: a corrupt existing file -----------------------------------------------------


def test_a_corrupt_existing_file_is_treated_as_empty_not_raised(state_root):
    state_root.mkdir(parents=True)
    path = state_root / "run_a__MRS_T1.progress.json"
    path.write_text("{not json at all", encoding="utf-8")
    pf = progress_state.ProgressFile("run_a", "MRS_T1")
    assert pf.chunks == {}
    with mock.patch("time.monotonic", return_value=0.0):
        pf.update("MRS_T1_2023ann", 1, 2, "orthomosaic", 10)
    assert json.loads(path.read_text())["chunks"]["MRS_T1_2023ann"]["pct"] == 10


def test_a_file_shaped_wrong_is_also_treated_as_empty(state_root):
    state_root.mkdir(parents=True)
    path = state_root / "run_a__MRS_T1.progress.json"
    path.write_text(json.dumps(["not", "a", "dict"]), encoding="utf-8")
    pf = progress_state.ProgressFile("run_a", "MRS_T1")
    assert pf.chunks == {}


def test_chunks_missing_or_not_a_dict_is_treated_as_empty(state_root):
    state_root.mkdir(parents=True)
    path = state_root / "run_a__MRS_T1.progress.json"
    path.write_text(json.dumps({"run_id": "run_a", "transect": "MRS_T1", "chunks": "not a dict either"}),
                    encoding="utf-8")
    pf = progress_state.ProgressFile("run_a", "MRS_T1")
    assert pf.chunks == {}


# -- two turns of one driver batch (round 2, D3) -------------------------------------------------


def test_two_turns_of_one_batch_sharing_a_run_id_never_share_a_file(state_root):
    """The exact bug the review found: a driver batch gives every turn the same --run-id.

    Turn 1 (MRS_T2) finishes its chunks at 100 percent under RUN_ID; turn 2
    (FLC_T1), launched later under the very same RUN_ID, must start its own
    file with no trace of turn 1's chunks, and turn 1's file must still
    read exactly as turn 1 left it.
    """
    turn_one = progress_state.ProgressFile(RUN_ID, "MRS_T2")
    with mock.patch("time.monotonic", return_value=0.0):
        turn_one.update("MRS_T2_2023ann", 1, 1, "orthomosaic", 100, force=True)
    turn_two = progress_state.ProgressFile(RUN_ID, "FLC_T1")
    assert turn_two.path != turn_one.path
    assert turn_two.chunks == {}   # never inherits turn one's chunks, even though the run id is identical
    with mock.patch("time.monotonic", return_value=0.0):
        turn_two.update("FLC_T1_2024ann", 1, 1, "elevation model", 15, force=True)
    turn_one_body = json.loads(turn_one.path.read_text())
    turn_two_body = json.loads(turn_two.path.read_text())
    assert set(turn_one_body["chunks"]) == {"MRS_T2_2023ann"}
    assert set(turn_two_body["chunks"]) == {"FLC_T1_2024ann"}
    assert turn_one_body["transect"] == "MRS_T2" and turn_two_body["transect"] == "FLC_T1"
    assert turn_one_body["run_id"] == turn_two_body["run_id"] == RUN_ID


def test_two_different_run_ids_write_two_separate_files(state_root):
    first = progress_state.ProgressFile("run_a", "MRS_T1")
    second = progress_state.ProgressFile("run_b", "BIT_T3")
    with mock.patch("time.monotonic", return_value=0.0):
        first.update("MRS_T1_2023ann", 1, 1, "orthomosaic", 10)
        second.update("BIT_T3_2024ann", 1, 1, "elevation model", 90)
    assert first.path != second.path
    assert json.loads(first.path.read_text())["chunks"]["MRS_T1_2023ann"]["pct"] == 10
    assert json.loads(second.path.read_text())["chunks"]["BIT_T3_2024ann"]["pct"] == 90


def test_the_same_turn_reopened_picks_up_where_the_first_instance_left_off(state_root):
    """A resumed process (same run folder, same run id, same transect) sees the earlier chunk."""
    first = progress_state.ProgressFile("run_a", "MRS_T1")
    with mock.patch("time.monotonic", return_value=0.0):
        first.update("MRS_T1_2023ann", 1, 2, "orthomosaic", 100, force=True)
    second = progress_state.ProgressFile("run_a", "MRS_T1")
    assert second.chunks["MRS_T1_2023ann"]["pct"] == 100
    with mock.patch("time.monotonic", return_value=0.0):
        second.update("MRS_T1_2024_pbl", 2, 2, "orthomosaic", 5, force=True)
    body = json.loads(second.path.read_text())
    # The first chunk's finished progress is still there: a resumed run's file was not reset to blank.
    assert body["chunks"]["MRS_T1_2023ann"]["pct"] == 100
    assert body["chunks"]["MRS_T1_2024_pbl"]["pct"] == 5
