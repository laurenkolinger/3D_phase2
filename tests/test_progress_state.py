"""
Module: tests/test_progress_state.py
Purpose: progress_state.py, the per-run progress file kept off the synced
    drive (survey-4 T20261103-212535; ADR-0014's rule generalised to
    Voyager 2): path resolution (the default under ~/.local/state/vicarius,
    the env var override, a hostile run id), the write throttle and its
    force override, surviving an unwritable folder and a corrupt existing
    file, and two runs (two different ids, and the same id reopened by a
    fresh process) never clobbering each other.
Inputs: tmp_path only; no real file under ~/.local/state is ever touched
    (every test sets VOYAGER2_PROGRESS_STATE_DIR first).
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


def test_path_for_names_the_run_id(state_root):
    assert progress_state.path_for("run_20261105-030000") == state_root / "run_20261105-030000.progress.json"


@pytest.mark.parametrize("run_id", ["", "../escape", "a/b", None])
def test_path_for_refuses_a_hostile_or_empty_run_id(state_root, run_id):
    with pytest.raises((ValueError, TypeError)):
        progress_state.path_for(run_id)


# -- the write throttle and its force override ---------------------------------------------------


def test_the_first_update_writes_at_once(state_root):
    pf = progress_state.ProgressFile("run_a")
    with mock.patch("time.monotonic", return_value=0.0):
        pf.update("MRS_T1_2023ann", 1, 2, "orthomosaic", 10)
    assert pf.path.exists()
    body = json.loads(pf.path.read_text())
    assert body["chunks"]["MRS_T1_2023ann"] == {"index": 1, "count": 2, "stage": "orthomosaic", "pct": 10}


def test_a_second_update_inside_the_interval_does_not_rewrite(state_root):
    pf = progress_state.ProgressFile("run_a", min_interval_s=30)
    with mock.patch("time.monotonic", side_effect=[0.0, 1.0]):
        pf.update("MRS_T1_2023ann", 1, 2, "orthomosaic", 10)
        written_at = pf.path.stat().st_mtime_ns
        pf.update("MRS_T1_2023ann", 1, 2, "orthomosaic", 20)
    assert pf.path.stat().st_mtime_ns == written_at
    # In-memory state still tracks the latest percent even when the file was not rewritten.
    assert pf.chunks["MRS_T1_2023ann"]["pct"] == 20


def test_an_update_past_the_interval_rewrites(state_root):
    pf = progress_state.ProgressFile("run_a", min_interval_s=30)
    with mock.patch("time.monotonic", side_effect=[0.0, 31.0]):
        pf.update("MRS_T1_2023ann", 1, 2, "orthomosaic", 10)
        pf.update("MRS_T1_2023ann", 1, 2, "orthomosaic", 45)
    body = json.loads(pf.path.read_text())
    assert body["chunks"]["MRS_T1_2023ann"]["pct"] == 45


def test_force_writes_at_once_even_inside_the_interval(state_root):
    pf = progress_state.ProgressFile("run_a", min_interval_s=30)
    with mock.patch("time.monotonic", side_effect=[0.0, 1.0]):
        pf.update("MRS_T1_2023ann", 1, 2, "orthomosaic", 10)
        pf.update("MRS_T1_2023ann", 1, 2, "orthomosaic", 100, force=True)
    body = json.loads(pf.path.read_text())
    assert body["chunks"]["MRS_T1_2023ann"]["pct"] == 100


def test_a_second_chunk_is_added_beside_the_first_not_replacing_it(state_root):
    pf = progress_state.ProgressFile("run_a")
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
        pf = progress_state.ProgressFile("run_a")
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
    path = state_root / "run_a.progress.json"
    path.write_text("{not json at all", encoding="utf-8")
    pf = progress_state.ProgressFile("run_a")
    assert pf.chunks == {}
    with mock.patch("time.monotonic", return_value=0.0):
        pf.update("MRS_T1_2023ann", 1, 2, "orthomosaic", 10)
    assert json.loads(path.read_text())["chunks"]["MRS_T1_2023ann"]["pct"] == 10


def test_a_file_shaped_wrong_is_also_treated_as_empty(state_root):
    state_root.mkdir(parents=True)
    path = state_root / "run_a.progress.json"
    path.write_text(json.dumps(["not", "a", "dict"]), encoding="utf-8")
    pf = progress_state.ProgressFile("run_a")
    assert pf.chunks == {}


def test_chunks_missing_or_not_a_dict_is_treated_as_empty(state_root):
    state_root.mkdir(parents=True)
    path = state_root / "run_a.progress.json"
    path.write_text(json.dumps({"run_id": "run_a", "chunks": "not a dict either"}), encoding="utf-8")
    pf = progress_state.ProgressFile("run_a")
    assert pf.chunks == {}


# -- two runs ------------------------------------------------------------------------------------


def test_two_different_run_ids_write_two_separate_files(state_root):
    first = progress_state.ProgressFile("run_a")
    second = progress_state.ProgressFile("run_b")
    with mock.patch("time.monotonic", return_value=0.0):
        first.update("MRS_T1_2023ann", 1, 1, "orthomosaic", 10)
        second.update("BIT_T3_2024ann", 1, 1, "elevation model", 90)
    assert first.path != second.path
    assert json.loads(first.path.read_text())["chunks"]["MRS_T1_2023ann"]["pct"] == 10
    assert json.loads(second.path.read_text())["chunks"]["BIT_T3_2024ann"]["pct"] == 90


def test_the_same_run_id_reopened_picks_up_where_the_first_instance_left_off(state_root):
    """A resumed process (same run folder, same run id) reopens the file and sees the earlier chunk."""
    first = progress_state.ProgressFile("run_a")
    with mock.patch("time.monotonic", return_value=0.0):
        first.update("MRS_T1_2023ann", 1, 2, "orthomosaic", 100, force=True)
    second = progress_state.ProgressFile("run_a")
    assert second.chunks["MRS_T1_2023ann"]["pct"] == 100
    with mock.patch("time.monotonic", return_value=0.0):
        second.update("MRS_T1_2024_pbl", 2, 2, "orthomosaic", 5, force=True)
    body = json.loads(second.path.read_text())
    # The first chunk's finished progress is still there: a resumed run's file was not reset to blank.
    assert body["chunks"]["MRS_T1_2023ann"]["pct"] == 100
    assert body["chunks"]["MRS_T1_2024_pbl"]["pct"] == 5
