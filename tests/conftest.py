"""
Module: tests/conftest.py
Purpose: Suite-wide isolation for Voyager 2's local progress file (survey-4
    round 2, D4): every test's VOYAGER2_PROGRESS_STATE_DIR points at a
    throwaway per-test folder, so no test, however it builds its world, can
    write into the real ~/.local/state/vicarius/voyager2/; a session-wide
    guard fails the suite if one does anyway. Every test's VICARIUS_KEYRING
    points at a throwaway file that does not exist, so no test can read the
    keyring saved on this machine.
Inputs: none.
Outputs: none outside pytest's own tmp_path; the guard only lists the real
    progress state folder's file names, never reads or changes them.
"""
from __future__ import annotations

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(os.path.dirname(HERE), "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import progress_state  # noqa: E402

REAL_STATE_DIR = progress_state.STATE_DIR_DEFAULT
# The platform keyring reader's own variable (vicarius/_METADATA/vicarius_keyring.py, KEYRING_ENV).
KEYRING_ENV = "VICARIUS_KEYRING"


@pytest.fixture(autouse=True)
def _isolate_progress_state_dir(tmp_path, monkeypatch):
    """Point every test's progress file at a throwaway folder, so none can ever write the real one.

    Runs for every test in this suite without being named, before whatever
    fixture that test itself requests (fake_project.make_world sets its own
    copy under the same world, tests/test_progress_state.py's state_root
    fixture sets its own); whichever runs last still points at a tmp
    folder, never the real path.
    """
    monkeypatch.setenv(progress_state.STATE_DIR_ENV, str(tmp_path / "voyager2_progress_state_isolation"))


@pytest.fixture(autouse=True)
def _isolate_the_keyring(tmp_path, monkeypatch):
    """Point every test's keyring at a file that does not exist, so no test can read this machine's keyring.

    The platform reader takes the file VICARIUS_KEYRING names before the
    pointer file and the keyring under ~/.config/vicarius/, so with the
    variable set it never reaches either. A test that needs a key writes its
    own keyring under tmp_path and points the variable at it, which
    overrides this one.
    """
    monkeypatch.setenv(KEYRING_ENV, str(tmp_path / "keyring_isolation" / "keyring.yaml"))


@pytest.fixture(scope="session", autouse=True)
def _guard_the_real_progress_state_dir():
    """Fail the suite if anything appears under the real progress state folder despite the isolation above.

    Snapshots the real folder's file names before the first test runs and
    compares again after the last one finishes. The per-test fixture above
    is what prevents a leak; this is the check that proves it did, not a
    second way to cause one.
    """
    before = set(os.listdir(REAL_STATE_DIR)) if REAL_STATE_DIR.is_dir() else set()
    yield
    after = set(os.listdir(REAL_STATE_DIR)) if REAL_STATE_DIR.is_dir() else set()
    leaked = sorted(after - before)
    assert not leaked, (f"the suite wrote into the real progress state folder {REAL_STATE_DIR} "
                        f"despite the isolation fixture: {leaked}")
