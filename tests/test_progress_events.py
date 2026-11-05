"""
Module: tests/test_progress_events.py
Purpose: step2_export.progress_callback, the throttled callback handed to
    Metashape's long build and export calls (survey-4 T20261103-212535):
    it must emit a "progress" event at most once per interval, always emit
    exactly one guaranteed 100 percent, clamp a percentage outside 0 to
    100, swallow garbage input and any exception from events.emit, and
    never let a raised exception escape into Metashape's own C++ caller.
    Ported pattern (not code) from 3D_phase_1/github_repo/src/step1.py's
    _progress_logger and its own tests/test_progress_logging.py.
Inputs: none outside this process; time.monotonic and events.emit are
    monkeypatched per test.
Outputs: none.
"""
from __future__ import annotations

import os
import sys
from unittest import mock

import pytest

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import events  # noqa: E402
import step2_export  # noqa: E402

LABEL = "orthomosaic"


@pytest.fixture
def caught(monkeypatch):
    """Every (kind, fields) events.emit is called with while this fixture is active."""
    calls = []
    monkeypatch.setattr(events, "emit", lambda kind, **fields: calls.append((kind, fields)))
    return calls


def _progress_pcts(caught):
    """Just the pct of every "progress" event among `caught`, in order."""
    return [fields["pct"] for kind, fields in caught if kind == "progress"]


def _callback(min_interval_s=30, chunk_id="MRS_T1_2023ann", index=1, count=2, stage=LABEL):
    """A fresh progress_callback() closure for one test."""
    return step2_export.progress_callback(chunk_id, index, count, stage, min_interval_s=min_interval_s)


# -- the throttle contract ----------------------------------------------------------------------


def test_two_calls_one_second_apart_emit_once(caught):
    callback = _callback()
    with mock.patch("time.monotonic", side_effect=[0.0, 1.0]):
        callback(10)
        callback(11)
    assert _progress_pcts(caught) == [10]


def test_two_calls_thirty_one_seconds_apart_emit_twice(caught):
    callback = _callback()
    with mock.patch("time.monotonic", side_effect=[0.0, 31.0]):
        callback(10)
        callback(55)
    assert _progress_pcts(caught) == [10, 55]


def test_exactly_thirty_seconds_apart_emits_twice(caught):
    callback = _callback()
    with mock.patch("time.monotonic", side_effect=[0.0, 30.0]):
        callback(5)
        callback(60)
    assert _progress_pcts(caught) == [5, 60]


def test_a_suppressed_call_does_not_reset_the_timer(caught):
    """t=0 emits, t=29 is suppressed, t=31 must still emit (31 s since the last EMITTED tick)."""
    callback = _callback()
    with mock.patch("time.monotonic", side_effect=[0.0, 29.0, 31.0]):
        callback(10)
        callback(20)
        callback(30)
    assert _progress_pcts(caught) == [10, 30]


def test_bursts_of_calls_within_one_instant_emit_once(caught):
    """Many calls at the same monotonic reading (a burst) collapse to the first."""
    callback = _callback()
    with mock.patch("time.monotonic", return_value=0.0):
        for pct in range(1, 11):
            callback(pct)
    assert _progress_pcts(caught) == [1]


def test_hundred_percent_always_emits_even_inside_the_interval(caught):
    callback = _callback()
    with mock.patch("time.monotonic", side_effect=[0.0, 1.0]):
        callback(50)
        callback(100)
    assert _progress_pcts(caught) == [50, 100]


def test_hundred_percent_emits_only_once(caught):
    callback = _callback()
    with mock.patch("time.monotonic", return_value=0.0):
        callback(100)
        callback(100)
        callback(100)
    assert _progress_pcts(caught) == [100]


def test_no_final_call_leaves_nothing_broken(caught):
    """A chunk killed mid-build never reaches 100: the callback is simply abandoned, cleanly."""
    callback = _callback()
    with mock.patch("time.monotonic", side_effect=[0.0, 5.0, 10.0]):
        callback(10)
        callback(40)  # suppressed, inside the interval
        callback(70)  # suppressed too; never a 100 call
    assert _progress_pcts(caught) == [10]


# -- percents Metashape should never send, but the callback must survive -----------------------


@pytest.mark.parametrize("pct", [150, 999])
def test_a_percent_above_100_clamps_to_100(caught, pct):
    callback = _callback()
    with mock.patch("time.monotonic", return_value=0.0):
        callback(pct)
    assert _progress_pcts(caught) == [100]


@pytest.mark.parametrize("pct", [-5, -0.5])
def test_a_percent_below_zero_clamps_to_zero(caught, pct):
    callback = _callback()
    with mock.patch("time.monotonic", return_value=0.0):
        callback(pct)
    assert _progress_pcts(caught) == [0]


def test_out_of_order_percents_never_raise_and_are_still_throttled(caught):
    callback = _callback()
    with mock.patch("time.monotonic", side_effect=[0.0, 1.0, 2.0]):
        callback(50)
        callback(10)   # lower than the last emitted percent; no ordering requirement
        callback(30)
    assert _progress_pcts(caught) == [50]


def test_repeated_identical_percents_emit_once_per_interval(caught):
    callback = _callback()
    with mock.patch("time.monotonic", side_effect=[0.0, 0.5, 31.0]):
        callback(42)
        callback(42)
        callback(42)
    assert _progress_pcts(caught) == [42, 42]


def test_percentage_is_rounded(caught):
    callback = _callback()
    with mock.patch("time.monotonic", return_value=0.0):
        callback(12.6)
    assert _progress_pcts(caught) == [13]


def test_garbage_percentage_never_escapes(caught):
    callback = _callback()
    callback(None)      # pct comparison raises TypeError internally
    callback("weird")   # swallowed the same way
    callback(object())  # not even string-like
    assert caught == []


# -- a callback (or the clock) that raises must never escape into Metashape's caller ------------


def test_an_exception_inside_events_emit_never_escapes(monkeypatch):
    monkeypatch.setattr(events, "emit", mock.Mock(side_effect=RuntimeError("emit blew up")))
    callback = _callback()
    with mock.patch("time.monotonic", return_value=0.0):
        callback(50)    # must not raise into the Metashape caller
        callback(100)   # the 100 branch emits too; must not raise either


def test_an_exception_reading_monotonic_never_escapes():
    callback = _callback()
    with mock.patch("time.monotonic", side_effect=RuntimeError("clock blew up")):
        callback(50)


# -- the event's shape, and independence between chunks ---------------------------------------


def test_the_event_carries_every_field_the_console_line_needs(caught):
    callback = _callback(chunk_id="MRS_T1_2024ann", index=3, count=4, stage=step2_export.STAGE_ORTHO_LABEL)
    with mock.patch("time.monotonic", return_value=0.0):
        callback(62)
    [(kind, fields)] = caught
    assert kind == "progress"
    assert fields == {"id": "MRS_T1_2024ann", "index": 3, "count": 4, "stage": "orthomosaic", "pct": 62}


def test_two_independent_chunks_never_share_throttle_state(caught):
    """Each progress_callback() call returns its own closure; one chunk's ticks never suppress another's."""
    first = _callback(chunk_id="MRS_T1_2023ann", index=1, count=2)
    second = _callback(chunk_id="MRS_T1_2024_pbl", index=2, count=2)
    with mock.patch("time.monotonic", return_value=0.0):
        first(10)
        second(20)  # a fresh chunk's first call always emits, regardless of the other's state
    assert _progress_pcts(caught) == [10, 20]
