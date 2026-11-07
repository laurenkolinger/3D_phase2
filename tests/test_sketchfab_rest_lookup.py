"""
Module: tests/test_sketchfab_rest_lookup.py
Purpose: src/sketchfab_copy.py's Sketchfab REST lookup (find_uploaded_model,
    wait_for_processing, _api_get) against a stubbed urllib opener: no
    network call, no Sketchfab account, ever reached by this suite.
Inputs: none outside this file.
Outputs: none.
Environment: runs under the default test Python
    (/mnt/rip/vicarius_drive/vicarius_ui_os/.venv/bin/python).
"""
from __future__ import annotations

import json
import os
import sys
import urllib.error

import pytest

CLONE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(CLONE, "src"))

import sketchfab_copy as sc  # noqa: E402

TOKEN = "test-token-not-real"


class FakeResponse:
    """A urllib response stand-in: a context manager whose read() returns fixed bytes."""

    def __init__(self, body: bytes):
        self._body = body

    def __enter__(self):
        return self

    def __exit__(self, *_exc_info):
        return False

    def read(self):
        return self._body


def opener_sequence(*payloads):
    """An opener returning one FakeResponse per call, from `payloads` (dict -> JSON, Exception -> raised);
    the last payload repeats once the sequence is exhausted."""
    calls = {"n": 0}

    def opener(request, timeout=None):
        index = min(calls["n"], len(payloads) - 1)
        calls["n"] += 1
        payload = payloads[index]
        if isinstance(payload, BaseException):
            raise payload
        return FakeResponse(json.dumps(payload).encode("utf-8"))
    opener.calls = calls
    return opener


# -- find_uploaded_model ---------------------------------------------------------------------------

def test_finds_the_model_by_exact_title():
    opener = opener_sequence({"results": [{"name": "other", "uid": "u1", "createdAt": "2026-01-01"},
                                          {"name": "MRS T1 2023 Annual", "uid": "u2",
                                           "createdAt": "2026-01-02"}]})
    found = sc.find_uploaded_model(TOKEN, "MRS T1 2023 Annual", opener)
    assert found["uid"] == "u2"


def test_picks_the_newest_match_when_several_share_a_name():
    opener = opener_sequence({"results": [{"name": "x", "uid": "older", "createdAt": "2026-01-01T00:00:00Z"},
                                          {"name": "x", "uid": "newer", "createdAt": "2026-06-01T00:00:00Z"}]})
    found = sc.find_uploaded_model(TOKEN, "x", opener)
    assert found["uid"] == "newer"


def test_no_matching_title_is_refused():
    opener = opener_sequence({"results": [{"name": "something else", "uid": "u1"}]})
    with pytest.raises(sc.SketchfabCopyError, match="no Sketchfab model named"):
        sc.find_uploaded_model(TOKEN, "MRS T1 2023 Annual", opener)


def test_an_empty_results_list_is_refused():
    opener = opener_sequence({"results": []})
    with pytest.raises(sc.SketchfabCopyError, match="no Sketchfab model named"):
        sc.find_uploaded_model(TOKEN, "x", opener)


# -- _api_get: the shared HTTP layer ---------------------------------------------------------------

def test_a_401_names_the_keyring_entry():
    opener = opener_sequence(urllib.error.HTTPError("https://x", 401, "Unauthorized", {}, None))
    with pytest.raises(sc.SketchfabCopyError, match="sketchfab_api_key"):
        sc._api_get(sc.SKETCHFAB_ME_MODELS_URL, TOKEN, opener)


def test_a_non_401_http_error_names_the_status_code():
    opener = opener_sequence(urllib.error.HTTPError("https://x", 500, "Server Error", {}, None))
    with pytest.raises(sc.SketchfabCopyError, match="500"):
        sc._api_get(sc.SKETCHFAB_ME_MODELS_URL, TOKEN, opener)


def test_a_network_error_is_refused_naming_the_url():
    opener = opener_sequence(urllib.error.URLError("not reachable"))
    with pytest.raises(sc.SketchfabCopyError, match="could not be reached"):
        sc._api_get(sc.SKETCHFAB_ME_MODELS_URL, TOKEN, opener)


def test_a_non_json_body_is_refused():
    def opener(request, timeout=None):
        return FakeResponse(b"not json")
    with pytest.raises(sc.SketchfabCopyError, match="not valid JSON"):
        sc._api_get(sc.SKETCHFAB_ME_MODELS_URL, TOKEN, opener)


def test_the_token_reaches_the_authorization_header():
    captured = {}

    def opener(request, timeout=None):
        captured["auth"] = request.get_header("Authorization")
        return FakeResponse(b"{}")

    sc._api_get(sc.SKETCHFAB_ME_MODELS_URL, "super-secret-token", opener)
    assert captured["auth"] == "Token super-secret-token"


# -- wait_for_processing ----------------------------------------------------------------------------

def test_a_model_with_no_status_field_is_treated_as_already_finished():
    opener = opener_sequence({"uid": "u1"})
    data = sc.wait_for_processing(TOKEN, "u1", opener, sleep=lambda s: None)
    assert data == {"uid": "u1"}


def test_succeeded_is_returned_without_further_polling():
    opener = opener_sequence({"uid": "u1", "status": {"processing": "SUCCEEDED"}})
    data = sc.wait_for_processing(TOKEN, "u1", opener, sleep=lambda s: None)
    assert data["status"]["processing"] == "SUCCEEDED"


def test_pending_then_done_polls_exactly_once_and_sleeps_between():
    opener = opener_sequence({"uid": "u1", "status": {"processing": "PROCESSING"}},
                             {"uid": "u1", "status": {"processing": "SUCCEEDED"}})
    slept = []
    data = sc.wait_for_processing(TOKEN, "u1", opener, sleep=slept.append, poll_interval_s=5, timeout_s=60)
    assert data["status"]["processing"] == "SUCCEEDED"
    assert opener.calls["n"] == 2
    assert slept == [5]


def test_failed_processing_is_refused():
    opener = opener_sequence({"uid": "u1", "status": {"processing": "FAILED"}})
    with pytest.raises(sc.SketchfabCopyError, match="failed processing"):
        sc.wait_for_processing(TOKEN, "u1", opener, sleep=lambda s: None)


def test_an_unrecognised_status_is_refused():
    opener = opener_sequence({"uid": "u1", "status": {"processing": "SOMETHING_NEW"}})
    with pytest.raises(sc.SketchfabCopyError, match="unrecognised processing status"):
        sc.wait_for_processing(TOKEN, "u1", opener, sleep=lambda s: None)


def test_a_timeout_of_zero_is_refused_on_the_first_pending_poll():
    opener = opener_sequence({"uid": "u1", "status": {"processing": "PENDING"}})
    with pytest.raises(sc.SketchfabCopyError, match="still processing"):
        sc.wait_for_processing(TOKEN, "u1", opener, sleep=lambda s: None, timeout_s=0)
