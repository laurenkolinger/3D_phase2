"""
Module: tests/test_sketchfab_lookup.py
Purpose: src/sketchfab_lookup.py's Sketchfab REST lookup (find_uploaded_model, _api_get)
    against a stubbed urllib opener: no network call, no Sketchfab account, ever reached by
    this suite. This module runs only under an ordinary Python (tools/sketchfab_publish.py,
    src/run_phase2.py after step 2's Metashape child has exited), never inside Metashape, which
    has no ssl module for an https:// call ("unknown url type: https", found running this
    feature for real). Covers review D4: the lookup pages through the account's models, matches
    a title created at or after the publish it is confirming (so a republish can never pick an
    older model of the same title), and is bounded to a couple of minutes, never a wait for
    Sketchfab's own processing (Metashape's own publishData call already did that before it
    returned; see Note D of the review).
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

import sketchfab_lookup as sl  # noqa: E402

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


def opener_pages(*pages):
    """An opener serving `pages` (each a dict with its own "results" and "next") by URL: page 0 at
    SKETCHFAB_ME_MODELS_URL, page N at f"{SKETCHFAB_ME_MODELS_URL}?page={N}" (a real, parseable
    URL urllib.request.Request accepts; "next" values below point there directly)."""
    by_url = {sl.SKETCHFAB_ME_MODELS_URL: pages[0]}
    for index, page in enumerate(pages[1:], start=1):
        by_url[f"{sl.SKETCHFAB_ME_MODELS_URL}?page={index}"] = page

    def opener(request, timeout=None):
        return FakeResponse(json.dumps(by_url[request.full_url]).encode("utf-8"))
    return opener


# -- find_uploaded_model: the basic match -----------------------------------------------------------

def test_finds_the_model_by_exact_title():
    opener = opener_sequence({"results": [{"name": "other", "uid": "u1", "createdAt": "2026-01-01"},
                                          {"name": "MRS T1 2023 Annual", "uid": "u2",
                                           "createdAt": "2026-01-02"}]})
    found = sl.find_uploaded_model(TOKEN, "MRS T1 2023 Annual", opener=opener)
    assert found["uid"] == "u2"


def test_picks_the_newest_match_when_several_share_a_name():
    opener = opener_sequence({"results": [{"name": "x", "uid": "older", "createdAt": "2026-01-01T00:00:00Z"},
                                          {"name": "x", "uid": "newer", "createdAt": "2026-06-01T00:00:00Z"}]})
    found = sl.find_uploaded_model(TOKEN, "x", opener=opener)
    assert found["uid"] == "newer"


def test_no_matching_title_is_refused_quickly_with_timeout_zero():
    opener = opener_sequence({"results": [{"name": "something else", "uid": "u1"}]})
    with pytest.raises(sl.SketchfabCopyError, match="no Sketchfab model named"):
        sl.find_uploaded_model(TOKEN, "MRS T1 2023 Annual", opener=opener, sleep=lambda s: None, timeout_s=0)


def test_an_empty_results_list_is_refused_quickly_with_timeout_zero():
    opener = opener_sequence({"results": []})
    with pytest.raises(sl.SketchfabCopyError, match="no Sketchfab model named"):
        sl.find_uploaded_model(TOKEN, "x", opener=opener, sleep=lambda s: None, timeout_s=0)


# -- D4: never an older model of the same title ------------------------------------------------------

def test_a_model_created_before_created_after_is_not_matched():
    """A republish must never pick up an older model of the same title (review D4)."""
    opener = opener_sequence({"results": [{"name": "x", "uid": "old", "createdAt": "2026-01-01T00:00:00"}]})
    with pytest.raises(sl.SketchfabCopyError, match="no Sketchfab model named"):
        sl.find_uploaded_model(TOKEN, "x", created_after="2026-06-01T00:00:00", opener=opener,
                               sleep=lambda s: None, timeout_s=0)


def test_a_model_created_at_or_after_created_after_is_matched():
    opener = opener_sequence({"results": [{"name": "x", "uid": "new", "createdAt": "2026-06-01T00:00:05"}]})
    found = sl.find_uploaded_model(TOKEN, "x", created_after="2026-06-01T00:00:00", opener=opener)
    assert found["uid"] == "new"


def test_with_both_an_old_and_a_new_model_the_new_one_wins():
    opener = opener_sequence({"results": [{"name": "x", "uid": "old", "createdAt": "2026-01-01T00:00:00"},
                                          {"name": "x", "uid": "new", "createdAt": "2026-06-01T00:00:05"}]})
    found = sl.find_uploaded_model(TOKEN, "x", created_after="2026-06-01T00:00:00", opener=opener)
    assert found["uid"] == "new"


# -- R2: created_after must be UTC, the same timezone createdAt is in -------------------------------

def test_an_ast_floor_wrongly_accepts_a_model_two_hours_older_by_the_utc_clock():
    """Review R2's own reproduction: a publish floor of 2026-11-07T00:10:00-04:00 (00:10 AST,
    04:10 UTC) wrongly accepts a model Sketchfab itself says was created at 2026-11-07T01:30:00
    (UTC, 2 h 40 min before the real floor), because created_after here is compared as plain
    text: the AST string's offset suffix sorts after the UTC string's bare hour digits. Every
    caller of find_uploaded_model passes now_utc_iso() or created_after_from_uploaded_at(), never
    an AST string directly, which is what keeps this from happening; find_uploaded_model itself
    does not know about timezones at all, so handing it an AST string reproduces the bug here."""
    opener = opener_sequence({"results": [{"name": "x", "uid": "two-hours-old",
                                          "createdAt": "2026-11-07T01:30:00"}]})
    found = sl.find_uploaded_model(TOKEN, "x", created_after="2026-11-07T00:10:00-04:00", opener=opener)
    assert found["uid"] == "two-hours-old"  # the bug: an older model still passes an AST floor


def test_the_same_model_is_correctly_rejected_by_the_equivalent_utc_floor():
    """The fix: now_utc_iso()'s own format for the same instant (2026-11-07T00:10:00-04:00 is
    2026-11-07T04:10:00 UTC) correctly rejects the model from the test above, since it really
    was created 2 h 40 min earlier."""
    opener = opener_sequence({"results": [{"name": "x", "uid": "two-hours-old",
                                          "createdAt": "2026-11-07T01:30:00"}]})
    with pytest.raises(sl.SketchfabCopyError, match="no Sketchfab model named"):
        sl.find_uploaded_model(TOKEN, "x", created_after="2026-11-07T04:10:00", opener=opener,
                               sleep=lambda s: None, timeout_s=0)


def test_now_utc_iso_has_no_offset_suffix_unlike_an_ast_timestamp():
    """now_utc_iso() must read the same way Sketchfab's own createdAt does (no offset), never
    with AST's trailing -04:00 (review R2)."""
    assert sl.now_utc_iso()[-6:] not in ("-04:00", "+00:00")
    assert "T" in sl.now_utc_iso()


def test_created_after_from_uploaded_at_converts_ast_to_the_equivalent_utc_floor():
    """created_after_from_uploaded_at is how every real caller turns the AST
    sketchfab_uploaded_at fact into the UTC floor this lookup needs (review R2): the same
    2026-11-07T00:10:00-04:00 (00:10 AST) from the reproduction above converts to its own
    correct UTC instant, 04:10, not the bare hour digits a naive text swap might produce."""
    assert sl.created_after_from_uploaded_at("2026-11-07T00:10:00-04:00") == "2026-11-07T04:10:00"


def test_created_after_from_uploaded_at_refuses_a_malformed_timestamp():
    with pytest.raises(sl.SketchfabCopyError, match="not a valid"):
        sl.created_after_from_uploaded_at("not a timestamp")


# -- D4: pages through the account's models -----------------------------------------------------------

def test_the_match_is_found_on_a_later_page():
    opener = opener_pages({"results": [{"name": "other", "uid": "u0", "createdAt": "2026-01-01"}],
                          "next": f"{sl.SKETCHFAB_ME_MODELS_URL}?page=1"},
                         {"results": [{"name": "x", "uid": "u1", "createdAt": "2026-06-01T00:00:00"}],
                          "next": None})
    found = sl.find_uploaded_model(TOKEN, "x", opener=opener)
    assert found["uid"] == "u1"


def test_paging_stops_once_next_is_absent():
    calls = {"n": 0}

    def opener(request, timeout=None):
        calls["n"] += 1
        return FakeResponse(json.dumps({"results": []}).encode("utf-8"))

    with pytest.raises(sl.SketchfabCopyError, match="no Sketchfab model named"):
        sl.find_uploaded_model(TOKEN, "x", opener=opener, sleep=lambda s: None, timeout_s=0)
    assert calls["n"] == 1  # one page, no "next": the loop never re-requests the same page


def test_paging_is_bounded_even_if_next_never_runs_out():
    """A malformed or cyclic "next" must never spin this loop forever within one poll sweep."""
    calls = {"n": 0}

    def opener(request, timeout=None):
        calls["n"] += 1
        return FakeResponse(json.dumps({"results": [], "next": sl.SKETCHFAB_ME_MODELS_URL}).encode("utf-8"))

    with pytest.raises(sl.SketchfabCopyError, match="no Sketchfab model named"):
        sl.find_uploaded_model(TOKEN, "x", opener=opener, sleep=lambda s: None, timeout_s=0)
    assert calls["n"] == sl.SKETCHFAB_LOOKUP_MAX_PAGES


# -- D4: a bounded lookup, never a wait for Sketchfab's processing -------------------------------------

def test_a_lookup_that_succeeds_on_a_later_poll_sleeps_between_tries():
    opener = opener_sequence({"results": []}, {"results": [{"name": "x", "uid": "u1", "createdAt": "2026-01-01"}]})
    slept = []
    found = sl.find_uploaded_model(TOKEN, "x", opener=opener, sleep=slept.append, poll_interval_s=5, timeout_s=60)
    assert found["uid"] == "u1"
    assert slept == [5]


def test_a_lookup_still_empty_after_timeout_is_refused_naming_the_seconds():
    opener = opener_sequence({"results": []})
    with pytest.raises(sl.SketchfabCopyError, match="0 seconds"):
        sl.find_uploaded_model(TOKEN, "x", opener=opener, sleep=lambda s: None, timeout_s=0)


def test_the_default_timeout_is_a_couple_of_minutes_not_a_processing_wait():
    """Review D4 and Note D: Metashape's own upload already waited for Sketchfab's processing;
    this lookup only allows for the account's model list to catch up, a couple of minutes at
    most, never the tens of minutes a processing wait could take."""
    assert sl.SKETCHFAB_LOOKUP_TIMEOUT_S <= 300


# -- _api_get: the shared HTTP layer ---------------------------------------------------------------

def test_a_401_names_the_keyring_entry():
    opener = opener_sequence(urllib.error.HTTPError("https://x", 401, "Unauthorized", {}, None))
    with pytest.raises(sl.SketchfabCopyError, match="sketchfab_token"):
        sl._api_get(sl.SKETCHFAB_ME_MODELS_URL, TOKEN, opener)


def test_a_non_401_http_error_names_the_status_code():
    opener = opener_sequence(urllib.error.HTTPError("https://x", 500, "Server Error", {}, None))
    with pytest.raises(sl.SketchfabCopyError, match="500"):
        sl._api_get(sl.SKETCHFAB_ME_MODELS_URL, TOKEN, opener)


def test_a_network_error_is_refused_naming_the_url():
    opener = opener_sequence(urllib.error.URLError("not reachable"))
    with pytest.raises(sl.SketchfabCopyError, match="could not be reached"):
        sl._api_get(sl.SKETCHFAB_ME_MODELS_URL, TOKEN, opener)


def test_a_non_json_body_is_refused():
    def opener(request, timeout=None):
        return FakeResponse(b"not json")
    with pytest.raises(sl.SketchfabCopyError, match="not valid JSON"):
        sl._api_get(sl.SKETCHFAB_ME_MODELS_URL, TOKEN, opener)


def test_the_token_reaches_the_authorization_header():
    captured = {}

    def opener(request, timeout=None):
        captured["auth"] = request.get_header("Authorization")
        return FakeResponse(b"{}")

    sl._api_get(sl.SKETCHFAB_ME_MODELS_URL, "super-secret-token", opener)
    assert captured["auth"] == "Token super-secret-token"


# -- patch_model_metadata and patch_model_options: multipart/form-data, exact fields ------------

def _parse_multipart(body: bytes, content_type: str) -> list:
    """[(field name, value), ...] parsed back out of a multipart/form-data body, in field order,
    a list (not a dict) because tags sends one field per item under the same name."""
    boundary = content_type.split("boundary=", 1)[1]
    text = body.decode("utf-8")
    parts = text.split(f"--{boundary}")
    fields = []
    for part in parts:
        part = part.strip("\r\n")
        if not part or part == "--":
            continue
        header, _blank, value = part.partition("\r\n\r\n")
        name = header.split('name="', 1)[1].split('"', 1)[0]
        fields.append((name, value.rstrip("\r\n")))
    return fields


def test_patch_model_metadata_sends_name_description_and_each_tag_as_its_own_field():
    captured = {}

    def opener(request, timeout=None):
        captured["method"] = request.get_method()
        captured["url"] = request.full_url
        captured["auth"] = request.get_header("Authorization")
        captured["fields"] = _parse_multipart(request.data, request.get_header("Content-type"))
        return FakeResponse(b"{}")

    sl.patch_model_metadata(TOKEN, "abc123", "A title", "A description.", ["reef", "3d"], opener=opener)

    assert captured["method"] == "PATCH"
    assert captured["url"] == "https://api.sketchfab.com/v3/models/abc123"
    assert captured["auth"] == f"Token {TOKEN}"
    assert ("name", "A title") in captured["fields"]
    assert ("description", "A description.") in captured["fields"]
    assert captured["fields"].count(("tags", "reef")) == 1
    assert captured["fields"].count(("tags", "3d")) == 1


def test_patch_model_options_sends_shading_and_background_as_json_text():
    captured = {}

    def opener(request, timeout=None):
        captured["url"] = request.full_url
        captured["fields"] = dict(_parse_multipart(request.data, request.get_header("Content-type")))
        return FakeResponse(b"{}")

    sl.patch_model_options(TOKEN, "abc123", shading=sl.SHADING_SHADELESS, background={"color": "#000000"},
                          opener=opener)

    assert captured["url"] == "https://api.sketchfab.com/v3/models/abc123/options"
    assert captured["fields"]["shading"] == "shadeless"
    assert json.loads(captured["fields"]["background"]) == {"color": "#000000"}
    assert "orientation" not in captured["fields"]


def test_patch_model_options_sends_orientation_only_when_given():
    captured = {}

    def opener(request, timeout=None):
        captured["fields"] = dict(_parse_multipart(request.data, request.get_header("Content-type")))
        return FakeResponse(b"{}")

    sl.patch_model_options(TOKEN, "abc123", orientation={"axis": [0, 0, 1], "angle": 12.5}, opener=opener)

    assert "shading" not in captured["fields"]
    assert "background" not in captured["fields"]
    assert json.loads(captured["fields"]["orientation"]) == {"axis": [0, 0, 1], "angle": 12.5}


def test_patch_model_options_with_nothing_to_send_makes_no_request():
    def opener(request, timeout=None):
        raise AssertionError("no field was given; this must never reach the network")

    sl.patch_model_options(TOKEN, "abc123", opener=opener)


def test_patch_model_metadata_refuses_a_401_naming_the_keyring_entry():
    def opener(request, timeout=None):
        raise urllib.error.HTTPError("https://x", 401, "Unauthorized", {}, None)

    with pytest.raises(sl.SketchfabCopyError, match="sketchfab_token"):
        sl.patch_model_metadata(TOKEN, "abc123", "title", "description", [], opener=opener)


def test_patch_model_options_refuses_a_non_401_http_error_naming_the_status():
    def opener(request, timeout=None):
        raise urllib.error.HTTPError("https://x", 500, "Server Error", {}, None)

    with pytest.raises(sl.SketchfabCopyError, match="500"):
        sl.patch_model_options(TOKEN, "abc123", shading=sl.SHADING_SHADELESS, opener=opener)


# -- candidate_titles and find_uploaded_model_trying_titles: review T20261107 -------------------
#
# Every lookup here once searched by readable_id alone, which stopped finding a survey the
# moment publishData itself started taking a human title (sketchfab_metadata.build_title)
# instead, since 53098d8; three real surveys published after that change went stuck at
# "link pending" for exactly this reason.

def test_candidate_titles_with_a_recorded_title_tries_it_alone():
    titles = sl.candidate_titles("MRS_T1_2024ann", "Meri Shoal T1 TCRMP, 2024 Annual", {"MRS": "Meri Shoal"})
    assert titles == ["Meri Shoal T1 TCRMP, 2024 Annual"]


def test_candidate_titles_with_no_recorded_title_tries_human_then_readable_id():
    titles = sl.candidate_titles("MRS_T1_2024ann", None, {"MRS": "Meri Shoal"})
    assert titles == ["Meri Shoal T1 TCRMP, 2024 Annual", "MRS_T1_2024ann"]


def test_candidate_titles_with_no_site_name_falls_back_to_the_bare_code_then_readable_id():
    """With no site_names entry, build_title's own human title already falls back to the bare
    site code (sketchfab_metadata.build_title's own rule), so there are still only two distinct
    candidates, never three."""
    titles = sl.candidate_titles("MRS_T1_2024ann", None, {})
    assert titles == ["MRS T1 TCRMP, 2024 Annual", "MRS_T1_2024ann"]


def test_candidate_titles_never_repeats_an_identical_candidate():
    """An id that is not a readable id: build_title returns it unchanged, so the human title and
    readable_id would otherwise collide."""
    titles = sl.candidate_titles("not-a-readable-id", None, {})
    assert titles == ["not-a-readable-id"]


def test_candidate_titles_never_repeats_the_recorded_title_either():
    titles = sl.candidate_titles("MRS_T1_2024ann", "MRS_T1_2024ann", {})
    assert titles == ["MRS_T1_2024ann"]


def test_find_uploaded_model_trying_titles_returns_the_first_match_and_its_own_title():
    def opener(request, timeout=None):
        return FakeResponse(json.dumps({"results": [{"name": "Meri Shoal T1 TCRMP, 2024 Annual", "uid": "abc",
                                                      "createdAt": "2026-11-07T00:00:00"}],
                                        "next": None}).encode("utf-8"))

    found, matched = sl.find_uploaded_model_trying_titles(
        TOKEN, ["Meri Shoal T1 TCRMP, 2024 Annual", "MRS_T1_2024ann"], created_after="2026-11-06T00:00:00",
        opener=opener)

    assert found["uid"] == "abc"
    assert matched == "Meri Shoal T1 TCRMP, 2024 Annual"


def test_find_uploaded_model_trying_titles_falls_through_to_the_second_candidate():
    def opener(request, timeout=None):
        return FakeResponse(json.dumps({"results": [{"name": "MRS_T1_2024ann", "uid": "old-title-uid",
                                                      "createdAt": "2026-11-07T00:00:00"}],
                                        "next": None}).encode("utf-8"))

    found, matched = sl.find_uploaded_model_trying_titles(
        TOKEN, ["Meri Shoal T1 TCRMP, 2024 Annual", "MRS_T1_2024ann"], created_after="2026-11-06T00:00:00",
        opener=opener, timeout_s=0.01, poll_interval_s=0.01)

    assert found["uid"] == "old-title-uid"
    assert matched == "MRS_T1_2024ann"


def test_find_uploaded_model_trying_titles_raises_naming_every_title_tried():
    def opener(request, timeout=None):
        return FakeResponse(json.dumps({"results": [], "next": None}).encode("utf-8"))

    with pytest.raises(sl.SketchfabCopyError, match=r"Meri Shoal T1 TCRMP, 2024 Annual.*MRS_T1_2024ann"):
        sl.find_uploaded_model_trying_titles(TOKEN, ["Meri Shoal T1 TCRMP, 2024 Annual", "MRS_T1_2024ann"],
                                             created_after="2026-11-06T00:00:00", opener=opener,
                                             timeout_s=0.01, poll_interval_s=0.01)
