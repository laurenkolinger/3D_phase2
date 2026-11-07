"""
Module: tests/test_sketchfab_tally_facts.py
Purpose: tally.row_facts() surfaces the sketchfab_* registry facts from one
    timepoint's "sketchfab" step result, only when the step actually ran
    this turn (review D1: "with the step off, every survey still gets six
    blank Sketchfab facts, and a recorded Sketchfab link is erased"). What
    an unresolved or absent attempt does to an existing fact is not one
    rule but three, each pinned here: the step not running this turn at
    all leaves every sketchfab_* fact untouched (D1); a publish whose link
    lookup is still pending clears the older url and uid explicitly, so a
    new upload date is never shown beside a stale link (review N2,
    reversing the first pass's "leave the older link alone"); an outcome
    carrying "error" (review R1, D3's catch-all) leaves faces, texture_px
    and the colour verdict untouched, since a crash has no build data of
    its own to report. Every value produced passes the 3D registry's own
    value rule (text or numbers, never a bare bool); the same discipline
    tests/test_tone_facts_registry.py already holds the tone_* facts to.
Inputs: none outside this file; the registry's own value rule, and the
    scratch-registry survival test, run only when the 3D registry library
    is on this machine (skipped otherwise).
Outputs: none.
Environment: runs under the default test Python
    (/mnt/rip/vicarius_drive/vicarius_ui_os/.venv/bin/python).
"""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

import tally  # noqa: E402

RUN = {"facts": {}}


def result_with_sketchfab(step: dict) -> dict:
    return {"scan": {}, "steps": {"sketchfab": step}}


# -- D1: the step off adds nothing, and a pending link lookup never blanks a resolved one -----------

def test_no_sketchfab_step_adds_no_sketchfab_fact_at_all():
    """The step never ran this turn (run_chunk's own outer guard keeps "sketchfab" out of
    result["steps"] entirely while sketchfab.enabled is false): no sketchfab_* key is added, not
    even as a null value, so a sketchfab-off tally can never blank an existing one."""
    facts, _links, _units = tally.row_facts({"scan": {}, "steps": {}}, "ref", (None, 0), RUN)
    for key in ("sketchfab_url", "sketchfab_uid", "sketchfab_uploaded_at", "sketchfab_faces",
               "sketchfab_texture_px", "sketchfab_colour_check"):
        assert key not in facts


def test_a_published_copy_surfaces_every_fact():
    step = {"published": True, "sketchfab_url": "https://sketchfab.com/3d-models/abc123",
           "sketchfab_uid": "abc123", "sketchfab_uploaded_at": "2026-11-06T14:35:02-04:00",
           "faces": 487213, "texture_px": 8192, "colour_check": {"passed": True, "reasons": []}}
    facts, _links, _units = tally.row_facts(result_with_sketchfab(step), "ref", (None, 0), RUN)
    assert facts["sketchfab_url"] == "https://sketchfab.com/3d-models/abc123"
    assert facts["sketchfab_uid"] == "abc123"
    assert facts["sketchfab_uploaded_at"] == "2026-11-06T14:35:02-04:00"
    assert facts["sketchfab_faces"] == 487213
    assert facts["sketchfab_texture_px"] == 8192
    assert facts["sketchfab_colour_check"] == "pass"


def test_a_published_copy_with_a_pending_link_clears_the_older_url_and_uid():
    """published true, link not yet resolved (review D4): sketchfab_uploaded_at updates to this
    attempt's new timestamp, and sketchfab_url/sketchfab_uid are written explicitly null (review
    N2, reversing the first pass's "leave them out"), never left holding an older link: an older
    link beside this new upload date would read, in the atlas, as a confirmed copy of the survey
    this attempt just made, when it is really a stale link to a different upload."""
    step = {"published": True, "sketchfab_url": None, "sketchfab_uid": None,
           "sketchfab_uploaded_at": "2026-11-06T14:35:02-04:00", "faces": 1000000, "texture_px": 8192,
           "colour_check": {"passed": True}, "note": "published, link pending: ..."}
    facts, _links, _units = tally.row_facts(result_with_sketchfab(step), "ref", (None, 0), RUN)
    assert facts["sketchfab_uploaded_at"] == "2026-11-06T14:35:02-04:00"
    assert facts["sketchfab_url"] is None
    assert facts["sketchfab_uid"] is None


def test_a_failed_colour_check_reads_as_the_text_fail_never_a_bool():
    step = {"published": False, "colour_check": {"passed": False, "reasons": ["channel r: mean differs"]}}
    facts, _links, _units = tally.row_facts(result_with_sketchfab(step), "ref", (None, 0), RUN)
    assert facts["sketchfab_colour_check"] == "fail"
    assert isinstance(facts["sketchfab_colour_check"], str)


def test_an_attempt_that_built_but_did_not_publish_still_records_faces_and_verdict():
    """The step ran (it is in result["steps"]) but did not publish this time (no token, a size
    refusal, --dry-run): faces, texture_px and the colour verdict still update (they describe
    this attempt, not an external link), but url/uid/uploaded_at are absent, never null."""
    step = {"published": False, "faces": 1000000, "texture_px": 8192, "colour_check": {"passed": True},
           "note": "built and checked; not published (--dry-run or the caller asked not to publish)"}
    facts, _links, _units = tally.row_facts(result_with_sketchfab(step), "ref", (None, 0), RUN)
    assert facts["sketchfab_faces"] == 1000000
    assert facts["sketchfab_colour_check"] == "pass"
    assert "sketchfab_url" not in facts and "sketchfab_uid" not in facts and "sketchfab_uploaded_at" not in facts


def test_a_step_that_never_reached_the_colour_check_leaves_the_verdict_null():
    step = {"published": False, "note": "the Sketchfab copy is switched off"}
    facts, _links, _units = tally.row_facts(result_with_sketchfab(step), "ref", (None, 0), RUN)
    assert facts["sketchfab_colour_check"] is None
    assert facts["sketchfab_faces"] is None


def test_an_error_outcome_omits_faces_and_colour_check_rather_than_blanking_them():
    """review R1 and N2: run_sketchfab_copy's own catch-all (review D3) returns an outcome
    carrying "error" with no build data of its own (the crash happened before a variant was
    ever built); sketchfab_faces, sketchfab_texture_px and sketchfab_colour_check must be left
    out of the facts entirely here, never written as null, so an unrelated crash on a later turn
    can never blank an earlier successful attempt's recorded faces and verdict."""
    step = {"published": False, "error": "RuntimeError: decimateModel failed",
           "note": "the Sketchfab copy of X failed: RuntimeError: decimateModel failed"}
    facts, _links, _units = tally.row_facts(result_with_sketchfab(step), "ref", (None, 0), RUN)
    assert "sketchfab_faces" not in facts
    assert "sketchfab_texture_px" not in facts
    assert "sketchfab_colour_check" not in facts


def test_sketchfab_faces_and_texture_px_carry_a_count_unit():
    step = {"faces": 1000, "texture_px": 4096, "colour_check": {"passed": True}}
    _facts, _links, units = tally.row_facts(result_with_sketchfab(step), "ref", (None, 0), RUN)
    assert units["sketchfab_faces"] == "count"
    assert units["sketchfab_texture_px"] == "count"


def test_url_uid_and_uploaded_at_carry_no_unit():
    step = {"published": True, "sketchfab_url": "https://x", "sketchfab_uid": "u1",
           "sketchfab_uploaded_at": "2026-01-01T00:00:00-04:00"}
    _facts, _links, units = tally.row_facts(result_with_sketchfab(step), "ref", (None, 0), RUN)
    assert "sketchfab_url" not in units and "sketchfab_uid" not in units and "sketchfab_uploaded_at" not in units


# -- the registry's own value rule, when the 3D registry library is on this machine -----------------

REGISTRY_DIR = os.path.join(os.environ.get("VICARIUS_ROOT", "/mnt/rip/vicarius_drive/vicarius"), "_METADATA", "3d")

if not os.path.isfile(os.path.join(REGISTRY_DIR, "registry.py")):
    pytest.skip("the 3D registry library is not on this machine", allow_module_level=True)
sys.path.insert(0, REGISTRY_DIR)
import registry  # noqa: E402


@pytest.mark.parametrize("step", [
    {"published": True, "sketchfab_url": "https://sketchfab.com/3d-models/abc123", "sketchfab_uid": "abc123",
     "sketchfab_uploaded_at": "2026-11-06T14:35:02-04:00", "faces": 487213, "texture_px": 8192,
     "colour_check": {"passed": True}},
    {"published": False, "colour_check": {"passed": False, "reasons": ["x"]}},
    {"published": False, "note": "switched off"},
    {"published": True, "sketchfab_url": None, "sketchfab_uid": None, "sketchfab_uploaded_at": "2026-01-01T00:00:00-04:00"},
])
def test_every_sketchfab_fact_passes_the_registry_value_rule(step):
    facts, _links, _units = tally.row_facts(result_with_sketchfab(step), "ref", (None, 0), RUN)
    for key, value in facts.items():
        if key.startswith("sketchfab_"):
            registry._normalise_fact_value("MRS_T1_2023ann", "voyager2", key, value)


# -- the registry-level reproduction: a sketchfab-off tally never erases an existing link -----------

sys.path.insert(0, HERE)
import fake_project  # noqa: E402
import registry_client  # noqa: E402

READABLE_ID = fake_project.IDS[0]


def test_a_sketchfab_off_tally_never_erases_an_earlier_published_link(tmp_path, monkeypatch):
    """Reproduces review D1's own scenario against a real scratch registry: the retroactive tool
    (or an earlier turn with the step on) already recorded a link; a later tally with no
    sketchfab step at all (the step switched off, or this chunk simply never reached it) must
    leave that link exactly as it was."""
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    registry_client.facts(READABLE_ID, {"sketchfab_url": "https://sketchfab.com/3d-models/already-there",
                                        "sketchfab_uid": "already-there"})

    facts, links, units = tally.row_facts({"scan": {}, "steps": {}}, "ref", (None, 0), RUN)
    registry_client.facts(READABLE_ID, facts, links=links, units=units)

    assert registry_client.fact_value(READABLE_ID, "sketchfab_url") == "https://sketchfab.com/3d-models/already-there"
    assert registry_client.fact_value(READABLE_ID, "sketchfab_uid") == "already-there"


def test_a_pending_link_tally_clears_an_earlier_resolved_link(tmp_path, monkeypatch):
    """A later run published again (sketchfab_uploaded_at updates to a new timestamp) but this
    time the link lookup is pending (review D4): the earlier resolved url and uid must be
    cleared, not kept (review N2), so the registry never pairs a new upload date with an older
    model's link."""
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    registry_client.facts(READABLE_ID, {"sketchfab_url": "https://sketchfab.com/3d-models/first",
                                        "sketchfab_uid": "first"})
    step = {"published": True, "sketchfab_url": None, "sketchfab_uid": None,
           "sketchfab_uploaded_at": "2026-11-07T09:00:00-04:00", "faces": 1000000, "texture_px": 8192,
           "colour_check": {"passed": True}}

    facts, links, units = tally.row_facts(result_with_sketchfab(step), "ref", (None, 0), RUN)
    registry_client.facts(READABLE_ID, facts, links=links, units=units)

    assert registry_client.fact_value(READABLE_ID, "sketchfab_url") is None
    assert registry_client.fact_value(READABLE_ID, "sketchfab_uid") is None
    assert registry_client.fact_value(READABLE_ID, "sketchfab_uploaded_at") == "2026-11-07T09:00:00-04:00"


def test_an_error_outcome_tally_never_erases_an_earlier_recorded_faces_and_verdict(tmp_path, monkeypatch):
    """Registry-level reproduction of the R1/N2 guarantee: an earlier successful build recorded
    its faces and a passing verdict; a later turn's unrelated crash (an outcome carrying "error",
    no build data of its own) must leave them exactly as they were."""
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    registry_client.facts(READABLE_ID, {"sketchfab_faces": 487213, "sketchfab_colour_check": "pass"})
    step = {"published": False, "error": "RuntimeError: x", "note": "the Sketchfab copy of X failed: x"}

    facts, links, units = tally.row_facts(result_with_sketchfab(step), "ref", (None, 0), RUN)
    registry_client.facts(READABLE_ID, facts, links=links, units=units)

    assert registry_client.fact_value(READABLE_ID, "sketchfab_faces") == "487213"
    assert registry_client.fact_value(READABLE_ID, "sketchfab_colour_check") == "pass"
