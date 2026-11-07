"""
Module: tests/test_sketchfab_tally_facts.py
Purpose: tally.row_facts() surfaces the sketchfab_* registry facts from one
    timepoint's "sketchfab" step result, and every value it produces passes
    the 3D registry's own value rule (text or numbers, never a bare bool);
    the same discipline tests/test_tone_facts_registry.py already holds the
    tone_* facts to (that file's own docstring records why: a 2026-11-03
    failure from a bool reaching the registry).
Inputs: none outside this file; the registry's own value rule is checked
    only when the 3D registry library is on this machine (skipped otherwise).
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


def test_no_sketchfab_step_gives_every_fact_null():
    facts, _links, _units = tally.row_facts({"scan": {}, "steps": {}}, "ref", (None, 0), RUN)
    for key in ("sketchfab_url", "sketchfab_uid", "sketchfab_uploaded_at", "sketchfab_faces",
               "sketchfab_texture_px", "sketchfab_colour_check"):
        assert facts[key] is None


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


def test_a_failed_colour_check_reads_as_the_text_fail_never_a_bool():
    step = {"published": False, "colour_check": {"passed": False, "reasons": ["channel r: mean differs"]}}
    facts, _links, _units = tally.row_facts(result_with_sketchfab(step), "ref", (None, 0), RUN)
    assert facts["sketchfab_colour_check"] == "fail"
    assert isinstance(facts["sketchfab_colour_check"], str)


def test_a_step_that_never_reached_the_colour_check_leaves_the_verdict_null():
    step = {"published": False, "note": "the Sketchfab copy is switched off"}
    facts, _links, _units = tally.row_facts(result_with_sketchfab(step), "ref", (None, 0), RUN)
    assert facts["sketchfab_colour_check"] is None
    assert facts["sketchfab_faces"] is None


def test_sketchfab_faces_and_texture_px_carry_a_count_unit():
    step = {"faces": 1000, "texture_px": 4096, "colour_check": {"passed": True}}
    _facts, _links, units = tally.row_facts(result_with_sketchfab(step), "ref", (None, 0), RUN)
    assert units["sketchfab_faces"] == "count"
    assert units["sketchfab_texture_px"] == "count"


def test_url_uid_and_uploaded_at_carry_no_unit():
    step = {"sketchfab_url": "https://x", "sketchfab_uid": "u1", "sketchfab_uploaded_at": "2026-01-01T00:00:00-04:00"}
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
])
def test_every_sketchfab_fact_passes_the_registry_value_rule(step):
    facts, _links, _units = tally.row_facts(result_with_sketchfab(step), "ref", (None, 0), RUN)
    for key, value in facts.items():
        if key.startswith("sketchfab_"):
            registry._normalise_fact_value("MRS_T1_2023ann", "voyager2", key, value)
