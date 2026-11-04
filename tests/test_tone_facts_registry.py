"""Every colour correction fact Voyager 2 writes is a value the 3D registry accepts.

The 2026-11-03 MRS T1 run failed at its tally after 2.5 hours because tone_held_back went to the
registry as a bool, which the registry refuses (it stores text or numbers). The fake worlds run with
the correction switched off, so their facts carry no tone values; this test feeds row_facts a real
correction result, held back and not, and passes every fact through the registry's own value rule.
"""
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))
REGISTRY_DIR = os.path.join(os.environ.get("VICARIUS_ROOT", "/mnt/rip/vicarius_drive/vicarius"), "_METADATA", "3d")

import tally  # noqa: E402

if not os.path.isfile(os.path.join(REGISTRY_DIR, "registry.py")):
    pytest.skip("the 3D registry library is not on this machine", allow_module_level=True)
sys.path.insert(0, REGISTRY_DIR)
import registry  # noqa: E402


def colour_result(held_back):
    """A chunk result whose colour correction ran, held back or not."""
    return {"scan": {}, "steps": {"colour_correction": {
        "curve": {"exposure_stops": 0.13, "contrast_factor": 1.4, "bounds_reached": [], "limited_by": []},
        "held_back": held_back, "before": {"low": 0.2, "median": 0.37, "high": 0.64}}}}


@pytest.mark.parametrize("held_back,expected", [(True, "true"), (False, "false")])
def test_every_fact_passes_the_registry_value_rule(held_back, expected):
    """tone_held_back is text, and the registry accepts every fact row_facts returns."""
    facts, _links, _units = tally.row_facts(colour_result(held_back), "ref", (None, 0), {"facts": {}})
    assert facts["tone_held_back"] == expected
    for key, value in facts.items():
        registry._normalise_fact_value("MRS_T1_2023ann", "voyager2", key, value)
