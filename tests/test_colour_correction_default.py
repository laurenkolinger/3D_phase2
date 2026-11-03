"""The colour correction is on for real runs: in the module defaults and in settings v1.0.0.

The fake worlds in tests/fake_project.py switch it off because their fake models carry no texture
pages; the step itself is tested in test_colour_correction_step.py and
test_colour_correction_integration.py.
"""
import sys
from pathlib import Path

import yaml

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT / "src"))

import params  # noqa: E402
V1_SETTINGS = MODULE_ROOT / "deploy" / "voyagerparams" / "voyager2" / "versions" / "v1.0.0.yaml"


def test_module_defaults_run_the_colour_correction():
    """A run on module defaults corrects the texture and orthomosaic."""
    values = params.load()[0]
    assert values["colour_correction"]["enabled"] is True


def test_settings_v1_run_the_colour_correction():
    """The settings version the deploy publishes keeps the correction on."""
    body = yaml.safe_load(V1_SETTINGS.read_text(encoding="utf-8"))
    assert body["voyager2"]["colour_correction"]["enabled"] is True
