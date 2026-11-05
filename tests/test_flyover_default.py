"""The flyover video is off by default: in the module defaults, and in settings v1.0.0.

Lauren's ruling (2026-10-31, T20261104-171356) is a trial first, then into
Voyager 2 only after she approves the look; the step itself, with the
subprocess invoked and its failure modes, is tested in
tests/test_flyover_step.py.
"""
import sys
from pathlib import Path

import yaml

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT / "src"))

import params  # noqa: E402

V1_SETTINGS = MODULE_ROOT / "deploy" / "voyagerparams" / "voyager2" / "versions" / "v1.0.0.yaml"


def test_module_defaults_leave_the_flyover_video_off():
    values = params.load()[0]
    assert values["flyover"]["enabled"] is False


def test_settings_v1_leaves_the_flyover_video_off():
    body = yaml.safe_load(V1_SETTINGS.read_text(encoding="utf-8"))
    assert body["voyager2"]["flyover"]["enabled"] is False


def test_the_default_interpreter_is_the_conda_environment_with_rasterio():
    values = params.load()[0]
    assert values["flyover"]["interpreter"].endswith("vicarius-tagfab/bin/python")


def test_the_default_blender_is_the_snap_executable():
    values = params.load()[0]
    assert values["flyover"]["blender"] == "/snap/bin/blender"


def test_a_bad_blender_value_is_refused(tmp_path):
    bad = tmp_path / "v9.9.9.yaml"
    bad.write_text("voyager2:\n  flyover:\n    blender: 7\n", encoding="utf-8")
    try:
        params.load(bad)
        raise AssertionError("a non-string blender path must be refused")
    except params.ParamsError as exc:
        assert "flyover.blender" in str(exc)


def test_a_blank_blender_value_is_refused(tmp_path):
    bad = tmp_path / "v9.9.9.yaml"
    bad.write_text('voyager2:\n  flyover:\n    blender: "   "\n', encoding="utf-8")
    try:
        params.load(bad)
        raise AssertionError("a blank blender path must be refused")
    except params.ParamsError as exc:
        assert "flyover.blender" in str(exc)


def test_a_bad_interpreter_value_is_refused(tmp_path):
    bad = tmp_path / "v9.9.9.yaml"
    bad.write_text("voyager2:\n  flyover:\n    interpreter: 7\n", encoding="utf-8")
    try:
        params.load(bad)
        raise AssertionError("a non-string interpreter must be refused")
    except params.ParamsError as exc:
        assert "flyover.interpreter" in str(exc)


def test_a_blank_interpreter_value_is_refused(tmp_path):
    bad = tmp_path / "v9.9.9.yaml"
    bad.write_text('voyager2:\n  flyover:\n    interpreter: "   "\n', encoding="utf-8")
    try:
        params.load(bad)
        raise AssertionError("a blank interpreter must be refused")
    except params.ParamsError as exc:
        assert "flyover.interpreter" in str(exc)


def test_a_non_positive_timeout_is_refused(tmp_path):
    bad = tmp_path / "v9.9.9.yaml"
    bad.write_text("voyager2:\n  flyover:\n    timeout_s: 0\n", encoding="utf-8")
    try:
        params.load(bad)
        raise AssertionError("a zero timeout must be refused")
    except params.ParamsError as exc:
        assert "flyover.timeout_s" in str(exc)


def test_an_unknown_flyover_key_is_refused(tmp_path):
    bad = tmp_path / "v9.9.9.yaml"
    bad.write_text("voyager2:\n  flyover:\n    threads: 4\n", encoding="utf-8")
    try:
        params.load(bad)
        raise AssertionError("an unknown flyover key must be refused")
    except params.ParamsError as exc:
        assert "flyover.threads" in str(exc)


def test_a_version_file_can_switch_the_flyover_video_on(tmp_path):
    version = tmp_path / "v9.9.9.yaml"
    version.write_text("voyager2:\n  flyover:\n    enabled: true\n", encoding="utf-8")
    values, _version = params.load(version)
    assert values["flyover"]["enabled"] is True
    assert values["flyover"]["interpreter"] == params.load()[0]["flyover"]["interpreter"]  # unchanged
