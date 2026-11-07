"""The Sketchfab copy is off by default, and its parameter block is validated.

Lauren's ruling: Metashape, never Blender, and the colour correction must survive the copy
exactly; the step itself (the pipeline, the colour check, the retry) is tested in
tests/test_sketchfab_copy_pipeline.py and tests/test_sketchfab_colour_check.py. This file
mirrors tests/test_flyover_default.py for the sketchfab: parameter block.
"""
import sys
from pathlib import Path

import pytest

MODULE_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(MODULE_ROOT / "src"))

import params  # noqa: E402


def write_version(tmp_path: Path, body: str) -> Path:
    version = tmp_path / "v9.9.9.yaml"
    version.write_text(body, encoding="utf-8")
    return version


def test_module_defaults_leave_the_sketchfab_copy_off():
    values = params.load()[0]
    assert values["sketchfab"]["enabled"] is False


def test_module_defaults_default_values():
    sketchfab = params.load()[0]["sketchfab"]
    assert sketchfab["max_faces"] == 1_000_000
    assert sketchfab["texture_size_px"] == 8192
    assert sketchfab["max_upload_mb"] == 200
    assert sketchfab["is_private"] is True
    assert sketchfab["is_draft"] is False
    assert sketchfab["keyring_entry"] == "sketchfab_token"
    assert sketchfab["tags"] == ["TCRMP", "coral reef", "3D model"]


def test_module_defaults_exclude_2023_annual_and_2024_post_bleaching():
    """Lauren's ruling: these two seasons never reach Sketchfab; every other season, 2025
    annual and later included, is untouched by the default list."""
    assert params.load()[0]["sketchfab"]["skip_seasons"] == ["2023ann", "2024_pbl"]


def test_a_version_file_can_switch_the_sketchfab_copy_on(tmp_path):
    version = write_version(tmp_path, "voyager2:\n  sketchfab:\n    enabled: true\n")
    values, _version = params.load(version)
    assert values["sketchfab"]["enabled"] is True
    assert values["sketchfab"]["max_faces"] == params.load()[0]["sketchfab"]["max_faces"]  # unchanged


def test_a_version_file_can_change_the_skip_seasons_list(tmp_path):
    version = write_version(tmp_path, "voyager2:\n  sketchfab:\n    skip_seasons: [2025ann]\n")
    values, _version = params.load(version)
    assert values["sketchfab"]["skip_seasons"] == ["2025ann"]


def test_an_empty_skip_seasons_list_is_allowed(tmp_path):
    version = write_version(tmp_path, "voyager2:\n  sketchfab:\n    skip_seasons: []\n")
    values, _version = params.load(version)
    assert values["sketchfab"]["skip_seasons"] == []


@pytest.mark.parametrize("body", ["sketchfab:\n    skip_seasons: 2023ann\n",
                                  "sketchfab:\n    skip_seasons:\n      - 2023ann\n      - 23ann\n",
                                  "sketchfab:\n    skip_seasons:\n      - 2023_ann\n",
                                  "sketchfab:\n    skip_seasons:\n      - 2023\n",
                                  "sketchfab:\n    skip_seasons:\n      - 7\n"])
def test_skip_seasons_must_be_a_list_of_year_plus_season_tokens(tmp_path, body):
    version = write_version(tmp_path, "voyager2:\n  " + body)
    with pytest.raises(params.ParamsError, match="sketchfab.skip_seasons"):
        params.load(version)


@pytest.mark.parametrize("field,bad", [("max_faces", 0), ("max_faces", 500), ("max_faces", 50_000_000),
                                       ("max_faces", 3.5), ("max_faces", True)])
def test_max_faces_out_of_range_or_wrong_type_is_refused(tmp_path, field, bad):
    version = write_version(tmp_path, f"voyager2:\n  sketchfab:\n    {field}: {bad!r}\n")
    with pytest.raises(params.ParamsError, match="sketchfab.max_faces"):
        params.load(version)


@pytest.mark.parametrize("bad", [0, 32, 32768, 1.5, False])
def test_texture_size_px_out_of_range_or_wrong_type_is_refused(tmp_path, bad):
    version = write_version(tmp_path, f"voyager2:\n  sketchfab:\n    texture_size_px: {bad!r}\n")
    with pytest.raises(params.ParamsError, match="sketchfab.texture_size_px"):
        params.load(version)


@pytest.mark.parametrize("bad", [0, -5])
def test_a_non_positive_max_upload_mb_is_refused(tmp_path, bad):
    version = write_version(tmp_path, f"voyager2:\n  sketchfab:\n    max_upload_mb: {bad}\n")
    with pytest.raises(params.ParamsError, match="max_upload_mb"):
        params.load(version)


def test_a_blank_keyring_entry_is_refused(tmp_path):
    version = write_version(tmp_path, 'voyager2:\n  sketchfab:\n    keyring_entry: "   "\n')
    with pytest.raises(params.ParamsError, match="sketchfab.keyring_entry"):
        params.load(version)


def test_a_non_string_keyring_entry_is_refused(tmp_path):
    version = write_version(tmp_path, "voyager2:\n  sketchfab:\n    keyring_entry: 7\n")
    with pytest.raises(params.ParamsError, match="sketchfab.keyring_entry"):
        params.load(version)


@pytest.mark.parametrize("body", ["sketchfab:\n    tags: TCRMP\n",
                                  "sketchfab:\n    tags:\n      - TCRMP\n      - \"\"\n",
                                  "sketchfab:\n    tags:\n      - 7\n"])
def test_tags_must_be_a_list_of_non_empty_strings(tmp_path, body):
    version = write_version(tmp_path, "voyager2:\n  " + body)
    with pytest.raises(params.ParamsError, match="sketchfab.tags"):
        params.load(version)


def test_an_empty_tags_list_is_allowed(tmp_path):
    version = write_version(tmp_path, "voyager2:\n  sketchfab:\n    tags: []\n")
    values, _version = params.load(version)
    assert values["sketchfab"]["tags"] == []


@pytest.mark.parametrize("flag", ["enabled", "is_private", "is_draft"])
def test_a_non_boolean_flag_is_refused(tmp_path, flag):
    version = write_version(tmp_path, f'voyager2:\n  sketchfab:\n    {flag}: "false"\n')
    with pytest.raises(params.ParamsError, match=f"sketchfab.{flag}"):
        params.load(version)


def test_an_unknown_sketchfab_key_is_refused(tmp_path):
    version = write_version(tmp_path, "voyager2:\n  sketchfab:\n    service: picterra\n")
    with pytest.raises(params.ParamsError, match="sketchfab.service"):
        params.load(version)
