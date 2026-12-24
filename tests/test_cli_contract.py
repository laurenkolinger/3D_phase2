"""
Module: tests/test_cli_contract.py
Purpose: The command line contract of a module with no web page: module.yaml
    names a main script that exists, every flag it maps is one the parser
    takes, the parser answers --help and refuses an empty command line, and
    the contract block validates as version 2 with every need declared.
Inputs: module.yaml and src/run_phase2.py of this clone.
Outputs: none.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

CLONE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CLONE / "src"))

import run_phase2  # noqa: E402

CONTRACT = yaml.safe_load((CLONE / "module.yaml").read_text(encoding="utf-8"))
V2_BLOCKS = ("runtime", "needs", "locations", "checks", "ports")
NEEDS_KEYS = {"modules", "programs", "credentials", "gpu"}
LOCATION_KEYS = {"env", "default", "kind", "purpose"}


def test_main_script_exists():
    assert CONTRACT["cli"]["main_script"] == "src/run_phase2.py"
    assert (CLONE / CONTRACT["cli"]["main_script"]).is_file()


def test_every_flag_map_value_is_a_parser_option():
    options = {option for action in run_phase2.build_parser()._actions for option in action.option_strings}
    flag_map = CONTRACT["cli"]["flag_map"]
    assert flag_map["sketchfab_flag"] == "--sketchfab"
    assert not {flag for flag in flag_map.values() if flag not in options}


def test_help_exits_zero(capsys):
    with pytest.raises(SystemExit) as stop:
        run_phase2.build_parser().parse_args(["--help"])
    assert stop.value.code == 0
    assert "--sketchfab" in capsys.readouterr().out


def test_missing_required_flags_exit_two(capsys):
    with pytest.raises(SystemExit) as stop:
        run_phase2.build_parser().parse_args([])
    assert stop.value.code == 2
    assert "--run-dir" in capsys.readouterr().err


def test_contract_version_is_2_with_every_block():
    assert CONTRACT["contract"] == 2
    assert not [block for block in V2_BLOCKS if block not in CONTRACT]
    assert set(CONTRACT["needs"]) == NEEDS_KEYS
    assert CONTRACT["needs"]["credentials"] == ["sketchfab_token"]      # a name, never a value
    assert CONTRACT["name"] not in CONTRACT["needs"]["modules"]
    assert CONTRACT["runtime"]["env"]["kind"] == "venv"
    assert CONTRACT["ports"] == []
    for name, location in CONTRACT["locations"].items():
        assert set(location) == LOCATION_KEYS, name
        assert location["default"].startswith("/") and location["env"].isupper(), name


def test_the_checks_the_contract_names_exist_and_are_executable():
    for level in ("quick", "full"):
        script, argument = CONTRACT["checks"][level].split()
        assert argument == level and (CLONE / script).is_file()
        assert (CLONE / script).stat().st_mode & 0o111


def test_the_version_a_run_records_is_the_contract_version():
    """module.yaml is the one place the version is written; a run record reads it from there."""
    import code_record

    assert CONTRACT["version"].count(".") == 2
    assert code_record.module_version(CLONE) == CONTRACT["version"]


def test_the_manifest_rows_carry_the_contract_version():
    """manifest.csv rows name the module version from a constant; it never drifts from module.yaml."""
    import artifact_manifest

    assert artifact_manifest.MODULE_VERSION == CONTRACT["version"]
