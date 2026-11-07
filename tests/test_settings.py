"""
Module: tests/test_settings.py
Purpose: The Voyager 2 settings are visible and versioned: every run writes
    voyager2_settings.yaml into the output folder (who ran with what, the
    parameter version or module-defaults, and the whole parameter set, which
    loads back as a version file), Voyager 1's analysis_params.yaml is copied
    unchanged beside it, a real run's step 2 snapshot keeps both, and the
    prepared voyagerparams version v1.0.0 for the deploy step holds exactly
    the module defaults in a voyager2 block, in the form the parameter store
    saves, readable by the Voyager 2 setup reader and by this module's loader.
Inputs: tests/fake_project.py worlds under pytest's tmp_path; the prepared
    file deploy/voyagerparams/voyager2/versions/v1.0.0.yaml; the desktop code
    at VICARIUS_UI_OS_DIR (or /mnt/rip/vicarius_drive/vicarius_ui_os), skipped
    with a printed reason when absent; the live voyagerparams checkout's
    voyager2 DEFAULT and v0.1.0, copied read only into a temporary checkout.
Outputs: none outside tmp_path.
"""
from __future__ import annotations

import argparse
import importlib
import os
import shutil
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fake_project  # noqa: E402

sys.path.insert(0, str(fake_project.SRC))
import params  # noqa: E402
import run_phase2  # noqa: E402
import tally  # noqa: E402

PREPARED = fake_project.CLONE / "deploy" / "voyagerparams" / "voyager2" / "versions" / "v1.0.0.yaml"
UI_OS = Path(os.environ.get("VICARIUS_UI_OS_DIR") or "/mnt/rip/vicarius_drive/vicarius_ui_os")
LIVE_PARAMS = fake_project.REAL_ROOT / "modules" / "voyagerparams" / "github_repo" / "voyager2"
PHASE = "voyager2"
LEGACY = "v0.1.0"
PREPARED_VERSION = "v1.0.0"
# Version 1.0.0 held the module defaults of its day; the module default card mask
# has been 3 (both cards) since 2026-11-03 (decision record 0002, Amendment), and
# 1.0.0 keeps its 0 as history.
PREPARED_GPU_MASK = 0
# 1.0.0 also predates the Sketchfab copy (sketchfab: added 2026-11-06): the key is inherited from
# the module defaults when v1.0.0 is loaded through params.load (it carries no sketchfab: line of
# its own to override), so a live comparison needs it folded in; the raw file on disk never gains
# it, the same historical-snapshot rule gpu_mask follows above.
NEW_SINCE_PREPARED = ("sketchfab",)
# The header keys the parameter store writes, in its order (voyagertools/paramsstore.py HEADER_KEYS).
STORE_HEADER_ORDER = ("params_version", "phase", "kind", "status", "branch", "base_ref", "run_id",
                      "description", "why", "saved_at", "saved_by")


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A test-run world."""
    return fake_project.make_world(tmp_path, monkeypatch)


def _settings(output: Path) -> dict:
    """The parsed voyager2_settings.yaml of an output folder."""
    return yaml.safe_load((output / tally.SETTINGS_NAME).read_text(encoding="utf-8"))


# -- the settings file in the output folder -------------------------------------------------------------------


def test_a_run_writes_its_settings_beside_voyager1s_parameters(world):
    assert fake_project.run_cli(world) == 0
    settings = _settings(world.output)
    run = settings["voyager2_run"]
    assert run["run_id"] == "TCRMP_V2TEST_27sep26_LO_MRS1_23ann-24pbl" and run["run_kind"] == "test"
    assert run["params_version"] == "9.9.9-test" and run["params_file"] == str(world.params_file)
    assert run["limits"]["scale_mm"] == 4.94 and run["compute"] == "cpu" and run["written_at"].endswith("AST")
    used, _version = params.load(world.params_file)
    assert settings["voyager2"] == used
    copied = (world.output / "analysis_params.yaml").read_bytes()
    assert copied == (world.source / "analysis_params.yaml").read_bytes(), "Voyager 1's file is copied unchanged"


def test_the_settings_file_loads_back_as_a_version_file(world):
    assert fake_project.run_cli(world) == 0
    values, version = params.load(world.output / tally.SETTINGS_NAME)
    assert values == params.load(world.params_file)[0] and version == "custom"


def test_without_a_version_file_the_settings_name_the_module_defaults(tmp_path):
    args = argparse.Namespace(params_file="", limit_scale_mm=4.94, limit_scale_pct=0.66, limit_spread_mm=8.65,
                              settings_saved_at="", settings_saved_by="", test_run=True, initials="LO")
    run = run_phase2.Run(args)
    run.run_id, run.params_version, run.gpu_mask = "R", "module-defaults", 0
    block = run.settings_run()
    assert block["params_version"] == "module-defaults" and block["params_file"] == str(params.DEFAULTS_PATH)
    path = tally.write_settings(str(tmp_path), block, params.load()[0])
    assert _settings(tmp_path)["voyager2"] == params.load()[0] and Path(path).name == tally.SETTINGS_NAME


def test_a_processing_folder_without_voyager1s_parameters_copies_none(world):
    (world.source / "analysis_params.yaml").unlink()
    assert fake_project.run_cli(world) == 0
    assert not (world.output / "analysis_params.yaml").exists()
    assert (world.output / tally.SETTINGS_NAME).is_file()


def test_a_hostile_settings_value_round_trips_as_text(tmp_path):
    block = {"run_id": 'R: "x"\n- y', "params_version": "module-defaults", "params_file": "/a b/c.yaml"}
    tally.write_settings(str(tmp_path), block, {"min_free_disk_gb": 0})
    assert _settings(tmp_path)["voyager2_run"] == block


def test_a_real_run_snapshot_keeps_both_parameter_files(tmp_path, monkeypatch):
    real = fake_project.make_world(tmp_path, monkeypatch, real=True)
    assert fake_project.run_real(real) == 0
    for rid in fake_project.IDS:
        snapshot = real.registry_root / "snapshots" / rid / "step2"
        assert (snapshot / tally.SETTINGS_NAME).is_file() and (snapshot / "analysis_params.yaml").is_file()
        assert yaml.safe_load((snapshot / tally.SETTINGS_NAME).read_text())["voyager2_run"]["run_kind"] == "driver"


# -- the prepared voyagerparams version v1.0.0 --------------------------------------------------------------------


def _header(text: str) -> list:
    """The leading "# key: value" lines of a parameter file as (key, value) pairs."""
    pairs = []
    for line in text.splitlines():
        if not line.startswith("# ") or ": " not in line:
            break
        key, value = line[2:].split(": ", 1)
        pairs.append((key, value))
    return pairs


def _defaults_as_prepared():
    """The module defaults with the card mask version 1.0.0 was prepared with."""
    defaults, _ = params.load()
    defaults = {**defaults, "compute": {**defaults["compute"], "gpu_mask": PREPARED_GPU_MASK}}
    return defaults


def test_the_prepared_version_holds_the_module_defaults_but_the_card_mask():
    defaults = _defaults_as_prepared()
    values, version = params.load(PREPARED)
    assert values == defaults and version == "1.0.0"
    assert params.load()[0]["compute"]["gpu_mask"] == 3, "the module default builds on the cards"
    raw = yaml.safe_load(PREPARED.read_text(encoding="utf-8"))
    on_disk = {k: v for k, v in defaults.items() if k not in NEW_SINCE_PREPARED}
    assert list(raw) == [PHASE] and raw[PHASE] == on_disk
    assert not (set(raw[PHASE]) & set(NEW_SINCE_PREPARED)), "a key new since 1.0.0 must stay out of the frozen file"


def test_the_prepared_version_carries_the_store_header_in_the_store_order():
    pairs = _header(PREPARED.read_text(encoding="utf-8"))
    keys = [key for key, _value in pairs]
    assert keys == sorted(keys, key=STORE_HEADER_ORDER.index)
    header = dict(pairs)
    assert header["params_version"] == "1.0.0" and header["phase"] == PHASE and header["kind"] == "version"
    assert header["base_ref"] == LEGACY and "saved_at" not in header and "saved_by" not in header
    assert 0 < len(header["description"]) <= 2000


@pytest.fixture
def setup_reader():
    """The desktop's Voyager 2 setup views, imported by path."""
    if not (UI_OS / "voyager2_views.py").is_file():
        pytest.skip(f"the desktop code is not at {UI_OS}")
    if str(UI_OS) not in sys.path:
        sys.path.insert(0, str(UI_OS))
    return importlib.import_module("voyager2_views")


@pytest.fixture
def checkout(tmp_path):
    """A temporary voyagerparams checkout as the deploy step leaves it: v0.1.0, the prepared v1.0.0, DEFAULT v1.0.0.

    The live checkout's v0.1.0 is only read; nothing is written there.
    """
    if not (LIVE_PARAMS / "versions" / f"{LEGACY}.yaml").is_file():
        pytest.skip(f"the voyagerparams checkout is not at {LIVE_PARAMS}")
    phase = tmp_path / "voyagerparams" / PHASE
    (phase / "versions").mkdir(parents=True)
    shutil.copyfile(LIVE_PARAMS / "versions" / f"{LEGACY}.yaml", phase / "versions" / f"{LEGACY}.yaml")
    shutil.copyfile(PREPARED, phase / "versions" / f"{PREPARED_VERSION}.yaml")
    (phase / "DEFAULT").write_text(PREPARED_VERSION + "\n", encoding="utf-8")
    return phase.parent


def _store(setup_reader, checkout):
    """The setup reader's own parameter store class over the temporary checkout, with a git runner that refuses."""
    def no_git(args, cwd):
        raise AssertionError(f"the proof never runs git ({args})")
    return setup_reader.vv.ps.ParamsStore(root=checkout, run_git=no_git)


def test_the_setup_reader_can_choose_the_prepared_version(setup_reader, checkout):
    store = _store(setup_reader, checkout)
    assert setup_reader._readable_by_voyager2(store, PREPARED_VERSION) is True
    assert setup_reader._readable_by_voyager2(store, LEGACY) is False
    choices, default_ref, error = setup_reader._versions(store)
    assert error is None and default_ref == setup_reader.vv.DEFAULT_REF
    chosen = setup_reader._resolve_params(store, {"mode": "version", "ref": default_ref})
    assert chosen["version"] == PREPARED_VERSION and Path(chosen["file"]).name == f"{PREPARED_VERSION}.yaml"
    values, version = params.load(chosen["file"])
    assert values == _defaults_as_prepared() and version == "1.0.0"


def test_the_store_would_save_these_values_as_the_prepared_body(setup_reader, checkout):
    """A save of the module defaults over v0.1.0 is a MAJOR step to v1.0.0 whose body is the prepared one."""
    store_module = setup_reader.vv.ps
    store = _store(setup_reader, checkout)
    legacy = store.load(PHASE, LEGACY)
    prepared = store.load(PHASE, PREPARED_VERSION)
    assert store_module.validate_values(PHASE, prepared.values) == []
    level = store_module.classify_change(store_module.flatten(legacy.values), store_module.flatten(prepared.values))
    assert store_module.next_version(LEGACY, level) == PREPARED_VERSION
    header = dict(_header(prepared.text))
    assert store_module.render_file(legacy.text, legacy.values, prepared.values, header) == prepared.text
