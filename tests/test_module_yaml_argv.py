"""
Module: tests/test_module_yaml_argv.py
Purpose: Prove the real module.yaml, read by the desktop's module registry and
    turned into argv by the desktop runner's _build_argv, gives a command line
    run_phase2.build_parser() accepts: every flag known, --run-dir, --purpose
    and --yes present, --force and --cpu-only only when true. Also checks every
    output binds a descriptor with eml true and every parameter has a tooltip.
Inputs: this clone's module.yaml; the desktop code at VICARIUS_UI_OS_DIR (or
    /mnt/rip/vicarius_drive/vicarius_ui_os), skipped with a printed reason
    when absent.
Outputs: none.
"""
from __future__ import annotations

import importlib
import os
import sys
from pathlib import Path

import pytest
import yaml

CLONE = Path(__file__).resolve().parents[1]
MODULE_FOLDER = "3D_phase2"
UI_OS = Path(os.environ.get("VICARIUS_UI_OS_DIR") or "/mnt/rip/vicarius_drive/vicarius_ui_os")
sys.path.insert(0, str(CLONE / "src"))
import run_phase2  # noqa: E402

FORM = {"ids": "MRS_T1_2023ann,MRS_T1_2024_pbl", "run_id": "TCRMP_V2_27sep26_LO_MRS1_23ann-24pbl",
        "run_dir": "/x/modules/3D_phase2/inprocess/run_1", "params_version": "v0.2.0",
        "params_file": "/x/voyager2/versions/v0.2.0.yaml", "limit_scale_mm": 4.94, "limit_scale_pct": 0.66,
        "limit_spread_mm": 8.65, "settings_saved_at": "2026-09-26T21:54:25-04:00", "settings_saved_by": "LO",
        "shelf_source": "192.0.2.10:/volume6/Archive8_12TB/driver_deposits/T/MRS_T1_3D",
        "__purpose": "Driver batch_v2_20260927-020000 turn001"}


@pytest.fixture(scope="module")
def desktop():
    """The desktop's runner and module registry, imported by path."""
    if not (UI_OS / "runner.py").is_file():
        pytest.skip(f"the desktop code is not at {UI_OS}")
    sys.path.insert(0, str(UI_OS))
    runner = importlib.import_module("runner")
    registry = importlib.import_module("module_registry")
    return runner, registry


@pytest.fixture(scope="module")
def modules_root(tmp_path_factory) -> Path:
    """The modules folder that holds this clone as 3D_phase2/github_repo.

    The live clone sits at vicarius/modules/3D_phase2/github_repo, so its
    grandparent is the modules folder. A clone checked out elsewhere (a
    build worktree) gets a scratch modules folder whose
    3D_phase2/github_repo is a link to it, so the registry reads this
    clone's module.yaml either way.
    """
    live = CLONE.parent.parent
    if (live / MODULE_FOLDER / "github_repo").resolve() == CLONE:
        return live
    scratch = tmp_path_factory.mktemp("modules")
    (scratch / MODULE_FOLDER).mkdir()
    (scratch / MODULE_FOLDER / "github_repo").symlink_to(CLONE)
    return scratch


def _argv(desktop, modules_root, monkeypatch, **extra):
    runner, registry = desktop
    detail = registry.get_module(MODULE_FOLDER, modules_root=modules_root)
    raw = yaml.safe_load((CLONE / "module.yaml").read_text())
    detail["cli"], detail["ui"] = raw.get("cli") or {}, raw.get("ui") or {}  # as the driver's resolve_module_detail does
    monkeypatch.setattr(runner, "MODULES_ROOT", modules_root)
    argv = runner._build_argv(detail, "", "", dict(FORM, **extra))
    assert argv[1].endswith("src/run_phase2.py")
    return argv[2:]


@pytest.mark.parametrize("force,cpu", [(True, True), (False, False)])
def test_the_runner_argv_parses(desktop, modules_root, monkeypatch, force, cpu):
    argv = _argv(desktop, modules_root, monkeypatch, force=force, cpu_only=cpu)
    args = run_phase2.build_parser().parse_args(argv)
    assert args.run_dir == FORM["run_dir"] and args.yes and args.purpose == FORM["__purpose"]
    assert args.force is force and args.cpu_only is cpu
    assert ("--force" in argv) is force and ("--cpu-only" in argv) is cpu
    assert args.limit_scale_mm == 4.94 and args.ids == FORM["ids"]
    assert args.shelf_source == FORM["shelf_source"]
    run_phase2.validate_args(args)  # a driver form is accepted as a driver run


@pytest.mark.parametrize("choice", ["on", "off", ""])
def test_the_runner_argv_round_trips_the_sketchfab_choice(desktop, modules_root, monkeypatch, choice):
    """The Voyager 2 setup checkbox (review T20261107) reaches run_phase2.py through this same
    flag_map path, not a special case: on or off passes --sketchfab through, and leaving the form
    key out entirely (its module.yaml default, "") omits the flag, so the setting stands."""
    extra = {"sketchfab": choice} if choice else {}
    argv = _argv(desktop, modules_root, monkeypatch, **extra)
    args = run_phase2.build_parser().parse_args(argv)
    assert args.sketchfab == choice
    assert ("--sketchfab" in argv) is bool(choice)
    run_phase2.validate_args(args)


def test_the_runner_argv_round_trips_the_sketchfab_description_template_path(
        desktop, modules_root, monkeypatch, tmp_path):
    """The Voyager 2 setup window's own per-batch edit (review T20261107) reaches run_phase2.py
    the same way: a path in the form passes --sketchfab-description-template through; leaving the
    form key out (its module.yaml default, "") omits the flag, so the setting stands."""
    template_file = tmp_path / "template.txt"
    template_file.write_text("{site}", encoding="utf-8")
    argv = _argv(desktop, modules_root, monkeypatch, sketchfab_description_template=str(template_file))
    args = run_phase2.build_parser().parse_args(argv)
    assert args.sketchfab_description_template == str(template_file)
    assert "--sketchfab-description-template" in argv
    run_phase2.validate_args(args)

    argv_without = _argv(desktop, modules_root, monkeypatch)
    args_without = run_phase2.build_parser().parse_args(argv_without)
    assert args_without.sketchfab_description_template == ""
    assert "--sketchfab-description-template" not in argv_without


def test_every_output_binds_a_descriptor_and_every_parameter_has_a_tooltip():
    data = yaml.safe_load((CLONE / "module.yaml").read_text())
    assert data["cli"]["interactive"] is True
    datasets = Path(os.environ.get("VICARIUS_ROOT") or "/mnt/rip/vicarius_drive/vicarius") / "_METADATA" / \
        "dictionary" / "datasets"
    for output in data["outputs"]:
        assert output["eml"] is True
        if datasets.is_dir():
            assert (datasets / f"{output['dataset']}.yaml").is_file(), output["dataset"]
    for parameter in data["parameters"]:
        tip = parameter.get("description", "")
        assert tip.endswith(".") and not tip.startswith("You"), parameter["name"]
    for key, flag in data["cli"]["flag_map"].items():
        name = key[:-len("_flag")]
        if name not in ("purpose", "yes"):
            assert any(p["name"] == name for p in data["parameters"]), key
        assert flag in {a for action in run_phase2.build_parser()._actions for a in action.option_strings}


def test_module_yaml_is_the_only_place_the_version_is_written():
    readme = (CLONE / "README.md").read_text(encoding="utf-8")
    assert "Version:" not in readme, "README.md states a version; module.yaml is the only place it is written"
