"""
Module: tests/test_config_and_state.py
Purpose: Unit and adversarial tests of the parameter loader, the folder
    rules (stage root, run folder, test copy, psx, output folder, GPU ladder
    memory), the space and memory checks, and the run folder's project.json.
Inputs: files made under pytest's tmp_path.
Outputs: none outside tmp_path.
"""
from __future__ import annotations

import json
import os
import sys
import threading

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

import locations  # noqa: E402
import params  # noqa: E402
import run_state  # noqa: E402
import space_check  # noqa: E402


# -- params ---------------------------------------------------------------------

def test_the_shipped_defaults_load_and_say_where_they_came_from():
    values, version = params.load()
    assert version == "module-defaults"
    assert values["orthomosaic"]["resolution_mm"] == 0 and values["compute"]["gpu_mask"] == 0
    assert values["orthomosaic"]["surface"] == "model" and values["psx"]["save"] is True
    assert values["psx"]["keep_ortho_and_dem"] is False and values["psx"]["upload_cap_gb"] > 0
    assert values["working_estimate_gb_per_timepoint"] > values["output_estimate_gb_per_timepoint"] > 0


def test_a_params_file_overlays_and_reports_its_version(tmp_path):
    path = tmp_path / "v.yaml"
    path.write_text("# params_version: 0.2.0\nvoyager2:\n  orthomosaic:\n    resolution_mm: 0.5\n")
    values, version = params.load(path)
    assert version == "0.2.0" and values["orthomosaic"]["resolution_mm"] == 0.5
    assert values["orthomosaic"]["fill_holes"] is True


@pytest.mark.parametrize("body", [
    "voyager2:\n  sketchfab_token: x\n", "voyager2:\n  orthomosaic: 3\n", "voyager2:\n  psx:\n    save: 1\n",
    "voyager2:\n  dem:\n    source: lidar\n", "voyager2:\n  min_free_disk_gb: -1\n",
    "voyager2:\n  compute:\n    gpu_mask: 70000\n", "voyager2:\n  preview:\n    max_side_px: 3\n",
    "voyager2:\n  output_estimate_gb_per_timepoint: 0\n", "voyager2:\n  working_estimate_gb_per_timepoint: 0\n",
    "voyager2:\n  psx:\n    keep_orthomosaic: false\n", "voyager2:\n  psx:\n    keep_ortho_and_dem: 1\n",
    "voyager2:\n  psx:\n    upload_cap_gb: 0\n", "voyager2:\n  psx:\n    upload_cap_gb: true\n",
    "processing:\n  tcrmp: true\n", "[1, 2]\n", "{bad: [\n"])
def test_bad_params_files_are_refused_with_the_path(tmp_path, body):
    path = tmp_path / "bad.yaml"
    path.write_text(body)
    with pytest.raises(params.ParamsError, match="bad.yaml"):
        params.load(path)


def test_a_missing_params_file_is_refused(tmp_path):
    with pytest.raises(params.ParamsError):
        params.load(tmp_path / "none.yaml")


# -- locations ------------------------------------------------------------------

def test_stage_root_from_env_nas_key_and_workbench_fallback(tmp_path, monkeypatch):
    monkeypatch.setenv("VOYAGER2_STAGE_ROOT", "/x/stage")
    assert str(locations.stage_root(tmp_path)) == "/x/stage"
    monkeypatch.delenv("VOYAGER2_STAGE_ROOT")
    nas = tmp_path.joinpath(*locations.NAS_YAML_REL)
    nas.parent.mkdir(parents=True)
    nas.write_text("defaults:\n  workbench_root: /mnt/rip/driver_staging\n")
    assert str(locations.stage_root(tmp_path)) == "/mnt/rip/driver_staging/voyager2_stage"
    nas.write_text("defaults:\n  workbench_root: /w\n  voyager2_stage_root: /v2\n")
    assert str(locations.stage_root(tmp_path)) == "/v2"
    nas.write_text("defaults:\n  voyager2_stage_root: relative/path\n")
    with pytest.raises(locations.LocationError):
        locations.stage_root(tmp_path)


def _run_root(tmp_path):
    runs = locations.run_root(tmp_path)
    runs.mkdir(parents=True)
    return runs


def test_run_dir_rules(tmp_path):
    runs = _run_root(tmp_path)
    good = runs / "run_x"
    good.mkdir()
    (good / "project.json").write_text("{}")
    assert locations.validate_run_dir(str(good), tmp_path) == good
    (runs / "run_nojson").mkdir()
    link = runs / "run_link"
    link.symlink_to(tmp_path)
    for bad in ("/tmp/run_x", str(runs / "run_nojson"), str(runs / ".." / "inprocess2" / "run_x"),
                str(link), str(tmp_path / "modules" / "3D_phase2" / "github_repo" / "inprocess" / "run_x"),
                str(runs / "notrun")):
        with pytest.raises(locations.LocationError):
            locations.validate_run_dir(bad, tmp_path)


def test_test_source_rules(tmp_path):
    stage = tmp_path / "stage"
    good = stage / "test_20260927-010000" / "MRS_T1_3D"
    good.mkdir(parents=True)
    assert locations.validate_test_source(str(good), stage) == good
    plain = stage / "MRS_T1_3D"
    plain.mkdir()
    outside = tmp_path / "elsewhere" / "test_20260927-010000" / "MRS_T1_3D"
    outside.mkdir(parents=True)
    linked = stage / "test_20260927-020000"
    linked.symlink_to(outside.parent)
    wrong_name = stage / "test_20260927-010000" / "MRS_T1_3D_voy1_archive"
    wrong_name.mkdir()
    for bad in (plain, outside, linked / "MRS_T1_3D", wrong_name, stage / "test_2026" / "MRS_T1_3D",
                stage / "test_20260927-030000" / "MRS_T1_3D"):
        with pytest.raises(locations.LocationError):
            locations.validate_test_source(str(bad), stage)


def test_psx_rules_and_output_folder(tmp_path):
    folder = tmp_path / "MRS_T1_3D"
    folder.mkdir()
    with pytest.raises(locations.LocationError):
        locations.the_psx(folder)
    (folder / "a.psx").write_text("x")
    assert locations.the_psx(folder).name == "a.psx"
    with pytest.raises(locations.LocationError):
        locations.the_psx(folder, "b.psx")
    (folder / "b.psx").write_text("x")
    with pytest.raises(locations.LocationError):
        locations.the_psx(folder)
    assert locations.output_folder(folder) == tmp_path / "MRS_T1_3doutput"
    assert locations.metashape_lock(folder / "a.psx") == folder / "a.files" / "lock"


def test_ladder_memory_key(tmp_path):
    assert locations.ladder_min_available_gb(tmp_path) is None
    ladder = tmp_path.joinpath(*locations.LADDER_REL)
    ladder.parent.mkdir(parents=True)
    ladder.write_text("tiers:\n  - name: voyager\n    beside_editor_min_available_gb: 160\n")
    assert locations.ladder_min_available_gb(tmp_path) == 160.0
    ladder.write_text("tiers:\n  - name: voyager\n    beside_editor_min_available_gb: lots\n")
    with pytest.raises(locations.LocationError):
        locations.ladder_min_available_gb(tmp_path)


_LADDER_WITH_EDITOR = ("tiers:\n  - name: voyager\n    kind: model\n    beside_editor_min_available_gb: 160\n"
                       "  - name: editor\n    kind: editor\n")


def _write_claims(path, *tiers):
    """Write a claims file at `path` holding one claim per tier named."""
    path.parent.mkdir(parents=True, exist_ok=True)
    claims = {f"c-{i}": {"tier": tier, "pid": 1} for i, tier in enumerate(tiers)}
    path.write_text(json.dumps({"schema_version": 1, "claims": claims}))
    return path


def _claims(tmp_path, *tiers):
    """Write the legacy-location claims file under tmp_path holding one claim per tier named."""
    return _write_claims(tmp_path.joinpath(*locations.CLAIMS_REL), *tiers)


def _no_real_default(tmp_path, monkeypatch):
    """Point CLAIMS_DEFAULT at an absent path under tmp_path, so a test can never read this box's real file."""
    monkeypatch.setattr(locations, "CLAIMS_DEFAULT", tmp_path / "home_state" / "gpu_claims.json")


def test_an_editor_claim_is_seen_only_when_one_is_held(tmp_path, monkeypatch):
    monkeypatch.delenv(locations.CLAIMS_ENV, raising=False)
    _no_real_default(tmp_path, monkeypatch)
    assert locations.editor_claim_active(tmp_path) is False          # no ladder, no claims file
    ladder = tmp_path.joinpath(*locations.LADDER_REL)
    ladder.parent.mkdir(parents=True)
    ladder.write_text(_LADDER_WITH_EDITOR)
    assert locations.editor_claim_active(tmp_path) is False          # no claims file
    _claims(tmp_path, "voyager")
    assert locations.editor_claim_active(tmp_path) is False
    _claims(tmp_path, "voyager", "editor")
    assert locations.editor_claim_active(tmp_path) is True


@pytest.mark.parametrize("text", ["{not json", "[]", '{"claims": []}', '{"claims": {"c-1": "editor"}}'])
def test_an_unreadable_claims_file_counts_as_an_editor(tmp_path, monkeypatch, text):
    monkeypatch.delenv(locations.CLAIMS_ENV, raising=False)
    _no_real_default(tmp_path, monkeypatch)
    ladder = tmp_path.joinpath(*locations.LADDER_REL)
    ladder.parent.mkdir(parents=True)
    ladder.write_text(_LADDER_WITH_EDITOR)
    _claims(tmp_path).write_text(text)
    assert locations.editor_claim_active(tmp_path) is True


def test_the_claims_path_follows_the_platform_override(tmp_path, monkeypatch):
    _no_real_default(tmp_path, monkeypatch)
    ladder = tmp_path.joinpath(*locations.LADDER_REL)
    ladder.parent.mkdir(parents=True)
    ladder.write_text(_LADDER_WITH_EDITOR)
    elsewhere = tmp_path / "elsewhere.json"
    elsewhere.write_text(json.dumps({"claims": {"c-1": {"tier": "editor"}}}))
    monkeypatch.setenv(locations.CLAIMS_ENV, str(elsewhere))
    assert locations.editor_claim_active(tmp_path) is True


def test_claims_file_resolution_order(tmp_path, monkeypatch):
    """Env beats the machine-local default beats the legacy synced-drive file beats absent."""
    monkeypatch.delenv(locations.CLAIMS_ENV, raising=False)
    _no_real_default(tmp_path, monkeypatch)
    legacy = tmp_path.joinpath(*locations.CLAIMS_REL)

    assert locations.claims_file(tmp_path) == locations.CLAIMS_DEFAULT  # neither present -> the default, absent
    assert not locations.claims_file(tmp_path).exists()

    _write_claims(legacy, "voyager")
    assert locations.claims_file(tmp_path) == legacy                   # legacy read when the default is absent

    _write_claims(locations.CLAIMS_DEFAULT, "editor")
    assert locations.claims_file(tmp_path) == locations.CLAIMS_DEFAULT  # the default wins once it exists

    elsewhere = tmp_path / "elsewhere.json"
    _write_claims(elsewhere, "editor")
    monkeypatch.setenv(locations.CLAIMS_ENV, str(elsewhere))
    assert locations.claims_file(tmp_path) == elsewhere                # the env override wins over both


def test_the_new_default_claims_file_wins_over_a_legacy_one(tmp_path, monkeypatch):
    """editor_claim_active reads the machine-local default, not a stale legacy file, once the default exists."""
    monkeypatch.delenv(locations.CLAIMS_ENV, raising=False)
    _no_real_default(tmp_path, monkeypatch)
    ladder = tmp_path.joinpath(*locations.LADDER_REL)
    ladder.parent.mkdir(parents=True)
    ladder.write_text(_LADDER_WITH_EDITOR)
    _claims(tmp_path, "editor")                             # the legacy file claims an editor
    _write_claims(locations.CLAIMS_DEFAULT, "voyager")      # the default claims only voyager
    assert locations.editor_claim_active(tmp_path) is False  # the default is read, not the stale legacy file


def test_a_hostile_default_claims_file_counts_as_an_editor(tmp_path, monkeypatch):
    """The same never-fail-open rule applies at the new default location as at the legacy one."""
    monkeypatch.delenv(locations.CLAIMS_ENV, raising=False)
    _no_real_default(tmp_path, monkeypatch)
    ladder = tmp_path.joinpath(*locations.LADDER_REL)
    ladder.parent.mkdir(parents=True)
    ladder.write_text(_LADDER_WITH_EDITOR)
    locations.CLAIMS_DEFAULT.parent.mkdir(parents=True)
    locations.CLAIMS_DEFAULT.write_text("{not json")
    assert locations.editor_claim_active(tmp_path) is True


def test_claims_default_is_outside_the_synced_drive():
    """The desktop's GPU claims default must never sit inside the Synology sync root."""
    assert not str(locations.CLAIMS_DEFAULT).startswith("/mnt/rip/vicarius_drive")


# -- space and memory -----------------------------------------------------------

def test_require_free_passes_and_refuses_with_the_figures(tmp_path):
    reading = space_check.require_free(tmp_path, 0, 0, "a test")
    assert reading["free_bytes"] > 0
    with pytest.raises(space_check.SpaceShort, match="needs"):
        space_check.require_free(tmp_path / "not" / "yet", 10 ** 30, 0, "the orthomosaic of X")


@pytest.mark.parametrize("value", [-1, 1.5, True, "100"])
def test_require_free_refuses_bad_byte_counts(tmp_path, value):
    with pytest.raises(ValueError):
        space_check.require_free(tmp_path, value, 0, "x")


def test_memory_reading_and_refusals(tmp_path):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal: 263000000 kB\nMemAvailable: 100000000 kB\n")
    assert space_check.mem_available_gb(str(meminfo)) == pytest.approx(102.4)
    assert space_check.require_memory(50, "x", str(meminfo)) == pytest.approx(102.4)
    with pytest.raises(space_check.MemoryShort, match="102.4"):
        space_check.require_memory(160, "x", str(meminfo))
    meminfo.write_text("MemTotal: 1 kB\n")
    with pytest.raises(space_check.MemoryShort, match="could not be read"):
        space_check.require_memory(1, "x", str(meminfo))
    meminfo.write_text("MemAvailable: lots kB\n")
    assert space_check.mem_available_gb(str(meminfo)) is None


# -- project.json ---------------------------------------------------------------

def test_project_json_steps_access_and_a_corrupt_file(tmp_path, capsys):
    (tmp_path / "project.json").write_text("{not json")
    data = run_state.update_project_json(str(tmp_path), steps={1: "running"}, current_step=1,
                                         access={"initials": "LO", "action": "start", "purpose": "p"})
    assert "rewriting" in capsys.readouterr().err
    assert data["steps"]["1"] == {"name": "scan", "status": "running"}
    assert data["access_log"][0]["action"] == "start" and data["access_log"][0]["ts"].endswith("AST")
    with pytest.raises(ValueError):
        run_state.update_project_json(str(tmp_path), steps={9: "running"})
    with pytest.raises(ValueError):
        run_state.update_project_json(str(tmp_path), steps={1: "exploded"})


def test_running_step_finds_the_one_step_marked_running(tmp_path):
    run_state.update_project_json(str(tmp_path), steps={1: "done", 2: "running"})
    assert run_state.running_step(str(tmp_path)) == "2"


def test_running_step_is_none_with_nothing_running_or_a_missing_or_corrupt_file(tmp_path):
    run_state.update_project_json(str(tmp_path), steps={1: "done"})
    assert run_state.running_step(str(tmp_path)) is None  # every step pending or done
    assert run_state.running_step(str(tmp_path / "no_such_dir")) is None  # no project.json there
    (tmp_path / "project.json").write_text("{not json")
    assert run_state.running_step(str(tmp_path)) is None


def test_fifty_concurrent_writers_lose_no_access_entry(tmp_path):
    (tmp_path / "project.json").write_text(json.dumps(run_state.stub(str(tmp_path), "n", "/p")))
    threads = [threading.Thread(target=run_state.update_project_json, args=(str(tmp_path),),
                                kwargs={"access": {"initials": "LO", "action": f"a{i}"}}) for i in range(50)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    data = json.loads((tmp_path / "project.json").read_text())
    assert len(data["access_log"]) == 50
