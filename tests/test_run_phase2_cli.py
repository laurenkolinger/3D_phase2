"""
Module: tests/test_run_phase2_cli.py
Purpose: run_phase2.py's command line: every refusal (exit 3, nothing
    written), the exit code mapping, and a real (driver) run's registry cells,
    facts and step 2 snapshot, all against the fake Metashape and a scratch
    registry.
Inputs: tests/fake_project.py worlds under pytest's tmp_path.
Outputs: none outside tmp_path.
"""
from __future__ import annotations

import csv
import fcntl
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fake_project  # noqa: E402

sys.path.insert(0, str(fake_project.SRC))
import locations  # noqa: E402
import run_phase2  # noqa: E402
import sketchfab_metadata  # noqa: E402


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A fresh fake world per test."""
    return fake_project.make_world(tmp_path, monkeypatch)


@pytest.fixture
def real_world(tmp_path, monkeypatch):
    """A fake world whose copy is a driver turn copy, for real (driver) runs."""
    return fake_project.make_world(tmp_path, monkeypatch, real=True)


def _replace(argv, flag, value):
    """argv with one flag's value replaced (or the flag removed when value is None)."""
    out = list(argv)
    index = out.index(flag)
    if value is None:
        del out[index:index + 2]
    else:
        out[index + 1] = value
    return out


def _run_notes(world, rid, section="voyager2"):
    """The run_notes fact of one row (Voyager 2 never writes the notes cell)."""
    return {r["key"]: r["value"] for r in csv.DictReader(open(world.registry_root / "row_facts.csv"))
            if r["readable_id"] == rid and r["section"] == section}.get("run_notes", "")


def _refused(world, argv, capsys, needle):
    before = (world.registry_root / "tcrmp_3d_registry.csv").read_bytes()
    assert run_phase2.main(argv) == 3
    err = capsys.readouterr().err
    assert "refused" in err and needle in err, err
    assert (world.registry_root / "tcrmp_3d_registry.csv").read_bytes() == before
    assert not world.output.exists()


def test_a_source_outside_the_stage_is_refused(world, tmp_path, capsys):
    outside = tmp_path / "elsewhere" / "test_20260927-010000" / "MRS_T1_3D"
    outside.mkdir(parents=True)
    _refused(world, _replace(world.argv(), "--source-folder", str(outside)), capsys, "--source-folder")


def test_a_source_without_the_test_parent_is_refused(world, capsys):
    plain = world.stage / "MRS_T1_3D"
    plain.mkdir()
    _refused(world, _replace(world.argv(), "--source-folder", str(plain)), capsys, "test_")


def test_a_source_reached_through_a_symlink_is_refused(world, capsys):
    link = world.stage / "test_20260927-020000"
    link.symlink_to(world.source.parent)
    _refused(world, _replace(world.argv(), "--source-folder", str(link / "MRS_T1_3D")), capsys, "link")


def test_test_run_without_a_source_is_refused(world, capsys):
    _refused(world, _replace(world.argv(), "--source-folder", None), capsys, "go together")


@pytest.mark.parametrize("bad", ["/tmp/run_x", "modules/3D_phase2/github_repo/inprocess/run_x"])
def test_bad_run_folders_are_refused(world, capsys, bad):
    value = bad if bad.startswith("/") else str(world.root / bad)
    _refused(world, _replace(world.argv(), "--run-dir", value), capsys, "run")


def test_ids_of_two_transects_are_refused(world, capsys):
    world.registry().upsert("MRS_T2_2023ann", {"site": "MRS", "transect": "T2"}, actor="test")
    _refused(world, _replace(world.argv(), "--ids", "MRS_T1_2023ann,MRS_T2_2023ann"), capsys, "more than one")


def test_an_unknown_id_is_refused(world, capsys):
    _refused(world, _replace(world.argv(), "--ids", "MRS_T1_1999ann"), capsys, "MRS_T1_1999ann")


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_a_bad_limit_is_refused(world, capsys, value):
    _refused(world, _replace(world.argv(), "--limit-scale-mm", value), capsys, "above zero")


def test_a_second_psx_is_refused(world, capsys):
    (world.source / "other.psx").write_text("{}")
    _refused(world, world.argv(), capsys, "exactly one")


def test_an_open_metashape_window_is_refused(world, capsys):
    (world.source / "MRS_T1_2023_2025.files" / "lock").write_text("gui")
    world.add_process(4242, ["/opt/metashape/metashape", str(world.psx)])
    _refused(world, world.argv(), capsys, "process 4242")
    assert (world.source / "MRS_T1_2023_2025.files" / "lock").exists()


def test_a_held_processing_lock_is_refused(world, capsys):
    with open(world.source / ".processing.lock", "w") as holder:
        fcntl.flock(holder.fileno(), fcntl.LOCK_EX)
        holder.write("pid=1 step=step1\n")
        holder.flush()
        _refused(world, world.argv(), capsys, "another VICARIUS 3D step")


def test_short_disk_is_refused_before_anything_starts(world, capsys):
    world.params_file.write_text(fake_project.PARAMS_YAML.replace("min_free_disk_gb: 0", "min_free_disk_gb: 1000000000"))
    _refused(world, world.argv(), capsys, "needs")


def test_short_memory_is_refused_for_a_cpu_run(world, capsys):
    world.params_file.write_text(fake_project.PARAMS_YAML.replace("min_available_gb: 0", "min_available_gb: 100000"))
    _refused(world, world.argv(), capsys, "memory")


def _ladder_and_claims(world, *tiers):
    """Write a GPU ladder asking 100,000 GB beside an editor, and a claims file holding `tiers`."""
    metadata = world.root / "_METADATA"
    metadata.mkdir(parents=True, exist_ok=True)
    (metadata / "gpu_ladder.yaml").write_text(
        "tiers:\n  - name: voyager\n    kind: model\n    beside_editor_min_available_gb: 100000\n"
        "  - name: editor\n    kind: editor\n", encoding="utf-8")
    claims = {f"c-{i}": {"tier": tier, "pid": 1} for i, tier in enumerate(tiers)}
    (metadata / "gpu_claims.json").write_text(json.dumps({"claims": claims}), encoding="utf-8")


def _no_real_claims_default(world, monkeypatch):
    """Point locations.CLAIMS_DEFAULT at an absent path under this world's own tmp folder.

    Without this, locations.claims_file() would check the real
    ~/.local/state/vicarius/gpu_claims.json on this box before falling back
    to the legacy file these tests write under world.root, so a file left
    there by a live desktop could change the test's result.
    """
    monkeypatch.setattr(locations, "CLAIMS_DEFAULT", world.tmp / "home_state" / "gpu_claims.json")


def test_the_ladder_memory_figure_is_left_alone_with_no_editor_window(world, monkeypatch):
    monkeypatch.delenv("VICARIUS_GPU_CLAIMS_PATH", raising=False)
    _no_real_claims_default(world, monkeypatch)
    _ladder_and_claims(world, "voyager")
    assert run_phase2.main(world.argv()) == 0


def test_the_ladder_memory_figure_applies_beside_an_editor_window(world, capsys, monkeypatch):
    monkeypatch.delenv("VICARIUS_GPU_CLAIMS_PATH", raising=False)
    _no_real_claims_default(world, monkeypatch)
    _ladder_and_claims(world, "editor")
    _refused(world, world.argv(), capsys, "beside a manual edit window")


def test_a_missing_metashape_is_refused(world, capsys, monkeypatch):
    monkeypatch.setenv("METASHAPE_PATH", "/nonexistent/metashape")
    monkeypatch.setattr(run_phase2, "METASHAPE_SEARCH_PATHS", ())
    monkeypatch.setattr(run_phase2.shutil, "which", lambda name: None)
    _refused(world, world.argv(), capsys, "METASHAPE_PATH")


def test_a_gpu_run_asks_the_right_of_way_and_stops_on_refused(world, monkeypatch):
    world.params_file.write_text(fake_project.PARAMS_YAML.replace("gpu_mask: 0", "gpu_mask: 3"))
    argv = [a for a in world.argv() if a != "--cpu-only"]
    monkeypatch.setattr(run_phase2.gpu_claim, "check", lambda **kw: {"decision": "refused", "message": "held"})
    with pytest.raises(SystemExit):
        run_phase2.main(argv)
    assert not world.output.exists()


def test_the_test_run_leaves_the_registry_and_writes_no_snapshot(world):
    before = (world.registry_root / "tcrmp_3d_registry.csv").read_bytes()
    assert run_phase2.main(world.argv("--test-source", "/mnt/rip/driver_staging/editbench/MRS_T1_3D")) == 0
    assert (world.registry_root / "tcrmp_3d_registry.csv").read_bytes() == before
    assert not (world.registry_root / "snapshots").exists()
    facts = [r for r in csv.DictReader(open(world.registry_root / "row_facts.csv")) if r["key"] == "test_source"]
    assert {r["value"] for r in facts} == {"/mnt/rip/driver_staging/editbench/MRS_T1_3D"}


def test_a_driver_run_writes_the_step2_cells_and_the_snapshot(real_world):
    world = real_world
    assert run_phase2.main(world.real_argv()) == 0
    registry = world.registry()
    for rid in fake_project.IDS:
        row = registry.get(rid)
        assert row["step2_status"] == "complete" and row["stage"] == "done" and row["step"] == "2"
        assert row["output_folder"] == "MRS_T1_3doutput" and row["output_location"] == str(world.output)
        assert row["console_log"].endswith(".log") and "step2_" in row["console_log"]
        assert float(row["output_size_gb"]) >= 0 and row["sizes_verified"]
        assert row["manual_edit_status"] == "editing"  # never written by Voyager 2
        snap = world.registry_root / "snapshots" / rid / "step2" / "snapshot.yaml"
        assert snap.exists()
    assert not (world.registry_root / "snapshots" / fake_project.IDS[0] / "snapshot.yaml").exists()
    events = list(csv.DictReader(open(world.registry_root / "events.csv")))
    stages = [e["new"] for e in events if e["field"] == "stage" and e["actor"] == "3D_phase2"]
    for stage in ("scanning", "dem_build", "dem_export", "ortho", "model_export", "markers", "report", "preview",
                  "tallying", "done"):
        assert stage in stages, stage
    assert "manual_edit_report" not in stages


def test_a_driver_run_refuses_a_shelf_location(real_world, capsys):
    world = real_world
    registry = world.registry()
    for rid in fake_project.IDS:
        registry.upsert(rid, {"processing_location": "146.226.147.140:/volume6/x/MRS_T1_3D"}, actor="test")
    assert run_phase2.main(world.real_argv()) == 3
    assert "Shelf" in capsys.readouterr().err


def test_a_driver_run_after_a_crash_notes_the_resume(real_world):
    world = real_world
    registry = world.registry()
    for rid in fake_project.IDS:
        registry.upsert(rid, {"stage": "ortho", "step": "2"}, actor="test")
    assert run_phase2.main(world.real_argv()) == 0
    assert "resumed after interrupted run" in _run_notes(world, fake_project.IDS[0])


def test_a_failed_chunk_marks_only_its_row_failed(real_world, monkeypatch):
    world = real_world
    monkeypatch.setenv("FAKE_MS_FAIL", f"exportModel:{fake_project.IDS[1]}")
    assert run_phase2.main(world.real_argv()) == 1
    registry = world.registry()
    assert registry.get(fake_project.IDS[0])["step2_status"] == "complete"
    failed = registry.get(fake_project.IDS[1])
    assert failed["step2_status"] == "failed" and "injected failure" in _run_notes(world, fake_project.IDS[1])


def test_the_plan_carries_the_gpu_mask_and_limits(world):
    assert run_phase2.main(world.argv()) == 0
    plan = json.loads((world.run_dir / run_phase2.PLAN_NAME).read_text())
    assert plan["gpu_mask"] == 0 and plan["limits"]["scale_mm"] == 4.94 and plan["run_kind"] == "test"


# -- --sketchfab on is the one switch that publishes; left out or off, a run publishes nothing --------

def test_an_unknown_sketchfab_choice_is_refused_by_argparse():
    """choices=("", "on", "off") on the flag itself; argparse exits 2 before Run ever resolves."""
    with pytest.raises(SystemExit):
        run_phase2.build_parser().parse_args(["--sketchfab", "maybe", "--run-dir", "/x"])


def test_sketchfab_on_overrides_a_configured_false_for_this_run_only(world):
    world.params_file.write_text(fake_project.PARAMS_YAML + "  sketchfab:\n    enabled: false\n")
    assert run_phase2.main(world.argv("--sketchfab", "on")) == 0
    plan = json.loads((world.run_dir / run_phase2.PLAN_NAME).read_text())
    assert plan["params"]["sketchfab"]["enabled"] is True


def test_sketchfab_off_overrides_a_parameter_file_that_says_true(world):
    world.params_file.write_text(fake_project.PARAMS_YAML + "  sketchfab:\n    enabled: true\n")
    assert run_phase2.main(world.argv("--sketchfab", "off")) == 0
    plan = json.loads((world.run_dir / run_phase2.PLAN_NAME).read_text())
    assert plan["params"]["sketchfab"]["enabled"] is False


def test_no_sketchfab_flag_publishes_nothing_on_the_module_defaults(world):
    """A run that was sent nothing publishes nothing."""
    assert run_phase2.main(world.argv()) == 0
    plan = json.loads((world.run_dir / run_phase2.PLAN_NAME).read_text())
    assert plan["params"]["sketchfab"]["enabled"] is False


def test_no_sketchfab_flag_publishes_nothing_even_when_a_parameter_file_says_true(world, capsys):
    """A version file cannot switch publishing on; the console names the setting it ignored."""
    world.params_file.write_text(fake_project.PARAMS_YAML + "  sketchfab:\n    enabled: true\n")
    assert run_phase2.main(world.argv()) == 0
    plan = json.loads((world.run_dir / run_phase2.PLAN_NAME).read_text())
    assert plan["params"]["sketchfab"]["enabled"] is False
    assert "was not told --sketchfab on, so it publishes nothing" in capsys.readouterr().out


@pytest.mark.parametrize("choice,recorded", [("on", "on"), ("off", "off"), (None, "not set")])
def test_the_sketchfab_choice_is_recorded_in_project_json_and_the_console_line(world, capsys, choice, recorded):
    extra = ("--sketchfab", choice) if choice else ()
    assert run_phase2.main(world.argv(*extra)) == 0
    project = json.loads((world.run_dir / run_phase2.run_state.PROJECT_JSON).read_text())
    assert project["sketchfab"] == recorded
    assert f"--sketchfab {recorded}" in capsys.readouterr().out


# -- --sketchfab-description-template: overrides sketchfab.description_template (review T20261107) --

def test_sketchfab_description_template_overrides_the_setting_for_this_run_only(world, tmp_path):
    template_file = tmp_path / "template.txt"
    template_file.write_text("{site}, transect {transect}.", encoding="utf-8")
    assert run_phase2.main(world.argv("--sketchfab-description-template", str(template_file))) == 0
    plan = json.loads((world.run_dir / run_phase2.PLAN_NAME).read_text())
    assert plan["params"]["sketchfab"]["description_template"] == "{site}, transect {transect}."


def test_no_sketchfab_description_template_flag_leaves_the_configured_setting_alone(world):
    assert run_phase2.main(world.argv()) == 0
    plan = json.loads((world.run_dir / run_phase2.PLAN_NAME).read_text())
    assert plan["params"]["sketchfab"]["description_template"] == sketchfab_metadata.DEFAULT_DESCRIPTION_TEMPLATE


def test_a_missing_sketchfab_description_template_file_is_refused(world, tmp_path, capsys):
    missing = tmp_path / "no_such_template.txt"
    assert run_phase2.main(world.argv("--sketchfab-description-template", str(missing))) == 3
    assert "could not be read" in capsys.readouterr().err


def test_an_unknown_variable_in_the_description_template_file_is_refused_before_metashape_starts(
        world, tmp_path, capsys):
    template_file = tmp_path / "template.txt"
    template_file.write_text("{site} {nonsense}", encoding="utf-8")
    assert run_phase2.main(world.argv("--sketchfab-description-template", str(template_file))) == 3
    assert "nonsense" in capsys.readouterr().err
    assert not world.output.exists()  # refused before Metashape ever starts


def test_an_unmatched_bracket_in_the_description_template_file_is_refused(world, tmp_path, capsys):
    template_file = tmp_path / "template.txt"
    template_file.write_text("{site} [unterminated", encoding="utf-8")
    assert run_phase2.main(world.argv("--sketchfab-description-template", str(template_file))) == 3
    assert "unmatched '['" in capsys.readouterr().err


@pytest.mark.parametrize("given,recorded", [(True, True), (False, False)])
def test_the_sketchfab_description_template_choice_is_recorded_in_project_json_and_the_console_line(
        world, tmp_path, capsys, given, recorded):
    extra = ()
    expected = "not set"
    if given:
        template_file = tmp_path / "template.txt"
        template_file.write_text("{site}", encoding="utf-8")
        extra = ("--sketchfab-description-template", str(template_file))
        expected = str(template_file)
    assert run_phase2.main(world.argv(*extra)) == 0
    project = json.loads((world.run_dir / run_phase2.run_state.PROJECT_JSON).read_text())
    assert project["sketchfab_description_template"] == expected
    assert f"--sketchfab-description-template {expected}" in capsys.readouterr().out
