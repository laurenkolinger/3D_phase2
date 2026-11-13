"""
Module: tests/test_set_aside.py
Purpose: A set-aside timepoint (an admin's mark in the TCRMP 3D registry, or a
    lifted mark that Mark done has not checked yet) is left out of Voyager 2: the
    run plans, exports and tallies only the other timepoints, the alignment
    reference and the VIGIL manifest never name it, and the Sketchfab and flyover
    tools refuse it (the texture tone trial is in tests/test_set_aside_tone_trial.py). Every
    test points the registry at a scratch root (tests/fake_project.py), never
    the live registry, and runs the fake Metashape.
Inputs: tests/fake_project.py worlds under pytest's tmp_path.
Outputs: none outside tmp_path.
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

CLONE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake_project  # noqa: E402

sys.path.insert(0, str(fake_project.SRC))
sys.path.insert(0, str(CLONE / "tools"))
import flyover_batch  # noqa: E402
import registry_client  # noqa: E402
import run_phase2  # noqa: E402
import sketchfab_publish  # noqa: E402
import voyager2_test_run  # noqa: E402

FIRST, SECOND = fake_project.IDS
ACTOR = "manual_edit:LO"
NOTE = "the 2023 build is warped"


@pytest.fixture
def real(tmp_path, monkeypatch):
    """A real-run world (driver turn copy)."""
    return fake_project.make_world(tmp_path, monkeypatch, real=True)


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A test-run world."""
    return fake_project.make_world(tmp_path, monkeypatch)


def _set_aside(world, rid):
    world.registry().set_aside(rid, NOTE, ACTOR)


def _lift(world, rid):
    world.registry().lift_set_aside(rid, "fixed", ACTOR)


def _facts(world, rid, section="voyager2"):
    path = world.registry_root / "row_facts.csv"
    if not path.exists():
        return {}
    with open(path, newline="", encoding="utf-8") as handle:
        return {r["key"]: r["value"] for r in csv.DictReader(handle)
                if r["readable_id"] == rid and r["section"] == section}


def _manifest(world):
    return json.loads((world.output / "vigil_manifest.json").read_text())


# -- the run plans, exports and tallies only the other ids ---------------------------------------


def test_full_turn_plans_only_the_other_ids(real, capsys):
    _set_aside(real, FIRST)
    assert fake_project.run_real(real) == 0
    plan = (real.run_dir / run_phase2.PLAN_NAME).read_text()
    assert json.loads(plan)["ids"] == [SECOND]
    assert FIRST not in plan
    out = real.output
    assert not (out / "ortho" / FIRST).exists() and not (out / "models" / FIRST).exists()
    assert (out / "ortho" / SECOND).is_dir()
    assert [t["label"] for t in _manifest(real)["timepoints"]] == [SECOND]
    row = real.registry().get(FIRST)
    assert row["step2_status"] == "" and row["stage"] == "done"
    assert _facts(real, FIRST) == {} and not (real.registry_root / "snapshots" / FIRST).exists()
    assert real.registry().get(SECOND)["step2_status"] == "complete"
    assert f"{FIRST} is set aside; Voyager 2 leaves it out" in capsys.readouterr().out


def test_a_test_run_writes_no_fact_for_the_left_out_row(world):
    _set_aside(world, FIRST)
    assert fake_project.run_cli(world) == 0
    assert _facts(world, FIRST, "voyager2_test") == {}
    assert [t["label"] for t in _manifest(world)["timepoints"]] == [SECOND]


def test_spread_reference_skips_a_set_aside_last_chunk(real):
    _set_aside(real, SECOND)
    assert fake_project.run_real(real) == 0
    entry, = _manifest(real)["timepoints"]
    assert entry["label"] == FIRST and entry["align_reference"] == FIRST


def test_manifest_from_an_earlier_pass_loses_the_timepoint(real):
    assert fake_project.run_real(real) == 0
    assert [t["label"] for t in _manifest(real)["timepoints"]] == [FIRST, SECOND]
    _set_aside(real, FIRST)
    real.registry().upsert(SECOND, {"step2_status": ""}, actor="test")
    assert fake_project.run_real(real) == 0
    assert [t["label"] for t in _manifest(real)["timepoints"]] == [SECOND]


def test_the_lifted_phrase_names_mark_done_as_a_button_not_a_noun():
    phrase = registry_client.left_out_phrase("lifted")
    assert "until Mark done has checked it" in phrase
    assert "a Mark done" not in phrase


def test_lifted_row_is_left_out_too(real, capsys):
    _set_aside(real, FIRST)
    _lift(real, FIRST)
    assert fake_project.run_real(real) == 0
    assert [t["label"] for t in _manifest(real)["timepoints"]] == [SECOND]
    said = capsys.readouterr().out
    assert FIRST in said and "Voyager 2 leaves it out" in said


def test_a_transect_run_by_site_and_transect_drops_it_too(real):
    _set_aside(real, FIRST)
    argv = real.real_argv()
    i = argv.index("--ids")
    del argv[i:i + 2]
    assert run_phase2.main(argv + ["--site", "MRS", "--transect", "T1"]) == 0
    assert [t["label"] for t in _manifest(real)["timepoints"]] == [SECOND]


def test_every_id_left_out_refuses_before_metashape_starts(real, capsys):
    _set_aside(real, FIRST)
    _set_aside(real, SECOND)
    assert fake_project.run_real(real) != 0
    assert "VOYAGER 2 refused" in capsys.readouterr().err
    assert not real.output.exists() or not (real.output / "vigil_manifest.json").exists()
    assert not (real.run_dir / run_phase2.PLAN_NAME).exists()
    assert real.registry().get(FIRST)["step2_status"] == ""


# -- the registry client ---------------------------------------------------------------------------


def test_the_registry_library_without_left_out_ids_raises_one_clear_sentence(world, monkeypatch):
    registry_client.configure(test_run=False)
    older = SimpleNamespace(get=lambda rid: None, load=lambda: [])
    monkeypatch.setattr(registry_client, "_registry", older)
    with pytest.raises(registry_client.RegistryUnavailable) as caught:
        registry_client.left_out_ids([FIRST])
    assert "left_out_ids" in str(caught.value) and "\n" not in str(caught.value)
    with pytest.raises(registry_client.RegistryUnavailable):
        registry_client.finished_voyager2_rows()


def test_left_out_ids_answers_per_id_and_drop_splits_rows(world):
    _set_aside(world, FIRST)
    registry_client.configure(test_run=False)
    assert registry_client.left_out_ids([FIRST, SECOND, "NOPE_T9_2020ann"]) == {FIRST: "set_aside"}
    assert registry_client.left_out_ids([]) == {}
    rows = registry_client.rows_for(ids=list(fake_project.IDS))
    kept, left = registry_client.drop_left_out(rows)
    assert [r["readable_id"] for r in kept] == [SECOND] and left == {FIRST: "set_aside"}


def test_sketchfab_lists_skip_left_out_rows(world):
    registry_client.configure(test_run=False)
    for rid in fake_project.IDS:
        registry_client.update(rid, step2_status="complete")
        registry_client.facts(rid, {"sketchfab_uploaded_at": "2026-11-01T10:00:00-04:00"})
    _set_aside(world, FIRST)
    registry_client.configure(test_run=False)
    assert [r["readable_id"] for r in registry_client.finished_voyager2_rows()] == [SECOND]
    assert [r["readable_id"] for r in registry_client.pending_sketchfab_links()] == [SECOND]
    assert [r["readable_id"] for r in registry_client.published_sketchfab_rows()] == [SECOND]
    _lift(world, FIRST)
    registry_client.configure(test_run=False)
    assert [r["readable_id"] for r in registry_client.finished_voyager2_rows()] == [SECOND]


# -- the tools -------------------------------------------------------------------------------------


@pytest.fixture(autouse=False)
def _keyring(tmp_path, monkeypatch):
    path = tmp_path / "keyring.yaml"
    path.write_text("secrets:\n  sketchfab_token: not-real\n", encoding="utf-8")
    monkeypatch.setenv("VICARIUS_KEYRING", str(path))


@pytest.mark.parametrize("mode", [[], ["--resolve-links"], ["--update-metadata"]])
def test_publish_tool_refuses_a_named_set_aside_id(world, _keyring, capsys, mode):
    _set_aside(world, FIRST)
    assert sketchfab_publish.main(["--readable-id", FIRST, "--dry-run", *mode]) == sketchfab_publish.EXIT_REFUSED
    err = capsys.readouterr().err
    assert FIRST in err and "set aside" in err


def test_flyover_batch_refuses_a_named_set_aside_id(world, capsys):
    _set_aside(world, FIRST)
    assert flyover_batch.main(["--readable-id", FIRST]) == flyover_batch.EXIT_REFUSED
    err = capsys.readouterr().err
    assert FIRST in err and "set aside" in err


def test_test_run_tool_leaves_a_left_out_id_out(world):
    registry_client.configure(test_run=True)
    for rid in fake_project.IDS:
        world.registry().upsert(rid, {"process": "true"}, actor="test")
    _set_aside(world, FIRST)
    registry_client.configure(test_run=True)
    assert voyager2_test_run.transect_ids("MRS", "T1") == [SECOND]
    assert voyager2_test_run.transect_ids("MRS", "T1", include_left_out=True) == [FIRST, SECOND]
    assert voyager2_test_run.usable_ids([FIRST, SECOND]) == [SECOND]
    with pytest.raises(voyager2_test_run.ToolRefusal):
        voyager2_test_run.usable_ids([FIRST])
