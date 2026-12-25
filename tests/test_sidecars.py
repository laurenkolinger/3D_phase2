"""
Module: tests/test_sidecars.py
Purpose: Voyager 2 writes a platform .meta.json sidecar beside each declared
    output (T20260422-204004): artifact_manifest.write_sidecar and its two
    call sites in run_phase2.py (beside each per-timepoint product's
    append_event, and once after the manifest and the exported psx are
    written). Covers the happy path against every output module.yaml
    declares, the test-run/real-run boundary (only a real run's completed
    timepoints get a per-product sidecar), and the adversarial cases a
    sidecar must survive without ever failing the run it describes: an
    unknown descriptor, a missing or non-regular target, a generator that
    cannot be loaded, and concurrent writers on one target.
Inputs: tests/fake_project.py builds the world under pytest's tmp_path; this
    file additionally links the real _METADATA/sidecar generator into that
    world, the same way fake_project already links in _METADATA/3d and
    3D_phase_1's src (both read-only platform code the sandboxed
    VICARIUS_ROOT does not otherwise carry).
Outputs: none outside tmp_path.
"""
from __future__ import annotations

import json
import os
import sys
import threading
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fake_project  # noqa: E402

sys.path.insert(0, str(fake_project.SRC))
import artifact_manifest  # noqa: E402

PER_TIMEPOINT_TOKEN = "{readable_id}"
OUTPUT_FOLDER_ROOT = "${output_folder}/"
PSX_STEM = Path(fake_project.PSX_NAME).stem


def _expose_sidecar_generator(world) -> None:
    """Link the real platform sidecar generator into the sandboxed world.

    fake_project.make_world() already links _METADATA/3d and 3D_phase_1's
    src into the sandbox for the same reason: this is shared, read-only
    platform code outside the module's own sandboxable tree, so the test
    world needs an explicit link to reach it.
    """
    # The generator looks descriptors up under VICARIUS_ROOT (the desktop's dictionary_store
    # takes the platform tree from the resolver), so the data dictionary is linked in beside it.
    for name in ("sidecar", "dictionary"):
        link = world.root / "_METADATA" / name
        if not link.exists():
            link.parent.mkdir(parents=True, exist_ok=True)
            link.symlink_to(fake_project.REAL_ROOT / "_METADATA" / name)


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A test-run world (test_<stamp>/ copy) with the sidecar generator linked in."""
    w = fake_project.make_world(tmp_path, monkeypatch)
    _expose_sidecar_generator(w)
    return w


@pytest.fixture
def real_world(tmp_path, monkeypatch):
    """A real (driver) run world (batch_v2_<stamp>/turn001/ copy) with the sidecar generator linked in."""
    w = fake_project.make_world(tmp_path, monkeypatch, real=True)
    _expose_sidecar_generator(w)
    return w


def _sidecar(path) -> dict:
    """The parsed .meta.json beside path."""
    return json.loads(Path(str(path) + ".meta.json").read_text(encoding="utf-8"))


def _run_id(world) -> str:
    """The --run-id this world's command line carries."""
    argv = world.argv()
    return argv[argv.index("--run-id") + 1]


def _declared_outputs() -> list:
    """This module's outputs: entries a run writes into its output folder, parsed straight from
    module.yaml (the contract, not a copy of it); the sealed product folder is made later, elsewhere."""
    data = yaml.safe_load((fake_project.CLONE / "module.yaml").read_text(encoding="utf-8"))
    return [o for o in data["outputs"] if o["path_template"].startswith(OUTPUT_FOLDER_ROOT)]


# -- the per-timepoint map matches the declared contract ------------------------------------------------------


def test_step_datasets_matches_the_per_timepoint_outputs_declared_in_module_yaml():
    per_timepoint = {o["dataset"] for o in _declared_outputs() if PER_TIMEPOINT_TOKEN in o["path_template"]}
    assert per_timepoint == set(artifact_manifest.STEP_DATASETS.values())


# -- a real run: every declared output gets a sidecar ----------------------------------------------------------


def test_real_run_writes_a_sidecar_for_every_declared_per_timepoint_output(real_world):
    assert fake_project.run_real(real_world) == 0
    out = real_world.output
    run_id = _run_id(real_world)
    per_timepoint = [o for o in _declared_outputs() if PER_TIMEPOINT_TOKEN in o["path_template"]]
    for rid in fake_project.IDS:
        for entry in per_timepoint:
            path = entry["path_template"].replace("${output_folder}", str(out)).replace("{readable_id}", rid)
            sidecar = _sidecar(path)
            assert sidecar["descriptor_name"] == entry["dataset"], path
            assert sidecar["module"] == "3D_phase2"
            assert sidecar["job_id"] == run_id


def test_real_run_writes_the_manifest_and_psx_sidecar(real_world):
    assert fake_project.run_real(real_world) == 0
    out = real_world.output
    manifest_sidecar = _sidecar(out / "vigil_manifest.json")
    assert manifest_sidecar["descriptor_name"] == artifact_manifest.VIGIL_MANIFEST_DATASET
    assert manifest_sidecar["job_id"] == _run_id(real_world)
    psx_sidecar = _sidecar(out / "psx" / f"{PSX_STEM}_voyager2.psx")
    assert psx_sidecar["descriptor_name"] == artifact_manifest.OUTPUT_PSX_DATASET


# -- a test run: the manifest and psx get a sidecar, per-timepoint products do not ------------------------------


def test_a_test_run_writes_the_manifest_and_psx_sidecar_but_no_per_product_sidecar(world):
    assert fake_project.run_cli(world) == 0
    out = world.output
    manifest_sidecar = _sidecar(out / "vigil_manifest.json")
    assert manifest_sidecar["descriptor_name"] == artifact_manifest.VIGIL_MANIFEST_DATASET
    psx_sidecar = _sidecar(out / "psx" / f"{PSX_STEM}_voyager2.psx")
    assert psx_sidecar["descriptor_name"] == artifact_manifest.OUTPUT_PSX_DATASET
    rid = fake_project.IDS[0]
    ortho = out / "ortho" / rid / f"{rid}_ortho.tif"
    assert ortho.exists()
    assert not Path(str(ortho) + ".meta.json").exists(), "a test run never runs _real_tally"


# -- adversarial: a sidecar failure never fails the run it describes --------------------------------------------


def test_a_missing_descriptor_never_fails_a_real_run_or_a_sibling_sidecar(real_world, monkeypatch):
    monkeypatch.setitem(artifact_manifest.STEP_DATASETS, "ortho", "no_such_dataset_xyz")
    assert fake_project.run_real(real_world) == 0
    out = real_world.output
    rid = fake_project.IDS[0]
    ortho = out / "ortho" / rid / f"{rid}_ortho.tif"
    assert ortho.exists()
    assert not Path(str(ortho) + ".meta.json").exists()
    # a sibling product's sidecar still comes out: one bad mapping does not cascade
    dem_sidecar = _sidecar(out / "dems" / rid / f"{rid}_dem.tif")
    assert dem_sidecar["descriptor_name"] == "3D_phase2_dem_rasters"


def test_a_broken_generator_never_fails_a_real_run(real_world, monkeypatch):
    monkeypatch.setattr(artifact_manifest, "SIDECAR_GENERATOR_REL", ("_METADATA", "sidecar", "does_not_exist.py"))
    assert fake_project.run_real(real_world) == 0
    out = real_world.output
    rid = fake_project.IDS[0]
    assert (out / "ortho" / rid / f"{rid}_ortho.tif").exists()
    assert (out / "vigil_manifest.json").exists()
    assert not list(out.rglob("*.meta.json"))


# -- write_sidecar in isolation ------------------------------------------------------------------------------


def test_write_sidecar_happy_path_embeds_the_real_descriptor(world, tmp_path):
    target = tmp_path / "scratch" / "sample_dem.tif"
    target.parent.mkdir(parents=True)
    target.write_bytes(b"fake dem bytes")
    assert artifact_manifest.write_sidecar(str(target), "3D_phase2_dem_rasters", "run-xyz") is True
    sidecar = _sidecar(target)
    assert sidecar["descriptor_name"] == "3D_phase2_dem_rasters"
    assert sidecar["module"] == "3D_phase2"
    assert sidecar["job_id"] == "run-xyz"
    assert sidecar["byte_count"] == target.stat().st_size
    assert len(sidecar["file_sha256"]) == 64
    assert sidecar["descriptor_snapshot"]["name"] == "3D_phase2_dem_rasters"


def test_write_sidecar_returns_false_for_a_file_that_does_not_exist(world, tmp_path):
    missing = tmp_path / "ghost.tif"
    assert artifact_manifest.write_sidecar(str(missing), "3D_phase2_dem_rasters", "run-1") is False
    assert not Path(str(missing) + ".meta.json").exists()


def test_write_sidecar_returns_false_when_the_target_is_a_directory(world, tmp_path):
    folder = tmp_path / "a_directory"
    folder.mkdir()
    assert artifact_manifest.write_sidecar(str(folder), "3D_phase2_markers", "run-1") is False


@pytest.mark.parametrize("dataset", ["no_such_dataset_xyz", None, 12345])
def test_write_sidecar_returns_false_for_an_unknown_or_hostile_dataset_name(world, tmp_path, dataset):
    target = tmp_path / "x.csv"
    target.write_text("a,b\n1,2\n", encoding="utf-8")
    assert artifact_manifest.write_sidecar(str(target), dataset, "run-1") is False
    assert not Path(str(target) + ".meta.json").exists()


def test_write_sidecar_returns_false_when_the_generator_path_is_wrong(world, tmp_path, monkeypatch):
    monkeypatch.setattr(artifact_manifest, "SIDECAR_GENERATOR_REL", ("_METADATA", "sidecar", "does_not_exist.py"))
    target = tmp_path / "x.csv"
    target.write_text("a,b\n1,2\n", encoding="utf-8")
    assert artifact_manifest.write_sidecar(str(target), "3D_phase2_dem_rasters", "run-1") is False
    assert not Path(str(target) + ".meta.json").exists()


def test_concurrent_sidecar_writes_to_the_same_target_never_corrupt_the_file(world, tmp_path):
    """generate_sidecar writes through a temp file and os.replace; many writers racing on one
    target must each see a clean call and leave one well-formed, parseable sidecar behind."""
    target = tmp_path / "concurrent.csv"
    target.write_text("a,b\n1,2\n", encoding="utf-8")
    errors = []

    def _write(n):
        try:
            artifact_manifest.write_sidecar(str(target), "3D_phase2_markers", f"run-{n}")
        except Exception as exc:  # the point of this test is that nothing ever reaches here
            errors.append(exc)

    threads = [threading.Thread(target=_write, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    sidecar = _sidecar(target)
    assert sidecar["descriptor_name"] == "3D_phase2_markers"
    assert sidecar["job_id"].startswith("run-")
