"""
Module: tests/test_publish_from_product.py
Purpose: Sketchfab and flyover from approved products (plan task V2c, design R6): a survey of the new
    places publishes only once a person approved it in ATLAS, from its sealed product folder, and the
    publish is recorded as a Sketchfab line of the copies index; a dry run never reads the keyring; the
    flyover reads the sealed folder and never writes into it, and its output folder follows the
    driver's Workbench rather than a fixed path.
Inputs: tests/fake_project.py's scratch registry and tests/fake_places.py's made-up places, under
    pytest's tmp_path.
Outputs: none outside tmp_path. No Metashape, no Blender, no keyring and no network: the Sketchfab
    client and every subprocess runner are stand-ins.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

CLONE = Path(__file__).resolve().parents[1]
for folder in (CLONE / "src", CLONE / "tools", Path(__file__).resolve().parent):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import fake_places  # noqa: E402
import fake_project  # noqa: E402
import flyover_batch as fbatch  # noqa: E402
import registry_client  # noqa: E402
import run_phase2  # noqa: E402
import sketchfab_publish as sp  # noqa: E402

SHORT_ID = "MRS_T1_2025_pbl"          # a season Sketchfab takes (2023ann and 2024_pbl never go)
SETTINGS = {"enabled": True, "max_faces": 1000, "texture_size_px": 64, "max_upload_mb": 200,
           "is_private": True, "is_draft": False, "keyring_entry": "sketchfab_api_key", "tags": ["TCRMP"],
           "reencode_interpreter": "/fake/reencode/python"}
PRODUCTS_PLACE = "archivep_test"      # the products place of the shared fixture
OLD_WORKBENCH_PLACE = "staging_test"  # the fixture's old Workbench: an old place whose kind is local
UID = "abc123uid"
# What a Voyager 2 run on the new places records when it builds and checks the low model.
BUILD_FACTS = {"sketchfab_faces": "1000", "sketchfab_texture_px": "64", "sketchfab_colour_check": "pass"}


class StandInClient:
    """A Sketchfab client that records every call and never reaches the network."""

    def __init__(self):
        self.calls = []

    def upload(self, token, zip_path, title, description, tags):
        """Record the upload; the model's uid."""
        self.calls.append(("upload", token, Path(zip_path), title, tuple(tags)))
        return UID

    def finish(self, token, uid, orientation=None):
        """Record the viewer options and visibility call; no notes."""
        self.calls.append(("finish", token, uid))
        return []


def _never(*_args, **_kwargs):
    raise AssertionError("this call must not happen here")


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A scratch registry with one finished survey of the new places and a sealed product folder."""
    made = fake_project.make_world(tmp_path, monkeypatch)
    fake_places.write_places(tmp_path / "places", monkeypatch)
    registry_client.configure(test_run=False)
    made.registry().upsert(SHORT_ID, {"site": "MRS", "transect": "T1"}, actor="test")
    lay = fake_places.library()
    settings = lay.load_settings()
    folder = Path(lay.analysis_product_folder(settings, SHORT_ID).path)
    folder.mkdir(parents=True)
    low, high = f"{SHORT_ID}_model_low", f"{SHORT_ID}_model_high"
    (folder / f"{low}.obj").write_text(f"mtllib {low}.mtl\nv 0 0 0\nv 1 0 0\nv 0 2 0\n", encoding="utf-8")
    (folder / f"{low}.mtl").write_text(f"newmtl m\nmap_Kd {low}.jpg\n", encoding="utf-8")
    (folder / f"{low}.jpg").write_bytes(b"\xff\xd8 low texture")
    (folder / f"{high}.obj").write_text(f"mtllib {high}.mtl\nv 0 0 0\nv 1 0 0\nv 0 2 0\n", encoding="utf-8")
    (folder / f"{high}.mtl").write_text("newmtl m\n", encoding="utf-8")
    (folder / f"{SHORT_ID}_orthomosaic.tif").write_bytes(b"II*\x00 ortho")
    lay.seal(str(folder))
    row = {"readable_id": SHORT_ID, "site": "MRS", "transect": "T1", "step2_status": "complete",
           "output_location": ""}
    return {"world": made, "lay": lay, "settings": settings, "folder": folder, "row": row, "tmp": tmp_path}


def _approve(world) -> str:
    """Write what the driver's shelve job writes on Approve: the products line and the approval facts."""
    reg = world["world"].registry()
    copy_id = reg.record_copy({"site": "MRS", "transect": "T1", "season_set": "2025_pbl", "short_id": SHORT_ID,
                               "what": "product", "place": PRODUCTS_PLACE,
                               "relative_path": f"TCRMP_3D_products/MRS/MRS_T1/{SHORT_ID}",
                               "check_state": "matched"}, "carousel")
    reg.set_facts(SHORT_ID, "approval", {"approved_by": "LO", "approved_at": "2026-12-25T15:00:00-04:00",
                                         "purpose": "test approval", "shelve_job": "shelve_20261225-150000",
                                         "product_copy": copy_id}, "carousel")
    return copy_id


def _local_row(world) -> dict:
    """The row as a new-places run leaves it: output_location on the local processing place."""
    root = world["lay"].local_stage_folder(world["settings"], "voyager2").place.root
    return dict(world["row"], output_location=f"{root}/voyager2/batch/MRS_T1/MRS_T1_3doutput")


def _old_workbench_row(world, short_id: str = SHORT_ID) -> dict:
    """An old-places timepoint whose output is still on the old Workbench (an old place of kind local),
    not yet deposited on the Shelf, with its delivered model folder there; the row."""
    root = world["lay"].place_named(world["settings"], OLD_WORKBENCH_PLACE).root
    output = Path(root) / "voyager2_stage" / "batch_v2_20261101-000000" / "turn001" / f"{short_id}_3doutput"
    (output / "models" / short_id).mkdir(parents=True)
    (output / "models" / short_id / f"{short_id}.obj").write_text("v 0 0 0\n", encoding="utf-8")
    return dict(world["row"], readable_id=short_id, output_location=str(output))


def _manifest_text(folder: Path) -> str:
    return (folder / "MANIFEST.sha256").read_text(encoding="utf-8")


def test_publish_refuses_unapproved(world, monkeypatch):
    monkeypatch.setattr(sp, "read_sketchfab_token", _never)
    client = StandInClient()

    record = sp.process_survey(_local_row(world), SETTINGS, world["tmp"] / "out", force=False, dry_run=False,
                               timeout_s=60, run=_never, client=client)

    assert record["status"] == "refused"
    assert "approved" in record["reason"] and "ATLAS" in record["reason"]
    assert client.calls == []
    assert registry_client.fact_value(SHORT_ID, "sketchfab_uploaded_at") is None
    assert world["world"].registry().copies_for(short_id=SHORT_ID, what="sketchfab") == []


def test_publish_refuses_approval_facts_without_a_proven_products_copy(world, monkeypatch):
    world["world"].registry().set_facts(SHORT_ID, "approval", {"approved_by": "LO",
                                                               "approved_at": "2026-12-25T15:00:00-04:00"},
                                        "carousel")
    monkeypatch.setattr(sp, "read_sketchfab_token", _never)
    client = StandInClient()

    record = sp.process_survey(_local_row(world), SETTINGS, world["tmp"] / "out", force=False, dry_run=False,
                               timeout_s=60, run=_never, client=client)

    assert record["status"] == "refused"
    assert "products copy" in record["reason"]
    assert client.calls == []


def test_publish_refuses_a_sealed_folder_that_no_longer_matches_its_manifest(world, monkeypatch):
    _approve(world)
    (world["folder"] / f"{SHORT_ID}_model_low.jpg").write_bytes(b"changed")
    monkeypatch.setattr(sp, "read_sketchfab_token", _never)
    client = StandInClient()

    record = sp.process_survey(_local_row(world), SETTINGS, world["tmp"] / "out", force=False, dry_run=False,
                               timeout_s=60, run=_never, client=client)

    assert record["status"] == "refused"
    assert "manifest" in record["reason"]
    assert client.calls == []


def test_publish_records_sketchfab_copy_line(world, monkeypatch):
    product_copy = _approve(world)
    monkeypatch.setattr(sp, "read_sketchfab_token", lambda entry: "test-token-not-real")
    before = _manifest_text(world["folder"])
    client = StandInClient()

    record = sp.process_survey(_local_row(world), SETTINGS, world["tmp"] / "out", force=False, dry_run=False,
                               timeout_s=60, run=_never, client=client)

    assert record["status"] == "published", record["reason"]
    url = f"https://sketchfab.com/3d-models/{UID}"
    assert record["sketchfab_url"] == url
    lines = world["world"].registry().copies_for(short_id=SHORT_ID, what="sketchfab")
    assert len(lines) == 1
    line = lines[0]
    assert line["place"] == "sketchfab" and line["link"] == url and line["relative_path"] == ""
    assert line["site"] == "MRS" and line["transect"] == "T1" and line["status"] == "current"
    assert product_copy in line["note"]
    assert registry_client.fact_value(SHORT_ID, "sketchfab_url") == url
    assert registry_client.fact_value(SHORT_ID, "sketchfab_uid") == UID
    uploaded = [c for c in client.calls if c[0] == "upload"]
    assert len(uploaded) == 1 and uploaded[0][1] == "test-token-not-real"
    assert uploaded[0][2].parent == world["tmp"] / "out" / SHORT_ID
    assert _manifest_text(world["folder"]) == before
    assert world["lay"].check_seal(str(world["folder"])).passed


def test_publish_keeps_the_low_model_build_facts(world, monkeypatch):
    """The faces, texture size and colour check of the low model build stay beside the new link."""
    _approve(world)
    registry_client.facts(SHORT_ID, {"sketchfab_faces": 1000, "sketchfab_texture_px": 64,
                                     "sketchfab_colour_check": "pass"})
    monkeypatch.setattr(sp, "read_sketchfab_token", lambda entry: "test-token-not-real")

    record = sp.process_survey(_local_row(world), SETTINGS, world["tmp"] / "out", force=False, dry_run=False,
                               timeout_s=60, run=_never, client=StandInClient())

    assert record["status"] == "published", record["reason"]
    kept = {key: registry_client.fact_value(SHORT_ID, key) for key in BUILD_FACTS}
    assert {key: str(value) if value is not None else None for key, value in kept.items()} == BUILD_FACTS
    assert registry_client.fact_value(SHORT_ID, "sketchfab_uid") == UID


def test_a_test_timepoint_is_never_published(world, monkeypatch):
    """A timepoint of the test site TEST is built by a dry run only; a real publish is refused before the key."""
    _approve(world)
    monkeypatch.setattr(registry_client._lib(), "is_test_row", lambda row_or_id: row_or_id == SHORT_ID)
    monkeypatch.setattr(sp, "read_sketchfab_token", _never)
    client = StandInClient()

    dry = sp.process_survey(_local_row(world), SETTINGS, world["tmp"] / "out", force=False, dry_run=True,
                            timeout_s=60, run=_never, client=client)
    real = sp.process_survey(_local_row(world), SETTINGS, world["tmp"] / "out", force=True, dry_run=False,
                             timeout_s=60, run=_never, client=client)

    assert dry["status"] == "dry_run", dry["reason"]
    assert real["status"] == "refused"
    assert "test" in real["reason"]
    assert client.calls == []
    assert world["world"].registry().copies_for(short_id=SHORT_ID, what="sketchfab") == []


@pytest.mark.parametrize("force", [False, True])
def test_a_test_timepoint_on_the_old_places_is_never_sent_to_metashape(world, monkeypatch, force):
    """A real run of a TEST timepoint on the old Workbench is refused before the key, the plan and Metashape."""
    test_id = "TEST_T1_2024_pbl"
    row = _old_workbench_row(world, test_id)
    monkeypatch.setattr(sp, "read_sketchfab_token", _never)
    monkeypatch.setattr(run_phase2, "detect_metashape", _never)
    out_root = world["tmp"] / "out"

    record = sp.process_survey(row, SETTINGS, out_root, force=force, dry_run=False, timeout_s=60,
                               run=_never, client=StandInClient())

    assert record["status"] == "refused"
    assert "test" in record["reason"]
    assert not list(out_root.rglob(sp.PLAN_NAME))


def test_a_test_timepoint_on_the_old_places_still_shows_a_dry_run(world, monkeypatch):
    """--dry-run of a TEST timepoint is not refused: it reaches the Metashape stand-in as before."""
    called = {}

    def metashape(command, **_kwargs):
        called["command"] = command
        return subprocess.CompletedProcess(command, 1, "", "stand-in stop")

    monkeypatch.setattr(run_phase2, "detect_metashape", lambda: "/fake/metashape")
    record = sp.process_survey(_old_workbench_row(world, "TEST_T1_2025_pbl"), SETTINGS, world["tmp"] / "out",
                               force=False, dry_run=True, timeout_s=60, run=metashape, client=StandInClient())

    assert record["status"] != "refused", record["reason"]
    assert "command" in called


def test_an_old_places_survey_still_on_the_old_workbench_keeps_its_old_path(world, monkeypatch):
    """An old-places timepoint whose output_location is on the old Workbench is built as before, not refused."""
    called = {}

    def metashape(command, **_kwargs):
        called["command"] = command
        return subprocess.CompletedProcess(command, 1, "", "stand-in stop")

    monkeypatch.setattr(run_phase2, "detect_metashape", lambda: "/fake/metashape")

    record = sp.process_survey(_old_workbench_row(world), SETTINGS, world["tmp"] / "out", force=False,
                               dry_run=True, timeout_s=60, run=metashape, client=StandInClient())

    assert "approved" not in record["reason"], record["reason"]
    assert "command" in called
    assert record["status"] == "failed"


def test_publish_twice_records_one_line_and_uploads_once(world, monkeypatch):
    _approve(world)
    monkeypatch.setattr(sp, "read_sketchfab_token", lambda entry: "test-token-not-real")
    client = StandInClient()
    for _ in range(2):
        sp.process_survey(_local_row(world), SETTINGS, world["tmp"] / "out", force=False, dry_run=False,
                          timeout_s=60, run=_never, client=client)

    assert len([c for c in client.calls if c[0] == "upload"]) == 1
    assert len(world["world"].registry().copies_for(short_id=SHORT_ID, what="sketchfab")) == 1


def test_dry_run_reads_no_keyring(world, monkeypatch):
    _approve(world)
    monkeypatch.setattr(sp, "read_sketchfab_token", _never)
    monkeypatch.setattr(run_phase2, "usable_sketchfab_token", _never)
    client = StandInClient()

    record = sp.process_survey(_local_row(world), SETTINGS, world["tmp"] / "out", force=False, dry_run=True,
                               timeout_s=60, run=_never, client=client)

    assert record["status"] == "dry_run", record["reason"]
    assert client.calls == []
    assert (world["tmp"] / "out" / SHORT_ID / f"{SHORT_ID}{sp.UPLOAD_ZIP_SUFFIX}").is_file()
    assert world["world"].registry().copies_for(short_id=SHORT_ID, what="sketchfab") == []
    assert registry_client.fact_value(SHORT_ID, "sketchfab_uploaded_at") is None


def test_an_old_places_survey_keeps_its_old_path(world, monkeypatch):
    """A survey Voyager 2 finished on the old places, with no product and no approval, is built as before."""
    called = {}

    def metashape(command, **_kwargs):
        called["command"] = command
        return subprocess.CompletedProcess(command, 1, "", "stand-in stop")

    output = world["tmp"] / "old_output"
    (output / "models" / SHORT_ID).mkdir(parents=True)
    (output / "models" / SHORT_ID / f"{SHORT_ID}.obj").write_text("v 0 0 0\n", encoding="utf-8")
    monkeypatch.setattr(run_phase2, "detect_metashape", lambda: "/fake/metashape")
    row = dict(world["row"], output_location=str(output))

    record = sp.process_survey(row, SETTINGS, world["tmp"] / "out", force=False, dry_run=True, timeout_s=60,
                               run=metashape, client=StandInClient())

    assert "command" in called
    assert record["status"] == "failed"


def test_output_root_inside_a_sealed_folder_is_refused(world, monkeypatch):
    _approve(world)
    monkeypatch.setattr(sp, "read_sketchfab_token", _never)
    before = _manifest_text(world["folder"])

    record = sp.process_survey(_local_row(world), SETTINGS, world["folder"] / "inside", force=False,
                               dry_run=True, timeout_s=60, run=_never, client=StandInClient())

    assert record["status"] == "refused"
    assert "sealed" in record["reason"]
    assert not (world["folder"] / "inside").exists()
    assert _manifest_text(world["folder"]) == before


def _flyover_stand_in(seen):
    """A flyover.py stand-in that writes the video and result it is told to, recording the command."""
    def run(command, **_kwargs):
        seen["command"] = command
        out = Path(command[command.index("--out") + 1])
        result = Path(command[command.index("--result-json") + 1])
        out.write_bytes(b"mp4")
        result.write_text('{"frames": 1, "seconds": 1, "source": "model"}', encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "", "")
    return run


def test_flyover_never_writes_into_sealed_folder(world):
    _approve(world)
    before = _manifest_text(world["folder"])
    seen = {}
    out_root = world["tmp"] / "flyover"

    record = fbatch.process_survey(_local_row(world), out_root, "/fake/blender", "/fake/python", 60.0, 1, False,
                                   world["tmp"] / "fetch", run=_flyover_stand_in(seen), altitude_run=_never)

    assert record["status"] == "rendered", record["reason"]
    command = seen["command"]
    assert command[command.index("--model") + 1] == str(world["folder"] / f"{SHORT_ID}_model_high.obj")
    assert "--manifest" not in command
    for flag in ("--out", "--result-json"):
        assert world["folder"] not in Path(command[command.index(flag) + 1]).parents
    assert _manifest_text(world["folder"]) == before
    assert world["lay"].check_seal(str(world["folder"])).passed


def test_flyover_refuses_an_output_folder_inside_a_sealed_folder(world):
    _approve(world)
    before = _manifest_text(world["folder"])

    record = fbatch.process_survey(_local_row(world), world["folder"] / "flyover", "/fake/blender", "/fake/python",
                                   60.0, 1, False, world["tmp"] / "fetch", run=_never, altitude_run=_never)

    assert record["status"] == "refused"
    assert "sealed" in record["reason"]
    assert not (world["folder"] / "flyover").exists()
    assert _manifest_text(world["folder"]) == before


def test_flyover_refuses_unapproved(world):
    record = fbatch.process_survey(_local_row(world), world["tmp"] / "flyover", "/fake/blender", "/fake/python",
                                   60.0, 1, False, world["tmp"] / "fetch", run=_never, altitude_run=_never)

    assert record["status"] == "refused"
    assert "approved" in record["reason"]


def test_flyover_renders_an_old_places_survey_still_on_the_old_workbench(world):
    """The flyover of an old-places timepoint on the old Workbench renders its delivered model, not refused."""
    row = _old_workbench_row(world)
    seen = {}

    record = fbatch.process_survey(row, world["tmp"] / "flyover", "/fake/blender", "/fake/python", 60.0, 1, False,
                                   world["tmp"] / "fetch", run=_flyover_stand_in(seen), altitude_run=_never)

    assert record["status"] == "rendered", record["reason"]
    command = seen["command"]
    model = Path(row["output_location"]) / "models" / SHORT_ID / f"{SHORT_ID}.obj"
    assert command[command.index("--model") + 1] == str(model)


def test_flyover_output_root_follows_the_driver_workbench(tmp_path, monkeypatch):
    monkeypatch.delenv(fbatch.OUTPUT_ENV, raising=False)
    monkeypatch.delenv("VOYAGER2_STAGE_ROOT", raising=False)
    nas = tmp_path.joinpath("root", "modules", "driver", "github_repo", "config", "nas.yaml")
    nas.parent.mkdir(parents=True)
    nas.write_text(f"defaults:\n  workbench_root: {tmp_path / 'bench'}\n", encoding="utf-8")
    monkeypatch.setenv("VICARIUS_ROOT", str(tmp_path / "root"))

    assert fbatch.output_root() == tmp_path / "bench" / "flyover"
