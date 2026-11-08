"""
Module: tests/test_sketchfab_step.py
Purpose: step2_export.py's own wiring of the Sketchfab copy step, as
    opposed to the copy's real build (tests/test_sketchfab_copy_pipeline.py
    for the Metashape pipeline against the fake, tests/test_sketchfab_colour_check.py
    for the pure statistics). Covered here: run_chunk runs sketchfab after
    model_export and colour_correction; sketchfab.enabled false leaves a
    turn indistinguishable from one that never had the step (no run_step
    call, no stage event, no note, step_sketchfab itself never reached);
    any failure, anticipated or not, comes back as a note on the step,
    never a raised ChunkFailed (review R1: an outcome carrying "error" but
    no "note" of its own, the shape run_sketchfab_copy's own catch-all
    (review D3) returns, must still become a note here, or run_step's own
    note-surfacing, which reads only "note", never learns of it); a
    verified record is reused on resume.
Inputs: folders made under pytest's tmp_path; one test needs the fake
    Metashape module and a tiny real OBJ/MTL/texture fixture, built the
    same way tests/test_sketchfab_copy_pipeline.py does, to drive a real
    publishData failure all the way through run_chunk.
Outputs: none outside tmp_path.
Environment: every test but one needs no Metashape, real or fake; runs
    under the default test Python
    (/mnt/rip/vicarius_drive/vicarius_ui_os/.venv/bin/python).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

CLONE = Path(__file__).resolve().parents[1]
SRC = CLONE / "src"
FAKE = CLONE / "tests" / "fake_metashape"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(FAKE))

import params as params_module  # noqa: E402
import sketchfab_copy as sketchfab_copy_module  # noqa: E402
import step2_export  # noqa: E402
import Metashape as fake_ms  # noqa: E402

READABLE_ID = "MRS_T1_2024ann"
MODEL_EXPORT = {"path": "/x/models/MRS_T1_2024ann/MRS_T1_2024ann.obj", "files": {}}


def write_obj_fixture(folder: Path, readable_id: str) -> str:
    """A tiny real OBJ + MTL with one registered texture page; returns the OBJ path. Mirrors
    tests/test_sketchfab_copy_pipeline.py's own helper, kept local so this file stays
    self-contained and needs the fake Metashape only for the one test that calls this."""
    folder.mkdir(parents=True, exist_ok=True)
    obj_path = folder / f"{readable_id}.obj"
    mtl_path = folder / f"{readable_id}.mtl"
    tif_path = folder / f"{readable_id}.tif"
    obj_path.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")
    mtl_path.write_text("newmtl m\nmap_Kd " + tif_path.name + "\n", encoding="utf-8")
    fake_ms.register_test_image(str(tif_path), 8, 8, (90, 110, 130), channels=3, full_scale=255)
    return str(obj_path)


def make_exporter(tmp_path: Path, run_kind: str = "driver", **sketchfab_overrides) -> step2_export.Exporter:
    """A minimal real Exporter over a real output folder, sketchfab overridden for the test."""
    full_params, _version = params_module.load()
    full_params["sketchfab"] = dict(full_params["sketchfab"], **sketchfab_overrides)
    output = tmp_path / "MRS_T1_3doutput"
    output.mkdir(parents=True, exist_ok=True)
    return step2_export.Exporter(ms=None, plan={"params": full_params, "output_folder": str(output),
                                               "run_kind": run_kind})


# -- run_chunk's ordering ---------------------------------------------------------------------------

def test_sketchfab_runs_after_model_export_and_colour_correction(tmp_path):
    exporter = make_exporter(tmp_path, enabled=True)
    order = []

    def record_call(name, extra=None):
        def step(*_args, **_kwargs):
            order.append(name)
            return dict(extra or {}, files={})
        return step

    exporter.build_dem = lambda *a, **k: None
    exporter.save_working_copy = lambda: None
    exporter.step_dem = record_call("dem_export")
    exporter.step_ortho = record_call("ortho", {"path": "ortho.tif", "resolution_m": 0.001, "width_px": 10,
                                                "height_px": 10, "tfw": "x.tfw"})
    exporter.step_model = record_call("model_export")
    exporter.step_colour_correction = record_call("colour_correction")
    exporter.step_sketchfab = record_call("sketchfab")
    exporter.step_markers = record_call("markers")
    exporter.step_report = record_call("report")
    exporter.step_manual_edit_report = record_call("manual_edit_report")
    exporter.step_preview = record_call("preview")

    exporter.run_chunk(READABLE_ID, chunk=None, scan={"photos_missing": 0}, mode="fresh")

    assert order.index("colour_correction") < order.index("sketchfab") < order.index("markers")


def test_sketchfab_still_runs_when_photos_are_missing_and_no_orthomosaic_was_built(tmp_path):
    """Unlike the flyover (which needs the orthomosaic), the Sketchfab copy only needs the
    delivered OBJ, so it runs even on a chunk whose orthomosaic was never built; the chunk
    still ultimately fails for the missing-photos reason, but sketchfab was reached first."""
    exporter = make_exporter(tmp_path, enabled=True)
    order = []

    def record_call(name):
        def step(*_args, **_kwargs):
            order.append(name)
            return {"files": {}}
        return step

    exporter.build_dem = lambda *a, **k: None
    exporter.save_working_copy = lambda: None
    exporter.step_dem = record_call("dem_export")
    exporter.step_model = record_call("model_export")
    exporter.step_colour_correction = record_call("colour_correction")
    exporter.step_sketchfab = record_call("sketchfab")
    exporter.step_markers = record_call("markers")
    exporter.step_report = record_call("report")
    exporter.step_manual_edit_report = record_call("manual_edit_report")

    try:
        exporter.run_chunk(READABLE_ID, chunk=None, scan={"photos_missing": 3, "first_missing_photo": "a.jpg"},
                           mode="fresh")
        raised = False
    except step2_export.ChunkFailed:
        raised = True
    assert raised, "a chunk with no orthomosaic still fails the turn for that reason"
    assert "sketchfab" in order


# -- step_sketchfab's own orchestration: never a ChunkFailed ----------------------------------------

def test_disabled_sketchfab_returns_a_note(tmp_path):
    exporter = make_exporter(tmp_path, enabled=False)
    record = exporter.step_sketchfab(READABLE_ID, MODEL_EXPORT)
    assert record["published"] is False
    assert "switched off" in record["note"]


def test_a_missing_delivered_obj_is_a_note_never_a_raise(tmp_path):
    exporter = make_exporter(tmp_path, enabled=True)
    record = exporter.step_sketchfab(READABLE_ID, {"path": str(tmp_path / "nope.obj")})
    assert record["published"] is False
    assert "does not exist" in record["note"]


def test_an_excluded_season_returns_a_note_without_ever_building_anything(tmp_path, monkeypatch):
    """Review T20261107: the exclusion is hardcoded (flyover.SKETCHFAB_EXCLUDED_SEASONS), never
    a setting any more, so this uses a readable id whose own season token (2023ann) is one of
    the two it names directly, rather than READABLE_ID (2024ann, not excluded; see
    test_a_season_not_excluded_still_builds_normally below) or an inert settings override."""
    excluded_id = "MRS_T1_2023ann"
    exporter = make_exporter(tmp_path, enabled=True)

    def must_not_run(ms, doc, plan):
        raise AssertionError("run_sketchfab_copy must not run for a season flyover.SKETCHFAB_EXCLUDED_SEASONS excludes")
    monkeypatch.setattr(sketchfab_copy_module, "run_sketchfab_copy", must_not_run)

    record = exporter.step_sketchfab(excluded_id, dict(MODEL_EXPORT, path="/x/models/MRS_T1_2023ann/MRS_T1_2023ann.obj"))

    assert record["enabled"] is True
    assert record["published"] is False
    assert "2023ann" in record["note"]
    assert "excluded from Sketchfab" in record["note"]


def test_a_season_not_excluded_still_builds_normally(tmp_path, monkeypatch):
    """READABLE_ID's own season (2024ann) is not one of flyover.SKETCHFAB_EXCLUDED_SEASONS's two
    tokens (2023ann, 2024_pbl), so the step must still reach run_sketchfab_copy."""
    exporter = make_exporter(tmp_path, enabled=True)
    captured = {}

    def fake_run_sketchfab_copy(ms, doc, plan):
        captured["ran"] = True
        return {"published": False, "files": {}, "note": "stubbed"}
    monkeypatch.setattr(sketchfab_copy_module, "run_sketchfab_copy", fake_run_sketchfab_copy)

    exporter.step_sketchfab(READABLE_ID, MODEL_EXPORT)

    assert captured.get("ran") is True


def test_an_unanticipated_failure_inside_the_pipeline_is_still_only_a_note(tmp_path):
    """model_export carrying no "path" at all (a shape step_model never actually produces) makes
    sketchfab_copy.run_sketchfab_copy receive obj_path=None, which os.path.isfile raises a
    TypeError on; step_sketchfab's own broad catch must still turn that into a note, proving the
    guarantee holds even for a bug this module's own author did not anticipate."""
    exporter = make_exporter(tmp_path, enabled=True)
    record = exporter.step_sketchfab(READABLE_ID, {})
    assert record["published"] is False
    assert "failed unexpectedly" in record["note"]


# -- step_sketchfab builds the title and description from scan, not a fixed string -----------------

def test_the_plan_s_title_and_description_are_built_from_scan(tmp_path, monkeypatch):
    """Review: the plan's title and description used to be a fixed readable_id and a one-line
    constant; now they come from sketchfab_metadata, fed scan's own scale error and coverage
    (self.plan carries neither original_videos nor the site code table, so the title falls back
    to the bare site code and the description leaves out the filmed date; see step_sketchfab's
    own docstring)."""
    exporter = make_exporter(tmp_path, enabled=True)
    captured = {}

    def fake_run_sketchfab_copy(ms, doc, plan):
        captured["plan"] = plan
        return {"published": False, "files": {}, "note": "stubbed"}
    monkeypatch.setattr(sketchfab_copy_module, "run_sketchfab_copy", fake_run_sketchfab_copy)

    scan = {"scale_error_pct": 0.6, "scale_error_mm": 4.5,
           "scan_area_m2": 15.1, "scan_extent": [-5.07, 1.71, -1.03, 5.95, 2.99, 0.81]}
    exporter.step_sketchfab(READABLE_ID, MODEL_EXPORT, scan)

    assert captured["plan"]["title"] == "MRS T1 TCRMP, 2024 Annual"
    description = captured["plan"]["description"]
    assert "a scale error of 4.5 mm (0.60% of scale-bar length)" in description
    assert "15.1 m² of reef surface" in description
    assert " on " not in description.split(" during its")[0]  # no original_videos to read a date from


def test_step_sketchfab_with_no_scan_at_all_still_builds_a_plan(tmp_path, monkeypatch):
    """scan defaults to {} (test_sketchfab_step.py's own existing calls never pass one); the
    description is then just the constant lines, never a crash on a missing dict."""
    exporter = make_exporter(tmp_path, enabled=True)
    captured = {}

    def fake_run_sketchfab_copy(ms, doc, plan):
        captured["plan"] = plan
        return {"published": False, "files": {}, "note": "stubbed"}
    monkeypatch.setattr(sketchfab_copy_module, "run_sketchfab_copy", fake_run_sketchfab_copy)

    exporter.step_sketchfab(READABLE_ID, MODEL_EXPORT)

    assert captured["plan"]["title"] == "MRS T1 TCRMP, 2024 Annual"
    assert "See https://vitcrmp.org and https://vicarlab.org for more." in captured["plan"]["description"]


# -- review R1: a Metashape error run_sketchfab_copy itself caught (review D3) still becomes a note -

def test_a_refused_upload_through_run_chunk_leaves_a_note_on_the_chunk(tmp_path, monkeypatch):
    """Reproduces the review's own scenario: publishData raises "Upload failed: 401 Unauthorized"
    (a refused token, here any ordinary exception stands in); run_sketchfab_copy's own catch-all
    (review D3) turns that into result["error"] with "note" left untouched. Driven through the
    real run_chunk/run_step/step_sketchfab wiring (every other step stubbed, matching
    test_sketchfab_runs_after_model_export_and_colour_correction's own pattern), the chunk's own
    notes list, and the "note" event run_step emits, must both carry this failure; before the R1
    fix neither did, and the only event reaching the console was the "sketchfab" stage."""
    monkeypatch.setattr(sketchfab_copy_module, "RENDER_IMAGE_PX", 48)  # the render check's own, not texture_size_px
    exporter = make_exporter(tmp_path, enabled=True, max_faces=100, texture_size_px=64)
    obj_path = write_obj_fixture(tmp_path / "models" / READABLE_ID, READABLE_ID)
    exporter.ms = fake_ms
    exporter.doc = fake_ms.Document()
    monkeypatch.setenv(sketchfab_copy_module.SKETCHFAB_TOKEN_ENV, "tok-not-real")

    def boom(self, *args, **kwargs):
        raise RuntimeError("Upload failed: 401 Unauthorized")
    monkeypatch.setattr(fake_ms.Chunk, "publishData", boom)

    def record_call(name, extra=None):
        def step(*_args, **_kwargs):
            return dict(extra or {}, files={})
        return step

    exporter.build_dem = lambda *a, **k: None
    exporter.save_working_copy = lambda: None
    exporter.step_dem = record_call("dem_export")
    exporter.step_ortho = record_call("ortho", {"path": "ortho.tif", "resolution_m": 0.001, "width_px": 10,
                                                "height_px": 10, "tfw": "x.tfw"})
    exporter.step_model = record_call("model_export", {"path": obj_path})
    exporter.step_colour_correction = record_call("colour_correction")
    exporter.step_markers = record_call("markers")
    exporter.step_report = record_call("report")
    exporter.step_manual_edit_report = record_call("manual_edit_report")
    exporter.step_preview = record_call("preview")
    events_seen = []
    monkeypatch.setattr(step2_export.events, "emit",
                        lambda kind, **kw: events_seen.append((kind, kw)))

    result = exporter.run_chunk(READABLE_ID, chunk=None, scan={"photos_missing": 0}, mode="fresh")

    assert any("Upload failed: 401 Unauthorized" in note for note in result["notes"])
    note_events = [kw["text"] for kind, kw in events_seen if kind == "note"]
    assert any("Upload failed: 401 Unauthorized" in text for text in note_events)


# -- review Note F: a test run never publishes ------------------------------------------------------

def _capture_plan(monkeypatch):
    """Stub sketchfab_copy.run_sketchfab_copy to capture the plan step_sketchfab built it, rather
    than running the real pipeline (which needs a real OBJ, MTL and texture page, covered
    end to end in tests/test_sketchfab_copy_pipeline.py; this file's own concern is the plan
    step_sketchfab hands it, not the build itself)."""
    captured = {}

    def fake_run_sketchfab_copy(ms, doc, plan):
        captured["plan"] = plan
        return {"published": False, "faces": None, "files": {}, "note": "stub"}

    monkeypatch.setattr(step2_export.sketchfab_copy, "run_sketchfab_copy", fake_run_sketchfab_copy)
    return captured


def test_a_test_run_never_publishes_even_when_sketchfab_is_otherwise_ready(tmp_path, monkeypatch):
    """A test run (run_kind="test") still builds and checks, but must never add a model to the
    real Sketchfab account, regardless of sketchfab.enabled or the OBJ's own state."""
    exporter = make_exporter(tmp_path, run_kind="test", enabled=True)
    captured = _capture_plan(monkeypatch)

    exporter.step_sketchfab(READABLE_ID, MODEL_EXPORT)

    assert captured["plan"]["publish"] is False


def test_a_driver_run_is_allowed_to_publish(tmp_path, monkeypatch):
    """The other half of the same check: a driver run (run_kind="driver", what a real Voyager 2
    turn always carries) still sets publish=True, so the fix does not disable publishing
    altogether."""
    exporter = make_exporter(tmp_path, run_kind="driver", enabled=True)
    captured = _capture_plan(monkeypatch)

    exporter.step_sketchfab(READABLE_ID, MODEL_EXPORT)

    assert captured["plan"]["publish"] is True


def test_a_plan_with_no_recognised_run_kind_fails_safe_toward_never_publishing(tmp_path, monkeypatch):
    """A plan naming neither "driver" nor "test" (missing, blank, or a future value this build
    does not know about) must never be read as license to publish."""
    exporter = make_exporter(tmp_path, enabled=True)
    exporter.plan.pop("run_kind", None)
    captured = _capture_plan(monkeypatch)

    exporter.step_sketchfab(READABLE_ID, MODEL_EXPORT)

    assert captured["plan"]["publish"] is False


def test_a_successful_record_lets_a_later_resume_skip_rebuilding(tmp_path):
    """product_ok sees the recorded files at their recorded size, so run_step reuses the record."""
    exporter = make_exporter(tmp_path, enabled=True)
    obj = tmp_path / "x.obj"
    obj.write_text("v 0 0 0\n", encoding="utf-8")
    first = {"enabled": True, "published": True, "note": None, "files": {str(obj): obj.stat().st_size},
            "faces": 100, "zip_path": None, "colour_check": {"passed": True}}

    def must_not_be_called(*_a, **_k):
        raise AssertionError("a verified Sketchfab copy must not be rebuilt")

    exporter.step_sketchfab = must_not_be_called
    first["ok"] = True
    assert exporter.product_ok(first) is True
    result = {"steps": {"sketchfab": first}}
    record = exporter.run_step(result, "sketchfab", READABLE_ID, must_not_be_called, mode="ours")
    assert record is first


# -- the setting off leaves no trace at all, the same guarantee flyover keeps ------------------------

def test_with_sketchfab_disabled_run_chunk_emits_no_sketchfab_event_at_all(tmp_path, monkeypatch):
    exporter = make_exporter(tmp_path, enabled=False)
    seen = []
    monkeypatch.setattr(step2_export.events, "emit", lambda kind, **kw: seen.append((kind, kw)))

    def record_call(name, extra=None):
        def step(*_args, **_kwargs):
            return dict(extra or {}, files={})
        return step

    def must_not_be_called(*_a, **_k):
        raise AssertionError("step_sketchfab must never run while sketchfab.enabled is false")

    exporter.build_dem = lambda *a, **k: None
    exporter.save_working_copy = lambda: None
    exporter.step_dem = record_call("dem_export")
    exporter.step_ortho = record_call("ortho", {"path": "ortho.tif", "resolution_m": 0.001, "width_px": 10,
                                                "height_px": 10, "tfw": "x.tfw"})
    exporter.step_model = record_call("model_export")
    exporter.step_colour_correction = record_call("colour_correction")
    exporter.step_sketchfab = must_not_be_called
    exporter.step_markers = record_call("markers")
    exporter.step_report = record_call("report")
    exporter.step_manual_edit_report = record_call("manual_edit_report")
    exporter.step_preview = record_call("preview")

    exporter.run_chunk(READABLE_ID, chunk=None, scan={"photos_missing": 0}, mode="fresh")

    stages = [kw["stage"] for kind, kw in seen if kind == "stage"]
    assert "sketchfab" not in stages
    assert not any(kind == "note" for kind, _kw in seen)


def test_sketchfab_enabled_by_default_in_the_module_defaults():
    """Lauren's own ruling: "You MUST add the sketchfab upload to V2 and implement it... don't
    make it private. Public, but no download." Every other test above builds its own params
    dict and sets sketchfab.enabled explicitly, so this is the one place the real module
    default itself is checked (test_sketchfab_default.py's own concern in full)."""
    values = params_module.load()[0]
    assert values["sketchfab"]["enabled"] is True
    assert values["sketchfab"]["is_private"] is False
