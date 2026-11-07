"""
Module: tests/test_sketchfab_copy_pipeline.py
Purpose: src/sketchfab_copy.py's Metashape-side pipeline (run_sketchfab_copy):
    importModel, copy, decimate, buildUV, buildTexture, the colour check,
    export, zip and publish, wired together against the fake Metashape.
    The colour check's own statistics are proven correct, independent of
    Metashape, in tests/test_sketchfab_colour_check.py; this file proves
    the wiring: real data flows from A to B through the actual calls, is
    written to real files, read back, and gates the zip and the publish
    call exactly as it should, and the temporary chunk never survives.
Inputs: a tiny real OBJ and MTL fixture this file writes per test, with a
    texture page registered through the fake's register_test_image.
Outputs: none outside tmp_path.
Environment: runs under the default test Python
    (/mnt/rip/vicarius_drive/vicarius_ui_os/.venv/bin/python); the fake
    Metashape stands in for the real one, so no card or process is touched.
"""
from __future__ import annotations

import json
import os
import sys
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

CLONE = Path(__file__).resolve().parent.parent
SRC = CLONE / "src"
FAKE = CLONE / "tests" / "fake_metashape"
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(FAKE))

import sketchfab_copy as sc  # noqa: E402
import Metashape as fake_ms  # noqa: E402

READABLE_ID = "MRS_T1_2023ann"
A_FILL = (90, 110, 130)


def write_obj_fixture(folder: Path, readable_id: str, faces: int = 4, texture_fill=A_FILL) -> str:
    """A tiny real OBJ + MTL with `faces` faces and one registered texture page; returns the OBJ path."""
    folder.mkdir(parents=True, exist_ok=True)
    obj_path = folder / f"{readable_id}.obj"
    mtl_path = folder / f"{readable_id}.mtl"
    tif_path = folder / f"{readable_id}.tif"
    lines = ["v 0 0 0", "v 1 0 0", "v 0 1 0"]
    faces_lines = ["f 1 2 3"] * faces
    obj_path.write_text("\n".join(lines + faces_lines) + "\n", encoding="utf-8")
    mtl_path.write_text("newmtl m\nmap_Kd " + tif_path.name + "\n", encoding="utf-8")
    fake_ms.register_test_image(str(tif_path), 8, 8, texture_fill, channels=3, full_scale=255)
    return str(obj_path)


def base_settings(**overrides) -> dict:
    """A validated-shape sketchfab settings block, small and fast for a test."""
    settings = {"enabled": True, "max_faces": 100, "texture_size_px": 64, "max_upload_mb": 200,
               "is_private": True, "is_draft": False, "keyring_entry": "sketchfab_api_key",
               "tags": ["TCRMP", "coral reef"]}
    settings.update(overrides)
    return settings


def base_plan(obj_path: str, output_folder: str, **overrides) -> dict:
    plan = {"readable_id": READABLE_ID, "obj_path": obj_path, "output_folder": output_folder,
           "settings": base_settings(), "publish": True, "title": "MRS T1 2023 Annual",
           "description": "A TCRMP 3D reef survey.", "tags": ["TCRMP"]}
    plan.update(overrides)
    return plan


@pytest.fixture(autouse=True)
def _clear_publish_call(monkeypatch):
    """LAST_PUBLISH_CALL and the token env var never leak between tests."""
    fake_ms.LAST_PUBLISH_CALL = None
    monkeypatch.delenv(sc.SKETCHFAB_TOKEN_ENV, raising=False)
    monkeypatch.delenv("FAKE_MS_SKETCHFAB_SHIFT", raising=False)
    yield
    fake_ms.LAST_PUBLISH_CALL = None


@pytest.fixture(autouse=True)
def _small_render_check(monkeypatch):
    """A small RENDER_IMAGE_PX for every test here: the real default (768) renders three views
    of two models in pure Python on every call that reaches the colour check, which is what a
    real survey needs for a meaningful comparison but is needless weight for this file's own
    four-vertex fixture."""
    monkeypatch.setattr(sc, "RENDER_IMAGE_PX", 48)


def _stub_rest(monkeypatch, uid="abc123"):
    """Stub the REST lookup so a pipeline test never reaches the network."""
    monkeypatch.setattr(sc, "find_uploaded_model", lambda token, title, **kwargs: {"uid": uid})


# -- switched off: no Metashape call at all ------------------------------------------------------

def test_switched_off_touches_no_chunk_and_returns_a_note(tmp_path):
    obj_path = write_obj_fixture(tmp_path / "models" / READABLE_ID, READABLE_ID)
    doc = fake_ms.Document()
    plan = base_plan(obj_path, str(tmp_path / "out"), settings=base_settings(enabled=False))

    result = sc.run_sketchfab_copy(fake_ms, doc, plan)

    assert result["enabled"] is False
    assert "switched off" in result["note"]
    assert doc.chunks == []


# -- a missing delivered OBJ is a note, not a crash -----------------------------------------------

def test_a_missing_obj_is_a_note(tmp_path):
    doc = fake_ms.Document()
    plan = base_plan(str(tmp_path / "nope.obj"), str(tmp_path / "out"))

    result = sc.run_sketchfab_copy(fake_ms, doc, plan)

    assert result["published"] is False
    assert "does not exist" in result["note"]
    assert doc.chunks == []


# -- the temporary chunk never survives, success or failure --------------------------------------

@pytest.mark.parametrize("publish,token", [(True, "tok"), (False, ""), (True, "")])
def test_the_temporary_chunk_is_always_removed(tmp_path, monkeypatch, publish, token):
    if token:
        monkeypatch.setenv(sc.SKETCHFAB_TOKEN_ENV, token)
    _stub_rest(monkeypatch)
    obj_path = write_obj_fixture(tmp_path / "models" / READABLE_ID, READABLE_ID)
    doc = fake_ms.Document()
    plan = base_plan(obj_path, str(tmp_path / "out"), publish=publish)

    sc.run_sketchfab_copy(fake_ms, doc, plan)

    assert doc.chunks == []


# -- the colour-correct path: build, pass, zip, publish -------------------------------------------

def test_a_correct_transfer_passes_zips_and_publishes(tmp_path, monkeypatch):
    monkeypatch.setenv(sc.SKETCHFAB_TOKEN_ENV, "tok-12345")
    _stub_rest(monkeypatch, uid="uid-999")
    obj_path = write_obj_fixture(tmp_path / "models" / READABLE_ID, READABLE_ID)
    doc = fake_ms.Document()
    plan = base_plan(obj_path, str(tmp_path / "out"))

    result = sc.run_sketchfab_copy(fake_ms, doc, plan)

    assert result["colour_check"]["passed"] is True
    assert result["note"] is None
    assert result["published"] is True
    assert result["sketchfab_uid"] == "uid-999"
    assert result["sketchfab_url"].endswith("uid-999")
    assert result["sketchfab_uploaded_at"]
    assert result["faces"] <= base_settings()["max_faces"]
    assert os.path.isfile(result["zip_path"])
    with zipfile.ZipFile(result["zip_path"]) as archive:
        names = sorted(os.path.basename(n) for n in archive.namelist())
        assert names == sorted(os.path.basename(p) for p in result["files"])
        assert any(n.endswith(".obj") for n in names)
        assert any(n.endswith(".mtl") for n in names)
        assert any(n.endswith(".jpg") for n in names)
    assert fake_ms.LAST_PUBLISH_CALL["token"] == "tok-12345"
    assert fake_ms.LAST_PUBLISH_CALL["is_private"] is True
    assert fake_ms.LAST_PUBLISH_CALL["service"] == fake_ms.ServiceType.ServiceSketchfab


def test_the_lookup_floor_run_sketchfab_copy_passes_is_utc_not_the_ast_uploaded_at(tmp_path, monkeypatch):
    """Review R2: run_sketchfab_copy must floor find_uploaded_model's lookup on now_utc_iso(),
    never now_ast_iso() (the same instant sketchfab_uploaded_at carries, with a -04:00 offset
    that reads hours later than the UTC clock Sketchfab's own createdAt uses, which could let a
    republish match an older model of the same title). Capturing the real created_after argument
    the pipeline hands find_uploaded_model, rather than stubbing find_uploaded_model away
    entirely (as _stub_rest does for the other publish tests), is what proves the wiring itself,
    not just that find_uploaded_model behaves once given the right floor."""
    monkeypatch.setenv(sc.SKETCHFAB_TOKEN_ENV, "tok-12345")
    captured = {}

    def fake_find_uploaded_model(token, title, **kwargs):
        captured["created_after"] = kwargs.get("created_after")
        return {"uid": "uid-999"}
    monkeypatch.setattr(sc, "find_uploaded_model", fake_find_uploaded_model)
    obj_path = write_obj_fixture(tmp_path / "models" / READABLE_ID, READABLE_ID)
    doc = fake_ms.Document()
    plan = base_plan(obj_path, str(tmp_path / "out"))

    before = datetime.now(timezone.utc)
    result = sc.run_sketchfab_copy(fake_ms, doc, plan)
    after = datetime.now(timezone.utc)

    assert result["published"] is True
    floor = captured["created_after"]
    assert floor != result["sketchfab_uploaded_at"]  # never the AST string, even as text
    assert floor[-6:] not in ("-04:00", "+00:00")  # no offset suffix, the way createdAt reads
    floor_dt = datetime.strptime(floor, "%Y-%m-%dT%H:%M:%S").replace(tzinfo=timezone.utc)
    assert before - timedelta(seconds=5) <= floor_dt <= after + timedelta(seconds=5)
    assert fake_ms.LAST_PUBLISH_CALL["source_data"] == fake_ms.DataSource.ModelData


def test_building_from_photos_would_be_caught_by_the_colour_check(tmp_path):
    """A sanity check on the fake itself: a buildTexture sourced from images (the path the real
    Sketchfab copy never takes) produces a texture visibly different from A's, so the colour
    check this module runs would refuse it. Exercises the fake's two source paths directly,
    beneath run_sketchfab_copy (which always passes ModelData), to prove the fake can tell them
    apart at all."""
    doc = fake_ms.Document()
    chunk = doc.addChunk()
    obj_path = write_obj_fixture(tmp_path / "models" / READABLE_ID, READABLE_ID)
    chunk.importModel(path=obj_path, format=fake_ms.ModelFormat.ModelFormatOBJ, replace_asset=True)
    model_a = chunk.model
    model_b = model_a.copy()
    chunk.model = model_b
    chunk.buildTexture(texture_size=64, source_data=fake_ms.DataSource.ImagesData, transfer_texture=False)
    out = tmp_path / "b.obj"
    chunk.exportModel(path=str(out), model=model_b.key, format=fake_ms.ModelFormat.ModelFormatOBJ,
                      texture_format=fake_ms.ImageFormat.ImageFormatJPEG, save_texture=True)
    b_jpg = str(out)[:-4] + ".jpg"
    a_tif = str(tmp_path / "models" / READABLE_ID / f"{READABLE_ID}.tif")
    check = sc.compare_exported_colour(fake_ms, [a_tif], b_jpg)
    assert check["passed"] is False


def test_a_drifted_transfer_fails_the_colour_check_and_is_never_published(tmp_path, monkeypatch):
    monkeypatch.setenv(sc.SKETCHFAB_TOKEN_ENV, "tok")
    monkeypatch.setenv("FAKE_MS_SKETCHFAB_SHIFT", "Chunk 1")   # the first chunk addChunk() mints in a fresh doc
    _stub_rest(monkeypatch)
    obj_path = write_obj_fixture(tmp_path / "models" / READABLE_ID, READABLE_ID)
    doc = fake_ms.Document()
    plan = base_plan(obj_path, str(tmp_path / "out"))

    result = sc.run_sketchfab_copy(fake_ms, doc, plan)

    assert result["colour_check"]["passed"] is False
    assert "colour check failed" in result["note"]
    assert result["published"] is False
    assert result["zip_path"] is None
    assert fake_ms.LAST_PUBLISH_CALL is None
    # Review D2: a failed colour check must leave no deliverable zip on disk at all, not merely
    # an unset zip_path in the returned result.
    expected_zip = os.path.join(str(tmp_path / "out"), "sketchfab", READABLE_ID, f"{READABLE_ID}_sketchfab.zip")
    assert not os.path.exists(expected_zip)


def test_a_zip_from_an_earlier_passing_build_does_not_survive_a_later_failed_check(tmp_path, monkeypatch):
    """Review N1's own reproduction: a first run passes and zips; a later run in the same output
    folder (the same survey rebuilt: a later Voyager 2 turn, or the retroactive tool rerun by
    hand) drifts and fails its check. The zip from the earlier, passing run must not still be on
    disk afterward: a deliverable zip at this path is supposed to be proof the colour check that
    is beside it passed, and before this fix it was not."""
    monkeypatch.setenv(sc.SKETCHFAB_TOKEN_ENV, "tok")
    _stub_rest(monkeypatch)
    obj_path = write_obj_fixture(tmp_path / "models" / READABLE_ID, READABLE_ID)
    out = str(tmp_path / "out")
    expected_zip = os.path.join(out, "sketchfab", READABLE_ID, f"{READABLE_ID}_sketchfab.zip")

    first_doc = fake_ms.Document()
    first_result = sc.run_sketchfab_copy(fake_ms, first_doc, base_plan(obj_path, out))
    assert first_result["published"] is True
    assert os.path.isfile(expected_zip)  # the earlier, passing run's own zip

    monkeypatch.setenv("FAKE_MS_SKETCHFAB_SHIFT", "Chunk 1")  # a fresh doc's first chunk again
    second_doc = fake_ms.Document()
    second_result = sc.run_sketchfab_copy(fake_ms, second_doc, base_plan(obj_path, out))

    assert second_result["colour_check"]["passed"] is False
    assert second_result["published"] is False
    assert not os.path.exists(expected_zip)


def test_a_drifted_transfer_still_writes_the_colour_check_record_next_to_the_outputs(tmp_path, monkeypatch):
    """Review Note J: the comparison is written to <id>_colour_check.json beside the outputs,
    whether the check passed or not, so a person can see why a survey was refused."""
    monkeypatch.setenv("FAKE_MS_SKETCHFAB_SHIFT", "Chunk 1")
    obj_path = write_obj_fixture(tmp_path / "models" / READABLE_ID, READABLE_ID)
    doc = fake_ms.Document()
    plan = base_plan(obj_path, str(tmp_path / "out"), publish=False)

    result = sc.run_sketchfab_copy(fake_ms, doc, plan)

    assert result["colour_check"]["passed"] is False
    check_path = os.path.join(str(tmp_path / "out"), "sketchfab", READABLE_ID, f"{READABLE_ID}_colour_check.json")
    assert os.path.isfile(check_path)
    with open(check_path, encoding="utf-8") as handle:
        on_disk = json.load(handle)
    assert on_disk["passed"] is False
    assert on_disk == result["colour_check"]


# -- the render check is the gate; the texel histogram is kept as information only (docs/adr/0008) -

def test_a_failing_texel_histogram_never_refuses_a_passing_render_check(tmp_path, monkeypatch):
    """Review's own finding: the texel-weighted histogram can refuse a survey the rendered
    appearance in fact matches (biased by how each UV layout spends its texels). Forcing a
    failing texel_histogram here, with the render check otherwise passing unshifted, proves the
    overall verdict follows the render check alone."""
    monkeypatch.setenv(sc.SKETCHFAB_TOKEN_ENV, "tok")
    _stub_rest(monkeypatch)
    failing_texel = {"passed": False, "reasons": ["channel r: mean differs by 80.0 levels (over 2.0)"]}
    monkeypatch.setattr(sc, "compare_exported_colour", lambda *a, **k: failing_texel)
    obj_path = write_obj_fixture(tmp_path / "models" / READABLE_ID, READABLE_ID)
    doc = fake_ms.Document()
    plan = base_plan(obj_path, str(tmp_path / "out"))

    result = sc.run_sketchfab_copy(fake_ms, doc, plan)

    assert result["colour_check"]["passed"] is True
    assert result["colour_check"]["texel_histogram"] == failing_texel
    assert result["published"] is True
    assert os.path.isfile(result["zip_path"])


def test_a_passing_texel_histogram_never_saves_a_failing_render_check(tmp_path, monkeypatch):
    """The other half of the same guarantee: a passing texel_histogram must never let a failing
    render_check through."""
    monkeypatch.setenv(sc.SKETCHFAB_TOKEN_ENV, "tok")
    _stub_rest(monkeypatch)
    failing_render = {"passed": False, "reasons": ["top_down view, channel r: mean differs by 80.0 levels "
                                                   "(over 2.0)"], "views": []}
    monkeypatch.setattr(sc, "compare_rendered_views", lambda *a, **k: failing_render)
    obj_path = write_obj_fixture(tmp_path / "models" / READABLE_ID, READABLE_ID)
    doc = fake_ms.Document()
    plan = base_plan(obj_path, str(tmp_path / "out"))

    result = sc.run_sketchfab_copy(fake_ms, doc, plan)

    assert result["colour_check"]["passed"] is False
    assert result["colour_check"]["texel_histogram"]["passed"] is True
    assert result["published"] is False
    assert result["zip_path"] is None


def test_the_written_record_carries_both_the_render_check_and_the_texel_histogram(tmp_path, monkeypatch):
    monkeypatch.setenv(sc.SKETCHFAB_TOKEN_ENV, "tok")
    _stub_rest(monkeypatch)
    obj_path = write_obj_fixture(tmp_path / "models" / READABLE_ID, READABLE_ID)
    doc = fake_ms.Document()
    plan = base_plan(obj_path, str(tmp_path / "out"))

    result = sc.run_sketchfab_copy(fake_ms, doc, plan)

    check = result["colour_check"]
    assert check["passed"] is check["render_check"]["passed"]
    assert check["reasons"] == check["render_check"]["reasons"]
    assert {"top_down", "oblique_a", "oblique_b"} == {v["name"] for v in check["render_check"]["views"]}
    assert "texel_histogram" in check and "channels" in check["texel_histogram"]


# -- D3: every exception this module can foresee, and some it cannot, are caught -------------------

def test_an_unanticipated_metashape_error_is_caught_and_still_removes_the_chunk(tmp_path, monkeypatch):
    """A fake chunk whose decimateModel raises an ordinary RuntimeError, the kind a real Metashape
    call might raise for a reason this module never anticipated: run_sketchfab_copy must still
    return a result (never propagate), with "error" set, and the temporary chunk still removed."""
    obj_path = write_obj_fixture(tmp_path / "models" / READABLE_ID, READABLE_ID)
    doc = fake_ms.Document()
    plan = base_plan(obj_path, str(tmp_path / "out"))
    real_decimate = fake_ms.Chunk.decimateModel

    def boom(self, *args, **kwargs):
        raise RuntimeError("an unanticipated Metashape failure")

    monkeypatch.setattr(fake_ms.Chunk, "decimateModel", boom)
    try:
        result = sc.run_sketchfab_copy(fake_ms, doc, plan)
    finally:
        monkeypatch.setattr(fake_ms.Chunk, "decimateModel", real_decimate)

    assert result["error"] is not None
    assert "an unanticipated Metashape failure" in result["error"]
    assert doc.chunks == []


def test_a_publishdata_failure_is_caught_as_an_error_not_a_crash(tmp_path, monkeypatch):
    """publishData refusing a token, or failing on the network, raises inside Metashape; this
    must come back as result["error"], not propagate out of run_sketchfab_copy (review D3)."""
    monkeypatch.setenv(sc.SKETCHFAB_TOKEN_ENV, "tok")
    obj_path = write_obj_fixture(tmp_path / "models" / READABLE_ID, READABLE_ID)
    doc = fake_ms.Document()
    plan = base_plan(obj_path, str(tmp_path / "out"))

    def boom(self, *args, **kwargs):
        raise RuntimeError("Sketchfab refused the upload")

    monkeypatch.setattr(fake_ms.Chunk, "publishData", boom)

    result = sc.run_sketchfab_copy(fake_ms, doc, plan)

    assert result["error"] is not None
    assert "Sketchfab refused the upload" in result["error"]
    assert result["published"] is False
    assert doc.chunks == []


# -- publish gating: dry run and a missing token --------------------------------------------------

def test_publish_false_builds_and_checks_but_never_calls_publishdata(tmp_path, monkeypatch):
    monkeypatch.setenv(sc.SKETCHFAB_TOKEN_ENV, "tok")  # present, but publish=False must still skip it
    obj_path = write_obj_fixture(tmp_path / "models" / READABLE_ID, READABLE_ID)
    doc = fake_ms.Document()
    plan = base_plan(obj_path, str(tmp_path / "out"), publish=False)

    result = sc.run_sketchfab_copy(fake_ms, doc, plan)

    assert result["published"] is False
    assert "not published" in result["note"]
    assert fake_ms.LAST_PUBLISH_CALL is None
    assert os.path.isfile(result["zip_path"])  # built and checked regardless


def test_no_token_in_the_environment_skips_publish_with_a_note(tmp_path):
    obj_path = write_obj_fixture(tmp_path / "models" / READABLE_ID, READABLE_ID)
    doc = fake_ms.Document()
    plan = base_plan(obj_path, str(tmp_path / "out"))

    result = sc.run_sketchfab_copy(fake_ms, doc, plan)

    assert result["published"] is False
    assert sc.SKETCHFAB_TOKEN_ENV in result["note"]
    assert fake_ms.LAST_PUBLISH_CALL is None


# -- the zip-size retry: at most 3 tries, calibrated against the fake's own measured sizes --------

def test_zip_oversized_on_every_try_is_refused_after_three_tries(tmp_path):
    obj_path = write_obj_fixture(tmp_path / "models" / READABLE_ID, READABLE_ID, faces=50)
    doc = fake_ms.Document()
    tiny_cap = 0.000001  # smaller than any non-empty zip could ever be
    # max_faces well above MIN_RETRY_FACE_COUNT so _retry_face_counts actually proposes all
    # three tries, rather than stopping early because a smaller candidate hit the floor.
    plan = base_plan(obj_path, str(tmp_path / "out"),
                     settings=base_settings(max_faces=100_000, max_upload_mb=tiny_cap))

    result = sc.run_sketchfab_copy(fake_ms, doc, plan)

    assert result["published"] is False
    assert "over the" in result["note"] and "MB limit" in result["note"]
    assert result["retries"] == sc.ZIP_SIZE_RETRY_MAX_TRIES - 1


def test_zip_too_big_at_full_size_but_fitting_after_one_retry_succeeds(tmp_path, monkeypatch):
    """Calibrated against the fake's own measured sizes (never a guessed compression ratio): build
    once at max_faces and once at the first retry's smaller face count, then set max_upload_mb
    strictly between the two measured zip sizes, so the pipeline must retry exactly once and
    then succeed."""
    monkeypatch.setenv(sc.SKETCHFAB_TOKEN_ENV, "tok")
    _stub_rest(monkeypatch)
    big_faces = 20000
    small_faces = int(big_faces * sc.ZIP_SIZE_RETRY_FACE_FACTOR)

    def zip_bytes_at(face_count: int, tag: str) -> int:
        calib_dir = tmp_path / f"calib_{tag}"
        obj = write_obj_fixture(calib_dir / "models" / READABLE_ID, READABLE_ID, faces=face_count)
        calib_doc = fake_ms.Document()
        calib_chunk = calib_doc.addChunk()
        calib_chunk.importModel(path=obj, format=fake_ms.ModelFormat.ModelFormatOBJ, replace_asset=True)
        model_a = calib_chunk.model
        work = calib_dir / "work"
        work.mkdir(parents=True, exist_ok=True)
        variant = sc._build_variant(fake_ms, calib_chunk, model_a, base_settings(max_faces=face_count),
                                    face_count, str(work), READABLE_ID)
        _zip_path, zip_bytes = sc._zip_variant(variant)
        return zip_bytes

    big_zip_bytes = zip_bytes_at(big_faces, "big")
    small_zip_bytes = zip_bytes_at(small_faces, "small")
    assert small_zip_bytes < big_zip_bytes, "the calibration needs a real size difference to test against"
    cap_mb = (big_zip_bytes + small_zip_bytes) / 2 / 1_000_000

    obj_path = write_obj_fixture(tmp_path / "models" / READABLE_ID, READABLE_ID, faces=big_faces)
    doc = fake_ms.Document()
    plan = base_plan(obj_path, str(tmp_path / "out"),
                     settings=base_settings(max_faces=big_faces, max_upload_mb=cap_mb))

    result = sc.run_sketchfab_copy(fake_ms, doc, plan)

    assert result["retries"] == 1
    assert result["published"] is True
    assert result["zip_bytes"] <= cap_mb * 1_000_000


def test_retry_face_counts_are_strictly_decreasing_and_at_most_three():
    counts = sc._retry_face_counts(1_000_000)
    assert len(counts) <= sc.ZIP_SIZE_RETRY_MAX_TRIES
    assert counts[0] == 1_000_000
    assert all(b < a for a, b in zip(counts, counts[1:]))
    assert all(c >= sc.MIN_RETRY_FACE_COUNT for c in counts)


def test_retry_face_counts_never_retries_below_the_floor_twice():
    """A model near MIN_RETRY_FACE_COUNT stops proposing new tries once a candidate would not
    actually shrink further (the floor was already reached)."""
    counts = sc._retry_face_counts(sc.MIN_RETRY_FACE_COUNT + 1)
    assert len(counts) <= 2


# -- the token never reaches a written file --------------------------------------------------------

def test_the_token_never_appears_in_any_file_this_module_writes(tmp_path, monkeypatch):
    secret = "sk_live_not_a_real_token_9f8e7d6c5b4a"
    monkeypatch.setenv(sc.SKETCHFAB_TOKEN_ENV, secret)
    _stub_rest(monkeypatch)
    obj_path = write_obj_fixture(tmp_path / "models" / READABLE_ID, READABLE_ID)
    out_root = tmp_path / "out"
    doc = fake_ms.Document()
    plan = base_plan(obj_path, str(out_root))

    sc.run_sketchfab_copy(fake_ms, doc, plan)

    scanned = 0
    for root, _dirs, files in os.walk(out_root):
        for name in files:
            scanned += 1
            path = os.path.join(root, name)
            try:
                content = Path(path).read_bytes()
            except OSError:
                continue
            assert secret.encode() not in content, f"the token appeared in {path}"
    assert scanned > 0  # the walk actually looked at something
