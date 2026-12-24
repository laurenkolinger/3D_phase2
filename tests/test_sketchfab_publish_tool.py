"""
Module: tests/test_sketchfab_publish_tool.py
Purpose: tools/sketchfab_publish.py, the retroactive tool: resolving a
    survey's model folder (already local, or fetched from the Shelf),
    the Shelf-fetch command shape, reading the token from the keyring,
    skip-unless-force, and the orchestration of one batch against a real
    scratch copy of the 3D registry (tests/fake_project.py), never the
    live one, with every Metashape call stubbed (no Metashape, real or
    fake, is started by this suite).
Inputs: tests/fake_project.py's World, under pytest's tmp_path.
Outputs: none outside tmp_path.
Environment: runs under the default test Python
    (/mnt/rip/vicarius_drive/vicarius_ui_os/.venv/bin/python).
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

CLONE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CLONE / "src"))
sys.path.insert(0, str(CLONE / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fake_project  # noqa: E402
import params as params_mod  # noqa: E402
import registry_client  # noqa: E402
import sketchfab_copy  # noqa: E402
import sketchfab_lookup  # noqa: E402
import sketchfab_publish as sp  # noqa: E402

READABLE_ID = fake_project.IDS[0]
SETTINGS = {"enabled": True, "max_faces": 1000, "texture_size_px": 64, "max_upload_mb": 200,
           "is_private": True, "is_draft": False, "keyring_entry": "sketchfab_api_key", "tags": ["TCRMP"],
           "reencode_interpreter": "/fake/reencode/python"}


@pytest.fixture(autouse=True)
def _default_keyring(tmp_path, monkeypatch):
    """Every test gets a working scratch keyring, so none of them ever reads the real, shared,
    machine-wide one at ~/.config/vicarius/keyring.yaml; a test that cares about keyring
    behaviour itself (a missing entry, no file at all) overrides this env var afterward. Two
    entries: sketchfab_api_key for this file's own SETTINGS constant, sketchfab_token for a
    main() call with no --params-file (config/voyager2_defaults.yaml's own keyring_entry)."""
    keyring_file = tmp_path / "default_keyring.yaml"
    keyring_file.write_text("secrets:\n  sketchfab_api_key: test-default-token-not-real\n"
                            "  sketchfab_token: test-default-token-not-real\n", encoding="utf-8")
    monkeypatch.setenv("VICARIUS_KEYRING", str(keyring_file))


@pytest.fixture(autouse=True)
def _stub_viewer_options(monkeypatch):
    """Every test in this file gets patch_model_options, publish_publicly and
    recover_failed_processing stubbed to a no-op, file-wide: process_survey calls all three (and
    update_metadata_for_survey the first two) on every successful publish or update now, and an
    earlier version of this suite, before this fixture existed, stubbed only patch_model_metadata,
    leaving patch_model_options unstubbed, and that reached the real network with a fake token (a
    real 401 came back) before it was caught. recover_failed_processing joined the same fixture
    straight away (review T20261107) rather than repeat that history a second time. A test that
    cares about one of these calls itself (test_apply_viewer_options_*, test_publish_publicly_*
    or test_process_survey_recovers_* below) overrides its own stub."""
    monkeypatch.setattr(sketchfab_lookup, "patch_model_options", lambda *a, **k: None)
    monkeypatch.setattr(sketchfab_lookup, "publish_publicly", lambda *a, **k: None)
    monkeypatch.setattr(sketchfab_lookup, "recover_failed_processing", lambda *a, **k: None)


# -- sketchfab_output_root ---------------------------------------------------------------------------

def test_output_root_follows_the_sketchfab_output_root_override(monkeypatch, tmp_path):
    monkeypatch.setenv(sp.SKETCHFAB_OUTPUT_ENV, str(tmp_path / "custom"))
    assert sp.sketchfab_output_root() == tmp_path / "custom"


def test_output_root_defaults_to_a_sibling_of_the_voyager2_stage(tmp_path, monkeypatch):
    monkeypatch.delenv(sp.SKETCHFAB_OUTPUT_ENV, raising=False)
    monkeypatch.setenv("VOYAGER2_STAGE_ROOT", str(tmp_path / "driver_staging" / "voyager2_stage"))
    assert sp.sketchfab_output_root() == tmp_path / "driver_staging" / "sketchfab"


# -- requested_ids ------------------------------------------------------------------------------------

def test_requested_ids_flattens_repeats_and_commas():
    assert sp.requested_ids(["A,B", " C ", "D,,E"]) == ["A", "B", "C", "D", "E"]


def test_requested_ids_of_nothing_is_empty():
    assert sp.requested_ids([]) == []


# -- resolve_model_folder -----------------------------------------------------------------------------

def test_resolve_model_folder_uses_an_existing_local_folder(tmp_path):
    local_output = tmp_path / "MRS_T1_3doutput"
    model_dir = local_output / "models" / READABLE_ID
    model_dir.mkdir(parents=True)
    row = {"output_location": str(local_output)}

    found = sp.resolve_model_folder(row, READABLE_ID, tmp_path / "fetch_root")

    assert found == model_dir


def test_resolve_model_folder_with_no_output_location_is_refused():
    with pytest.raises(sp.ToolRefusal, match="output_location"):
        sp.resolve_model_folder({"output_location": ""}, READABLE_ID, Path("/tmp/x"))


def test_resolve_model_folder_local_but_missing_and_no_shelf_path_is_refused(tmp_path):
    row = {"output_location": str(tmp_path / "nowhere")}
    with pytest.raises(sp.ToolRefusal, match="not on local staging"):
        sp.resolve_model_folder(row, READABLE_ID, tmp_path / "fetch_root")


def test_resolve_model_folder_fetches_from_the_shelf_when_output_location_is_remote(tmp_path):
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        # Simulate rsync having populated the destination (the last argument, a folder with a
        # trailing separator) with the delivered files.
        dest = Path(command[-1])
        dest.mkdir(parents=True, exist_ok=True)
        (dest / f"{READABLE_ID}.obj").write_text("v 0 0 0\n", encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "", "")

    row = {"output_location": f"146.226.147.140:/volume6/driver_deposits/MRS_T1_3doutput"}
    found = sp.resolve_model_folder(row, READABLE_ID, tmp_path / "fetch_root", ssh_run=fake_run)

    assert (found / f"{READABLE_ID}.obj").is_file()
    assert "146.226.147.140" in " ".join(captured["command"])
    assert "models/" + READABLE_ID in " ".join(captured["command"])


def test_find_on_voyager2_stage_without_site_or_transect_is_none(tmp_path):
    assert sp.find_on_voyager2_stage(READABLE_ID, "", "T1", stage_root=tmp_path) is None
    assert sp.find_on_voyager2_stage(READABLE_ID, "MRS", "", stage_root=tmp_path) is None


def test_find_on_voyager2_stage_with_no_matching_folder_is_none(tmp_path):
    assert sp.find_on_voyager2_stage(READABLE_ID, "MRS", "T1", stage_root=tmp_path) is None


def test_find_on_voyager2_stage_finds_the_model_folder(tmp_path):
    model_dir = (tmp_path / "batch_v2_20261103-212345" / "turn001" / "MRS_T1_3doutput" / "models" / READABLE_ID)
    model_dir.mkdir(parents=True)
    (model_dir / f"{READABLE_ID}.obj").write_text("v 0 0 0\n", encoding="utf-8")

    found = sp.find_on_voyager2_stage(READABLE_ID, "mrs", "t1", stage_root=tmp_path)

    assert found == model_dir


def test_find_on_voyager2_stage_ignores_a_batch_folder_missing_the_obj(tmp_path):
    empty = tmp_path / "batch_v2_20261103-212345" / "turn001" / "MRS_T1_3doutput" / "models" / READABLE_ID
    empty.mkdir(parents=True)  # no .obj written: a stale or partial folder

    assert sp.find_on_voyager2_stage(READABLE_ID, "MRS", "T1", stage_root=tmp_path) is None


def test_find_on_voyager2_stage_prefers_the_newest_batch(tmp_path):
    older = tmp_path / "batch_v2_20260101-000000" / "turn001" / "MRS_T1_3doutput" / "models" / READABLE_ID
    newer = tmp_path / "batch_v2_20261103-212345" / "turn001" / "MRS_T1_3doutput" / "models" / READABLE_ID
    for folder in (older, newer):
        folder.mkdir(parents=True)
        (folder / f"{READABLE_ID}.obj").write_text("v 0 0 0\n", encoding="utf-8")

    assert sp.find_on_voyager2_stage(READABLE_ID, "MRS", "T1", stage_root=tmp_path) == newer


def _write_step2_result(model_dir: Path, readable_id: str, complete: bool) -> None:
    """model_dir's own turn's logs/step2_results/<readable_id>.json, two levels up from
    models/<readable_id> (tally.RESULTS_SUBDIR), the way step2_export.py's Run.run_chunk writes
    it at the end of a real chunk."""
    results_dir = model_dir.parent.parent / "logs" / "step2_results"
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / f"{readable_id}.json").write_text(
        json.dumps({"id": readable_id, "complete": complete}), encoding="utf-8")


def test_resolve_model_folder_prefers_a_verified_stage_copy_over_a_shelf_output_location(tmp_path):
    """A stage copy whose own turn finished this chunk (review D7's own verification) is still
    preferred over a Shelf fetch: the registry's output_location is already a Shelf path
    (updated at deposit time) while the local copy is still on the Voyager 2 stage, uncleared;
    resolve_model_folder must use the local copy and never touch the (stubbed, and in this test
    asserted-unreached) Shelf."""
    stage = tmp_path / "stage"
    model_dir = stage / "batch_v2_20261103-212345" / "turn001" / "MRS_T1_3doutput" / "models" / READABLE_ID
    model_dir.mkdir(parents=True)
    (model_dir / f"{READABLE_ID}.obj").write_text("v 0 0 0\n", encoding="utf-8")
    _write_step2_result(model_dir, READABLE_ID, complete=True)
    row = {"site": "MRS", "transect": "T1", "output_location": "146.226.147.140:/volume6/driver_deposits/x"}

    def must_not_fetch(*_a, **_k):
        raise AssertionError("the Shelf must not be reached when a verified local copy is on the stage")

    found = sp.resolve_model_folder(row, READABLE_ID, tmp_path / "fetch_root", ssh_run=must_not_fetch,
                                    stage_root=stage)

    assert found == model_dir


def test_resolve_model_folder_never_trusts_an_unverified_stage_copy(tmp_path):
    """Review D7's own reproduction: a newer turn that re-ran this transect and is still in
    progress, or failed after the model export, leaves models/<readable_id>/ on the stage with a
    half-written or uncorrected OBJ and no logs/step2_results/<readable_id>.json saying complete.
    That copy must never be published in place of the one output_location names: resolve_model_folder
    falls through to the Shelf fetch instead of returning it."""
    stage = tmp_path / "stage"
    model_dir = stage / "batch_v2_20261103-212345" / "turn001" / "MRS_T1_3doutput" / "models" / READABLE_ID
    model_dir.mkdir(parents=True)
    (model_dir / f"{READABLE_ID}.obj").write_text("v 0 0 0\n", encoding="utf-8")
    # No logs/step2_results/<id>.json at all: a turn still in progress has not written one yet.
    row = {"site": "MRS", "transect": "T1", "output_location": "146.226.147.140:/volume6/driver_deposits/x"}
    fetched = {}

    def fake_fetch(command, **kwargs):
        fetched["reached"] = True
        dest = Path(command[-1])
        dest.mkdir(parents=True, exist_ok=True)
        (dest / f"{READABLE_ID}.obj").write_text("v 0 0 0\n", encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "", "")

    found = sp.resolve_model_folder(row, READABLE_ID, tmp_path / "fetch_root", ssh_run=fake_fetch,
                                    stage_root=stage)

    assert fetched.get("reached") is True
    assert found != model_dir


def test_resolve_model_folder_never_trusts_a_stage_copy_marked_incomplete(tmp_path):
    """The same reproduction, but the turn did write a results file before failing: complete is
    explicitly false (the ChunkFailed path step2_export.py's own run_chunk takes), which must
    read exactly like no results file at all."""
    stage = tmp_path / "stage"
    model_dir = stage / "batch_v2_20261103-212345" / "turn001" / "MRS_T1_3doutput" / "models" / READABLE_ID
    model_dir.mkdir(parents=True)
    (model_dir / f"{READABLE_ID}.obj").write_text("v 0 0 0\n", encoding="utf-8")
    _write_step2_result(model_dir, READABLE_ID, complete=False)
    row = {"site": "MRS", "transect": "T1", "output_location": "146.226.147.140:/volume6/driver_deposits/x"}

    def fake_fetch(command, **kwargs):
        dest = Path(command[-1])
        dest.mkdir(parents=True, exist_ok=True)
        (dest / f"{READABLE_ID}.obj").write_text("v 0 0 0\n", encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "", "")

    found = sp.resolve_model_folder(row, READABLE_ID, tmp_path / "fetch_root", ssh_run=fake_fetch,
                                    stage_root=stage)

    assert found != model_dir


# -- _stage_copy_is_verified_complete ------------------------------------------------------------------

def test_verified_complete_is_false_with_no_results_file(tmp_path):
    model_dir = tmp_path / "MRS_T1_3doutput" / "models" / READABLE_ID
    model_dir.mkdir(parents=True)
    assert sp._stage_copy_is_verified_complete(model_dir, READABLE_ID) is False


def test_verified_complete_is_false_on_malformed_json(tmp_path):
    model_dir = tmp_path / "MRS_T1_3doutput" / "models" / READABLE_ID
    model_dir.mkdir(parents=True)
    results_dir = model_dir.parent.parent / "logs" / "step2_results"
    results_dir.mkdir(parents=True)
    (results_dir / f"{READABLE_ID}.json").write_text("{not valid json", encoding="utf-8")
    assert sp._stage_copy_is_verified_complete(model_dir, READABLE_ID) is False


def test_verified_complete_is_true_only_when_the_results_file_says_so(tmp_path):
    model_dir = tmp_path / "MRS_T1_3doutput" / "models" / READABLE_ID
    model_dir.mkdir(parents=True)
    _write_step2_result(model_dir, READABLE_ID, complete=False)
    assert sp._stage_copy_is_verified_complete(model_dir, READABLE_ID) is False
    _write_step2_result(model_dir, READABLE_ID, complete=True)
    assert sp._stage_copy_is_verified_complete(model_dir, READABLE_ID) is True


def test_resolve_model_folder_does_not_fetch_twice(tmp_path):
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command)
        dest = Path(command[-1])
        dest.mkdir(parents=True, exist_ok=True)
        (dest / f"{READABLE_ID}.obj").write_text("v 0 0 0\n", encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "", "")

    row = {"output_location": "host:/path/MRS_T1_3doutput"}
    fetch_root = tmp_path / "fetch_root"
    sp.resolve_model_folder(row, READABLE_ID, fetch_root, ssh_run=fake_run)
    sp.resolve_model_folder(row, READABLE_ID, fetch_root, ssh_run=fake_run)

    assert len(calls) == 1


# -- fetch_model_folder_from_shelf: the rsync command shape -------------------------------------------

def _write_obj_at(command, readable_id: str) -> None:
    """Stand in for rsync actually delivering the model: writes <readable_id>.obj into the
    command's own destination argument (command[-1]), the temporary folder review D8 has
    fetch_model_folder_from_shelf rsync into."""
    dest = Path(command[-1])
    dest.mkdir(parents=True, exist_ok=True)
    (dest / f"{readable_id}.obj").write_text("v 0 0 0\n", encoding="utf-8")


def test_the_rsync_command_is_read_only_and_names_the_right_remote_path(tmp_path):
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        _write_obj_at(command, READABLE_ID)
        return subprocess.CompletedProcess(command, 0, "", "")

    dest = tmp_path / "dest"
    sp.fetch_model_folder_from_shelf("1.2.3.4", "/volume/out", READABLE_ID, dest, run=fake_run)

    command = captured["command"]
    assert command[0] == "rsync"
    assert f"driver_svc@1.2.3.4:/volume/out/models/{READABLE_ID}/" in command
    # Review D8: rsync targets a temporary sibling of dest, never dest itself, until the fetch is
    # verified complete.
    assert str(dest) + sp.FETCH_TEMP_SUFFIX + "/" in command[-1]
    assert "--delete" not in command  # never removes anything on the local side
    # Once verified, the temporary folder is renamed onto dest, and only dest is left behind.
    assert (dest / f"{READABLE_ID}.obj").is_file()
    assert not (tmp_path / ("dest" + sp.FETCH_TEMP_SUFFIX)).exists()


def test_a_non_zero_rsync_exit_is_refused(tmp_path):
    def fake_run(command, **kwargs):
        return subprocess.CompletedProcess(command, 23, "", "connection reset")

    with pytest.raises(sp.ToolRefusal, match="rsync exit"):
        sp.fetch_model_folder_from_shelf("1.2.3.4", "/volume/out", READABLE_ID, tmp_path / "dest", run=fake_run)
    assert not (tmp_path / "dest").exists()  # never created on a refusal


def test_an_exit_zero_with_the_obj_still_missing_is_refused(tmp_path):
    """Review D8: rsync exit 0 is not on its own proof of a complete transfer (a dropped
    connection can still report success for the files it did finish); the OBJ's absence from
    the fetch is caught here rather than surfacing later as a confusing Metashape import error."""
    def fake_run(command, **kwargs):
        Path(command[-1]).mkdir(parents=True, exist_ok=True)  # the folder, but no files inside it
        return subprocess.CompletedProcess(command, 0, "", "")

    with pytest.raises(sp.ToolRefusal, match=f"{READABLE_ID}.obj"):
        sp.fetch_model_folder_from_shelf("1.2.3.4", "/volume/out", READABLE_ID, tmp_path / "dest", run=fake_run)
    assert not (tmp_path / "dest").exists()  # never renamed onto dest when unverified


def test_an_interrupted_fetch_never_blocks_a_rerun_from_completing(tmp_path):
    """Review D8's own reproduction: rsync sends a folder's files in name order
    (<id>.mtl, <id>.obj, then the pages), and --partial keeps whatever transferred fully under
    its final name, so an interruption after the OBJ but before every page used to leave dest
    itself holding the OBJ with pages missing; resolve_model_folder's own "already fetched"
    check then skipped every later retry forever. Fetching into a temporary folder, renamed onto
    dest only once verified, means the failed attempt never reaches dest, so retrying is never
    blocked, and reusing that same temporary folder lets the retry resume rather than restart."""
    calls = {"n": 0}

    def flaky_run(command, **kwargs):
        calls["n"] += 1
        temp_dest = Path(command[-1])
        temp_dest.mkdir(parents=True, exist_ok=True)
        (temp_dest / f"{READABLE_ID}.mtl").write_text("newmtl m\n", encoding="utf-8")
        (temp_dest / f"{READABLE_ID}.obj").write_text("v 0 0 0\n", encoding="utf-8")
        if calls["n"] == 1:
            return subprocess.CompletedProcess(command, 12, "", "connection unexpectedly closed")
        (temp_dest / "page_0.jpg").write_bytes(b"\xff\xd8\xff")
        return subprocess.CompletedProcess(command, 0, "", "")

    row = {"output_location": "1.2.3.4:/volume/out"}
    fetch_root = tmp_path / "fetch_root"

    with pytest.raises(sp.ToolRefusal, match="rsync exit"):
        sp.resolve_model_folder(row, READABLE_ID, fetch_root, ssh_run=flaky_run)

    found = sp.resolve_model_folder(row, READABLE_ID, fetch_root, ssh_run=flaky_run)

    assert calls["n"] == 2  # the retry was not skipped because an old OBJ looked "already fetched"
    assert (found / f"{READABLE_ID}.obj").is_file()
    assert (found / "page_0.jpg").is_file()


def test_rsync_that_cannot_start_is_refused(tmp_path):
    def fake_run(command, **kwargs):
        raise OSError("rsync not found")

    with pytest.raises(sp.ToolRefusal, match="could not be started"):
        sp.fetch_model_folder_from_shelf("1.2.3.4", "/volume/out", READABLE_ID, tmp_path / "dest", run=fake_run)


def test_the_ssh_identity_env_override_reaches_the_command(tmp_path, monkeypatch):
    monkeypatch.setenv(sp.SSH_IDENTITY_ENV, "/custom/identity")
    captured = {}

    def fake_run(command, **kwargs):
        captured["command"] = command
        _write_obj_at(command, READABLE_ID)
        return subprocess.CompletedProcess(command, 0, "", "")

    sp.fetch_model_folder_from_shelf("1.2.3.4", "/volume/out", READABLE_ID, tmp_path / "dest", run=fake_run)
    assert "/custom/identity" in " ".join(captured["command"])


# -- _remove_fetched_model_copy: disk space, once the last reader is done ------------------------

def _logger(lines: list):
    """A process_survey-shaped `log` callable that only records what it was told."""
    def log(message: str) -> None:
        lines.append(message)
    return log


def test_removes_the_fetched_copy_when_model_folder_is_exactly_out_fetched_model(tmp_path):
    out = tmp_path / "out" / READABLE_ID
    fetched = out / sp.FETCHED_MODEL_DIRNAME
    fetched.mkdir(parents=True)
    (fetched / f"{READABLE_ID}.obj").write_text("v 0 0 0\n", encoding="utf-8")
    lines = []

    sp._remove_fetched_model_copy(fetched, out, _logger(lines))

    assert not fetched.exists()
    assert any("removed" in line for line in lines)


def test_never_removes_a_stage_copy_or_any_other_local_folder(tmp_path):
    """model_folder here is a stage-shaped path, not out/_fetched_model/; a model folder that
    happens to share no structure with the fetched-copy path must never be touched."""
    out = tmp_path / "out" / READABLE_ID
    out.mkdir(parents=True)
    stage_copy = tmp_path / "voyager2_stage" / "batch_v2_1" / "turn001" / "MRS_T1_3doutput" / "models" / READABLE_ID
    stage_copy.mkdir(parents=True)
    lines = []

    sp._remove_fetched_model_copy(stage_copy, out, _logger(lines))

    assert stage_copy.is_dir()
    assert lines == []


def test_is_a_no_op_when_there_is_no_fetched_copy_to_remove(tmp_path):
    out = tmp_path / "out" / READABLE_ID
    out.mkdir(parents=True)
    lines = []

    sp._remove_fetched_model_copy(out / sp.FETCHED_MODEL_DIRNAME, out, _logger(lines))

    assert lines == []


def test_a_removal_that_fails_is_logged_not_raised(tmp_path, monkeypatch):
    out = tmp_path / "out" / READABLE_ID
    fetched = out / sp.FETCHED_MODEL_DIRNAME
    fetched.mkdir(parents=True)
    lines = []

    def fail(_path):
        raise OSError("permission denied (simulated)")
    monkeypatch.setattr(sp.shutil, "rmtree", fail)

    sp._remove_fetched_model_copy(fetched, out, _logger(lines))

    assert fetched.is_dir()  # still there: the failed removal left it exactly as it was
    assert any("could not remove" in line for line in lines)


def test_never_removes_anything_outside_the_tool_s_own_output_root(tmp_path):
    """A `model_folder` that coincidentally ends in _fetched_model but sits outside `out`
    entirely (not a shape resolve_model_folder ever produces, but defensive) is left alone:
    the equality check compares the whole path, not only the trailing folder name."""
    out = tmp_path / "out" / READABLE_ID
    out.mkdir(parents=True)
    elsewhere = tmp_path / "elsewhere" / sp.FETCHED_MODEL_DIRNAME
    elsewhere.mkdir(parents=True)
    lines = []

    sp._remove_fetched_model_copy(elsewhere, out, _logger(lines))

    assert elsewhere.is_dir()
    assert lines == []


# -- read_sketchfab_token -----------------------------------------------------------------------------

def test_read_sketchfab_token_reads_the_named_entry(tmp_path, monkeypatch):
    keyring_file = tmp_path / "keyring.yaml"
    keyring_file.write_text("secrets:\n  sketchfab_api_key: test-token-not-real\n", encoding="utf-8")
    monkeypatch.setenv("VICARIUS_KEYRING", str(keyring_file))
    assert sp.read_sketchfab_token("sketchfab_api_key") == "test-token-not-real"


def test_read_sketchfab_token_missing_entry_is_a_tool_refusal(tmp_path, monkeypatch):
    keyring_file = tmp_path / "keyring.yaml"
    keyring_file.write_text("secrets: {}\n", encoding="utf-8")
    monkeypatch.setenv("VICARIUS_KEYRING", str(keyring_file))
    with pytest.raises(sp.ToolRefusal):
        sp.read_sketchfab_token("sketchfab_api_key")


def test_a_malformed_keyring_never_puts_the_offending_line_in_the_refusal(tmp_path, monkeypatch):
    """Review D5: vicarius_keyring parses the keyring as YAML, so a malformed file's own error
    can carry PyYAML's snippet of the offending line, secret value included; the review's own
    reproduction read "sketchfab_api_key: sf-REAL:SECRET: 0002" with a caret under it. The
    message this tool sees (and says on its console, writes to publish.log, and run_phase2.py
    separately says on the console and the console log) must stay fixed and generic."""
    keyring_file = tmp_path / "keyring.yaml"
    keyring_file.write_text("secrets:\n  sketchfab_api_key: sf-REAL:SECRET: 0002\n", encoding="utf-8")
    monkeypatch.setenv("VICARIUS_KEYRING", str(keyring_file))
    with pytest.raises(sp.ToolRefusal) as excinfo:
        sp.read_sketchfab_token("sketchfab_api_key")
    message = str(excinfo.value)
    assert "SECRET" not in message
    assert "0002" not in message
    assert message == sp.run_phase2.sketchfab_key.MISSING_SENTENCE


# -- process_survey: orchestration of one survey, Metashape stubbed -----------------------------------

def _row(output_location: str, step2_status: str = "complete") -> dict:
    return {"readable_id": READABLE_ID, "output_location": output_location, "step2_status": step2_status}


def _with_model_folder(tmp_path) -> dict:
    output = tmp_path / "MRS_T1_3doutput"
    model_dir = output / "models" / READABLE_ID
    model_dir.mkdir(parents=True)
    (model_dir / f"{READABLE_ID}.obj").write_text("v 0 0 0\n", encoding="utf-8")
    return _row(str(output))


def _stub_metashape_run(outcome: dict):
    """A `run` stand-in for subprocess.run: writes `outcome` to the --result-json path."""
    def run(command, **kwargs):
        result_path = Path(command[command.index("--result-json") + 1])
        result_path.write_text(json.dumps(outcome), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "", "")
    return run


def _stub_metashape_run_with_echo(outcome: dict, echoed_stdout: str):
    """Like _stub_metashape_run, but stdout also carries a line standing in for Metashape's own
    per-call echo (review D6's reproduction: a real dry run's log echoed ImportModel's path the
    same way)."""
    def run(command, **kwargs):
        result_path = Path(command[command.index("--result-json") + 1])
        result_path.write_text(json.dumps(outcome), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, echoed_stdout, "")
    return run


def test_already_published_is_skipped_without_touching_metashape(tmp_path, monkeypatch):
    """READABLE_ID (fake_project.IDS[0]) is now unconditionally excluded
    (flyover.SKETCHFAB_EXCLUDED_SEASONS, review T20261107), so it would be refused for its
    season before ever reaching the already-published check; a survey outside that constant is
    built directly instead, the same way test_a_season_not_excluded_is_never_refused_for_it
    does, to keep the already-published skip itself under test. The already-published check
    returns before resolve_model_folder is ever reached, so no model folder is needed here."""
    world = fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    not_excluded_id = "MRS_T1_2025ann"
    # registry_client.facts needs a row to attach to; fake_project seeds only its own two
    # (excluded) ids, so this one gets a bare row, the same way the fixture creates its own.
    world.registry().upsert(not_excluded_id, {"site": "MRS", "transect": "T1"}, actor="test")
    registry_client.facts(not_excluded_id, {"sketchfab_url": "https://sketchfab.com/3d-models/old"})
    row = {"readable_id": not_excluded_id, "output_location": "", "step2_status": "complete"}

    def must_not_run(*_a, **_k):
        raise AssertionError("Metashape must not run for an already-published survey without --force")

    record = sp.process_survey(row, SETTINGS, tmp_path / "out", force=False,
                               dry_run=False, timeout_s=60, run=must_not_run)

    assert record["status"] == "skipped"
    assert record["sketchfab_url"] == "https://sketchfab.com/3d-models/old"


def test_force_republishes_an_already_published_survey(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    registry_client.facts(READABLE_ID, {"sketchfab_url": "https://sketchfab.com/3d-models/old"})
    outcome = {"published": True, "sketchfab_url": "https://sketchfab.com/3d-models/new",
              "sketchfab_uid": "new", "sketchfab_uploaded_at": "2026-11-06T12:00:00-04:00",
              "faces": 500, "texture_px": 64, "colour_check": {"passed": True}}

    record = sp.process_survey(_with_model_folder(tmp_path), SETTINGS, tmp_path / "out", force=True,
                               dry_run=False, timeout_s=60, run=_stub_metashape_run(outcome))

    assert record["status"] == "published"
    assert registry_client.fact_value(READABLE_ID, "sketchfab_url") == "https://sketchfab.com/3d-models/new"


# -- flyover.SKETCHFAB_EXCLUDED_SEASONS: hardcoded, refused unless --force -------------------------
#
# READABLE_ID (fake_project.IDS[0]) is MRS_T1_2023ann, exactly one of the two hardcoded tokens
# (review, T20261107: "hardcode hide the 23 ann and 24 pbl, but keep everything else"), so these
# tests exercise the real constant directly, with no settings override to build any more.

def test_an_excluded_season_is_refused_before_resolving_the_model_folder(tmp_path, monkeypatch):
    """An empty output_location would otherwise be refused for that reason instead (see
    test_a_missing_model_folder_is_refused), so seeing the season reason here proves the
    exclusion is checked first, before resolve_model_folder is ever reached."""
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)

    def must_not_run(*_a, **_k):
        raise AssertionError("Metashape must not run for a season flyover.SKETCHFAB_EXCLUDED_SEASONS excludes")

    record = sp.process_survey(_row(""), SETTINGS, tmp_path / "out", force=False, dry_run=False,
                               timeout_s=60, run=must_not_run)

    assert record["status"] == "refused"
    assert "2023ann" in record["reason"]
    assert "excluded from Sketchfab" in record["reason"]


def test_force_publishes_a_survey_whose_season_is_excluded(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    outcome = {"published": True, "sketchfab_url": "https://sketchfab.com/3d-models/forced",
              "sketchfab_uid": "forced", "sketchfab_uploaded_at": "2026-11-06T12:00:00-04:00",
              "faces": 500, "texture_px": 64, "colour_check": {"passed": True}}

    record = sp.process_survey(_with_model_folder(tmp_path), SETTINGS, tmp_path / "out", force=True,
                               dry_run=False, timeout_s=60, run=_stub_metashape_run(outcome))

    assert record["status"] == "published"
    assert registry_client.fact_value(READABLE_ID, "sketchfab_url") == "https://sketchfab.com/3d-models/forced"


def test_a_season_not_excluded_is_never_refused_for_it(tmp_path, monkeypatch):
    """A survey outside flyover.SKETCHFAB_EXCLUDED_SEASONS (2025, neither ann nor the excluded
    _pbl year): fake_project's own two fixture ids are both excluded tokens, so this one is
    built directly, the same way _with_model_folder builds READABLE_ID's own. --dry-run keeps
    this to the one thing it checks (the exclusion never fires for this season), without also
    needing a registry row and a keyring entry fake_project never seeds for a third id."""
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    not_excluded_id = "MRS_T1_2025ann"
    output = tmp_path / "MRS_T1_3doutput"
    model_dir = output / "models" / not_excluded_id
    model_dir.mkdir(parents=True)
    (model_dir / f"{not_excluded_id}.obj").write_text("v 0 0 0\n", encoding="utf-8")
    row = {"readable_id": not_excluded_id, "output_location": str(output), "step2_status": "complete"}
    outcome = {"published": False, "files": {}, "note": "built and checked; not published (--dry-run)"}

    record = sp.process_survey(row, SETTINGS, tmp_path / "out", force=False,
                               dry_run=True, timeout_s=60, run=_stub_metashape_run(outcome))

    assert record["status"] == "dry_run"


# -- disk space: the fetched model copy, once a verified publish means nothing reads it again ------

def test_a_verified_publish_removes_the_shelf_fetched_copy(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    out_root = tmp_path / "out"

    def fake_ssh_run(command, **kwargs):
        dest = Path(command[-1])
        dest.mkdir(parents=True, exist_ok=True)
        (dest / f"{READABLE_ID}.obj").write_text("v 0 0 0\n", encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "", "")

    row = _row("146.226.147.140:/volume6/driver_deposits/MRS_T1_3doutput")
    outcome = {"published": True, "sketchfab_url": "https://sketchfab.com/3d-models/shelf",
              "sketchfab_uid": "shelf", "sketchfab_uploaded_at": "2026-11-06T12:00:00-04:00",
              "faces": 500, "texture_px": 64, "colour_check": {"passed": True}}

    record = sp.process_survey(row, SETTINGS, out_root, force=True, dry_run=False, timeout_s=60,
                               run=_stub_metashape_run(outcome), ssh_run=fake_ssh_run)

    assert record["status"] == "published"
    assert not (out_root / READABLE_ID / sp.FETCHED_MODEL_DIRNAME).exists()
    # The small result and log files stay; they are siblings of _fetched_model/, never inside it.
    assert (out_root / READABLE_ID / sp.RESULT_NAME).is_file()
    assert (out_root / READABLE_ID / sp.LOG_NAME).is_file()


def test_a_publish_whose_link_is_still_pending_keeps_the_fetched_copy(tmp_path, monkeypatch):
    """The cleanup is gated on a verified publish (the link recorded); a lookup failure leaves
    sketchfab_url empty, so the copy must still be there for a later --resolve-links or retry."""
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    out_root = tmp_path / "out"

    def fake_ssh_run(command, **kwargs):
        dest = Path(command[-1])
        dest.mkdir(parents=True, exist_ok=True)
        (dest / f"{READABLE_ID}.obj").write_text("v 0 0 0\n", encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "", "")

    def refuse(token, title, **kwargs):
        raise sketchfab_copy.SketchfabCopyError("no Sketchfab model named 'x' was found")
    monkeypatch.setattr(sketchfab_lookup, "find_uploaded_model", refuse)

    row = _row("146.226.147.140:/volume6/driver_deposits/MRS_T1_3doutput")
    record = sp.process_survey(row, SETTINGS, out_root, force=True, dry_run=False, timeout_s=60,
                               run=_stub_metashape_run(_realistic_publish_outcome()), ssh_run=fake_ssh_run)

    assert record["status"] == "published"
    assert record["sketchfab_url"] is None
    assert (out_root / READABLE_ID / sp.FETCHED_MODEL_DIRNAME / f"{READABLE_ID}.obj").is_file()


def test_a_verified_publish_from_a_stage_copy_never_removes_the_stage(tmp_path, monkeypatch):
    """resolve_model_folder found this survey on the Voyager 2 stage, not fetched from the
    Shelf; a verified publish must still leave that stage folder exactly as it was."""
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    stage_root = tmp_path / "voyager2_stage"
    model_dir = stage_root / "batch_v2_1" / "turn001" / "MRS_T1_3doutput" / "models" / READABLE_ID
    model_dir.mkdir(parents=True)
    (model_dir / f"{READABLE_ID}.obj").write_text("v 0 0 0\n", encoding="utf-8")
    _write_step2_result(model_dir, READABLE_ID, complete=True)
    outcome = {"published": True, "sketchfab_url": "https://sketchfab.com/3d-models/stage",
              "sketchfab_uid": "stage", "sketchfab_uploaded_at": "2026-11-06T12:00:00-04:00",
              "faces": 500, "texture_px": 64, "colour_check": {"passed": True}}
    row = dict(_row("146.226.147.140:/volume6/driver_deposits/MRS_T1_3doutput"), site="MRS", transect="T1")

    record = sp.process_survey(row, SETTINGS, tmp_path / "out", force=True, dry_run=False, timeout_s=60,
                               run=_stub_metashape_run(outcome), stage_root=stage_root,
                               ssh_run=lambda *a, **k: (_ for _ in ()).throw(
                                   AssertionError("the verified stage copy must be used; no Shelf fetch")))

    assert record["status"] == "published"
    assert model_dir.is_dir()
    assert (model_dir / f"{READABLE_ID}.obj").is_file()


def test_a_missing_model_folder_is_refused(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)

    record = sp.process_survey(_row(""), SETTINGS, tmp_path / "out", force=True, dry_run=False,
                               timeout_s=60, run=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no run")))

    assert record["status"] == "refused"
    assert "output_location" in record["reason"]


def test_a_successful_publish_writes_every_registry_fact(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    outcome = {"published": True, "sketchfab_url": "https://sketchfab.com/3d-models/abc",
              "sketchfab_uid": "abc", "sketchfab_uploaded_at": "2026-11-06T12:00:00-04:00",
              "faces": 487213, "texture_px": 8192, "colour_check": {"passed": True}}

    record = sp.process_survey(_with_model_folder(tmp_path), SETTINGS, tmp_path / "out", force=True,
                               dry_run=False, timeout_s=60, run=_stub_metashape_run(outcome))

    assert record["status"] == "published"
    assert registry_client.fact_value(READABLE_ID, "sketchfab_uid") == "abc"
    # The registry's own storage is text; a written number reads back as its string form.
    assert registry_client.fact_value(READABLE_ID, "sketchfab_faces") == "487213"
    assert registry_client.fact_value(READABLE_ID, "sketchfab_colour_check") == "pass"


# -- processing-failure recovery wiring (review T20261107) ---------------------------------------
#
# recover_failed_processing's own retry logic is tested directly, against a stubbed opener, in
# tests/test_sketchfab_lookup.py; these tests cover only process_survey's own wiring to it (the
# right arguments, the right handling of what it returns), with recover_failed_processing itself
# stubbed by _stub_viewer_options above, overridden where a test needs the call.

def test_process_survey_calls_recover_failed_processing_with_the_outcomes_own_zip_path(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    outcome = {"published": True, "sketchfab_url": "https://sketchfab.com/3d-models/abc",
              "sketchfab_uid": "abc", "sketchfab_uploaded_at": "2026-11-06T12:00:00-04:00",
              "faces": 487213, "texture_px": 8192, "colour_check": {"passed": True},
              "zip_path": "/out/MRS_T1_2023ann/MRS_T1_2023ann_sketchfab.zip"}
    captured = {}

    def fake_recover(token, uid, zip_path, *, interpreter, script_path, scratch_dir, log, run=None):
        captured.update(token=token, uid=uid, zip_path=zip_path, interpreter=interpreter,
                        script_path=script_path, scratch_dir=scratch_dir)
        return None
    monkeypatch.setattr(sketchfab_lookup, "recover_failed_processing", fake_recover)

    sp.process_survey(_with_model_folder(tmp_path), SETTINGS, tmp_path / "out", force=True,
                      dry_run=False, timeout_s=60, run=_stub_metashape_run(outcome))

    assert captured["uid"] == "abc"
    assert captured["zip_path"] == "/out/MRS_T1_2023ann/MRS_T1_2023ann_sketchfab.zip"
    assert captured["interpreter"] == SETTINGS["reencode_interpreter"]
    assert captured["scratch_dir"] == str(tmp_path / "out" / READABLE_ID)
    assert captured["script_path"].endswith("sketchfab_reencode.py")


def test_process_survey_logs_a_processing_recovery_note(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    outcome = {"published": True, "sketchfab_url": "https://sketchfab.com/3d-models/abc",
              "sketchfab_uid": "abc", "sketchfab_uploaded_at": "2026-11-06T12:00:00-04:00",
              "faces": 487213, "texture_px": 8192, "colour_check": {"passed": True},
              "zip_path": "/out/MRS_T1_2023ann/MRS_T1_2023ann_sketchfab.zip"}
    monkeypatch.setattr(sketchfab_lookup, "recover_failed_processing",
                        lambda *a, **k: "Sketchfab model abc's own processing still fails")

    out = tmp_path / "out"
    sp.process_survey(_with_model_folder(tmp_path), SETTINGS, out, force=True, dry_run=False,
                      timeout_s=60, run=_stub_metashape_run(outcome))

    log_text = (out / READABLE_ID / sp.LOG_NAME).read_text(encoding="utf-8")
    assert "Sketchfab model abc's own processing still fails" in log_text


def test_process_survey_with_no_zip_path_never_calls_recover_failed_processing(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    outcome = {"published": True, "sketchfab_url": "https://sketchfab.com/3d-models/abc",
              "sketchfab_uid": "abc", "sketchfab_uploaded_at": "2026-11-06T12:00:00-04:00",
              "faces": 487213, "texture_px": 8192, "colour_check": {"passed": True}}  # no zip_path

    def must_not_be_called(*a, **k):
        raise AssertionError("recover_failed_processing must not run without a zip_path")
    monkeypatch.setattr(sketchfab_lookup, "recover_failed_processing", must_not_be_called)

    out = tmp_path / "out"
    sp.process_survey(_with_model_folder(tmp_path), SETTINGS, out, force=True, dry_run=False,
                      timeout_s=60, run=_stub_metashape_run(outcome))

    log_text = (out / READABLE_ID / sp.LOG_NAME).read_text(encoding="utf-8")
    assert "no zip_path" in log_text


def test_process_survey_a_recovery_failure_is_logged_never_raised(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    outcome = {"published": True, "sketchfab_url": "https://sketchfab.com/3d-models/abc",
              "sketchfab_uid": "abc", "sketchfab_uploaded_at": "2026-11-06T12:00:00-04:00",
              "faces": 487213, "texture_px": 8192, "colour_check": {"passed": True},
              "zip_path": "/out/MRS_T1_2023ann/MRS_T1_2023ann_sketchfab.zip"}

    def raise_error(*a, **k):
        raise sketchfab_copy.SketchfabCopyError("the zip could not be read")
    monkeypatch.setattr(sketchfab_lookup, "recover_failed_processing", raise_error)

    out = tmp_path / "out"
    record = sp.process_survey(_with_model_folder(tmp_path), SETTINGS, out, force=True, dry_run=False,
                               timeout_s=60, run=_stub_metashape_run(outcome))

    assert record["status"] == "published"  # never turned into a failure
    log_text = (out / READABLE_ID / sp.LOG_NAME).read_text(encoding="utf-8")
    assert "processing recovery not attempted" in log_text


# -- the link lookup, moved here from sketchfab_copy.py (Metashape has no ssl module) -----------

def _realistic_publish_outcome() -> dict:
    """What a real run_sketchfab_copy outcome looks like now: published and
    sketchfab_uploaded_at are set, but sketchfab_uid and sketchfab_url never are (review: the
    lookup that used to resolve them moved out of Metashape's own process)."""
    return {"published": True, "sketchfab_uid": None, "sketchfab_url": None,
           "sketchfab_uploaded_at": "2026-11-06T12:00:00-04:00", "faces": 487213, "texture_px": 8192,
           "colour_check": {"passed": True}}


def test_a_fresh_publish_resolves_the_link_after_metashape_exits(tmp_path, monkeypatch):
    """The realistic new shape: sketchfab_copy.py published but left the link unresolved; this
    tool, an ordinary Python, now does the lookup itself right after its Metashape subprocess
    exits, and records the resolved link."""
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    monkeypatch.setattr(sketchfab_lookup, "find_uploaded_model",
                        lambda token, title, **kwargs: {"uid": "resolved-123"})

    record = sp.process_survey(_with_model_folder(tmp_path), SETTINGS, tmp_path / "out", force=True,
                               dry_run=False, timeout_s=60, run=_stub_metashape_run(_realistic_publish_outcome()))

    assert record["status"] == "published"
    assert record["sketchfab_url"] == sketchfab_lookup.SKETCHFAB_PAGE_URL.format(uid="resolved-123")
    assert registry_client.fact_value(READABLE_ID, "sketchfab_uid") == "resolved-123"
    assert registry_client.fact_value(READABLE_ID, "sketchfab_url") == \
        sketchfab_lookup.SKETCHFAB_PAGE_URL.format(uid="resolved-123")


def test_the_lookup_floor_comes_from_sketchfab_uploaded_at_not_the_lookup_s_own_clock(tmp_path, monkeypatch):
    """Review: the floor is the moment publishData was called (sketchfab_uploaded_at), converted
    to UTC, not whenever this lookup itself happens to run, which could be much later. Capturing
    the real created_after argument proves the wiring, not just that find_uploaded_model behaves
    once handed the right floor (test_sketchfab_lookup.py's own concern)."""
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    captured = {}

    def fake_find_uploaded_model(token, title, **kwargs):
        captured["created_after"] = kwargs.get("created_after")
        return {"uid": "resolved-123"}
    monkeypatch.setattr(sketchfab_lookup, "find_uploaded_model", fake_find_uploaded_model)

    sp.process_survey(_with_model_folder(tmp_path), SETTINGS, tmp_path / "out", force=True, dry_run=False,
                      timeout_s=60, run=_stub_metashape_run(_realistic_publish_outcome()))

    assert captured["created_after"] == "2026-11-06T16:00:00"  # 12:00 AST == 16:00 UTC


def test_a_publish_whose_link_lookup_fails_still_records_published_and_uploaded_at(tmp_path, monkeypatch):
    """D4's own guarantee, still true with the lookup moved here: a lookup failure never loses
    the fact that a real upload happened, so a rerun without --force still skips it rather than
    uploading a duplicate."""
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)

    def refuse(token, title, **kwargs):
        raise sketchfab_copy.SketchfabCopyError("no Sketchfab model named 'x' was found")
    monkeypatch.setattr(sketchfab_lookup, "find_uploaded_model", refuse)

    record = sp.process_survey(_with_model_folder(tmp_path), SETTINGS, tmp_path / "out", force=True,
                               dry_run=False, timeout_s=60, run=_stub_metashape_run(_realistic_publish_outcome()))

    assert record["status"] == "published"
    assert record["sketchfab_url"] is None
    assert registry_client.fact_value(READABLE_ID, "sketchfab_uploaded_at") == "2026-11-06T12:00:00-04:00"
    assert registry_client.fact_value(READABLE_ID, "sketchfab_url") is None


def test_an_outcome_that_already_carries_a_link_is_never_looked_up_again(tmp_path, monkeypatch):
    """Defensive: an outcome that somehow already has a sketchfab_url (not a shape the real
    sketchfab_copy.py produces any more, but a reused result file could) is never re-resolved."""
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)

    def must_not_be_called(token, title, **kwargs):
        raise AssertionError("find_uploaded_model must not be called when sketchfab_url is already set")
    monkeypatch.setattr(sketchfab_lookup, "find_uploaded_model", must_not_be_called)
    outcome = {"published": True, "sketchfab_url": "https://sketchfab.com/3d-models/already",
              "sketchfab_uid": "already", "sketchfab_uploaded_at": "2026-11-06T12:00:00-04:00",
              "faces": 487213, "texture_px": 8192, "colour_check": {"passed": True}}

    record = sp.process_survey(_with_model_folder(tmp_path), SETTINGS, tmp_path / "out", force=True,
                               dry_run=False, timeout_s=60, run=_stub_metashape_run(outcome))

    assert record["sketchfab_url"] == "https://sketchfab.com/3d-models/already"


def test_metashapes_own_echo_of_the_token_never_reaches_the_metashape_log(tmp_path, monkeypatch):
    """Review D6: Metashape prints one line per call naming its own arguments, and publishData's
    own arguments include the token; a fake Metashape that echoes it (the default keyring token
    the _default_keyring fixture sets, "test-default-token-not-real") must never leave the raw
    value in metashape.log, only the redacted placeholder."""
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    outcome = {"published": False, "note": "built and checked; not published (--dry-run or the caller "
                                           "asked not to publish)"}
    echoed = ("PublishData: service = ServiceSketchfab, token = test-default-token-not-real, "
             "is_private = True\n")

    out = tmp_path / "out"
    sp.process_survey(_with_model_folder(tmp_path), SETTINGS, out, force=True, dry_run=False,
                      timeout_s=60, run=_stub_metashape_run_with_echo(outcome, echoed))

    log_text = (out / READABLE_ID / sp.METASHAPE_LOG_NAME).read_text(encoding="utf-8")
    assert "test-default-token-not-real" not in log_text
    assert sketchfab_copy.SKETCHFAB_TOKEN_REDACTED in log_text


def test_a_failed_colour_check_writes_no_registry_fact(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    outcome = {"published": False, "note": "the colour check failed, so nothing was zipped or published: x",
              "colour_check": {"passed": False, "reasons": ["x"]}}

    record = sp.process_survey(_with_model_folder(tmp_path), SETTINGS, tmp_path / "out", force=True,
                               dry_run=False, timeout_s=60, run=_stub_metashape_run(outcome))

    assert record["status"] == "built_not_published"
    assert registry_client.fact_value(READABLE_ID, "sketchfab_url") is None


def test_dry_run_never_reads_the_keyring_and_never_writes_a_registry_fact(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    # No keyring file at this path: if read_sketchfab_token were (wrongly) called under
    # --dry-run, it would raise and this survey would come back "refused", not "dry_run".
    monkeypatch.setenv("VICARIUS_KEYRING", str(tmp_path / "no_such_keyring.yaml"))
    outcome = {"published": False, "note": "built and checked; not published (--dry-run)",
              "colour_check": {"passed": True}}

    record = sp.process_survey(_with_model_folder(tmp_path), SETTINGS, tmp_path / "out", force=True,
                               dry_run=True, timeout_s=60, run=_stub_metashape_run(outcome))

    assert record["status"] == "dry_run"
    assert registry_client.fact_value(READABLE_ID, "sketchfab_url") is None
    # The tool's own run record names the code that made it, and its log says so in one line.
    plan = json.loads((tmp_path / "out" / READABLE_ID / sp.PLAN_NAME).read_text(encoding="utf-8"))
    assert {"repository", "branch", "commit", "dirty", "module_version"} <= set(plan["code"])
    assert "LO: code: " in (tmp_path / "out" / READABLE_ID / sp.LOG_NAME).read_text(encoding="utf-8")


def test_metashape_exiting_without_a_result_file_is_a_failure(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)

    def run(command, **kwargs):
        return subprocess.CompletedProcess(command, 1, "", "a crash before any result was written")

    record = sp.process_survey(_with_model_folder(tmp_path), SETTINGS, tmp_path / "out", force=True,
                               dry_run=False, timeout_s=60, run=run)

    assert record["status"] == "failed"
    assert "exited" in record["reason"]


def test_a_metashape_timeout_is_refused_not_a_crash(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)

    def run(command, **kwargs):
        raise subprocess.TimeoutExpired(cmd=command, timeout=kwargs.get("timeout"))

    record = sp.process_survey(_with_model_folder(tmp_path), SETTINGS, tmp_path / "out", force=True,
                               dry_run=False, timeout_s=5, run=run)

    assert record["status"] == "refused"
    assert "did not finish" in record["reason"]


def test_every_action_is_logged_signed_lo(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    outcome = {"published": True, "sketchfab_url": "https://x", "sketchfab_uid": "u",
              "sketchfab_uploaded_at": "2026-11-06T12:00:00-04:00", "faces": 10, "texture_px": 64,
              "colour_check": {"passed": True}}
    out = tmp_path / "out"

    sp.process_survey(_with_model_folder(tmp_path), SETTINGS, out, force=True, dry_run=False, timeout_s=60,
                      run=_stub_metashape_run(outcome))

    log_text = (out / READABLE_ID / sp.LOG_NAME).read_text(encoding="utf-8")
    assert log_text.strip()
    assert all(" LO: " in line for line in log_text.strip().splitlines())


# -- the token never reaches a plan, a command line, or a log line -------------------------------------

def test_the_token_never_appears_in_the_plan_or_the_log(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    keyring_file = tmp_path / "keyring.yaml"
    secret = "sk_live_not_a_real_token_1a2b3c"
    keyring_file.write_text(f"secrets:\n  sketchfab_api_key: {secret}\n", encoding="utf-8")
    monkeypatch.setenv("VICARIUS_KEYRING", str(keyring_file))
    captured = {}

    def run(command, **kwargs):
        captured["command"] = command
        captured["env_token"] = kwargs.get("env", {}).get(sketchfab_copy.SKETCHFAB_TOKEN_ENV)
        return _stub_metashape_run({"published": False, "note": "x"})(command, **kwargs)

    out = tmp_path / "out"
    sp.process_survey(_with_model_folder(tmp_path), SETTINGS, out, force=True, dry_run=False, timeout_s=60,
                      run=run)

    assert captured["env_token"] == secret           # the token did reach the subprocess environment
    assert secret not in " ".join(captured["command"])  # but never on its command line
    for path in (out / READABLE_ID).rglob("*"):
        if path.is_file():
            assert secret not in path.read_text(encoding="utf-8", errors="replace"), f"token leaked into {path}"


# -- main(): orchestration across a batch, process_survey stubbed -------------------------------------

def test_main_with_no_finished_rows_reports_nothing_to_do(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)

    code = sp.main(["--dry-run"])

    assert code == sp.EXIT_OK


def test_main_refuses_a_bad_params_file(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    bad = tmp_path / "bad.yaml"
    bad.write_text("voyager2:\n  sketchfab:\n    max_faces: 0\n", encoding="utf-8")

    code = sp.main(["--dry-run", "--params-file", str(bad)])

    assert code == sp.EXIT_REFUSED


def test_main_exit_code_reflects_a_failed_survey(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    registry_client.update(READABLE_ID, step2_status="complete")

    monkeypatch.setattr(sp, "process_survey", lambda *a, **k: {"readable_id": READABLE_ID, "status": "failed",
                                                                "reason": "x", "sketchfab_url": None})

    code = sp.main([])

    assert code == sp.EXIT_FAILED


def test_main_exit_code_ok_when_every_survey_is_published_or_skipped(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    registry_client.update(READABLE_ID, step2_status="complete")

    monkeypatch.setattr(sp, "process_survey", lambda *a, **k: {"readable_id": READABLE_ID, "status": "published",
                                                                "reason": "", "sketchfab_url": "https://x"})

    code = sp.main([])

    assert code == sp.EXIT_OK


def test_the_module_default_leaves_sketchfab_off_and_an_upload_public():
    """Off unless a run is told on; an upload this tool makes is public with no download, and
    is_draft stays false."""
    defaults = params_mod.load()[0]["sketchfab"]
    assert defaults["enabled"] is False
    assert defaults["is_private"] is False
    assert defaults["is_draft"] is False


def test_main_forces_sketchfab_enabled_even_when_a_params_file_turns_it_off(tmp_path, monkeypatch):
    """Caught by this build's own real integration run: without this, the tool silently did
    nothing whenever a params file's own sketchfab.enabled read false, since running this tool
    at all is itself the enabling action, independent of the automatic per-survey step's own
    switch (now true by default, Lauren's own ruling, but a specific turn's own params file can
    still turn it off for that turn alone, and this tool must still run regardless)."""
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    registry_client.update(READABLE_ID, step2_status="complete")
    off = tmp_path / "off.yaml"
    off.write_text("voyager2:\n  sketchfab:\n    enabled: false\n", encoding="utf-8")
    assert params_mod.load(str(off))[0]["sketchfab"]["enabled"] is False  # the file's own override
    captured = {}

    def capture(row, settings, *a, **k):
        captured["settings"] = settings
        return {"readable_id": row["readable_id"], "status": "dry_run", "reason": "", "sketchfab_url": None}

    monkeypatch.setattr(sp, "process_survey", capture)

    sp.main(["--readable-id", READABLE_ID, "--dry-run", "--params-file", str(off)])

    assert captured["settings"]["enabled"] is True


def test_main_with_explicit_readable_ids_only_processes_those(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    seen = []
    monkeypatch.setattr(sp, "process_survey",
                        lambda row, *a, **k: seen.append(row["readable_id"]) or
                        {"readable_id": row["readable_id"], "status": "dry_run", "reason": "", "sketchfab_url": None})

    sp.main(["--readable-id", READABLE_ID, "--dry-run"])

    assert seen == [READABLE_ID]


# -- resolve_pending_links: the --resolve-links flag, no Metashape run at all --------------------

def test_resolve_pending_links_resolves_and_records_a_pending_survey(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    registry_client.update(READABLE_ID, step2_status="complete")
    registry_client.facts(READABLE_ID, {"sketchfab_uploaded_at": "2026-11-06T12:00:00-04:00"})
    monkeypatch.setattr(sketchfab_lookup, "find_uploaded_model",
                        lambda token, title, **kwargs: {"uid": "resolved-456"})

    records = sp.resolve_pending_links([registry_client.row(READABLE_ID)], SETTINGS, tmp_path / "out")

    assert records[0]["status"] == "resolved"
    assert records[0]["sketchfab_url"] == sketchfab_lookup.SKETCHFAB_PAGE_URL.format(uid="resolved-456")
    assert registry_client.fact_value(READABLE_ID, "sketchfab_uid") == "resolved-456"


def test_resolve_pending_links_reports_pending_when_the_lookup_still_fails(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    registry_client.update(READABLE_ID, step2_status="complete")
    registry_client.facts(READABLE_ID, {"sketchfab_uploaded_at": "2026-11-06T12:00:00-04:00"})

    def refuse(token, title, **kwargs):
        raise sketchfab_copy.SketchfabCopyError("no Sketchfab model named 'x' was found")
    monkeypatch.setattr(sketchfab_lookup, "find_uploaded_model", refuse)

    records = sp.resolve_pending_links([registry_client.row(READABLE_ID)], SETTINGS, tmp_path / "out")

    assert records[0]["status"] == "pending"
    assert registry_client.fact_value(READABLE_ID, "sketchfab_url") is None


def test_resolve_pending_links_refuses_a_survey_with_no_upload_recorded(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    registry_client.update(READABLE_ID, step2_status="complete")

    def must_not_be_called(token, title, **kwargs):
        raise AssertionError("find_uploaded_model must not run for a survey never published")
    monkeypatch.setattr(sketchfab_lookup, "find_uploaded_model", must_not_be_called)

    records = sp.resolve_pending_links([registry_client.row(READABLE_ID)], SETTINGS, tmp_path / "out")

    assert records[0]["status"] == "refused"
    assert "sketchfab_uploaded_at" in records[0]["reason"]


def test_resolve_pending_links_skips_an_already_resolved_survey_without_looking_it_up_again(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    registry_client.update(READABLE_ID, step2_status="complete")
    registry_client.facts(READABLE_ID, {"sketchfab_uploaded_at": "2026-11-06T12:00:00-04:00",
                                        "sketchfab_url": "https://sketchfab.com/3d-models/already"})

    def must_not_be_called(token, title, **kwargs):
        raise AssertionError("find_uploaded_model must not run when sketchfab_url is already resolved")
    monkeypatch.setattr(sketchfab_lookup, "find_uploaded_model", must_not_be_called)

    records = sp.resolve_pending_links([registry_client.row(READABLE_ID)], SETTINGS, tmp_path / "out")

    assert records[0]["status"] == "resolved"
    assert records[0]["sketchfab_url"] == "https://sketchfab.com/3d-models/already"


def test_resolve_pending_links_reads_the_keyring_only_once_for_a_batch(tmp_path, monkeypatch):
    """Every survey in one --resolve-links run shares the same account's token; reading the
    keyring once, not once per survey, is both the smallest necessary read and avoids an
    identical message logged once per survey."""
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    other_id = fake_project.IDS[1]
    for rid in (READABLE_ID, other_id):
        registry_client.update(rid, step2_status="complete")
        registry_client.facts(rid, {"sketchfab_uploaded_at": "2026-11-06T12:00:00-04:00"})
    reads = []

    def fake_read_token(keyring_entry):
        reads.append(keyring_entry)
        return "tok"
    monkeypatch.setattr(sp, "read_sketchfab_token", fake_read_token)
    monkeypatch.setattr(sketchfab_lookup, "find_uploaded_model",
                        lambda token, title, **kwargs: {"uid": f"resolved-{title}"})

    sp.resolve_pending_links([registry_client.row(READABLE_ID), registry_client.row(other_id)], SETTINGS,
                             tmp_path / "out")

    assert len(reads) == 1


def test_resolve_pending_links_tries_the_human_title_before_readable_id(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    registry_client.update(READABLE_ID, step2_status="complete")
    registry_client.facts(READABLE_ID, {"sketchfab_uploaded_at": "2026-11-06T12:00:00-04:00"})
    titles_tried = []

    def fake_find(token, title, **kwargs):
        titles_tried.append(title)
        return {"uid": "resolved-456"}
    monkeypatch.setattr(sketchfab_lookup, "find_uploaded_model", fake_find)

    sp.resolve_pending_links([registry_client.row(READABLE_ID)], SETTINGS, tmp_path / "out", SITE_NAMES)

    assert titles_tried == ["Meri Shoal T1 TCRMP, 2023 Annual"]
    assert registry_client.fact_value(READABLE_ID, "sketchfab_title") == "Meri Shoal T1 TCRMP, 2023 Annual"


def test_resolve_pending_links_falls_back_to_readable_id(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    registry_client.update(READABLE_ID, step2_status="complete")
    registry_client.facts(READABLE_ID, {"sketchfab_uploaded_at": "2026-11-06T12:00:00-04:00"})
    titles_tried = []

    def fake_find(token, title, **kwargs):
        titles_tried.append(title)
        if title == READABLE_ID:
            return {"uid": "resolved-456"}
        raise sketchfab_copy.SketchfabCopyError(f"no Sketchfab model named {title!r} was found")
    monkeypatch.setattr(sketchfab_lookup, "find_uploaded_model", fake_find)

    records = sp.resolve_pending_links([registry_client.row(READABLE_ID)], SETTINGS, tmp_path / "out", SITE_NAMES)

    assert titles_tried == ["Meri Shoal T1 TCRMP, 2023 Annual", READABLE_ID]
    assert records[0]["status"] == "resolved"
    assert registry_client.fact_value(READABLE_ID, "sketchfab_title") == READABLE_ID


def test_resolve_pending_links_uses_a_recorded_title_alone_with_no_guessing(tmp_path, monkeypatch):
    """A survey this tool already recorded sketchfab_title for (an earlier --resolve-links, or a
    fresh publish, both since this review) is searched for under that title only."""
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    registry_client.update(READABLE_ID, step2_status="complete")
    registry_client.facts(READABLE_ID, {"sketchfab_uploaded_at": "2026-11-06T12:00:00-04:00",
                                        "sketchfab_title": "Flat Cay T5 TCRMP, 2024 Annual"})
    titles_tried = []

    def fake_find(token, title, **kwargs):
        titles_tried.append(title)
        return {"uid": "resolved-456"}
    monkeypatch.setattr(sketchfab_lookup, "find_uploaded_model", fake_find)

    sp.resolve_pending_links([registry_client.row(READABLE_ID)], SETTINGS, tmp_path / "out", SITE_NAMES)

    assert titles_tried == ["Flat Cay T5 TCRMP, 2024 Annual"]


# -- main's --resolve-links wiring ----------------------------------------------------------------

def test_main_resolve_links_sweeps_every_pending_survey_with_no_readable_id(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    registry_client.update(READABLE_ID, step2_status="complete")
    registry_client.facts(READABLE_ID, {"sketchfab_uploaded_at": "2026-11-06T12:00:00-04:00"})
    captured = {}

    def capture(rows, settings, output_root, site_names):
        captured["ids"] = [r["readable_id"] for r in rows]
        return [{"readable_id": READABLE_ID, "status": "resolved", "reason": "", "sketchfab_url": "https://x"}]
    monkeypatch.setattr(sp, "resolve_pending_links", capture)

    code = sp.main(["--resolve-links"])

    assert captured["ids"] == [READABLE_ID]
    assert code == sp.EXIT_OK


def test_main_resolve_links_with_no_pending_survey_is_a_quiet_ok(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)

    code = sp.main(["--resolve-links"])

    assert code == sp.EXIT_OK


def test_main_resolve_links_exit_code_reflects_a_refused_survey(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    registry_client.update(READABLE_ID, step2_status="complete")

    code = sp.main(["--readable-id", READABLE_ID, "--resolve-links"])

    assert code == sp.EXIT_FAILED


def test_main_resolve_links_exit_code_ok_when_a_link_is_still_only_pending(tmp_path, monkeypatch):
    """A lookup that has not resolved yet is not a failure (the same guarantee a normal publish's
    own "link pending" note already carries): --resolve-links can be run again later."""
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    registry_client.update(READABLE_ID, step2_status="complete")
    registry_client.facts(READABLE_ID, {"sketchfab_uploaded_at": "2026-11-06T12:00:00-04:00"})

    def refuse(token, title, **kwargs):
        raise sketchfab_copy.SketchfabCopyError("no Sketchfab model named 'x' was found")
    monkeypatch.setattr(sketchfab_lookup, "find_uploaded_model", refuse)

    code = sp.main(["--readable-id", READABLE_ID, "--resolve-links"])

    assert code == sp.EXIT_OK


def test_main_resolve_links_never_detects_metashape_or_launches_it(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    registry_client.update(READABLE_ID, step2_status="complete")
    registry_client.facts(READABLE_ID, {"sketchfab_uploaded_at": "2026-11-06T12:00:00-04:00"})
    monkeypatch.setattr(sketchfab_lookup, "find_uploaded_model",
                        lambda token, title, **kwargs: {"uid": "resolved-789"})

    def must_not_be_called():
        raise AssertionError("--resolve-links must never detect or launch Metashape")
    monkeypatch.setattr(sp.run_phase2, "detect_metashape", must_not_be_called)

    code = sp.main(["--readable-id", READABLE_ID, "--resolve-links"])

    assert code == sp.EXIT_OK


# -- title_and_description and _coverage_facts: the registry's own facts, with a nothing-recorded
# fallback for a survey processed before the newer coverage_* facts shipped -----------------------

SITE_NAMES = {"MRS": "Meri Shoal"}


def test_title_and_description_reads_the_filmed_date_from_original_videos(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    row = {"readable_id": READABLE_ID, "original_videos": "TCRMP20230107_3D_MRS_T1_Proxy.MOV"}

    title, description = sp.title_and_description(row, READABLE_ID, SETTINGS, SITE_NAMES)

    assert title == "Meri Shoal T1 TCRMP, 2023 Annual"
    assert "on 7 January 2023" in description


def test_title_and_description_uses_scale_error_facts_when_recorded(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    registry_client.facts(READABLE_ID, {"scale_error_pct": "0.6", "scale_error_mm": "4.5"})

    _title, description = sp.title_and_description({"readable_id": READABLE_ID}, READABLE_ID, SETTINGS, SITE_NAMES)

    # No coverage facts are recorded in this test: the default template nests the scale clause
    # inside the same [optional] span as the dimensions sentence itself (review T20261107), so a
    # scale known with no dimensions known drops the whole sentence, scale included, rather than
    # reading as a standalone sentence of its own (the hand-written code's own former fallback,
    # tests/test_sketchfab_metadata.py's own test_missing_dimensions_drops_the_whole_sentence_
    # scale_included covers sketchfab_metadata.build_description directly).
    assert "m long" not in description
    assert "scale error" not in description


def test_title_and_description_uses_the_settings_target_face_count_and_texture_size(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)

    _title, description = sp.title_and_description({"readable_id": READABLE_ID}, READABLE_ID, SETTINGS, SITE_NAMES)

    assert (f"This web version has {SETTINGS['max_faces']:,} faces and one "
           f"{SETTINGS['texture_size_px']} px texture.") in description


def test_title_and_description_omits_a_fact_that_is_not_recorded(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)

    _title, description = sp.title_and_description({"readable_id": READABLE_ID}, READABLE_ID, SETTINGS, SITE_NAMES)

    assert " on " not in description.split(" during its")[0]  # no date clause
    assert "m long" not in description
    assert "scale error" not in description


def test_coverage_facts_prefers_the_newer_coverage_facts_when_recorded(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    registry_client.facts(READABLE_ID, {"coverage_area_m2": "15.1", "coverage_length_m": "5.7",
                                        "coverage_width_m": "2.9", "scan_area_m2": "999"})

    area, length, width = sp._coverage_facts(READABLE_ID)

    assert (area, length, width) == (15.1, 5.7, 2.9)


def test_coverage_facts_falls_back_to_scan_area_and_scan_extent(tmp_path, monkeypatch):
    """A survey processed before the newer coverage_* facts shipped (survey-4, T20261104-170423,
    true of MRS_T1_2024ann itself): only scan_area_m2 and scan_extent are recorded."""
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    registry_client.facts(READABLE_ID, {"scan_area_m2": "15.1335",
                                        "scan_extent": json.dumps([-5.0745, 1.7149, -1.0315, 5.9461, 2.9935,
                                                                   0.8057])})

    area, length, width = sp._coverage_facts(READABLE_ID)

    assert area == 15.1335
    assert length == pytest.approx(11.02, abs=0.01)
    assert width == pytest.approx(1.28, abs=0.01)


def test_coverage_facts_is_all_none_when_nothing_at_all_is_recorded(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    assert sp._coverage_facts(READABLE_ID) == (None, None, None)


# -- update_metadata_for_survey and update_metadata: --update-metadata's own PATCH, no Metashape -

def test_update_metadata_uses_the_recorded_uid_when_there_is_one(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    registry_client.facts(READABLE_ID, {"sketchfab_uploaded_at": "2026-11-06T12:00:00-04:00",
                                        "sketchfab_uid": "already-known-uid"})
    captured = {}
    monkeypatch.setattr(sketchfab_lookup, "patch_model_metadata",
                        lambda token, uid, title, description, tags: captured.update(uid=uid, title=title))

    def must_not_be_called(token, title, **kwargs):
        raise AssertionError("a recorded sketchfab_uid must never trigger a lookup")
    monkeypatch.setattr(sketchfab_lookup, "find_uploaded_model", must_not_be_called)

    row = {"readable_id": READABLE_ID}
    record = sp.update_metadata_for_survey(row, SETTINGS, SITE_NAMES, "tok", tmp_path / "out", None)

    assert record["status"] == "updated"
    assert captured["uid"] == "already-known-uid"


def test_update_metadata_uses_a_recorded_title_alone_when_the_uid_is_not_known(tmp_path, monkeypatch):
    """No sketchfab_uid recorded, but sketchfab_title is (an earlier --resolve-links already
    found it): that title alone is searched, never the human title or readable_id."""
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    registry_client.facts(READABLE_ID, {"sketchfab_uploaded_at": "2026-11-06T12:00:00-04:00",
                                        "sketchfab_title": "Flat Cay T5 TCRMP, 2024 Annual"})
    titles_tried = []

    def fake_find(token, title, **kwargs):
        titles_tried.append(title)
        return {"uid": "found-by-recorded-title"}
    monkeypatch.setattr(sketchfab_lookup, "find_uploaded_model", fake_find)
    monkeypatch.setattr(sketchfab_lookup, "patch_model_metadata", lambda *a, **k: None)

    record = sp.update_metadata_for_survey({"readable_id": READABLE_ID}, SETTINGS, SITE_NAMES, "tok",
                                           tmp_path / "out", None)

    assert titles_tried == ["Flat Cay T5 TCRMP, 2024 Annual"]
    assert record["status"] == "updated"


def test_update_metadata_tries_the_human_title_before_readable_id(tmp_path, monkeypatch):
    """Every survey published after 53098d8 went up titled with sketchfab_metadata.build_title's
    own human title, not its readable_id, so that is the first title searched for."""
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    registry_client.facts(READABLE_ID, {"sketchfab_uploaded_at": "2026-11-06T12:00:00-04:00"})
    titles_tried = []

    def fake_find(token, title, **kwargs):
        titles_tried.append(title)
        return {"uid": "found-by-human-title"}
    monkeypatch.setattr(sketchfab_lookup, "find_uploaded_model", fake_find)
    monkeypatch.setattr(sketchfab_lookup, "patch_model_metadata", lambda *a, **k: None)

    record = sp.update_metadata_for_survey({"readable_id": READABLE_ID}, SETTINGS, SITE_NAMES, "tok",
                                           tmp_path / "out", None)

    assert titles_tried == ["Meri Shoal T1 TCRMP, 2023 Annual"]
    assert record["status"] == "updated"
    assert record["sketchfab_url"] == sketchfab_lookup.SKETCHFAB_PAGE_URL.format(uid="found-by-human-title")
    assert registry_client.fact_value(READABLE_ID, "sketchfab_title") == "Meri Shoal T1 TCRMP, 2023 Annual"
    assert registry_client.fact_value(READABLE_ID, "sketchfab_uid") == "found-by-human-title"


def test_update_metadata_falls_back_to_the_old_readable_id_title_lookup(tmp_path, monkeypatch):
    """A survey published before 53098d8 went up titled with its own readable_id; the human
    title sketchfab_metadata.build_title now computes for it never matches, so the lookup must
    still reach readable_id as its own last candidate."""
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    registry_client.facts(READABLE_ID, {"sketchfab_uploaded_at": "2026-11-06T12:00:00-04:00"})
    titles_tried = []

    def fake_find(token, title, **kwargs):
        titles_tried.append(title)
        if title == READABLE_ID:
            return {"uid": "found-by-old-title"}
        raise sketchfab_copy.SketchfabCopyError(f"no Sketchfab model named {title!r} was found")
    monkeypatch.setattr(sketchfab_lookup, "find_uploaded_model", fake_find)
    monkeypatch.setattr(sketchfab_lookup, "patch_model_metadata", lambda *a, **k: None)

    record = sp.update_metadata_for_survey({"readable_id": READABLE_ID}, SETTINGS, SITE_NAMES, "tok",
                                           tmp_path / "out", None)

    assert titles_tried == ["Meri Shoal T1 TCRMP, 2023 Annual", READABLE_ID]
    assert record["status"] == "updated"
    assert record["sketchfab_url"] == sketchfab_lookup.SKETCHFAB_PAGE_URL.format(uid="found-by-old-title")
    assert registry_client.fact_value(READABLE_ID, "sketchfab_title") == READABLE_ID


def test_update_metadata_with_no_uploaded_at_is_refused(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    record = sp.update_metadata_for_survey({"readable_id": READABLE_ID}, SETTINGS, SITE_NAMES, "tok",
                                           tmp_path / "out", None)
    assert record["status"] == "refused"
    assert "sketchfab_uploaded_at" in record["reason"]


def test_update_metadata_a_lookup_that_fails_is_refused_not_raised(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    registry_client.facts(READABLE_ID, {"sketchfab_uploaded_at": "2026-11-06T12:00:00-04:00"})

    def refuse(token, title, **kwargs):
        raise sketchfab_copy.SketchfabCopyError("no Sketchfab model named 'x' was found")
    monkeypatch.setattr(sketchfab_lookup, "find_uploaded_model", refuse)

    record = sp.update_metadata_for_survey({"readable_id": READABLE_ID}, SETTINGS, SITE_NAMES, "tok",
                                           tmp_path / "out", None)

    assert record["status"] == "refused"


def test_update_metadata_reads_the_token_once_for_every_row(tmp_path, monkeypatch):
    reads = []
    rows = [{"readable_id": "A"}, {"readable_id": "B"}]

    def fake_read(entry):
        reads.append(entry)
        return "tok"

    def fake_update(row, settings, site_names, token, output_root, reference_angle):
        return {"readable_id": row["readable_id"], "status": "updated", "reason": "", "sketchfab_url": None}

    monkeypatch.setattr(sp, "read_sketchfab_token", fake_read)
    monkeypatch.setattr(sp, "update_metadata_for_survey", fake_update)
    monkeypatch.setattr(sp, "reference_long_axis", lambda output_root, **k: None)

    sp.update_metadata(rows, SETTINGS, {}, tmp_path / "out")

    assert len(reads) == 1


def test_update_metadata_of_no_rows_never_reads_the_keyring_or_the_reference(tmp_path, monkeypatch):
    def must_not_be_called(entry):
        raise AssertionError("no row to update must never need the keyring")

    def must_not_read_reference(output_root, **kwargs):
        raise AssertionError("no row to update must never need the reference survey's own OBJ")

    monkeypatch.setattr(sp, "read_sketchfab_token", must_not_be_called)
    monkeypatch.setattr(sp, "reference_long_axis", must_not_read_reference)

    assert sp.update_metadata([], SETTINGS, {}, tmp_path / "out") == []


# -- apply_viewer_options and reference_long_axis: shading, background, orientation -------------

def test_apply_viewer_options_always_sends_shading_and_background(tmp_path, monkeypatch):
    captured = {}
    monkeypatch.setattr(sketchfab_lookup, "patch_model_options",
                        lambda token, uid, **kwargs: captured.update(kwargs))

    sp.apply_viewer_options("tok", "uid-1", {"readable_id": READABLE_ID}, tmp_path / "out", None)

    assert captured["shading"] == sketchfab_lookup.SHADING_SHADELESS
    assert captured["background"] == sp.BACKGROUND_BLACK
    assert captured["orientation"] is None


def test_apply_viewer_options_computes_orientation_from_a_real_obj(tmp_path, monkeypatch):
    model_dir = tmp_path / "out" / READABLE_ID / "_fetched_model"
    model_dir.mkdir(parents=True)
    rotated_rectangle = [(-1.0, -5.0, 0.0), (-1.0, 5.0, 0.0), (1.0, 5.0, 0.0), (1.0, -5.0, 0.0), (0.0, 0.0, 0.01)]
    (model_dir / f"{READABLE_ID}.obj").write_text(
        "\n".join(f"v {x} {y} {z}" for x, y, z in rotated_rectangle) + "\nf 1 2 3\n", encoding="utf-8")
    row = {"readable_id": READABLE_ID, "output_location": str(tmp_path / "out" / READABLE_ID / "_fetched_model")}
    captured = {}
    monkeypatch.setattr(sketchfab_lookup, "patch_model_options",
                        lambda token, uid, **kwargs: captured.update(kwargs))
    monkeypatch.setattr(sp, "resolve_model_folder", lambda row, readable_id, *a, **k: model_dir)

    reference_angle = (0.0, 2)  # the reference's own long axis runs along the first horizontal axis
    sp.apply_viewer_options("tok", "uid-1", row, tmp_path / "out", reference_angle)

    assert captured["orientation"] == {"axis": [0.0, 0.0, 1.0], "angle": -90.0}


def test_apply_viewer_options_a_missing_obj_still_sends_shading_and_background(tmp_path, monkeypatch):
    captured = {}
    monkeypatch.setattr(sketchfab_lookup, "patch_model_options",
                        lambda token, uid, **kwargs: captured.update(kwargs))
    monkeypatch.setattr(sp, "resolve_model_folder",
                        lambda *a, **k: (_ for _ in ()).throw(sp.ToolRefusal("no model folder")))

    sp.apply_viewer_options("tok", "uid-1", {"readable_id": READABLE_ID}, tmp_path / "out", (0.0, 2))

    assert captured["shading"] == sketchfab_lookup.SHADING_SHADELESS
    assert captured["orientation"] is None


def test_reference_long_axis_is_none_when_the_reference_row_is_not_in_the_registry(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    assert sp.reference_long_axis(tmp_path / "out") is None


# -- main's --update-metadata wiring --------------------------------------------------------------

def test_main_update_metadata_sweeps_every_published_survey_with_no_readable_id(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    registry_client.update(READABLE_ID, step2_status="complete")
    registry_client.facts(READABLE_ID, {"sketchfab_uploaded_at": "2026-11-06T12:00:00-04:00",
                                        "sketchfab_uid": "known-uid"})
    monkeypatch.setattr(sketchfab_lookup, "patch_model_metadata", lambda *a, **k: None)

    code = sp.main(["--update-metadata"])

    assert code == sp.EXIT_OK


def test_main_update_metadata_with_nothing_published_is_a_quiet_ok(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)

    code = sp.main(["--update-metadata"])

    assert code == sp.EXIT_OK


def test_main_update_metadata_exit_code_reflects_a_refused_survey(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    registry_client.update(READABLE_ID, step2_status="complete")

    code = sp.main(["--readable-id", READABLE_ID, "--update-metadata"])

    assert code == sp.EXIT_FAILED


def test_main_update_metadata_never_detects_or_launches_metashape(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    registry_client.update(READABLE_ID, step2_status="complete")
    registry_client.facts(READABLE_ID, {"sketchfab_uploaded_at": "2026-11-06T12:00:00-04:00",
                                        "sketchfab_uid": "known-uid"})
    monkeypatch.setattr(sketchfab_lookup, "patch_model_metadata", lambda *a, **k: None)

    def must_not_be_called():
        raise AssertionError("--update-metadata must never detect or launch Metashape")
    monkeypatch.setattr(sp.run_phase2, "detect_metashape", must_not_be_called)

    code = sp.main(["--readable-id", READABLE_ID, "--update-metadata"])

    assert code == sp.EXIT_OK
