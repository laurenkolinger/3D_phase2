"""
Module: tests/test_colour_correction_step.py
Purpose: step2_export.py's own wiring of the colour correction step, as
    opposed to the correction's real arithmetic (tested in
    tests/test_texture_tone.py and tests/test_texture_tone_apply.py) or its
    real end-to-end effect on delivered bytes (tested in
    tests/test_colour_correction_integration.py, which needs numpy and
    tifffile). Covered here: run_chunk runs colour_correction after
    model_export and before markers and preview; colour_correction.enabled
    false returns a note and starts no subprocess; a missing interpreter
    fails the survey loudly before any subprocess is tried; a subprocess
    that writes no tone.json fails with its stderr; one that writes
    tone.json with an "error" fails with that reason; one that times out
    fails loudly; a successful subprocess's pages and orthomosaic become
    this step's own "files" (for a later resume's product_ok) and resync
    step_model's and step_ortho's own recorded sizes; no orthomosaic given
    means no --ortho flag and no ortho_record.
Inputs: folders made under pytest's tmp_path; tiny stand-in interpreters
    written as plain Python scripts with a shebang, which need nothing
    this module's own Python does not already have.
Outputs: none outside tmp_path.
Environment: needs no numpy, tifffile or any other third-party package in
    its own process; runs under the default test Python
    (/mnt/rip/vicarius_drive/vicarius_ui_os/.venv/bin/python).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

CLONE = Path(__file__).resolve().parents[1]
SRC = CLONE / "src"
sys.path.insert(0, str(SRC))

import params as params_module  # noqa: E402
import step2_export  # noqa: E402

READABLE_ID = "MRS_T1_2024ann"
FAKE_INTERPRETER_NAME = "fake_interpreter.py"
FAKE_INTERPRETER_BODY = (
    "#!/usr/bin/env python3\n"
    "import json, os, sys\n"
    "args = dict(zip(sys.argv[2::2], sys.argv[3::2]))\n"
    "tone_json = args.get('--tone-json')\n"
    "record = {record!r}\n"
    "if tone_json and record is not None:\n"
    "    os.makedirs(os.path.dirname(tone_json), exist_ok=True)\n"
    "    with open(tone_json, 'w', encoding='utf-8') as handle:\n"
    "        json.dump(record, handle)\n"
    "sys.stderr.write({stderr!r})\n"
    "sys.exit({exit_code})\n"
)


def fake_interpreter(tmp_path: Path, record: dict = None, stderr: str = "", exit_code: int = 0) -> str:
    """A tiny executable standing in for colour_correction.interpreter, needing nothing but stdlib.

    When `record` is given, it writes that dict as the --tone-json file
    before exiting, the same contract tools/texture_tone_apply.py keeps;
    `record=None` simulates a crash before that file is ever written.
    """
    path = tmp_path / FAKE_INTERPRETER_NAME
    path.write_text(FAKE_INTERPRETER_BODY.format(record=record, stderr=stderr, exit_code=exit_code),
                    encoding="utf-8")
    path.chmod(0o755)
    return str(path)


def make_exporter(tmp_path: Path, **colour_overrides) -> step2_export.Exporter:
    """A minimal real Exporter over a real output folder, colour_correction overridden for the test."""
    full_params, _version = params_module.load()
    full_params["colour_correction"] = dict(full_params["colour_correction"], **colour_overrides)
    output = tmp_path / "MRS_T1_3doutput"
    output.mkdir(parents=True, exist_ok=True)
    return step2_export.Exporter(ms=None, plan={"params": full_params, "output_folder": str(output)})


# -- run_chunk's ordering -----------------------------------------------------------------------------------

def test_colour_correction_runs_after_model_export_and_before_markers_and_preview(tmp_path):
    exporter = make_exporter(tmp_path, enabled=True, interpreter=sys.executable)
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
    exporter.step_markers = record_call("markers")
    exporter.step_report = record_call("report")
    exporter.step_manual_edit_report = record_call("manual_edit_report")
    exporter.step_preview = record_call("preview")

    exporter.run_chunk(READABLE_ID, chunk=None, scan={"photos_missing": 0}, mode="fresh")

    assert order.index("model_export") < order.index("colour_correction") < order.index("markers")
    assert order.index("colour_correction") < order.index("preview")


def test_colour_correction_still_runs_when_the_orthomosaic_was_not_built(tmp_path):
    """Missing photos means no ortho and an eventual ChunkFailed, but colour_correction still ran on the texture."""
    exporter = make_exporter(tmp_path, enabled=True, interpreter=sys.executable)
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
    exporter.step_markers = record_call("markers")
    exporter.step_report = record_call("report")
    exporter.step_manual_edit_report = record_call("manual_edit_report")
    exporter.step_preview = record_call("preview")

    with pytest.raises(step2_export.ChunkFailed, match="photos are missing"):
        exporter.run_chunk(READABLE_ID, chunk=None, scan={"photos_missing": 3, "first_missing_photo": "a.jpg"},
                           mode="fresh")

    assert "colour_correction" in order and "preview" not in order


# -- step_colour_correction's own orchestration -------------------------------------------------------------

def test_disabled_colour_correction_returns_a_note_and_starts_no_subprocess(tmp_path, monkeypatch):
    exporter = make_exporter(tmp_path, enabled=False)

    def boom(*_a, **_k):
        raise AssertionError("no subprocess should run when colour_correction.enabled is false")

    monkeypatch.setattr(step2_export.subprocess, "run", boom)
    record = exporter.step_colour_correction(READABLE_ID, None, {"steps": {}})
    assert record["enabled"] is False and record["files"] == {}
    assert "switched off" in record["note"]


def test_a_missing_interpreter_fails_the_survey_loudly_before_any_subprocess(tmp_path):
    missing = str(tmp_path / "no_such_python")
    exporter = make_exporter(tmp_path, enabled=True, interpreter=missing)
    with pytest.raises(step2_export.ChunkFailed, match="is not installed"):
        exporter.step_colour_correction(READABLE_ID, None, {"steps": {}})


def test_a_subprocess_that_writes_no_tone_json_fails_with_its_stderr(tmp_path):
    interpreter = fake_interpreter(tmp_path, record=None, stderr="boom from the fake interpreter", exit_code=9)
    exporter = make_exporter(tmp_path, enabled=True, interpreter=interpreter)
    with pytest.raises(step2_export.ChunkFailed, match="boom from the fake interpreter"):
        exporter.step_colour_correction(READABLE_ID, None, {"steps": {}})


def test_a_subprocess_that_reports_an_error_fails_with_that_reason(tmp_path):
    interpreter = fake_interpreter(tmp_path, record={"error": "a fault was injected"}, exit_code=1)
    exporter = make_exporter(tmp_path, enabled=True, interpreter=interpreter)
    with pytest.raises(step2_export.ChunkFailed, match="a fault was injected"):
        exporter.step_colour_correction(READABLE_ID, None, {"steps": {}})


def test_a_subprocess_that_times_out_fails_loudly(tmp_path):
    slow = tmp_path / "slow_interpreter.py"
    slow.write_text("#!/usr/bin/env python3\nimport time\ntime.sleep(5)\n", encoding="utf-8")
    slow.chmod(0o755)
    exporter = make_exporter(tmp_path, enabled=True, interpreter=str(slow), timeout_s=1)
    with pytest.raises(step2_export.ChunkFailed, match="did not finish within"):
        exporter.step_colour_correction(READABLE_ID, None, {"steps": {}})


def test_a_successful_subprocess_builds_the_files_dict_and_resyncs_siblings(tmp_path):
    page_path = str(tmp_path / "models" / READABLE_ID / f"{READABLE_ID}.tif")
    ortho_path = str(tmp_path / "ortho" / READABLE_ID / f"{READABLE_ID}_ortho.tif")
    tool_record = {"curve": {"exposure_stops": 0.4, "contrast_factor": 1.1}, "held_back": False,
                   "before": {"low": 0.1, "median": 0.3, "high": 0.8}, "error": None,
                   "pages": [{"path": page_path, "bytes": 555}],
                   "ortho_record": {"path": ortho_path, "bytes": 999}}
    interpreter = fake_interpreter(tmp_path, record=tool_record)
    exporter = make_exporter(tmp_path, enabled=True, interpreter=interpreter)
    result = {"steps": {"model_export": {"files": {page_path: 1}}, "ortho": {"files": {ortho_path: 2}}}}

    step_record = exporter.step_colour_correction(READABLE_ID, {"path": ortho_path}, result)

    assert step_record["files"] == {page_path: 555, ortho_path: 999}
    assert step_record["curve"] == tool_record["curve"] and step_record["held_back"] is False
    assert step_record["before"] == tool_record["before"]
    # step_model's and step_ortho's own recorded sizes are kept in step with what was rewritten
    assert result["steps"]["model_export"]["files"][page_path] == 555
    assert result["steps"]["ortho"]["files"][ortho_path] == 999


def test_a_sibling_file_not_in_the_recorded_result_is_left_alone(tmp_path):
    """_resync_sibling_file_size never adds a key a sibling step never recorded."""
    page_path = str(tmp_path / "models" / READABLE_ID / f"{READABLE_ID}.tif")
    tool_record = {"curve": {"exposure_stops": 0.0, "contrast_factor": 1.0}, "held_back": True,
                   "before": {}, "error": None, "pages": [{"path": page_path, "bytes": 42}], "ortho_record": None}
    interpreter = fake_interpreter(tmp_path, record=tool_record)
    exporter = make_exporter(tmp_path, enabled=True, interpreter=interpreter)
    result = {"steps": {}}  # no model_export record at all

    exporter.step_colour_correction(READABLE_ID, None, result)

    assert result["steps"] == {}  # nothing invented


def test_no_orthomosaic_given_means_no_ortho_record(tmp_path):
    tool_record = {"curve": {"exposure_stops": 0.0, "contrast_factor": 1.0}, "held_back": True,
                   "before": {}, "error": None, "pages": [], "ortho_record": None}
    interpreter = fake_interpreter(tmp_path, record=tool_record)
    exporter = make_exporter(tmp_path, enabled=True, interpreter=interpreter)
    step_record = exporter.step_colour_correction(READABLE_ID, None, {"steps": {}})
    assert step_record["files"] == {} and step_record["held_back"] is True


def test_the_tone_json_path_sits_under_the_output_folders_colour_subfolder(tmp_path):
    captured = {}

    def capture_run(command, **_kwargs):
        captured["command"] = command
        tone_json = command[command.index("--tone-json") + 1]
        os.makedirs(os.path.dirname(tone_json), exist_ok=True)
        with open(tone_json, "w", encoding="utf-8") as handle:
            import json
            json.dump({"curve": {"exposure_stops": 0, "contrast_factor": 1}, "held_back": True, "before": {},
                      "error": None, "pages": [], "ortho_record": None}, handle)

        class _Done:
            returncode = 0
            stderr = ""
        return _Done()

    exporter = make_exporter(tmp_path, enabled=True, interpreter=sys.executable)
    import unittest.mock
    with unittest.mock.patch.object(step2_export.subprocess, "run", side_effect=capture_run):
        exporter.step_colour_correction(READABLE_ID, None, {"steps": {}})
    tone_json = captured["command"][captured["command"].index("--tone-json") + 1]
    assert tone_json == os.path.join(exporter.out, step2_export.COLOUR_JSON_SUBDIR, READABLE_ID + "_tone.json")
    assert captured["command"][0] == sys.executable
    assert captured["command"][2:4] == ["--mtl", os.path.join(exporter.out, "models", READABLE_ID,
                                                              READABLE_ID + ".mtl")]
    assert "--ortho" not in captured["command"]
