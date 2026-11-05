"""
Module: tests/test_flyover_step.py
Purpose: step2_export.py's own wiring of the flyover step, as opposed to
    the video's real rendering (tests/test_flyover.py for the pure path
    and label math, tests/test_flyover_render.py for a real rendered MP4).
    Covered here: run_chunk runs flyover after preview, only when an
    orthomosaic was built; flyover.enabled false returns a note and starts
    no subprocess; a missing interpreter, a subprocess that writes no
    result.json, one that reports an error, one that times out, and one
    that exits 0 but leaves no file at --out all come back as a note on
    the step, never a raised ChunkFailed (the one behaviour that sets this
    step apart from colour_correction); a successful subprocess's own
    frame count and size become this step's "files" for a later resume's
    product_ok.
Inputs: folders made under pytest's tmp_path; tiny stand-in interpreters
    written as plain Python scripts with a shebang, which need nothing
    this module's own Python does not already have.
Outputs: none outside tmp_path.
Environment: needs no rasterio, numpy or Pillow in its own process; runs
    under the default test Python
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
FAKE_INTERPRETER_NAME = "fake_flyover_interpreter.py"
# Mirrors flyover.py's own CLI contract: --result-json names where to write the outcome; a video
# of VIDEO_BYTES zero bytes is written at --out first when make_video is true, so a successful
# record can point at a real file for os.path.getsize.
FAKE_INTERPRETER_BODY = (
    "#!/usr/bin/env python3\n"
    "import json, os, sys\n"
    "args = dict(zip(sys.argv[2::2], sys.argv[3::2]))\n"
    "if {make_video!r}:\n"
    "    os.makedirs(os.path.dirname(args['--out']), exist_ok=True)\n"
    "    with open(args['--out'], 'wb') as handle:\n"
    "        handle.write(b'0' * {video_bytes})\n"
    "record = {record!r}\n"
    "if args.get('--result-json') and record is not None:\n"
    "    os.makedirs(os.path.dirname(args['--result-json']), exist_ok=True)\n"
    "    with open(args['--result-json'], 'w', encoding='utf-8') as handle:\n"
    "        json.dump(record, handle)\n"
    "sys.stderr.write({stderr!r})\n"
    "sys.exit({exit_code})\n"
)
VIDEO_BYTES = 999


def fake_interpreter(tmp_path: Path, record: dict = None, stderr: str = "", exit_code: int = 0,
                     make_video: bool = False) -> str:
    """A tiny executable standing in for flyover.interpreter, needing nothing but stdlib.

    When `record` is given, it writes that dict as the --result-json file
    before exiting, the same contract src/flyover.py keeps; `record=None`
    simulates a crash before that file is ever written. `make_video=True`
    also writes VIDEO_BYTES of filler at --out, simulating a successful render.
    """
    path = tmp_path / FAKE_INTERPRETER_NAME
    path.write_text(FAKE_INTERPRETER_BODY.format(record=record, stderr=stderr, exit_code=exit_code,
                                                 make_video=make_video, video_bytes=VIDEO_BYTES),
                    encoding="utf-8")
    path.chmod(0o755)
    return str(path)


def make_exporter(tmp_path: Path, **flyover_overrides) -> step2_export.Exporter:
    """A minimal real Exporter over a real output folder, flyover overridden for the test."""
    full_params, _version = params_module.load()
    full_params["flyover"] = dict(full_params["flyover"], **flyover_overrides)
    output = tmp_path / "MRS_T1_3doutput"
    output.mkdir(parents=True, exist_ok=True)
    return step2_export.Exporter(ms=None, plan={"params": full_params, "output_folder": str(output)})


ORTHO = {"path": "/x/ortho/MRS_T1_2024ann/MRS_T1_2024ann_ortho.tif"}


# -- run_chunk's ordering --------------------------------------------------------------------------

def test_flyover_runs_after_preview_and_only_when_an_orthomosaic_was_built(tmp_path):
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
    exporter.step_flyover = record_call("flyover")

    exporter.run_chunk(READABLE_ID, chunk=None, scan={"photos_missing": 0}, mode="fresh")

    assert order.index("preview") < order.index("flyover")


def test_flyover_never_runs_when_the_orthomosaic_was_not_built(tmp_path):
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

    with pytest.raises(step2_export.ChunkFailed, match="photos are missing"):
        exporter.run_chunk(READABLE_ID, chunk=None, scan={"photos_missing": 3, "first_missing_photo": "a.jpg"},
                           mode="fresh")

    assert "flyover" not in order


# -- step_flyover's own orchestration: never a ChunkFailed -----------------------------------------

def test_disabled_flyover_returns_a_note_and_starts_no_subprocess(tmp_path, monkeypatch):
    exporter = make_exporter(tmp_path, enabled=False)

    def boom(*_a, **_k):
        raise AssertionError("no subprocess should run when flyover.enabled is false")

    monkeypatch.setattr(step2_export.subprocess, "run", boom)
    record = exporter.step_flyover(READABLE_ID, ORTHO)
    assert record["path"] is None and record["files"] == {}
    assert "switched off" in record["note"]


def test_a_missing_interpreter_is_a_note_never_a_raise(tmp_path):
    missing = str(tmp_path / "no_such_python")
    exporter = make_exporter(tmp_path, enabled=True, interpreter=missing)
    record = exporter.step_flyover(READABLE_ID, ORTHO)
    assert record["path"] is None and record["files"] == {}
    assert "is not installed" in record["note"]


def test_a_subprocess_that_writes_no_result_json_is_a_note_never_a_raise(tmp_path):
    interpreter = fake_interpreter(tmp_path, record=None, stderr="boom from the fake interpreter", exit_code=9)
    exporter = make_exporter(tmp_path, enabled=True, interpreter=interpreter)
    record = exporter.step_flyover(READABLE_ID, ORTHO)
    assert record["path"] is None and record["files"] == {}
    assert "boom from the fake interpreter" in record["note"]


def test_a_subprocess_that_reports_an_error_is_a_note_never_a_raise(tmp_path):
    interpreter = fake_interpreter(tmp_path, record={"error": "a fault was injected"}, exit_code=1)
    exporter = make_exporter(tmp_path, enabled=True, interpreter=interpreter)
    record = exporter.step_flyover(READABLE_ID, ORTHO)
    assert record["path"] is None and record["files"] == {}
    assert "a fault was injected" in record["note"]


def test_a_subprocess_that_times_out_is_a_note_never_a_raise(tmp_path):
    slow = tmp_path / "slow_interpreter.py"
    slow.write_text("#!/usr/bin/env python3\nimport time\ntime.sleep(5)\n", encoding="utf-8")
    slow.chmod(0o755)
    exporter = make_exporter(tmp_path, enabled=True, interpreter=str(slow), timeout_s=1)
    record = exporter.step_flyover(READABLE_ID, ORTHO)
    assert record["path"] is None and record["files"] == {}
    assert "did not finish within" in record["note"]


def test_a_subprocess_that_reports_success_but_wrote_no_file_is_a_note_never_a_raise(tmp_path):
    """record has no "error" and exits 0, but --out was never written (make_video=False)."""
    interpreter = fake_interpreter(tmp_path, record={"frames": 480, "fps": 24}, make_video=False)
    exporter = make_exporter(tmp_path, enabled=True, interpreter=interpreter)
    record = exporter.step_flyover(READABLE_ID, ORTHO)
    assert record["path"] is None and record["files"] == {}
    assert "does not exist" in record["note"]


def test_a_successful_subprocess_builds_the_files_dict(tmp_path):
    interpreter = fake_interpreter(tmp_path, record={"frames": 480, "fps": 24, "width_px": 1920,
                                                      "height_px": 1080, "seconds": 9.1}, make_video=True)
    exporter = make_exporter(tmp_path, enabled=True, interpreter=interpreter)

    record = exporter.step_flyover(READABLE_ID, ORTHO)

    expected_path = os.path.join(exporter.out, "flyover", READABLE_ID + "_flyover.mp4")
    assert record["path"] == expected_path
    assert record["files"] == {expected_path: VIDEO_BYTES}
    assert record["frames"] == 480 and record["fps"] == 24


def test_a_successful_record_lets_a_later_resume_skip_rerendering(tmp_path):
    """product_ok sees the recorded file at its recorded size, so run_step reuses the record."""
    interpreter = fake_interpreter(tmp_path, record={"frames": 480, "fps": 24}, make_video=True)
    exporter = make_exporter(tmp_path, enabled=True, interpreter=interpreter)
    first = exporter.step_flyover(READABLE_ID, ORTHO)
    first["ok"] = True
    assert exporter.product_ok(first) is True

    def must_not_be_called():
        raise AssertionError("a verified product must not be rebuilt")

    result = {"steps": {"flyover": first}}
    record = exporter.run_step(result, "flyover", READABLE_ID, must_not_be_called, mode="ours")
    assert record is first


def test_the_interpreter_path_reaches_the_subprocess_command(tmp_path, monkeypatch):
    """The built command names the configured interpreter, this file's own flyover.py, and --ortho."""
    captured = {}

    class FakeDone:
        """A subprocess.run result that wrote nothing: step_flyover reads this as a soft failure."""

        returncode = 1
        stdout = ""
        stderr = ""

    def fake_run(command, **_kwargs):
        captured["command"] = command
        return FakeDone()

    monkeypatch.setattr(step2_export.subprocess, "run", fake_run)
    exporter = make_exporter(tmp_path, enabled=True, interpreter=sys.executable)

    record = exporter.step_flyover(READABLE_ID, ORTHO)

    assert captured["command"][0] == sys.executable
    assert captured["command"][1].endswith("flyover.py")
    assert "--ortho" in captured["command"] and ORTHO["path"] in captured["command"]
    assert record["path"] is None  # FakeDone wrote no result.json, so this is a soft-fail note
