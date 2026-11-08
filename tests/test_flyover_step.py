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
import time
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
MODEL = {"path": "/x/models/MRS_T1_2024ann/MRS_T1_2024ann.obj"}
DEM = {"path": "/x/dems/MRS_T1_2024ann/MRS_T1_2024ann_dem.tif"}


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
    record = exporter.step_flyover(READABLE_ID, MODEL, DEM, ORTHO)
    assert record["path"] is None and record["files"] == {}
    assert "switched off" in record["note"]


def test_a_missing_interpreter_is_a_note_never_a_raise(tmp_path):
    missing = str(tmp_path / "no_such_python")
    exporter = make_exporter(tmp_path, enabled=True, interpreter=missing)
    record = exporter.step_flyover(READABLE_ID, MODEL, DEM, ORTHO)
    assert record["path"] is None and record["files"] == {}
    assert "is not installed" in record["note"]


def test_a_subprocess_that_writes_no_result_json_is_a_note_never_a_raise(tmp_path):
    interpreter = fake_interpreter(tmp_path, record=None, stderr="boom from the fake interpreter", exit_code=9)
    exporter = make_exporter(tmp_path, enabled=True, interpreter=interpreter)
    record = exporter.step_flyover(READABLE_ID, MODEL, DEM, ORTHO)
    assert record["path"] is None and record["files"] == {}
    assert "boom from the fake interpreter" in record["note"]


def test_a_subprocess_that_reports_an_error_is_a_note_never_a_raise(tmp_path):
    interpreter = fake_interpreter(tmp_path, record={"error": "a fault was injected"}, exit_code=1)
    exporter = make_exporter(tmp_path, enabled=True, interpreter=interpreter)
    record = exporter.step_flyover(READABLE_ID, MODEL, DEM, ORTHO)
    assert record["path"] is None and record["files"] == {}
    assert "a fault was injected" in record["note"]


def test_a_subprocess_that_times_out_is_a_note_never_a_raise(tmp_path):
    slow = tmp_path / "slow_interpreter.py"
    slow.write_text("#!/usr/bin/env python3\nimport time\ntime.sleep(5)\n", encoding="utf-8")
    slow.chmod(0o755)
    exporter = make_exporter(tmp_path, enabled=True, interpreter=str(slow), timeout_s=1)
    record = exporter.step_flyover(READABLE_ID, MODEL, DEM, ORTHO)
    assert record["path"] is None and record["files"] == {}
    assert "did not finish within" in record["note"]


def test_a_subprocess_that_reports_success_but_wrote_no_file_is_a_note_never_a_raise(tmp_path):
    """record has no "error" and exits 0, but --out was never written (make_video=False)."""
    interpreter = fake_interpreter(tmp_path, record={"frames": 480, "fps": 24}, make_video=False)
    exporter = make_exporter(tmp_path, enabled=True, interpreter=interpreter)
    record = exporter.step_flyover(READABLE_ID, MODEL, DEM, ORTHO)
    assert record["path"] is None and record["files"] == {}
    assert "does not exist" in record["note"]


def test_a_successful_subprocess_builds_the_files_dict(tmp_path):
    interpreter = fake_interpreter(tmp_path, record={"frames": 480, "fps": 24, "width_px": 1920,
                                                      "height_px": 1080, "seconds": 9.1}, make_video=True)
    exporter = make_exporter(tmp_path, enabled=True, interpreter=interpreter)

    record = exporter.step_flyover(READABLE_ID, MODEL, DEM, ORTHO)

    expected_path = os.path.join(exporter.out, "flyover", READABLE_ID + "_flyover.mp4")
    assert record["path"] == expected_path
    assert record["files"] == {expected_path: VIDEO_BYTES}
    assert record["frames"] == 480 and record["fps"] == 24


def test_a_successful_record_lets_a_later_resume_skip_rerendering(tmp_path):
    """product_ok sees the recorded file at its recorded size, so run_step reuses the record."""
    interpreter = fake_interpreter(tmp_path, record={"frames": 480, "fps": 24}, make_video=True)
    exporter = make_exporter(tmp_path, enabled=True, interpreter=interpreter)
    first = exporter.step_flyover(READABLE_ID, MODEL, DEM, ORTHO)
    first["ok"] = True
    assert exporter.product_ok(first) is True

    def must_not_be_called():
        raise AssertionError("a verified product must not be rebuilt")

    result = {"steps": {"flyover": first}}
    record = exporter.run_step(result, "flyover", READABLE_ID, must_not_be_called, mode="ours")
    assert record is first


def test_the_interpreter_path_reaches_the_subprocess_command(tmp_path, monkeypatch):
    """The built command names the configured interpreter, this file's own flyover.py, --blender,
    and --model, --dem and --ortho (every one of the three Voyager 2 already has for this chunk)."""
    captured = {}

    class FakeProc:
        """A Popen stand-in whose communicate() reports nothing written: a soft failure, never a raise."""

        pid = 424242
        returncode = 1

        def communicate(self, timeout=None):
            return "", ""

    def fake_popen(command, **kwargs):
        captured["command"], captured["kwargs"] = command, kwargs
        return FakeProc()

    monkeypatch.setattr(step2_export.subprocess, "Popen", fake_popen)
    exporter = make_exporter(tmp_path, enabled=True, interpreter=sys.executable)

    record = exporter.step_flyover(READABLE_ID, MODEL, DEM, ORTHO)

    assert captured["command"][0] == sys.executable
    assert captured["command"][1].endswith("flyover.py")
    assert "--blender" in captured["command"]
    assert "--model" in captured["command"] and MODEL["path"] in captured["command"]
    assert "--dem" in captured["command"] and DEM["path"] in captured["command"]
    assert "--ortho" in captured["command"] and ORTHO["path"] in captured["command"]
    assert record["path"] is None  # FakeProc wrote no result.json, so this is a soft-fail note


def test_a_missing_model_or_dem_omits_only_its_own_flag(tmp_path, monkeypatch):
    """model_export's own step can fail and return no usable path (ChunkFailed catches that before
    step_flyover is ever reached in a real run, but step_flyover itself must still degrade cleanly
    if it is ever called with one part missing): --model (or --dem) is left off the command rather
    than passed as the string "None", and the other two parts still reach it."""
    captured = {}

    class FakeProc:
        pid = 424243
        returncode = 1

        def communicate(self, timeout=None):
            return "", ""

    def fake_popen(command, **kwargs):
        captured["command"] = command
        return FakeProc()

    monkeypatch.setattr(step2_export.subprocess, "Popen", fake_popen)
    exporter = make_exporter(tmp_path, enabled=True, interpreter=sys.executable)

    exporter.step_flyover(READABLE_ID, None, DEM, ORTHO)

    assert "--model" not in captured["command"]
    assert "--dem" in captured["command"] and DEM["path"] in captured["command"]
    assert "--ortho" in captured["command"] and ORTHO["path"] in captured["command"]
    assert "None" not in captured["command"]


# -- D1: the setting off leaves no trace at all --------------------------------------------------

def test_with_flyover_disabled_run_chunk_emits_no_flyover_event_at_all(tmp_path, monkeypatch):
    """A turn with flyover.enabled false emits exactly the events a turn before this step existed
    would: no "stage": "flyover" (run_step always announces one before calling its function, so the
    guard belongs at the call site, not only inside step_flyover), no flyover note, and step_flyover
    itself is never reached. Review defect 1 (T20261104-171356). step_sketchfab is stubbed like
    every other non-focal step below (sketchfab is on by default, review T20261107, and READABLE_ID's
    own season is one flyover.SKETCHFAB_EXCLUDED_SEASONS excludes, so the real function would add a
    skip note here that has nothing to do with what this test is about)."""
    exporter = make_exporter(tmp_path, enabled=False)
    seen = []
    monkeypatch.setattr(step2_export.events, "emit", lambda kind, **kw: seen.append((kind, kw)))

    def record_call(name, extra=None):
        def step(*_args, **_kwargs):
            return dict(extra or {}, files={})
        return step

    def must_not_be_called(*_a, **_k):
        raise AssertionError("step_flyover must never run while flyover.enabled is false")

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
    exporter.step_flyover = must_not_be_called

    exporter.run_chunk(READABLE_ID, chunk=None, scan={"photos_missing": 0}, mode="fresh")

    stages = [kw["stage"] for kind, kw in seen if kind == "stage"]
    assert stages == ["dem_export", "ortho", "model_export", "colour_correction", "sketchfab", "markers",
                      "report", "report", "preview"]  # manual_edit_report announces itself as "report" too
    assert "flyover" not in stages
    assert not any(kind == "note" for kind, _kw in seen)
    assert "flyover" not in result_notes_text(seen)


def result_notes_text(seen) -> str:
    """Every "note" event's text, joined, for a substring check that a word never appears anywhere."""
    return " ".join(kw.get("text", "") for kind, kw in seen if kind == "note")


# -- D2: a hang never orphans ffmpeg ---------------------------------------------------------------

FAKE_INNER_TIMEOUT_ARG = "--timeout-s"


def test_the_inner_timeout_passed_to_flyover_is_strictly_below_the_outer_one(tmp_path, monkeypatch):
    """flyover.py's own --timeout-s is below step_flyover's own outer timeout, with margin, so the
    inner, self-cleaning ffmpeg kill (src/flyover.py's _run_ffmpeg_over_frames) always has time to
    fire first in an ordinary hang. Review defect 2 (T20261104-171356)."""
    captured = {}

    class FakeProc:
        pid = 4242424243

        def communicate(self, timeout=None):
            if timeout is not None:
                raise step2_export.subprocess.TimeoutExpired(cmd="x", timeout=timeout)
            return "", ""  # the drain call after the kill, no timeout given

        def kill(self):
            pass  # exercised only if os.getpgid(pid) itself fails on this fake, nonexistent pid

    def fake_popen(command, **kwargs):
        captured["command"], captured["kwargs"] = command, kwargs
        return FakeProc()

    monkeypatch.setattr(step2_export.subprocess, "Popen", fake_popen)
    exporter = make_exporter(tmp_path, enabled=True, interpreter=sys.executable, timeout_s=600)

    record = exporter.step_flyover(READABLE_ID, MODEL, DEM, ORTHO)

    command = captured["command"]
    inner_timeout = float(command[command.index(FAKE_INNER_TIMEOUT_ARG) + 1])
    assert 0 < inner_timeout < 600
    assert captured["kwargs"].get("start_new_session") is True
    assert record["path"] is None and "did not finish within" in record["note"]


def test_a_hang_leaves_no_orphan_process_behind(tmp_path):
    """Reproduces the reviewer's finding directly: a stand-in flyover.py spawns a real child process
    (standing in for ffmpeg) and then hangs itself, forcing step_flyover's own outer timeout, not
    flyover.py's own inner one, to be what fires. The fix (flyover.py runs in its own process group;
    the outer timeout kills that whole group, not only flyover.py's own pid) must leave the spawned
    child dead too; before the fix it was still running, unbounded, after step_flyover returned."""
    interpreter = tmp_path / "hanging_interpreter.py"
    interpreter.write_text(
        "#!/usr/bin/env python3\n"
        "import os, subprocess, sys, time\n"
        "args = dict(zip(sys.argv[2::2], sys.argv[3::2]))\n"
        "pid_path = os.path.join(os.path.dirname(args['--result-json']), 'child.pid')\n"
        "os.makedirs(os.path.dirname(pid_path), exist_ok=True)\n"
        "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
        "with open(pid_path, 'w', encoding='utf-8') as handle:\n"
        "    handle.write(str(child.pid))\n"
        "time.sleep(60)\n",  # flyover.py itself also hangs: the outer timeout, not the inner one, must act
        encoding="utf-8")
    interpreter.chmod(0o755)
    exporter = make_exporter(tmp_path, enabled=True, interpreter=str(interpreter), timeout_s=2)

    record = exporter.step_flyover(READABLE_ID, MODEL, DEM, ORTHO)

    assert record["path"] is None and "did not finish within" in record["note"]
    pid_path = os.path.join(exporter.out, step2_export.FLYOVER_RESULTS_SUBDIR, "child.pid")
    with open(pid_path, encoding="utf-8") as handle:
        child_pid = int(handle.read().strip())
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        try:
            os.kill(child_pid, 0)
        except ProcessLookupError:
            break
        time.sleep(0.1)
    else:
        raise AssertionError(f"child pid {child_pid} is still alive; the outer timeout did not kill its group")
