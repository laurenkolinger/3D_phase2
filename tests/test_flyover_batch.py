"""
Module: tests/test_flyover_batch.py
Purpose: tools/flyover_batch.py, the retroactive flyover-video batch tool: the diver-altitude
    lookup from a real step2 PDF report (cm and m units, every fallback path), finding a survey's
    own vigil_manifest.json beside its model folder, the cores/parallel/2 thread split, request-id
    flattening, skip-unless-force, and the orchestration of one survey with flyover.py itself
    stubbed (no Blender, no real render, is started by this suite). resolve_model_folder itself
    is tools/sketchfab_publish.py's own and is not retested here (test_sketchfab_publish_tool.py
    already covers it); these tests only check that flyover_batch.py calls it and handles its
    ToolRefusal the same way.
Inputs: real step2 PDF reports already on this box
    (vicarius/_METADATA/3d/snapshots/<id>/step2/<id>_step2.pdf, read only) for the PDF-parsing
    tests; tests/fake_project.py's World, under pytest's tmp_path, for the registry-touching ones.
Outputs: none outside tmp_path.
Environment: runs under the default test Python
    (/mnt/rip/vicarius_drive/vicarius_ui_os/.venv/bin/python); the PDF-parsing tests also need
    pdftotext (poppler-utils) and are skipped when it is not installed.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

CLONE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CLONE / "src"))
sys.path.insert(0, str(CLONE / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fake_project  # noqa: E402
import flyover3d_path  # noqa: E402
import flyover_batch as fbatch  # noqa: E402
import registry_client  # noqa: E402
import sketchfab_publish  # noqa: E402

READABLE_ID = fake_project.IDS[0]
REAL_SNAPSHOTS_ROOT = fbatch.default_snapshots_root()  # the folder the lookup itself reads
PDFTOTEXT_MISSING = shutil.which("pdftotext") is None

# -- output_root --------------------------------------------------------------------------------

def test_output_root_follows_the_override(monkeypatch, tmp_path):
    monkeypatch.setenv(fbatch.OUTPUT_ENV, str(tmp_path / "custom"))
    assert fbatch.output_root() == tmp_path / "custom"


def test_output_root_defaults_to_a_sibling_of_the_voyager2_stage(monkeypatch, tmp_path):
    monkeypatch.delenv(fbatch.OUTPUT_ENV, raising=False)
    monkeypatch.setenv("VOYAGER2_STAGE_ROOT", str(tmp_path / "driver_staging" / "voyager2_stage"))
    assert fbatch.output_root() == tmp_path / "driver_staging" / "flyover"


# -- requested_ids --------------------------------------------------------------------------------

def test_requested_ids_flattens_repeats_and_commas():
    assert fbatch.requested_ids(["A,B", " C ", "D,,E"]) == ["A", "B", "C", "D", "E"]


def test_requested_ids_of_nothing_is_empty():
    assert fbatch.requested_ids([]) == []


# -- render_threads -------------------------------------------------------------------------------

def test_render_threads_is_cores_over_parallel_over_two():
    assert fbatch.render_threads(4, cpu_count=64) == 8
    assert fbatch.render_threads(1, cpu_count=64) == 32
    assert fbatch.render_threads(8, cpu_count=64) == 4


def test_render_threads_floors_at_one_rather_than_zero():
    assert fbatch.render_threads(100, cpu_count=4) == 1
    assert fbatch.render_threads(4, cpu_count=1) == 1


def test_render_threads_uses_os_cpu_count_when_none_given(monkeypatch):
    monkeypatch.setattr(fbatch.os, "cpu_count", lambda: 16)
    assert fbatch.render_threads(4) == 2


# -- diver_altitude_from_step2_report --------------------------------------------------------------

def test_missing_report_falls_back_to_the_default_with_a_note(tmp_path):
    altitude, note = fbatch.diver_altitude_from_step2_report("NO_SUCH_SURVEY", snapshots_root=tmp_path)
    assert altitude == flyover3d_path.DEFAULT_DIVER_ALTITUDE_M
    assert "no step2 report" in note


def test_pdftotext_that_cannot_start_falls_back_with_a_note(tmp_path):
    report_dir = tmp_path / READABLE_ID / "step2"
    report_dir.mkdir(parents=True)
    (report_dir / f"{READABLE_ID}_step2.pdf").write_bytes(b"%PDF-1.4 not a real pdf")

    def run(*_a, **_k):
        raise FileNotFoundError("no such file: pdftotext")

    altitude, note = fbatch.diver_altitude_from_step2_report(READABLE_ID, snapshots_root=tmp_path, run=run)
    assert altitude == flyover3d_path.DEFAULT_DIVER_ALTITUDE_M
    assert "could not be run" in note


def test_pdftotext_non_zero_exit_falls_back_with_a_note(tmp_path):
    report_dir = tmp_path / READABLE_ID / "step2"
    report_dir.mkdir(parents=True)
    (report_dir / f"{READABLE_ID}_step2.pdf").write_bytes(b"%PDF-1.4 not a real pdf")

    def run(command, **kwargs):
        return subprocess.CompletedProcess(command, 1, "", "Syntax Error: broken pdf")

    altitude, note = fbatch.diver_altitude_from_step2_report(READABLE_ID, snapshots_root=tmp_path, run=run)
    assert altitude == flyover3d_path.DEFAULT_DIVER_ALTITUDE_M
    assert "exited 1" in note


def test_no_flying_altitude_line_falls_back_with_a_note(tmp_path):
    report_dir = tmp_path / READABLE_ID / "step2"
    report_dir.mkdir(parents=True)
    (report_dir / f"{READABLE_ID}_step2.pdf").write_bytes(b"%PDF-1.4 not a real pdf")

    def run(command, **kwargs):
        return subprocess.CompletedProcess(command, 0, "Some other report text\nNo altitude here\n", "")

    altitude, note = fbatch.diver_altitude_from_step2_report(READABLE_ID, snapshots_root=tmp_path, run=run)
    assert altitude == flyover3d_path.DEFAULT_DIVER_ALTITUDE_M
    assert "Flying altitude" in note


def test_a_centimetre_reading_is_divided_by_a_hundred(tmp_path):
    report_dir = tmp_path / READABLE_ID / "step2"
    report_dir.mkdir(parents=True)
    (report_dir / f"{READABLE_ID}_step2.pdf").write_bytes(b"%PDF-1.4 not a real pdf")

    def run(command, **kwargs):
        return subprocess.CompletedProcess(command, 0, "Flying altitude:     68.5 cm   Tie points: 1\n", "")

    altitude, note = fbatch.diver_altitude_from_step2_report(READABLE_ID, snapshots_root=tmp_path, run=run)
    assert altitude == pytest.approx(0.685)
    assert note == ""


def test_a_metre_reading_is_used_directly(tmp_path):
    report_dir = tmp_path / READABLE_ID / "step2"
    report_dir.mkdir(parents=True)
    (report_dir / f"{READABLE_ID}_step2.pdf").write_bytes(b"%PDF-1.4 not a real pdf")

    def run(command, **kwargs):
        return subprocess.CompletedProcess(command, 0, "Flying altitude:     1.07 m   Tie points: 1\n", "")

    altitude, note = fbatch.diver_altitude_from_step2_report(READABLE_ID, snapshots_root=tmp_path, run=run)
    assert altitude == pytest.approx(1.07)
    assert note == ""


@pytest.mark.skipif(PDFTOTEXT_MISSING, reason="pdftotext (poppler-utils) is not installed")
@pytest.mark.skipif(not (REAL_SNAPSHOTS_ROOT / "MRS_T1_2023ann" / "step2").is_dir(),
                    reason="MRS_T1_2023ann's own real step2 report is not on this box")
def test_a_real_step2_report_reads_its_own_known_altitude():
    """MRS_T1_2023ann's own real, recorded altitude (Voyager 2's step2 report, "Flying altitude:
    68.5 cm"), used throughout this package's own test fixtures (mrs_t1_2023ann_terrain_profile.
    DIVER_ALTITUDE_M): the real pdftotext binary, the real PDF, no stand-in."""
    altitude, note = fbatch.diver_altitude_from_step2_report("MRS_T1_2023ann")
    assert altitude == pytest.approx(0.685)
    assert note == ""


# -- find_vigil_manifest --------------------------------------------------------------------------

def test_find_vigil_manifest_found_beside_the_output_folder(tmp_path):
    output = tmp_path / "MRS_T1_3doutput"
    model_dir = output / "models" / READABLE_ID
    model_dir.mkdir(parents=True)
    (output / "vigil_manifest.json").write_text("{}", encoding="utf-8")

    found = fbatch.find_vigil_manifest(model_dir)

    assert found == output / "vigil_manifest.json"


def test_find_vigil_manifest_missing_is_none(tmp_path):
    output = tmp_path / "MRS_T1_3doutput"
    model_dir = output / "models" / READABLE_ID
    model_dir.mkdir(parents=True)

    assert fbatch.find_vigil_manifest(model_dir) is None


def test_find_vigil_manifest_is_none_for_a_bare_fetched_copy(tmp_path):
    """A Shelf-fetched model folder (sketchfab_publish.FETCHED_MODEL_DIRNAME) carries no sibling
    manifest at all (only the model files were pulled); even one placed two levels up by
    coincidence must not be returned, since it belongs to a different survey's own fetch root."""
    fetched = tmp_path / READABLE_ID / sketchfab_publish.FETCHED_MODEL_DIRNAME
    fetched.mkdir(parents=True)
    (tmp_path / "vigil_manifest.json").write_text("{}", encoding="utf-8")

    assert fbatch.find_vigil_manifest(fetched) is None


# -- process_survey: orchestration of one survey, flyover.py stubbed ----------------------------

def _row(output_location: str) -> dict:
    return {"readable_id": READABLE_ID, "output_location": output_location, "site": "MRS", "transect": "T1"}


def _with_model_folder(tmp_path) -> dict:
    output = tmp_path / "MRS_T1_3doutput"
    model_dir = output / "models" / READABLE_ID
    model_dir.mkdir(parents=True)
    (model_dir / f"{READABLE_ID}.obj").write_text("v 0 0 0\n", encoding="utf-8")
    return _row(str(output))


def _stub_flyover_run(outcome: dict, returncode: int = 0):
    """A `run` stand-in for subprocess.run: writes `outcome` to the --result-json path, the same
    shape flyover.py's own main() writes for real, and records the exact command it was called
    with so a test can inspect it."""
    calls = []

    def run(command, **kwargs):
        calls.append(command)
        result_path = Path(command[command.index("--result-json") + 1])
        result_path.write_text(json.dumps(outcome), encoding="utf-8")
        out_path = Path(command[command.index("--out") + 1])
        if "error" not in outcome:
            out_path.write_bytes(b"not a real mp4 but nonempty")
        return subprocess.CompletedProcess(command, returncode, "", "")

    run.calls = calls
    return run


def _success_outcome(**extra) -> dict:
    base = {"path": "x.mp4", "frames": 100, "fps": 30, "width_px": 1920, "height_px": 1080,
           "seconds": 12.3, "source": "model"}
    base.update(extra)
    return base


def test_already_rendered_is_skipped_without_running_flyover(tmp_path):
    out_dir = tmp_path / "out" / READABLE_ID
    out_dir.mkdir(parents=True)
    (out_dir / f"{READABLE_ID}_flyover.mp4").write_bytes(b"already here")

    def must_not_run(*_a, **_k):
        raise AssertionError("flyover.py must not run for an already-rendered survey without --force")

    record = fbatch.process_survey(_with_model_folder(tmp_path), tmp_path / "out", "/snap/bin/blender",
                                   "/usr/bin/python3", 60.0, 4, False, tmp_path / "fetch_root",
                                   run=must_not_run)

    assert record["status"] == "skipped"
    assert "already exists" in record["reason"]


def test_force_rebuilds_an_already_rendered_survey():
    pass  # covered below with a real stub run, kept as its own test for clarity


def test_force_reruns_an_already_rendered_survey(tmp_path):
    out_dir = tmp_path / "out" / READABLE_ID
    out_dir.mkdir(parents=True)
    (out_dir / f"{READABLE_ID}_flyover.mp4").write_bytes(b"stale")
    run = _stub_flyover_run(_success_outcome())

    record = fbatch.process_survey(_with_model_folder(tmp_path), tmp_path / "out", "/snap/bin/blender",
                                   "/usr/bin/python3", 60.0, 4, True, tmp_path / "fetch_root", run=run)

    assert record["status"] == "rendered"
    assert len(run.calls) == 1


def test_a_missing_model_folder_is_refused(tmp_path):
    """No output_location, and stage_root points at a folder this box's own real Voyager 2 stage
    cannot be confused with (this box carries a real MRS_T1_2023ann there, used throughout this
    package's own fixtures, so the stage lookup must be pointed at an empty directory, not left to
    default to the real one, or this test would find a real survey it never asked for)."""
    record = fbatch.process_survey(_row(""), tmp_path / "out", "/snap/bin/blender", "/usr/bin/python3",
                                   60.0, 4, False, tmp_path / "fetch_root",
                                   run=lambda *a, **k: (_ for _ in ()).throw(AssertionError("no run")),
                                   stage_root=tmp_path / "empty_stage")

    assert record["status"] == "refused"
    assert "output_location" in record["reason"]


def test_a_successful_render_writes_the_expected_command(tmp_path):
    row = _with_model_folder(tmp_path)
    run = _stub_flyover_run(_success_outcome())

    record = fbatch.process_survey(row, tmp_path / "out", "/snap/bin/blender", "/usr/bin/python3", 60.0,
                                   8, False, tmp_path / "fetch_root", run=run)

    assert record["status"] == "rendered"
    command = run.calls[0]
    assert "--width" in command and command[command.index("--width") + 1] == str(fbatch.OUTPUT_WIDTH_PX)
    assert "--height" in command and command[command.index("--height") + 1] == str(fbatch.OUTPUT_HEIGHT_PX)
    assert "--threads" in command and command[command.index("--threads") + 1] == "8"
    assert "--nice" in command and command[command.index("--nice") + 1] == "19"
    assert "--model" in command
    assert command[command.index("--model") + 1].endswith(f"{READABLE_ID}.obj")
    assert "--diver-altitude-m" in command


def test_the_vigil_manifest_is_passed_when_found(tmp_path):
    row = _with_model_folder(tmp_path)
    manifest_path = Path(row["output_location"]) / "vigil_manifest.json"
    manifest_path.write_text("{}", encoding="utf-8")
    run = _stub_flyover_run(_success_outcome())

    fbatch.process_survey(row, tmp_path / "out", "/snap/bin/blender", "/usr/bin/python3", 60.0, 4,
                          False, tmp_path / "fetch_root", run=run)

    command = run.calls[0]
    assert "--manifest" in command
    assert command[command.index("--manifest") + 1] == str(manifest_path)


def test_no_manifest_flag_when_none_is_found(tmp_path):
    row = _with_model_folder(tmp_path)
    run = _stub_flyover_run(_success_outcome())

    fbatch.process_survey(row, tmp_path / "out", "/snap/bin/blender", "/usr/bin/python3", 60.0, 4,
                          False, tmp_path / "fetch_root", run=run)

    assert "--manifest" not in run.calls[0]


def test_flyovers_own_error_outcome_is_refused(tmp_path):
    row = _with_model_folder(tmp_path)
    run = _stub_flyover_run({"error": "Blender crashed"})

    record = fbatch.process_survey(row, tmp_path / "out", "/snap/bin/blender", "/usr/bin/python3", 60.0,
                                   4, False, tmp_path / "fetch_root", run=run)

    assert record["status"] == "refused"
    assert "Blender crashed" in record["reason"]


def test_no_result_file_written_is_refused(tmp_path):
    row = _with_model_folder(tmp_path)

    def run(command, **kwargs):
        return subprocess.CompletedProcess(command, 1, "", "some crash before the result was written")

    record = fbatch.process_survey(row, tmp_path / "out", "/snap/bin/blender", "/usr/bin/python3", 60.0,
                                   4, False, tmp_path / "fetch_root", run=run)

    assert record["status"] == "refused"
    assert "without writing a result" in record["reason"]


def test_success_outcome_but_missing_mp4_is_refused(tmp_path):
    row = _with_model_folder(tmp_path)

    def run(command, **kwargs):
        result_path = Path(command[command.index("--result-json") + 1])
        result_path.write_text(json.dumps(_success_outcome()), encoding="utf-8")
        return subprocess.CompletedProcess(command, 0, "", "")  # never writes --out

    record = fbatch.process_survey(row, tmp_path / "out", "/snap/bin/blender", "/usr/bin/python3", 60.0,
                                   4, False, tmp_path / "fetch_root", run=run)

    assert record["status"] == "refused"
    assert "missing or empty" in record["reason"]


def test_a_timeout_is_refused_not_raised(tmp_path):
    row = _with_model_folder(tmp_path)

    def run(command, **kwargs):
        raise subprocess.TimeoutExpired(command, kwargs.get("timeout", 0))

    record = fbatch.process_survey(row, tmp_path / "out", "/snap/bin/blender", "/usr/bin/python3", 60.0,
                                   4, False, tmp_path / "fetch_root", run=run)

    assert record["status"] == "refused"
    assert "did not finish" in record["reason"]


def test_an_unexpected_exception_is_caught_as_failed(tmp_path):
    row = _with_model_folder(tmp_path)

    def run(*_a, **_k):
        raise RuntimeError("something nobody anticipated")

    record = fbatch.process_survey(row, tmp_path / "out", "/snap/bin/blender", "/usr/bin/python3", 60.0,
                                   4, False, tmp_path / "fetch_root", run=run)

    assert record["status"] == "failed"
    assert "something nobody anticipated" in record["reason"]


def test_a_log_file_is_written_signed_lo(tmp_path):
    row = _with_model_folder(tmp_path)
    run = _stub_flyover_run(_success_outcome())

    fbatch.process_survey(row, tmp_path / "out", "/snap/bin/blender", "/usr/bin/python3", 60.0, 4,
                          False, tmp_path / "fetch_root", run=run)

    log_text = (tmp_path / "out" / READABLE_ID / fbatch.LOG_NAME).read_text(encoding="utf-8")
    assert "LO:" in log_text
    assert "rendered" in log_text
    assert "LO: code: " in log_text and "module version" in log_text   # which code rendered it


# -- build_parser / main --------------------------------------------------------------------------

def test_parser_requires_at_least_one_readable_id():
    with pytest.raises(SystemExit):
        fbatch.build_parser().parse_args([])


def test_parser_defaults():
    args = fbatch.build_parser().parse_args(["--readable-id", READABLE_ID])
    assert args.parallel == fbatch.DEFAULT_PARALLEL
    assert args.force is False


def test_main_refuses_with_no_readable_id_argument_value(capsys):
    # argparse itself refuses (required=True) before main's own body runs; this exercises main's
    # own belt-and-braces empty-ids check directly, via a flattened-to-empty value.
    exit_code = fbatch.main(["--readable-id", " , , "])
    assert exit_code == fbatch.EXIT_REFUSED
    assert "readable-id" in capsys.readouterr().err


def test_main_refuses_a_parallel_below_one(capsys):
    exit_code = fbatch.main(["--readable-id", READABLE_ID, "--parallel", "0"])
    assert exit_code == fbatch.EXIT_REFUSED
    assert "--parallel" in capsys.readouterr().err


def test_main_refuses_an_unknown_registry_id(tmp_path, monkeypatch, capsys):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)

    exit_code = fbatch.main(["--readable-id", "NO_SUCH_SURVEY_ANYWHERE"])

    assert exit_code == fbatch.EXIT_REFUSED
    assert "NO_SUCH_SURVEY_ANYWHERE" in capsys.readouterr().err
