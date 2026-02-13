"""Tests for Phase 2 CLI runner helper functions."""

import csv
import os
import sys
import tempfile
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from run_phase2 import validate_project_dir, read_tracking_status, print_status_summary


class TestValidateProjectDir:
    def _make_project(self, tmpdir, with_psxraw=True, with_params=True, with_csv=True, with_psx=True):
        """Create a minimal project directory structure."""
        project = Path(tmpdir) / "test_project"
        project.mkdir()

        if with_psxraw:
            psxraw = project / "processing" / "psxraw"
            psxraw.mkdir(parents=True)
            if with_psx:
                (psxraw / "test.psx").touch()

        if with_params:
            (project / "analysis_params.yaml").write_text("project:\n  name: test\n")

        if with_csv:
            csv_path = project / "status_test.csv"
            with open(csv_path, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["Model ID", "Scale", "Step 1 complete"])
                writer.writerow(["TEST_MODEL", "", "True"])

        return project

    def test_valid_project(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            project = self._make_project(tmpdir)
            result = validate_project_dir(project)
            assert result["psxraw_dir"].exists()
            assert result["params_file"].exists()
            assert result["csv_file"] is not None

    def test_missing_psxraw(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            project = self._make_project(tmpdir, with_psxraw=False)
            try:
                validate_project_dir(project)
                assert False, "Should have raised ValueError"
            except ValueError as e:
                assert "psxraw" in str(e).lower()

    def test_missing_params(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            project = self._make_project(tmpdir, with_params=False)
            try:
                validate_project_dir(project)
                assert False, "Should have raised ValueError"
            except ValueError as e:
                assert "analysis_params" in str(e)

    def test_missing_csv(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            project = self._make_project(tmpdir, with_csv=False)
            try:
                validate_project_dir(project)
                assert False, "Should have raised ValueError"
            except ValueError as e:
                assert "status_" in str(e)

    def test_missing_psx_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            project = self._make_project(tmpdir, with_psx=False)
            try:
                validate_project_dir(project)
                assert False, "Should have raised ValueError"
            except ValueError as e:
                assert ".psx" in str(e)


class TestReadTrackingStatus:
    def _make_csv(self, tmpdir, rows):
        """Create a tracking CSV with the given rows."""
        csv_path = Path(tmpdir) / "status_test.csv"
        headers = ["Model ID", "Step 1 complete", "Step 2 complete",
                    "Step 3 complete", "Scale", "Scale Error (m)"]
        with open(csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            for row in rows:
                writer.writerow(row)
        return csv_path

    def test_empty_csv(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = self._make_csv(tmpdir, [])
            models = read_tracking_status(csv_path)
            assert len(models) == 0

    def test_pass_model(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = self._make_csv(tmpdir, [
                ["MODEL_A", "True", "True", "False", "PASS", "0.003"],
            ])
            models = read_tracking_status(csv_path)
            assert len(models) == 1
            assert models[0]["model_id"] == "MODEL_A"
            assert models[0]["scale"] == "PASS"
            assert models[0]["scale_error"] == "0.003"
            assert models[0]["step1_complete"] is True
            assert models[0]["step2_complete"] is True

    def test_fail_model(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = self._make_csv(tmpdir, [
                ["MODEL_B", "True", "True", "False", "FAIL", "0.087"],
            ])
            models = read_tracking_status(csv_path)
            assert models[0]["scale"] == "FAIL"

    def test_done_model(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = self._make_csv(tmpdir, [
                ["MODEL_C", "True", "True", "True", "DONE", "0.002"],
            ])
            models = read_tracking_status(csv_path)
            assert models[0]["scale"] == "DONE"
            assert models[0]["step3_complete"] is True

    def test_mixed_statuses(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = self._make_csv(tmpdir, [
                ["MODEL_A", "True", "True", "False", "PASS", "0.003"],
                ["MODEL_B", "True", "True", "False", "FAIL", "0.087"],
                ["MODEL_C", "True", "True", "True", "DONE", "0.002"],
                ["MODEL_D", "True", "False", "False", "", ""],
            ])
            models = read_tracking_status(csv_path)
            assert len(models) == 4
            assert models[0]["scale"] == "PASS"
            assert models[1]["scale"] == "FAIL"
            assert models[2]["scale"] == "DONE"
            assert models[3]["scale"] == ""

    def test_no_scale_model(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = self._make_csv(tmpdir, [
                ["MODEL_D", "True", "False", "False", "", ""],
            ])
            models = read_tracking_status(csv_path)
            assert models[0]["scale"] == ""
            assert models[0]["step1_complete"] is True


class TestPrintStatusSummary:
    def test_summary_counts(self):
        models = [
            {"model_id": "A", "step1_complete": True, "scale": "PASS", "scale_error": "0.003",
             "step2_complete": True, "step3_complete": False},
            {"model_id": "B", "step1_complete": True, "scale": "FAIL", "scale_error": "0.087",
             "step2_complete": True, "step3_complete": False},
            {"model_id": "C", "step1_complete": True, "scale": "DONE", "scale_error": "0.002",
             "step2_complete": True, "step3_complete": True},
            {"model_id": "D", "step1_complete": True, "scale": "", "scale_error": "",
             "step2_complete": False, "step3_complete": False},
        ]
        counts = print_status_summary(models)
        assert counts["total"] == 4
        assert counts["step1_done"] == 4
        assert counts["scale_pass"] == 1
        assert counts["scale_fail"] == 1
        assert counts["scale_done"] == 1
        assert counts["scale_none"] == 1
