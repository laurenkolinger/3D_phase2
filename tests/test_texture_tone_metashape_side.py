"""
Module: tests/test_texture_tone_metashape_side.py
Purpose: Prove that src/texture_tone.py imports and does its curve and
    statistics arithmetic (tone_lut, ToneCurve, apply_tone) under an
    interpreter that has numpy but not tifffile or imagecodecs: the shape
    step2_export.py's preview step relies on, since it runs inside
    Metashape's own Python 3.9 (numpy present, tifffile and imagecodecs
    absent on this machine). Also proves that a call that genuinely needs to
    read or write a TIFF still fails there, but with a clear ToneError
    naming an interpreter that has the missing packages, never a bare
    ImportError a caller would have to decode.
Inputs: none beyond the interpreter under test.
Outputs: none.
Environment: this file runs under any Python (it shells out to the
    interpreter under test rather than importing texture_tone itself), but
    every test is skipped with a stated reason when Metashape's own Python
    is not installed at the path this machine uses.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src"
# The interpreter step2_export.py actually runs under: 3D_phase2's module
# docstring and src/run_phase2.py's METASHAPE_SEARCH_PATHS locate the same
# Metashape install on this machine; this is its bundled python3.9.
METASHAPE_PYTHON = Path("/home/bizon/applications/metashape-pro_2_2_2_amd64/metashape-pro/python/bin/python3.9")
SKIP_REASON = f"Metashape's own Python is not installed at {METASHAPE_PYTHON}"
SUBPROCESS_TIMEOUT_S = 30
VANGUARD_HINT = "vicarius-vanguard"

pytestmark = pytest.mark.skipif(not METASHAPE_PYTHON.is_file(), reason=SKIP_REASON)


def _run(code: str) -> subprocess.CompletedProcess:
    """`code` run under Metashape's own Python with src/ as the working directory, never a bare python3."""
    return subprocess.run([str(METASHAPE_PYTHON), "-c", code], cwd=str(SRC), capture_output=True,
                          text=True, timeout=SUBPROCESS_TIMEOUT_S, check=False)


def test_the_premise_this_python_truly_has_no_tifffile():
    """Pin the premise before trusting the tests below: this is the environment the preview step runs in."""
    done = _run("import tifffile")
    assert done.returncode != 0 and "tifffile" in done.stderr


def test_the_premise_this_python_truly_has_numpy():
    """The other half of the premise: numpy is there, which is what makes the lazy import worthwhile."""
    done = _run("import numpy; print(numpy.__version__)")
    assert done.returncode == 0 and done.stdout.strip(), done.stderr


def test_import_texture_tone_succeeds_without_tifffile():
    """The module imports cleanly here: the curve and statistics (this test's only claim) need only numpy."""
    done = _run("import texture_tone")
    assert done.returncode == 0, done.stderr


def test_tone_lut_and_apply_tone_work_without_tifffile():
    """The exact pure-numpy path step_preview uses: build a lookup table and apply it to a raw buffer."""
    done = _run(
        "import numpy as np, texture_tone as tt\n"
        "lut = tt.tone_lut(0.3, 1.2, np.uint16)\n"
        "assert lut.shape == (65536,) and lut.dtype == np.uint16\n"
        "block = np.array([[[100, 200, 300, 65535]]], dtype=np.uint16)\n"
        "adjusted = tt.apply_tone(block, lut)\n"
        "assert adjusted.shape == block.shape and adjusted.dtype == np.uint16\n"
        "print('ok')\n")
    assert done.returncode == 0 and "ok" in done.stdout, done.stderr


def test_reading_a_tiff_fails_with_a_clear_tone_error_not_a_bare_import_error(tmp_path):
    """RasterReader needs tifffile; missing it raises ToneError naming vicarius-vanguard, not ImportError."""
    stub = tmp_path / "stub.tif"
    stub.write_bytes(b"not a real tiff")
    done = _run(
        "import texture_tone as tt\n"
        "try:\n"
        f"    tt.RasterReader({str(stub)!r})\n"
        "    print('NO ERROR RAISED')\n"
        "except tt.ToneError as exc:\n"
        f"    assert {VANGUARD_HINT!r} in str(exc), str(exc)\n"
        "    print('ok')\n")
    assert done.returncode == 0 and "ok" in done.stdout, (done.stdout, done.stderr)


def test_write_toned_tiff_fails_with_a_clear_tone_error_not_a_bare_import_error(tmp_path):
    """write_toned_tiff needs tifffile too; the same clear ToneError, not an ImportError the caller must decode."""
    source = tmp_path / "source.tif"
    source.write_bytes(b"not a real tiff")
    done = _run(
        "import numpy as np, texture_tone as tt\n"
        "try:\n"
        f"    tt.write_toned_tiff({str(source)!r}, {str(tmp_path / 'out.tif')!r}, tt.tone_lut(0, 1, np.uint8))\n"
        "    print('NO ERROR RAISED')\n"
        "except tt.ToneError as exc:\n"
        f"    assert {VANGUARD_HINT!r} in str(exc), str(exc)\n"
        "    print('ok')\n")
    assert done.returncode == 0 and "ok" in done.stdout, (done.stdout, done.stderr)
