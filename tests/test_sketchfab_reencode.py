"""
Module: tests/test_sketchfab_reencode.py
Purpose: src/sketchfab_reencode.py, the Sketchfab processing-failure recovery's own Pillow
    re-encode step (review T20261107): a baseline JPEG, quality 92, no chroma subsampling,
    verified against the coordinator's own recovered texture for BPT_T5_2025_pbl (subsampling
    layers [(1, 1, 1, 0), (2, 1, 1, 1), (3, 1, 1, 1)], SOF0 present, SOF2 absent).
Inputs: none outside this file; every image this file reencodes is built here with Pillow.
Outputs: none outside pytest's tmp_path.
Environment: needs Pillow, which the default test venv
    (/mnt/rip/vicarius_drive/vicarius_ui_os/.venv/bin/python) does not carry (it lives only in
    the vicarius-tagfab conda environment, sketchfab.reencode_interpreter's own default); this
    file skips at collection when Pillow is not importable, the same way
    tests/test_flyover3d_simulate.py already does for its own Pillow dependency. Run for real
    with VOYAGER2_TEST_PYTHON=/home/bizon/anaconda3/envs/vicarius-tagfab/bin/python
    bash tests/run_all_tests.sh.
"""
from __future__ import annotations

import os
import sys

import pytest

DEPENDENCY_SKIP_REASON = "needs Pillow (the vicarius-tagfab environment)"
Image = pytest.importorskip("PIL.Image", reason=DEPENDENCY_SKIP_REASON)

CLONE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(CLONE, "src"))

import sketchfab_reencode as sr  # noqa: E402


def _write_jpeg(path, size=(64, 64), subsampling: int = 2) -> None:
    """A small real JPEG at path, subsampling 2 (4:2:0, Pillow's own default) unless told
    otherwise: the same chroma subsampling Metashape's own exporter uses, the fault this
    module's own reencode() fixes."""
    image = Image.new("RGB", size, color=(120, 60, 200))
    image.save(path, format="JPEG", quality=85, subsampling=subsampling)


def _has_marker(path, marker: bytes) -> bool:
    with open(path, "rb") as handle:
        return marker in handle.read(200_000)


# -- reencode: the pixels survive, the encoding changes -------------------------------------------

def test_reencode_writes_a_baseline_jpeg_with_no_chroma_subsampling(tmp_path):
    src = tmp_path / "source.jpg"
    dst = tmp_path / "reencoded.jpg"
    _write_jpeg(src)

    sr.reencode(str(src), str(dst))

    assert dst.is_file()
    with Image.open(dst) as image:
        assert image.size == (64, 64)
        assert image.mode == "RGB"
        # (1, 1, 1, 0): the luminance channel's own sampling factors are 1x1, 4:4:4, no chroma
        # subsampling (Lauren's own verified recovery setting, review T20261107).
        assert image.layer[0][:3] == (1, 1, 1)
    assert _has_marker(dst, b"\xff\xc0")   # SOF0: baseline
    assert not _has_marker(dst, b"\xff\xc2")  # SOF2: progressive, never written here


def test_reencode_changes_the_subsampling_from_a_4_2_0_source(tmp_path):
    """The fault this module exists to fix: Metashape's own exporter bakes 4:2:0 (subsampling
    2); the output here must read 4:4:4 (subsampling 0) regardless of the source's own encoding."""
    src = tmp_path / "source.jpg"
    dst = tmp_path / "reencoded.jpg"
    _write_jpeg(src, subsampling=2)
    with Image.open(src) as original:
        assert original.layer[0][:3] == (1, 2, 2)  # confirms the fixture really is 4:2:0 first

    sr.reencode(str(src), str(dst))

    with Image.open(dst) as reencoded:
        assert reencoded.layer[0][:3] == (1, 1, 1)


def test_reencode_flattens_an_rgba_source_to_rgb(tmp_path):
    """A JPEG carries no alpha; an RGBA source (never produced by Metashape's own exporter, but
    not assumed away either) must still reencode to a plain RGB JPEG, not raise."""
    src = tmp_path / "source.png"
    dst = tmp_path / "reencoded.jpg"
    Image.new("RGBA", (32, 32), color=(10, 20, 30, 128)).save(src, format="PNG")

    sr.reencode(str(src), str(dst))

    with Image.open(dst) as image:
        assert image.mode == "RGB"


def test_reencode_of_a_missing_source_is_refused(tmp_path):
    with pytest.raises(OSError):
        sr.reencode(str(tmp_path / "no_such_file.jpg"), str(tmp_path / "out.jpg"))


def test_reencode_of_an_unreadable_image_is_refused(tmp_path):
    src = tmp_path / "not_an_image.jpg"
    src.write_bytes(b"this is not image data")
    with pytest.raises((OSError, ValueError)):
        sr.reencode(str(src), str(tmp_path / "out.jpg"))


# -- main(): argv, exit codes, stderr ------------------------------------------------------------

def test_main_with_the_wrong_number_of_arguments_is_refused(capsys):
    assert sr.main([]) == 2
    assert sr.main(["one"]) == 2
    assert sr.main(["one", "two", "three"]) == 2
    assert "usage" in capsys.readouterr().err


def test_main_reencodes_and_prints_one_checkpoint_line(tmp_path, capsys):
    src = tmp_path / "source.jpg"
    dst = tmp_path / "reencoded.jpg"
    _write_jpeg(src)

    exit_code = sr.main([str(src), str(dst)])

    assert exit_code == 0
    assert dst.is_file()
    out = capsys.readouterr().out
    assert "Step complete" in out and str(src) in out and str(dst) in out


def test_main_of_a_missing_source_is_refused_on_stderr_not_a_traceback(tmp_path, capsys):
    missing = tmp_path / "no_such_file.jpg"
    dst = tmp_path / "reencoded.jpg"

    exit_code = sr.main([str(missing), str(dst)])

    assert exit_code == 1
    err = capsys.readouterr().err
    assert str(missing) in err
    assert "Traceback" not in err
    assert not dst.exists()


def test_main_of_an_unreadable_image_is_refused_on_stderr(tmp_path, capsys):
    src = tmp_path / "not_an_image.jpg"
    src.write_bytes(b"not a jpeg at all")
    dst = tmp_path / "reencoded.jpg"

    exit_code = sr.main([str(src), str(dst)])

    assert exit_code == 1
    assert str(src) in capsys.readouterr().err
    assert not dst.exists()


def test_jpeg_quality_and_subsampling_constants_match_the_verified_recovery_setting():
    """The exact values Lauren's own retry confirmed processed successfully for real on
    BPT_T5_2025_pbl (review T20261107): quality 92, no chroma subsampling."""
    assert sr.JPEG_QUALITY == 92
    assert sr.JPEG_SUBSAMPLING == 0
