"""
Module: tests/test_flyover_render.py
Purpose: The real, end-to-end promises of src/flyover.py that
    tests/test_flyover.py (pure path and label math) and
    tests/test_flyover_step.py (step2_export.py's wiring, with a fake
    interpreter) cannot prove: a real rasterio read of a real GeoTIFF, a
    real Pillow-drawn frame, and a real ffmpeg encode produce a video
    ffprobe agrees is correctly shaped, and every adversarial input named
    in the build brief (a missing, unreadable, 1 by 1 pixel or extreme
    aspect ratio orthomosaic, one with no world file, a site code the
    table does not know, a missing or failing ffmpeg, a read-only output
    folder) comes back as a plain error, never a crash.
Inputs: tiny synthetic 4-band uint16 GeoTIFFs built with rasterio under
    pytest's tmp_path; the real /usr/bin/ffmpeg and /usr/bin/ffprobe.
Outputs: none outside tmp_path.
Environment: needs rasterio, numpy and Pillow, and /usr/bin/ffmpeg and
    /usr/bin/ffprobe on the box; skips with a stated reason otherwise. Run
    it for real with
    VOYAGER2_TEST_PYTHON=/home/bizon/anaconda3/envs/vicarius-tagfab/bin/python bash tests/run_all_tests.sh
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

SKIP_REASON = ("flyover render tests need rasterio, numpy and Pillow; run them with "
              "VOYAGER2_TEST_PYTHON=/home/bizon/anaconda3/envs/vicarius-tagfab/bin/python bash tests/run_all_tests.sh")
rasterio = pytest.importorskip("rasterio", reason=SKIP_REASON)
pytest.importorskip("numpy", reason=SKIP_REASON)
pytest.importorskip("PIL", reason=SKIP_REASON)
import numpy as np  # noqa: E402
from rasterio.transform import from_origin  # noqa: E402

CLONE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CLONE / "src"))
import flyover  # noqa: E402

FFMPEG = "/usr/bin/ffmpeg"
FFPROBE = "/usr/bin/ffprobe"
if not os.path.isfile(FFMPEG) or not os.path.isfile(FFPROBE):
    pytest.skip(f"{FFMPEG} and {FFPROBE} are both needed", allow_module_level=True)

READABLE_ID = "MRS_T1_2024_pbl"
FAST_FRAMES = 3  # enough to prove a video comes out, far faster than a full 480-frame render


def make_ortho(path: Path, width: int = 400, height: int = 120, pixel_m: float = 0.001,
               with_crs: bool = True, border_px: int = 4) -> None:
    """A small 4-band uint16 GeoTIFF: a colour gradient with a valid-alpha region inset by `border_px`."""
    transform = from_origin(0, height * pixel_m, pixel_m, pixel_m) if with_crs else rasterio.Affine.identity()
    data = np.zeros((4, height, width), dtype=np.uint16)
    data[0] = np.linspace(0, 65535, width, dtype=np.uint16)[np.newaxis, :]
    data[1] = np.linspace(0, 65535, height, dtype=np.uint16)[:, np.newaxis]
    data[2] = 30000
    data[3] = 65535
    if border_px > 0 and height > 2 * border_px and width > 2 * border_px:
        data[3, :border_px, :] = 0
        data[3, -border_px:, :] = 0
        data[3, :, :border_px] = 0
        data[3, :, -border_px:] = 0
    kwargs = {"crs": "EPSG:32601", "transform": transform} if with_crs else {}
    with rasterio.open(path, "w", driver="GTiff", width=width, height=height, count=4, dtype="uint16",
                       **kwargs) as dst:
        dst.write(data)


def ffprobe_stream(path) -> dict:
    """ffprobe's video stream fields for `path`, as a dict of strings."""
    out = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,r_frame_rate,nb_frames,duration,codec_name",
                          "-of", "json", str(path)], capture_output=True, text=True, timeout=30, check=True)
    return json.loads(out.stdout)["streams"][0]


@pytest.fixture
def fast_render(monkeypatch):
    """Renders FAST_FRAMES frames instead of a full TOTAL_FRAMES, for a test that only needs to know
    a video comes out, not exactly how long it is (that is test_a_full_length_render_is_the_right_shape's
    own job): every adversarial case below still renders in a fraction of a second rather than several."""
    monkeypatch.setattr(flyover, "TOTAL_FRAMES", FAST_FRAMES)


# -- the one full-length, exactly-shaped render ----------------------------------------------------

def test_a_full_length_render_is_the_right_shape(tmp_path):
    ortho = tmp_path / "ortho.tif"
    make_ortho(ortho)
    out = tmp_path / "flyover.mp4"

    result = flyover.build_flyover(str(ortho), str(out), READABLE_ID, str(flyover.DEFAULT_SITE_TABLE),
                                   None, FFMPEG, 120.0)

    assert "error" not in result, result
    assert result["frames"] == round(flyover.TOTAL_DURATION_S * flyover.FPS) == 480
    stream = ffprobe_stream(out)
    assert stream["codec_name"] == "h264"
    assert int(stream["width"]) == flyover.OUTPUT_WIDTH_PX
    assert int(stream["height"]) == flyover.OUTPUT_HEIGHT_PX
    assert int(stream["nb_frames"]) == 480
    assert abs(float(stream["duration"]) - flyover.TOTAL_DURATION_S) < 0.5


def test_build_flyover_never_raises_and_writes_an_mp4(tmp_path, fast_render):
    ortho = tmp_path / "ortho.tif"
    make_ortho(ortho)
    out = tmp_path / "flyover.mp4"

    result = flyover.build_flyover(str(ortho), str(out), READABLE_ID, str(flyover.DEFAULT_SITE_TABLE),
                                   None, FFMPEG, 60.0)

    assert "error" not in result, result
    assert out.is_file() and out.stat().st_size > 0
    assert not out.with_name(out.stem + flyover.PARTIAL_SUFFIX + out.suffix).exists()  # no leftover partial


def test_the_cli_always_writes_result_json_and_a_zero_exit_on_success(tmp_path, fast_render):
    ortho = tmp_path / "ortho.tif"
    make_ortho(ortho)
    out = tmp_path / "flyover.mp4"
    result_json = tmp_path / "result.json"

    code = flyover.main(["--ortho", str(ortho), "--out", str(out), "--readable-id", READABLE_ID,
                        "--result-json", str(result_json), "--ffmpeg", FFMPEG])

    assert code == 0
    record = json.loads(result_json.read_text(encoding="utf-8"))
    assert record["path"] == str(out)
    assert out.is_file()


# -- adversarial: the orthomosaic --------------------------------------------------------------

def test_a_missing_orthomosaic_is_an_error_not_a_crash(tmp_path):
    result = flyover.build_flyover(str(tmp_path / "no_such_file.tif"), str(tmp_path / "out.mp4"), READABLE_ID,
                                   str(flyover.DEFAULT_SITE_TABLE), None, FFMPEG, 30.0)
    assert "error" in result and "does not exist" in result["error"]


def test_an_unreadable_orthomosaic_is_an_error_not_a_crash(tmp_path):
    hostile = tmp_path / "garbage.tif"
    hostile.write_bytes(b"this is not a GeoTIFF, just some bytes" * 100)
    result = flyover.build_flyover(str(hostile), str(tmp_path / "out.mp4"), READABLE_ID,
                                   str(flyover.DEFAULT_SITE_TABLE), None, FFMPEG, 30.0)
    assert "error" in result


def test_a_one_by_one_pixel_orthomosaic_still_renders(tmp_path, fast_render):
    ortho = tmp_path / "tiny.tif"
    make_ortho(ortho, width=1, height=1, border_px=0)
    out = tmp_path / "out.mp4"
    result = flyover.build_flyover(str(ortho), str(out), READABLE_ID, str(flyover.DEFAULT_SITE_TABLE),
                                   None, FFMPEG, 60.0)
    assert "error" not in result, result
    assert out.is_file() and out.stat().st_size > 0


def test_an_extreme_aspect_ratio_orthomosaic_still_renders(tmp_path, fast_render):
    ortho = tmp_path / "ribbon.tif"
    make_ortho(ortho, width=6000, height=6, border_px=1)
    out = tmp_path / "out.mp4"
    result = flyover.build_flyover(str(ortho), str(out), READABLE_ID, str(flyover.DEFAULT_SITE_TABLE),
                                   None, FFMPEG, 60.0)
    assert "error" not in result, result
    assert out.is_file() and out.stat().st_size > 0


def test_an_orthomosaic_with_no_world_file_still_renders_without_a_scale_bar(tmp_path, fast_render):
    ortho = tmp_path / "no_crs.tif"
    make_ortho(ortho, with_crs=False)
    rgb, alpha, pixel_size_m = flyover.read_decimated(str(ortho))
    assert pixel_size_m is None
    out = tmp_path / "out.mp4"
    result = flyover.build_flyover(str(ortho), str(out), READABLE_ID, str(flyover.DEFAULT_SITE_TABLE),
                                   None, FFMPEG, 60.0)
    assert "error" not in result, result
    assert out.is_file() and out.stat().st_size > 0


def test_a_fully_transparent_orthomosaic_is_an_error_not_a_crash(tmp_path):
    """valid_bbox finds nothing: a clear FlyoverError, named, never a stack trace."""
    ortho = tmp_path / "blank.tif"
    with rasterio.open(ortho, "w", driver="GTiff", width=20, height=20, count=4, dtype="uint16") as dst:
        dst.write(np.zeros((4, 20, 20), dtype=np.uint16))  # every alpha sample zero: nothing is valid
    result = flyover.build_flyover(str(ortho), str(tmp_path / "out.mp4"), READABLE_ID,
                                   str(flyover.DEFAULT_SITE_TABLE), None, FFMPEG, 30.0)
    assert "error" in result and "no valid pixel" in result["error"]


def test_too_few_bands_is_an_error_not_a_crash(tmp_path):
    ortho = tmp_path / "rgb_only.tif"
    with rasterio.open(ortho, "w", driver="GTiff", width=10, height=10, count=3, dtype="uint8") as dst:
        dst.write(np.full((3, 10, 10), 200, dtype=np.uint8))
    result = flyover.build_flyover(str(ortho), str(tmp_path / "out.mp4"), READABLE_ID,
                                   str(flyover.DEFAULT_SITE_TABLE), None, FFMPEG, 30.0)
    assert "error" in result and "band" in result["error"]


# -- adversarial: labels -------------------------------------------------------------------------

def test_a_site_code_with_no_name_still_renders(tmp_path, fast_render):
    ortho = tmp_path / "ortho.tif"
    make_ortho(ortho)
    empty_table = tmp_path / "empty_site_codes.csv"
    empty_table.write_text("site,site_code\n", encoding="utf-8")
    out = tmp_path / "out.mp4"

    result = flyover.build_flyover(str(ortho), str(out), "ZZZ_T9_2024ann", str(empty_table), None, FFMPEG, 60.0)

    assert "error" not in result, result
    assert out.is_file() and out.stat().st_size > 0


# -- adversarial: ffmpeg -------------------------------------------------------------------------

def test_a_missing_ffmpeg_is_an_error_not_a_crash(tmp_path):
    ortho = tmp_path / "ortho.tif"
    make_ortho(ortho)
    result = flyover.build_flyover(str(ortho), str(tmp_path / "out.mp4"), READABLE_ID,
                                   str(flyover.DEFAULT_SITE_TABLE), None, str(tmp_path / "no_such_ffmpeg"), 30.0)
    assert "error" in result and "could not be started" in result["error"]


def test_a_failing_ffmpeg_is_an_error_not_a_crash(tmp_path):
    fake_ffmpeg = tmp_path / "fake_ffmpeg.py"
    fake_ffmpeg.write_text("#!/usr/bin/env python3\nimport sys\nsys.stderr.write('synthetic failure')\n"
                           "sys.exit(17)\n", encoding="utf-8")
    fake_ffmpeg.chmod(0o755)
    ortho = tmp_path / "ortho.tif"
    make_ortho(ortho)

    result = flyover.build_flyover(str(ortho), str(tmp_path / "out.mp4"), READABLE_ID,
                                   str(flyover.DEFAULT_SITE_TABLE), None, str(fake_ffmpeg), 30.0)

    assert "error" in result and "17" in result["error"] and "synthetic failure" in result["error"]
    assert not (tmp_path / "out.mp4").exists()  # a failed encode never leaves a file at the delivered path


def test_an_ffmpeg_timeout_is_an_error_not_a_crash(tmp_path, fast_render):
    """Drains stdin first (so the frame-writing thread finishes normally, not blocked on a full pipe),
    then hangs well past the timeout without exiting: proc.wait(timeout=...) is what must catch this,
    proving the timeout bounds the whole encode, not only the time after the last frame was written."""
    slow_ffmpeg = tmp_path / "slow_ffmpeg.py"
    slow_ffmpeg.write_text("#!/usr/bin/env python3\nimport sys, time\nsys.stdin.buffer.read()\ntime.sleep(30)\n",
                           encoding="utf-8")
    slow_ffmpeg.chmod(0o755)
    ortho = tmp_path / "ortho.tif"
    make_ortho(ortho)

    result = flyover.build_flyover(str(ortho), str(tmp_path / "out.mp4"), READABLE_ID,
                                   str(flyover.DEFAULT_SITE_TABLE), None, str(slow_ffmpeg), 1.0)

    assert "error" in result and "did not finish within" in result["error"]


# -- adversarial: a read-only output folder -------------------------------------------------------

def test_a_read_only_output_folder_is_an_error_not_a_crash(tmp_path, fast_render):
    if hasattr(os, "geteuid") and os.geteuid() == 0:
        pytest.skip("root bypasses permission bits, so a read-only folder would not actually block the write")
    ortho = tmp_path / "ortho.tif"
    make_ortho(ortho)
    readonly_root = tmp_path / "readonly_output"
    readonly_root.mkdir()
    out = readonly_root / "flyover" / "out.mp4"
    result_json = readonly_root / "result.json"
    readonly_root.chmod(0o555)
    try:
        result = flyover.build_flyover(str(ortho), str(out), READABLE_ID, str(flyover.DEFAULT_SITE_TABLE),
                                       None, FFMPEG, 30.0)
        assert "error" in result

        code = flyover.main(["--ortho", str(ortho), "--out", str(out), "--readable-id", READABLE_ID,
                            "--result-json", str(result_json), "--ffmpeg", FFMPEG])
        assert code == 1
        assert not result_json.exists()  # main() could not write it either; it must still not crash
    finally:
        readonly_root.chmod(0o755)
