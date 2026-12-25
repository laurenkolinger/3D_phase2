"""
Module: tests/test_flyover_render.py
Purpose: The real, end-to-end promises of src/flyover.py's render_video
    that tests/test_flyover.py (pure label and scale-bar math) and
    tests/test_flyover3d_path.py (the camera path) cannot prove: a real
    Pillow-drawn label composited onto a rendered frame and a real ffmpeg
    encode produce a video ffprobe agrees is correctly shaped, driven
    through a fake "blender" executable so the suite never waits on a
    real multi-minute Cycles render (that is the trial, run by hand, not
    this suite). The fake blender honours src/blender_flyover_render.py's
    own stdout contract (one final "RESULT {json}" line) exactly, so
    render_video's own parsing of it is exercised for real. Also covers
    every adversarial input the build brief named for this layer: a
    missing model with no DEM/orthomosaic to fall back to, a model that
    cannot be read falling back to a real DEM/orthomosaic mesh, Blender
    exiting non-zero, timing out, or reporting the wrong frame count, and
    a missing or failing ffmpeg.
Inputs: a tiny synthetic OBJ (3 vertices, 1 face) and tiny synthetic DEM
    and orthomosaic GeoTIFFs, all under pytest's tmp_path; the real
    /usr/bin/ffmpeg and /usr/bin/ffprobe.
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

CLONE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CLONE / "src"))
import flyover  # noqa: E402
import flyover3d_path  # noqa: E402

FFMPEG = "/usr/bin/ffmpeg"
FFPROBE = "/usr/bin/ffprobe"
if not os.path.isfile(FFMPEG) or not os.path.isfile(FFPROBE):
    pytest.skip(f"{FFMPEG} and {FFPROBE} are both needed", allow_module_level=True)

READABLE_ID = "MRS_T1_2024_pbl"
FAST_FRAMES = 4  # enough to prove a video comes out, far faster than a full 1920-frame render
FAST_WIDTH, FAST_HEIGHT = 64, 36  # keeps the fake frames, the label draw and ffmpeg itself near-instant


def make_obj(path: Path) -> None:
    """The smallest real OBJ _why_model_unreadable (and a real Blender) would accept: one triangle."""
    path.write_text("v 0 0 0\nv 1 0 0\nv 0 1 0\nf 1 2 3\n", encoding="utf-8")


def make_dem(path: Path, width: int = 20, height: int = 10) -> None:
    from rasterio.transform import from_origin
    transform = from_origin(0.0, height * 0.01, 0.01, 0.01)
    elevation = np.zeros((height, width), dtype=np.float32)
    with rasterio.open(path, "w", driver="GTiff", width=width, height=height, count=1, dtype="float32",
                       crs="EPSG:32601", transform=transform, nodata=-32767.0) as dst:
        dst.write(elevation, 1)


def make_ortho(path: Path, width: int = 20, height: int = 10) -> None:
    data = np.zeros((4, height, width), dtype=np.uint16)
    data[:3] = 30000
    data[3] = 65535
    with rasterio.open(path, "w", driver="GTiff", width=width, height=height, count=4, dtype="uint16") as dst:
        dst.write(data)


def fake_blender(tmp_path: Path, name: str = "fake_blender.py", frames_rendered: int = None,
                 exit_code: int = 0, write_result: bool = True, sleep_s: float = 0.0,
                 bbox_min=(0.0, 0.0, 0.0), bbox_max=(1.0, 1.0, 0.2), band=None, z_top=None,
                 z_bot=None, occupancy_extent=None, terrain_profile=None,
                 diver_altitude_m: float = None, frame_step: int = 1,
                 capture_env_path: Path = None) -> str:
    """A stand-in for /snap/bin/blender: parses --frames-dir/--width/--height/--frame-step out of
    its own argv (everything blender_flyover_render.py would otherwise read after Blender's own
    "--"), writes `frames_rendered` (default: however many indices a full-length, `frame_step`-
    strided render would produce, patched down to FAST_FRAMES by the fast_render fixture) tiny
    solid PNGs there, each named by its real flyover3d_path frame index (0, frame_step,
    2*frame_step, ...), the same convention the real blender_flyover_render.py uses, and prints
    the same "RESULT {json}" line the real script's main() does.

    `capture_env_path`, when given, makes the fake process also write its own real `os.nice(0)`
    (the niceness `nice -n <N>`, if `_run_blender_render` prepended it, actually left the process
    at) and whatever `--threads` value it was launched with to that path, as JSON: the one way a
    test can check what _run_blender_render actually started the process with, not just what its
    own command-building logic intended to pass.

    `band`, `z_top`, `z_bot`, `occupancy_extent`, `terrain_profile` and `diver_altitude_m` default
    to sensible values derived from `bbox_min`/`bbox_max` (the real RESULT shape), not a bare
    bounding box: the real blender_flyover_render.py always reports all eight. `occupancy_extent`
    defaults to `band` itself widened by 0.05 m on every side (band is always a tighter subset of
    it, BAND_SHRINK_M, in the real pipeline); a test that cares about the two differing more than
    that passes its own. `terrain_profile` defaults to a flat profile at `z_top`
    (flyover3d_path.camera_pose_at's own traverse needs exactly
    flyover3d_path.TERRAIN_PROFILE_SAMPLE_COUNT real numbers; a flat survey has no real
    undulation for a test to care about by default).
    """
    if band is None:
        band = (bbox_min[0], bbox_max[0], bbox_min[1], bbox_max[1])
    if z_top is None:
        z_top = bbox_max[2]
    if z_bot is None:
        z_bot = bbox_min[2] - 0.1
    if occupancy_extent is None:
        occupancy_extent = (band[0] - 0.05, band[1] + 0.05, band[2] - 0.05, band[3] + 0.05)
    if terrain_profile is None:
        terrain_profile = [z_top] * flyover3d_path.TERRAIN_PROFILE_SAMPLE_COUNT
    if diver_altitude_m is None:
        diver_altitude_m = flyover3d_path.DEFAULT_DIVER_ALTITUDE_M
    from PIL import Image
    path = tmp_path / name
    expected = (len(range(0, flyover3d_path.TOTAL_FRAMES, frame_step)) if frames_rendered is None
               else frames_rendered)
    body = (
        "import json, os, sys, time\n"
        "from pathlib import Path\n"
        "argv = sys.argv[1:]\n"
        "def opt(flag, default=None):\n"
        "    return argv[argv.index(flag) + 1] if flag in argv else default\n"
        f"time.sleep({sleep_s})\n"
    )
    if capture_env_path is not None:
        body += (f"Path({str(capture_env_path)!r}).write_text(json.dumps("
                f"{{'nice': os.nice(0), 'threads': opt('--threads')}}))\n")
    body += (
        f"frames_dir = Path(opt('--frames-dir'))\n"
        "frames_dir.mkdir(parents=True, exist_ok=True)\n"
        "width, height = int(opt('--width')), int(opt('--height'))\n"
        f"step = int(opt('--frame-step', '1'))\n"
        "from PIL import Image\n"
        f"for n in range({expected}):\n"
        "    i = n * step\n"
        "    Image.new('RGB', (width, height), (10, 120, 90)).save(frames_dir / f'{i:06d}.png')\n"
    )
    if write_result:
        body += (f"print('RESULT ' + json.dumps({{'bbox_min': {list(bbox_min)!r}, "
                f"'bbox_max': {list(bbox_max)!r}, 'band': {list(band)!r}, 'z_top': {z_top!r}, "
                f"'z_bot': {z_bot!r}, 'occupancy_extent': {list(occupancy_extent)!r}, "
                f"'terrain_profile': {list(terrain_profile)!r}, "
                f"'diver_altitude_m': {diver_altitude_m!r}, "
                f"'frames_rendered': {expected}}}))\n")
    else:
        body += "print('blender crashed before writing a RESULT line', file=sys.stderr)\n"
    body += f"sys.exit({exit_code})\n"
    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8")
    path.chmod(0o755)
    return str(path)


def ffprobe_stream(path) -> dict:
    """ffprobe's video stream fields for `path`, as a dict of strings."""
    out = subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "stream=width,height,r_frame_rate,nb_frames,duration,codec_name",
                          "-of", "json", str(path)], capture_output=True, text=True, timeout=30, check=True)
    return json.loads(out.stdout)["streams"][0]


@pytest.fixture
def fast_render(monkeypatch):
    """TOTAL_FRAMES down to FAST_FRAMES and the output video down to FAST_WIDTH by FAST_HEIGHT, so
    every case below renders, labels and encodes in a fraction of a second rather than several
    minutes; flyover.py reads both through the flyover3d_path module and its own OUTPUT_* constants
    at call time, so patching them here reaches every layer render_video touches."""
    monkeypatch.setattr(flyover3d_path, "TOTAL_FRAMES", FAST_FRAMES)
    monkeypatch.setattr(flyover, "OUTPUT_WIDTH_PX", FAST_WIDTH)
    monkeypatch.setattr(flyover, "OUTPUT_HEIGHT_PX", FAST_HEIGHT)


# -- the happy path, through a real label draw and a real ffmpeg encode -------------------------

def test_render_video_with_a_real_model_produces_a_real_mp4(tmp_path, fast_render):
    model_path = tmp_path / "model.obj"
    make_obj(model_path)
    blender = fake_blender(tmp_path)
    out_path = tmp_path / "out" / f"{READABLE_ID}_flyover.mp4"

    result = flyover.render_video(str(model_path), None, None, out_path, "Meri Shoal (MRS)", blender,
                                  FFMPEG, timeout_s=30)

    assert out_path.exists() and out_path.stat().st_size > 0
    assert result["source"] == "model" and "note" not in result
    assert result["frames"] == FAST_FRAMES
    stream = ffprobe_stream(out_path)
    assert stream["codec_name"] == "h264"
    assert int(stream["width"]) == FAST_WIDTH and int(stream["height"]) == FAST_HEIGHT
    assert int(stream["nb_frames"]) == FAST_FRAMES


def test_a_frame_step_renders_fewer_frames_at_a_proportionally_lower_fps(tmp_path, fast_render):
    """A quick preview's own lever: a real 2026-11-05 trial measured Blender's own per-frame cost
    as overhead-dominated (far less than proportional to a resolution or sample-count cut), so
    frame_step is the one reliable way to bound wall-clock time. The delivered file's own frame
    rate drops with it, so playback still spans the full real-world duration, not sped up."""
    model_path = tmp_path / "model.obj"
    make_obj(model_path)
    step = 4
    blender = fake_blender(tmp_path, frame_step=step)
    out_path = tmp_path / "out" / f"{READABLE_ID}_flyover.mp4"

    result = flyover.render_video(str(model_path), None, None, out_path, "x", blender, FFMPEG,
                                  timeout_s=30, frame_step=step)

    expected_frames = len(range(0, FAST_FRAMES, step))
    expected_fps = flyover3d_path.FPS / step
    assert result["frames"] == expected_frames
    assert result["fps"] == pytest.approx(expected_fps)
    stream = ffprobe_stream(out_path)
    assert int(stream["nb_frames"]) == expected_frames
    numerator, denominator = stream["r_frame_rate"].split("/")  # ffprobe's own "num/den" form
    assert float(numerator) / float(denominator) == pytest.approx(expected_fps, rel=0.01)


def test_a_bad_frame_step_raises_flyover_error(tmp_path, fast_render):
    model_path = tmp_path / "model.obj"
    make_obj(model_path)
    blender = fake_blender(tmp_path)
    out_path = tmp_path / "out" / f"{READABLE_ID}_flyover.mp4"
    with pytest.raises(flyover.FlyoverError, match="frame_step"):
        flyover.render_video(str(model_path), None, None, out_path, "x", blender, FFMPEG, timeout_s=30,
                             frame_step=0)


def test_render_video_cleans_up_its_working_directory(tmp_path, fast_render, monkeypatch):
    """The frames directory (several MB to GB at full resolution) never survives a render."""
    import tempfile
    model_path = tmp_path / "model.obj"
    make_obj(model_path)
    blender = fake_blender(tmp_path)
    out_path = tmp_path / "out" / f"{READABLE_ID}_flyover.mp4"
    created = []
    real_mkdtemp = tempfile.mkdtemp

    def tracking_mkdtemp(*a, **k):
        work_dir = real_mkdtemp(*a, **k)
        created.append(work_dir)
        return work_dir

    monkeypatch.setattr(flyover.tempfile, "mkdtemp", tracking_mkdtemp)
    flyover.render_video(str(model_path), None, None, out_path, "x", blender, FFMPEG, timeout_s=30)
    assert created and not os.path.exists(created[0])


# -- the DEM/orthomosaic fallback: the model cannot be read -------------------------------------

def test_an_unreadable_model_falls_back_to_the_dem_and_orthomosaic(tmp_path, fast_render):
    dem_path, ortho_path = tmp_path / "dem.tif", tmp_path / "ortho.tif"
    make_dem(dem_path)
    make_ortho(ortho_path)
    blender = fake_blender(tmp_path)
    out_path = tmp_path / "out" / f"{READABLE_ID}_flyover.mp4"

    result = flyover.render_video(str(tmp_path / "no_such_model.obj"), str(dem_path), str(ortho_path),
                                  out_path, "x", blender, FFMPEG, timeout_s=30)

    assert out_path.exists()
    assert result["source"] == "fallback_dem_ortho"
    assert "could not be read" in result["note"]


def test_no_model_and_no_dem_or_ortho_raises_flyover_error(tmp_path, fast_render):
    blender = fake_blender(tmp_path)
    out_path = tmp_path / "out" / f"{READABLE_ID}_flyover.mp4"
    with pytest.raises(flyover.FlyoverError, match="no DEM or orthomosaic"):
        flyover.render_video(None, None, None, out_path, "x", blender, FFMPEG, timeout_s=30)


def test_build_flyover_turns_a_render_error_into_an_error_dict_never_a_raise(tmp_path, fast_render):
    """build_flyover (what the CLI and step2_export.py's subprocess both actually call) never lets
    render_video's exception reach the caller; it always comes back as {"error": ...}."""
    blender = fake_blender(tmp_path)
    out_path = tmp_path / "out" / f"{READABLE_ID}_flyover.mp4"
    result = flyover.build_flyover(None, None, None, str(out_path), READABLE_ID, str(flyover.default_site_table()),
                                   None, blender, FFMPEG, timeout_s=30)
    assert "error" in result
    assert not out_path.exists()


# -- Blender-side adversarial cases ---------------------------------------------------------------

def test_blender_exiting_non_zero_raises_flyover_error(tmp_path, fast_render):
    model_path = tmp_path / "model.obj"
    make_obj(model_path)
    blender = fake_blender(tmp_path, exit_code=3)
    out_path = tmp_path / "out" / f"{READABLE_ID}_flyover.mp4"
    with pytest.raises(flyover.FlyoverError, match="exited 3"):
        flyover.render_video(str(model_path), None, None, out_path, "x", blender, FFMPEG, timeout_s=30)


def test_blender_never_printing_a_result_line_raises_flyover_error(tmp_path, fast_render):
    model_path = tmp_path / "model.obj"
    make_obj(model_path)
    blender = fake_blender(tmp_path, write_result=False)
    out_path = tmp_path / "out" / f"{READABLE_ID}_flyover.mp4"
    with pytest.raises(flyover.FlyoverError, match="RESULT"):
        flyover.render_video(str(model_path), None, None, out_path, "x", blender, FFMPEG, timeout_s=30)


def test_blender_reporting_the_wrong_frame_count_raises_flyover_error(tmp_path, fast_render):
    model_path = tmp_path / "model.obj"
    make_obj(model_path)
    blender = fake_blender(tmp_path, frames_rendered=FAST_FRAMES - 1)
    out_path = tmp_path / "out" / f"{READABLE_ID}_flyover.mp4"
    with pytest.raises(flyover.FlyoverError, match="frame"):
        flyover.render_video(str(model_path), None, None, out_path, "x", blender, FFMPEG, timeout_s=30)


def test_blender_timing_out_raises_flyover_error_and_leaves_no_video(tmp_path, fast_render, monkeypatch):
    # MIN_PHASE_TIMEOUT_S (a floor meant for a sensibly-sized real timeout_s, 3600s by default) would
    # otherwise hand Blender's phase 15 real seconds no matter how small timeout_s is, defeating a
    # fast test of this path; lowered here only, so the real production floor is untouched elsewhere.
    monkeypatch.setattr(flyover, "MIN_PHASE_TIMEOUT_S", 0.1)
    model_path = tmp_path / "model.obj"
    make_obj(model_path)
    blender = fake_blender(tmp_path, sleep_s=3.0)
    out_path = tmp_path / "out" / f"{READABLE_ID}_flyover.mp4"
    with pytest.raises(flyover.FlyoverError, match="blender did not finish"):
        flyover.render_video(str(model_path), None, None, out_path, "x", blender, FFMPEG, timeout_s=1)
    assert not out_path.exists()


def test_a_missing_blender_executable_raises_flyover_error(tmp_path, fast_render):
    """With the default nice wrapper (BLENDER_NICE_DEFAULT), /usr/bin/nice itself starts fine (it
    exists) and it is `nice`, not subprocess.Popen, that reports the missing target: a non-zero
    exit, not an OSError, so the error surfaces through the "blender exited" path instead of
    "could not be started". Either way the render still raises a clear FlyoverError."""
    model_path = tmp_path / "model.obj"
    make_obj(model_path)
    out_path = tmp_path / "out" / f"{READABLE_ID}_flyover.mp4"
    with pytest.raises(flyover.FlyoverError, match="no_such_blender"):
        flyover.render_video(str(model_path), None, None, out_path, "x", str(tmp_path / "no_such_blender"),
                             FFMPEG, timeout_s=30)


def test_a_missing_blender_executable_with_nice_disabled_raises_flyover_error(tmp_path, fast_render):
    """The pre-round-7 path, still real and reachable with nice=None: subprocess.Popen itself
    fails to start the missing executable directly, an OSError this module turns into
    "could not be started"."""
    model_path = tmp_path / "model.obj"
    make_obj(model_path)
    out_path = tmp_path / "out" / f"{READABLE_ID}_flyover.mp4"
    with pytest.raises(flyover.FlyoverError, match="could not be started"):
        flyover.render_video(str(model_path), None, None, out_path, "x", str(tmp_path / "no_such_blender"),
                             FFMPEG, timeout_s=30, nice=None)


# -- ffmpeg-side adversarial cases (the unchanged pipeline, still reachable through render_video) --

def test_a_missing_ffmpeg_raises_flyover_error(tmp_path, fast_render):
    model_path = tmp_path / "model.obj"
    make_obj(model_path)
    blender = fake_blender(tmp_path)
    out_path = tmp_path / "out" / f"{READABLE_ID}_flyover.mp4"
    with pytest.raises(flyover.FlyoverError, match="could not be started"):
        flyover.render_video(str(model_path), None, None, out_path, "x", blender,
                             str(tmp_path / "no_such_ffmpeg"), timeout_s=30)


def test_a_failing_ffmpeg_raises_flyover_error(tmp_path, fast_render):
    model_path = tmp_path / "model.obj"
    make_obj(model_path)
    blender = fake_blender(tmp_path)
    bad_ffmpeg = tmp_path / "bad_ffmpeg.py"
    bad_ffmpeg.write_text(f"#!{sys.executable}\nimport sys\nsys.exit(7)\n", encoding="utf-8")
    bad_ffmpeg.chmod(0o755)
    out_path = tmp_path / "out" / f"{READABLE_ID}_flyover.mp4"
    with pytest.raises(flyover.FlyoverError, match="ffmpeg exited"):
        flyover.render_video(str(model_path), None, None, out_path, "x", blender, str(bad_ffmpeg), timeout_s=30)


def test_a_read_only_output_folder_raises_flyover_error(tmp_path, fast_render):
    model_path = tmp_path / "model.obj"
    make_obj(model_path)
    blender = fake_blender(tmp_path)
    read_only = tmp_path / "ro"
    read_only.mkdir(mode=0o555)
    out_path = read_only / "nested" / f"{READABLE_ID}_flyover.mp4"
    try:
        with pytest.raises(flyover.FlyoverError):
            flyover.render_video(str(model_path), None, None, out_path, "x", blender, FFMPEG, timeout_s=30)
    finally:
        read_only.chmod(0o755)  # tmp_path's own cleanup needs write access back


# -- the see-through label and scale bar appear on the frame, with no band or box ----------------
# (Lauren approved this design over the earlier opaque bar, T20261104-171356: "the site, transect
# and season text, plus the scale bar, go straight onto the picture with a soft dark shadow. No
# band and no box.")

CHANGED_PIXEL_DELTA_THRESHOLD = 15  # sum of per-channel abs difference from the fake frame's own
                                    # pure fill colour; comfortably above H.264 noise on a flat
                                    # region (the old bar-pixel check tolerated <=2 per channel,
                                    # so <=6 summed) and comfortably below a genuinely labelled
                                    # pixel's own delta (500 or more, confirmed by hand against
                                    # the fill colour used here and in fast_render)


def test_the_label_composites_onto_the_frame_with_no_band_or_box(tmp_path, fast_render):
    """The real pipeline, fake blender through a real ffmpeg encode: the label disturbs the fake
    frame's own solid fill colour only where the text sits, bottom-left, never across a band or
    box that would also disturb the top of the frame."""
    model_path = tmp_path / "model.obj"
    make_obj(model_path)
    blender = fake_blender(tmp_path)
    out_path = tmp_path / "out" / f"{READABLE_ID}_flyover.mp4"
    flyover.render_video(str(model_path), None, None, out_path, "Meri Shoal (MRS)", blender, FFMPEG, timeout_s=30)

    frame_png = tmp_path / "frame0.png"
    subprocess.run([FFMPEG, "-y", "-i", str(out_path), "-frames:v", "1", str(frame_png)],
                   capture_output=True, timeout=30, check=True)
    from PIL import Image
    pixels = np.array(Image.open(frame_png).convert("RGB")).astype(int)
    fake_fill_rgb = np.array((10, 120, 90))  # fake_blender's own solid PNG fill, see make_obj's
                                             # neighbour fake_blender() above
    changed = np.abs(pixels - fake_fill_rgb).sum(axis=-1) > CHANGED_PIXEL_DELTA_THRESHOLD
    height, width = changed.shape

    assert not changed[: height // 2, :].any(), "no band or box: the top half must stay untouched"
    assert changed[height * 2 // 3 :, : max(1, width // 8)].any(), "text must disturb bottom-left"


def test_the_scale_bar_draws_more_than_the_text_alone():
    """_draw_label's own scale bar adds pixels beyond the site/transect/season text: a direct,
    isolated check (no render_video, no ffmpeg) of the one promise the end-to-end test above
    cannot easily isolate, since the fake pipeline's own short preview never reaches a frame past
    the top-down hold where ground_sampling_distance_m stops returning one."""
    from PIL import Image
    width, height = 200, 120
    fill = (10, 120, 90)
    font = flyover._font(flyover._fitted_text_font_px("Meri Shoal (MRS)", width))

    text_only = Image.new("RGB", (width, height), fill)
    flyover._draw_label(text_only, "Meri Shoal (MRS)", None, font)

    text_and_scale = Image.new("RGB", (width, height), fill)
    flyover._draw_label(text_and_scale, "Meri Shoal (MRS)", (50, 60.0), font)

    fill_arr = np.array(fill)
    changed_text_only = (np.abs(np.array(text_only).astype(int) - fill_arr).sum(axis=-1)
                        > CHANGED_PIXEL_DELTA_THRESHOLD).sum()
    changed_text_and_scale = (np.abs(np.array(text_and_scale).astype(int) - fill_arr).sum(axis=-1)
                             > CHANGED_PIXEL_DELTA_THRESHOLD).sum()
    assert changed_text_and_scale > changed_text_only


def test_the_longest_label_the_registry_can_produce_never_touches_the_scale_bar():
    """The coordinator's own report: at frame 60 of the re-encoded preview4, "2023 Annual" ran
    straight into the left end of the 50 cm bar. This pins the fix at the worst case the real
    registry can ever hand the label: the longest site full name (read from the real platform
    site table, flyover.default_site_table(), so this test tracks the registry, not a guess frozen
    in the test) plus the longest TCRMP season word, at both widths the label is designed for.

    The scale bar is set to SCALE_BAR_NICE_CM's own longest candidate at _max_scale_bar_px, the
    worst case nice_scale_cm's own cap can ever produce (a longer caption string alongside the
    longest possible bar), not whatever a real ground sampling distance happens to pick, so this
    proves the gap for every bar nice_scale_cm could ever actually choose, not just one of them.
    """
    site_names = flyover.read_site_names(flyover.default_site_table())
    if not site_names:
        pytest.skip(f"{flyover.default_site_table()} is not readable in this environment")
    longest_code = max(site_names, key=lambda code: len(site_names[code]))
    longest_season = max(flyover.SEASON_WORDS.values(), key=len)
    text = flyover.LABEL_SEPARATOR.join([
        flyover.site_label(longest_code, site_names), "transect 1", f"2025 {longest_season}",
    ])
    assert f"2025 {longest_season}" == "2025 Post bleaching"  # the coordinator's own example

    from PIL import Image, ImageDraw
    for width in (960, 480):
        height = round(width * 9 / 16)
        margin = flyover._label_margin_px(width)
        max_bar_px = flyover._max_scale_bar_px(width)
        font = flyover._font(flyover._fitted_text_font_px(text, width))
        draw = ImageDraw.Draw(Image.new("RGB", (width, height)))
        text_box = flyover._text_placement(draw, text, font, height, margin).box
        worst_scale = (flyover.SCALE_BAR_NICE_CM[-1], max_bar_px)  # the widest caption string
        scale_box = flyover._scale_bar_placement(draw, worst_scale, font, width, height, margin).box
        gap = scale_box[0] - text_box[2]
        assert gap >= margin, (f"at {width} px wide, the gap between the text's box and the scale "
                              f"bar's box was {gap:.1f} px, under one margin ({margin} px)")


# -- every Blender render shares this box politely (T20261104-171356, round 7) -------------------

def test_a_render_with_no_nice_or_threads_override_starts_niced_and_capped(tmp_path, fast_render):
    """The coordinator's own report: a check render ran at nice 0 on every core because
    _run_blender_render's own defaults did not nice or cap it. Pins both defaults directly, by
    having the fake blender report its own real os.nice(0) and the --threads value it received,
    not just by inspecting the command _run_blender_render builds."""
    model_path = tmp_path / "model.obj"
    make_obj(model_path)
    capture_path = tmp_path / "captured_env.json"
    blender = fake_blender(tmp_path, capture_env_path=capture_path)
    out_path = tmp_path / "out" / f"{READABLE_ID}_flyover.mp4"

    flyover.render_video(str(model_path), None, None, out_path, "Meri Shoal (MRS)", blender, FFMPEG,
                         timeout_s=30)

    captured = json.loads(capture_path.read_text())
    assert captured["nice"] == flyover.BLENDER_NICE_DEFAULT
    assert int(captured["threads"]) == flyover._default_blender_threads()
    assert flyover._default_blender_threads() == max(1, (os.cpu_count() or 2) // 2)


def test_explicit_nice_and_threads_override_the_default(tmp_path, fast_render):
    """A caller that genuinely needs a different niceness or the whole box still gets it: the
    default above is only what applies when neither is given."""
    model_path = tmp_path / "model.obj"
    make_obj(model_path)
    capture_path = tmp_path / "captured_env.json"
    blender = fake_blender(tmp_path, capture_env_path=capture_path)
    out_path = tmp_path / "out" / f"{READABLE_ID}_flyover.mp4"

    flyover.render_video(str(model_path), None, None, out_path, "Meri Shoal (MRS)", blender, FFMPEG,
                         timeout_s=30, threads=5, nice=7)

    captured = json.loads(capture_path.read_text())
    assert captured["nice"] == 7
    assert captured["threads"] == "5"
