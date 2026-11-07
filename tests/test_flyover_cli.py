"""
Module: tests/test_flyover_cli.py
Purpose: src/flyover.py's own command line: build_parser()'s --diver-altitude-m flag (round 14
    part 3, added so tools/flyover_batch.py can pass a survey's own real diver altitude in) and
    main()'s wiring of every parsed argument into build_flyover(), with build_flyover itself
    stubbed so this needs no Blender, no ffmpeg, no rasterio, numpy or Pillow (flyover.py's own
    module docstring: only the DEM/ortho fallback and the PIL label import those lazily, so a bare
    interpreter imports this module cleanly). The real render path is tests/test_flyover_render.py's
    job; this file only proves argv reaches build_flyover as the same values, in the same
    positions, as before this round's own new trailing parameter was added (a regression guard
    for the positional-argument bug this change could have reintroduced: nice and nice_bin sit
    before diver_altitude_m in build_flyover's own signature, so a careless wiring could shift one
    into the other's slot without any test catching it).
Inputs: none outside this file.
Outputs: none.
Environment: runs under the default test Python
    (/mnt/rip/vicarius_drive/vicarius_ui_os/.venv/bin/python); no optional dependency needed.
"""
from __future__ import annotations

import sys
from pathlib import Path

CLONE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CLONE / "src"))

import flyover  # noqa: E402
import flyover3d_path  # noqa: E402


# -- build_parser: --diver-altitude-m ------------------------------------------------------------

def test_diver_altitude_m_defaults_to_the_module_constant():
    args = flyover.build_parser().parse_args(["--out", "x.mp4", "--readable-id", "R", "--result-json", "r.json"])
    assert args.diver_altitude_m == flyover3d_path.DEFAULT_DIVER_ALTITUDE_M


def test_diver_altitude_m_takes_an_explicit_override():
    args = flyover.build_parser().parse_args(["--out", "x.mp4", "--readable-id", "R", "--result-json", "r.json",
                                              "--diver-altitude-m", "0.685"])
    assert args.diver_altitude_m == 0.685


# -- main: every parsed argument reaches build_flyover, in the same slots -----------------------

def test_main_passes_every_argument_to_build_flyover_in_order(tmp_path, monkeypatch):
    captured = {}

    def fake_build_flyover(*args):
        captured["args"] = args
        out_path = Path(args[3])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"fake mp4")
        return {"path": str(out_path), "frames": 10, "seconds": 1.0, "source": "model"}

    monkeypatch.setattr(flyover, "build_flyover", fake_build_flyover)
    out_path = tmp_path / "out.mp4"
    result_path = tmp_path / "result.json"

    exit_code = flyover.main(["--model", "m.obj", "--dem", "d.tif", "--ortho", "o.tif", "--out", str(out_path),
                             "--readable-id", "MRS_T1_2023ann", "--result-json", str(result_path),
                             "--site-table", "sites.csv", "--manifest", "manifest.json", "--blender", "b",
                             "--ffmpeg", "f", "--timeout-s", "123", "--work-root", str(tmp_path),
                             "--width", "640", "--height", "360", "--decimate-target-faces", "5000",
                             "--samples", "8", "--frame-step", "2", "--threads", "4", "--nice", "7",
                             "--diver-altitude-m", "0.685"])

    assert exit_code == 0
    (model, dem, ortho, out, readable_id, site_table, manifest, blender, ffmpeg, timeout_s, work_root,
     width, height, decimate_target_faces, samples, frame_step, threads, nice, nice_bin,
     diver_altitude_m) = captured["args"]
    assert (model, dem, ortho, readable_id) == ("m.obj", "d.tif", "o.tif", "MRS_T1_2023ann")
    assert (site_table, manifest, blender, ffmpeg) == ("sites.csv", "manifest.json", "b", "f")
    assert (timeout_s, work_root) == (123.0, str(tmp_path))
    assert (width, height, decimate_target_faces, samples, frame_step) == (640, 360, 5000, 8, 2)
    # The regression this test exists for: nice and nice_bin keep their own slots, right before
    # diver_altitude_m, the new trailing one, rather than diver_altitude_m landing in nice's slot.
    assert (threads, nice, nice_bin) == (4, 7, flyover.NICE_BIN_DEFAULT)
    assert diver_altitude_m == 0.685


def test_main_omits_an_explicit_diver_altitude_and_still_passes_the_default(tmp_path, monkeypatch):
    captured = {}

    def fake_build_flyover(*args):
        captured["args"] = args
        out_path = Path(args[3])
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(b"fake mp4")
        return {"path": str(out_path), "frames": 10, "seconds": 1.0, "source": "model"}

    monkeypatch.setattr(flyover, "build_flyover", fake_build_flyover)
    out_path = tmp_path / "out.mp4"
    result_path = tmp_path / "result.json"

    exit_code = flyover.main(["--out", str(out_path), "--readable-id", "R", "--result-json", str(result_path)])

    assert exit_code == 0
    assert captured["args"][-1] == flyover3d_path.DEFAULT_DIVER_ALTITUDE_M
    assert captured["args"][-3] == flyover.BLENDER_NICE_DEFAULT  # nice, untouched by the new trailing arg
