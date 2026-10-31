"""
Module: tests/test_own_extent.py
Purpose: Every survey is exported on its own extent at exactly the
    resolution Metashape built, with no shared frame: the world-file extent
    reader, the built-resolution and pixel-cap checks, the preview cropped to
    the model with its 16-bit to 8-bit conversion, the DEM pixel-size rule,
    and whole runs through the fake Metashape (each survey's DEM and
    orthomosaic on its own grid with no region passed, markers against each
    survey's own orthomosaic, the preview cut to a thin valid strip, a survey
    with no DEM, an unscaled survey, a rotated world file, a resampled
    export, an orthomosaic with no valid pixel, a resume record from the
    shared-frame layout, and an output folder holding a schema 1 manifest).
Inputs: values made here and tests/fake_project.py worlds under pytest's tmp_path.
Outputs: none outside tmp_path.
"""
from __future__ import annotations

import array
import csv
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fake_project  # noqa: E402

sys.path.insert(0, str(fake_project.SRC))
import params  # noqa: E402
import preview  # noqa: E402
import raster_extent  # noqa: E402
import run_phase2  # noqa: E402
import tiff_check  # noqa: E402

FIRST, SECOND = fake_project.IDS
GSD = {chunk["label"]: chunk["gsd"] for chunk in fake_project.CHUNKS}
FOOTPRINT = {chunk["label"]: chunk["footprint"] for chunk in fake_project.CHUNKS}
DEM_FACTOR = 10            # tests/fake_metashape/Metashape.py DEM_FACTOR
# The high bytes of the fake's valid samples (VALID_RGBA there).
VALID_RGB8 = [0x12, 0x80, 0xFF]
THIN_STRIP = [0.1, 0.45, 0.9, 0.55]


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A fresh test-run world."""
    return fake_project.make_world(tmp_path, monkeypatch)


def _edit_chunk(world, label, **changes):
    """Change one chunk's spec in the world's fake psx."""
    data = json.loads(world.psx.read_text())
    for chunk in data["chunks"]:
        if chunk["label"] == label:
            chunk.update(changes)
    world.psx.write_text(json.dumps(data))


def _manifest(world) -> dict:
    """The output folder's vigil_manifest.json."""
    return json.loads((world.output / "vigil_manifest.json").read_text())


def _world_file(path) -> list:
    """The six numbers of a world file."""
    return [float(v) for v in open(path, encoding="ascii").read().split()]


def _result(world, rid) -> dict:
    """One chunk's result record."""
    return json.loads((world.output / "logs" / "step2_results" / f"{rid}.json").read_text())


def _rgba16(width, height, valid=(), low_alpha=()) -> bytes:
    """A width by height RGBA U16 picture in the machine's byte order.

    Pixels in `valid` hold (0x1234, 0x80FF, 0xFFFF, 0xFFFF); pixels in
    `low_alpha` hold the same colours with an alpha of 1; all others are zero.
    """
    values = array.array("H", [0] * (width * height * 4))
    for x, y in valid:
        values[(y * width + x) * 4:(y * width + x) * 4 + 4] = array.array("H", [0x1234, 0x80FF, 0xFFFF, 0xFFFF])
    for x, y in low_alpha:
        values[(y * width + x) * 4:(y * width + x) * 4 + 4] = array.array("H", [0x1234, 0x80FF, 0xFFFF, 1])
    return values.tobytes()


# -- the world-file extent reader -----------------------------------------------------------------------------


def test_the_extent_starts_at_the_top_left_corner_of_the_top_left_pixel():
    extent = raster_extent.extent_from_world((0.5, 0, 0, -0.5, 10.25, 20.75), 4, 2)
    assert extent.as_dict() == {"left": 10.0, "top": 21.0, "right": 12.0, "bottom": 20.0}
    assert (extent.pixel_size, extent.width_px, extent.height_px) == (0.5, 4, 2)


@pytest.mark.parametrize("tfw,match", [
    ((0.5, 1e-4, 0, -0.5, 0, 0), "rotated"), ((0.5, 0, 1e-4, -0.5, 0, 0), "rotated"),
    ((-0.5, 0, 0, -0.5, 0, 0), "north up"), ((0.5, 0, 0, 0.5, 0, 0), "north up"),
    ((0.5, 0, 0, -0.25, 0, 0), "square"), ((0.5, 0, 0, -0.5, float("nan"), 0), "finite"),
    ((0.5, 0, 0, -0.5, 0), "6 values"), ((0.5, 0, 0, -0.5, "1", 0), "finite"), ((0.5, 0, 0, -0.5, True, 0), "finite"),
])
def test_a_world_file_that_is_not_a_north_up_square_grid_is_refused(tfw, match):
    with pytest.raises(raster_extent.ExtentError, match=match):
        raster_extent.extent_from_world(tfw, 4, 2)


@pytest.mark.parametrize("width,height", [(0, 2), (4, -1), (4.0, 2), (True, 2), ("4", 2)])
def test_a_raster_size_that_is_not_a_positive_whole_number_is_refused(width, height):
    with pytest.raises(raster_extent.ExtentError, match="whole number"):
        raster_extent.extent_from_world((0.5, 0, 0, -0.5, 0, 0), width, height)


def test_the_export_must_keep_the_built_pixel_size():
    raster_extent.check_built_resolution(0.000102, 0.000102, "the orthomosaic of X")
    raster_extent.check_built_resolution(0.000102 * (1 + 1e-12), 0.000102, "the orthomosaic of X")
    with pytest.raises(raster_extent.ExtentError, match="built at 0.102000 mm per pixel but exported at 0.204000"):
        raster_extent.check_built_resolution(0.000204, 0.000102, "the orthomosaic of X")
    for bad in (0, -1.0, float("inf"), None, True):
        with pytest.raises(raster_extent.ExtentError, match="positive number"):
            raster_extent.check_built_resolution(bad, 0.001, "the DEM of X")


def test_the_pixel_cap_names_the_raster_and_its_size():
    assert raster_extent.check_raster_pixels(100_000, 28_000, "the orthomosaic of X") == 2_800_000_000
    with pytest.raises(raster_extent.ExtentError, match="200000 by 200000"):
        raster_extent.check_raster_pixels(200_000, 200_000, "the orthomosaic of X")


# -- the preview: conversion, crop and world file ---------------------------------------------------------------


@pytest.mark.parametrize("order", ["little", "big"])
def test_sixteen_bit_samples_keep_their_high_byte(order):
    samples = [0, 65535, 257 * 7, 0x80FF, 255, 256]
    raw = b"".join(v.to_bytes(2, order) for v in samples)
    assert list(preview.high_bytes(raw, 2, order)) == [0, 255, 7, 0x80, 0, 1]
    assert preview.high_bytes(bytes([3, 250]), 1) == bytes([3, 250])
    with pytest.raises(preview.PreviewError):
        preview.high_bytes(raw, 4, order)
    with pytest.raises(preview.PreviewError):
        preview.high_bytes(raw, 2, "middle")


def test_every_eight_bit_value_scaled_to_sixteen_bits_comes_back_exactly():
    raw = array.array("H", [v * 257 for v in range(256)]).tobytes()
    assert list(preview.high_bytes(raw, 2, sys.byteorder)) == list(range(256))


def test_the_valid_box_is_the_bounding_box_of_the_alpha():
    raw = _rgba16(6, 5, valid=[(1, 2), (4, 3)])
    assert preview.valid_box(raw, 6, 5, "RGBA", "U16") == preview.Box(1, 2, 5, 4)
    assert preview.valid_box(_rgba16(6, 5), 6, 5, "RGBA", "U16") is None
    assert preview.valid_box(_rgba16(6, 5, valid=[(5, 4)]), 6, 5, "RGBA", "U16") == preview.Box(5, 4, 6, 5)


def test_an_alpha_held_only_in_the_low_byte_is_still_valid():
    raw = _rgba16(4, 4, low_alpha=[(0, 0), (3, 3)])
    assert preview.valid_box(raw, 4, 4, "RGBA", "U16") == preview.Box(0, 0, 4, 4)


def test_a_thin_strip_crops_to_the_strip():
    width, height = 40, 30
    strip = [(x, y) for x in range(4, 36) for y in range(13, 16)]
    raw = _rgba16(width, height, valid=strip)
    box = preview.valid_box(raw, width, height, "RGBA", "U16")
    assert box == preview.Box(4, 13, 36, 16) and (box.width, box.height) == (32, 3)
    rgb = preview.rgb8_crop(raw, width, height, "RGBA", "U16", box)
    assert len(rgb) == 32 * 3 * 3 and rgb[:3] == bytes(VALID_RGB8)


def test_the_crop_reads_each_colour_from_its_own_channel():
    raw = _rgba16(3, 2, valid=[(0, 0), (1, 0), (2, 1)])
    rgb = preview.rgb8_crop(raw, 3, 2, "BGRA", "U16", preview.Box(0, 0, 3, 2))
    assert list(rgb[:3]) == [0xFF, 0x80, 0x12]          # B and R swap when the picture is stored BGRA
    assert list(rgb[6:9]) == [0, 0, 0]                  # the empty pixel stays black


@pytest.mark.parametrize("raw_len,channels,data_type,match", [
    (3 * 2 * 4 * 2 - 1, "RGBA", "U16", "bytes"), (3 * 2 * 3 * 2, "RGB", "U16", "without A"),
    (3 * 2 * 4 * 4, "RGBA", "F32", "only U8 and U16"),
])
def test_a_preview_buffer_that_does_not_match_its_description_is_refused(raw_len, channels, data_type, match):
    with pytest.raises(preview.PreviewError, match=match):
        preview.valid_box(bytes(raw_len), 3, 2, channels, data_type)


def test_a_crop_outside_the_picture_is_refused():
    with pytest.raises(preview.PreviewError, match="does not fit"):
        preview.rgb8_crop(_rgba16(3, 2), 3, 2, "RGBA", "U16", preview.Box(1, 0, 4, 2))
    with pytest.raises(preview.PreviewError, match="does not fit"):
        preview.rgb8_crop(_rgba16(3, 2), 3, 2, "RGBA", "U16", preview.Box(1, 1, 1, 2))


def test_the_cropped_world_file_moves_only_the_corner():
    assert preview.cropped_world((0.5, 0, 0, -0.5, 10.25, 20.75), preview.Box(2, 1, 4, 2)) == \
        (0.5, 0.0, 0.0, -0.5, 11.25, 20.25)
    values = (0.000102, 0.0, 0.0, -0.000102, -4.906, 3.003)
    assert [float(v) for v in preview.world_file_text(values).split()] == list(values)


def test_the_preview_pixel_fits_the_longest_side_and_is_never_finer_than_native():
    assert preview.preview_resolution(0.000102, 105_501, 28_340, 2048) == pytest.approx(105_501 * 0.000102 / 2048)
    assert preview.preview_resolution(0.002, 500, 249, 2048) == 0.002
    with pytest.raises(preview.PreviewError):
        preview.preview_resolution(0, 500, 249, 2048)


# -- the DEM pixel size rule --------------------------------------------------------------------------------------


def test_a_dem_pixel_size_is_refused_for_a_dem_voyager2_does_not_rebuild(tmp_path):
    path = tmp_path / "v.yaml"
    path.write_text("voyager2:\n  dem:\n    source: step1_elevation\n    resolution_mm: 2\n")
    with pytest.raises(params.ParamsError, match="dem.resolution_mm must stay 0"):
        params.load(path)
    path.write_text("voyager2:\n  dem:\n    source: step1_elevation\n")
    assert params.load(path)[0]["dem"]["source"] == "step1_elevation"
    path.write_text("voyager2:\n  dem:\n    resolution_mm: 2\n")
    assert params.load(path)[0]["dem"]["resolution_mm"] == 2


# -- whole runs through the fake Metashape --------------------------------------------------------------------------


def _expected_grid(label, pixel):
    """(left, top, width, height) of the grid the fake builds for `label` at `pixel` metres."""
    left, bottom, right, top = FOOTPRINT[label]
    return left, top, int(round((right - left) / pixel)), int(round((top - bottom) / pixel))


def test_each_survey_is_exported_on_the_grid_it_was_built_on(world, tmp_path, monkeypatch):
    exports = tmp_path / "exports.jsonl"
    monkeypatch.setenv("FAKE_MS_EXPORTS", str(exports))
    assert fake_project.run_cli(world) == 0
    for rid in fake_project.IDS:
        for folder, suffix, pixel in (("ortho", "_ortho", GSD[rid]), ("dems", "_dem", GSD[rid] * DEM_FACTOR)):
            tif = world.output / folder / rid / f"{rid}{suffix}.tif"
            a, d, b, e, c, f = _world_file(tif.with_suffix(".tfw"))
            left, top, width, height = _expected_grid(rid, pixel)
            summary = tiff_check.bigtiff_summary(tif)
            assert (summary["width"], summary["height"]) == (width, height), tif
            assert (a, d, b, e) == (pixel, 0, 0, -pixel)
            assert (c - a / 2, f - e / 2) == pytest.approx((left, top), abs=1e-12), tif
    lines = [json.loads(line) for line in exports.read_text().splitlines()]
    assert lines and not any(line["region"] for line in lines), "no export ever passes a region"
    natives = [line for line in lines if line["resolution"] is None]
    assert len(natives) == 2 * len(fake_project.IDS)     # every DEM and orthomosaic at its built pixel size
    assert all(line["resolution"] for line in lines if line not in natives)     # the previews only


def test_no_survey_is_padded_to_another_survey(world):
    assert fake_project.run_cli(world) == 0
    entries = {e["label"]: e for e in _manifest(world)["timepoints"]}
    first, second = entries[FIRST]["ortho_extent"], entries[SECOND]["ortho_extent"]
    assert first["left"] != second["left"] and first["top"] != second["top"]
    union_width_m = max(first["right"], second["right"]) - min(first["left"], second["left"])
    assert entries[FIRST]["ortho_width_px"] * GSD[FIRST] < union_width_m
    assert entries[FIRST]["ortho_pixel_size"] != entries[SECOND]["ortho_pixel_size"]


def test_markers_are_placed_on_each_surveys_own_orthomosaic(world):
    assert fake_project.run_cli(world) == 0
    for rid in fake_project.IDS:
        extent = _result(world, rid)["steps"]["ortho"]["extent"]
        rows = {r["label"]: r for r in csv.DictReader((world.output / "markers" / f"{rid}_markers.csv").open())}
        for row in rows.values():
            if row["in_ortho"] != "true":
                continue
            x, y = float(row["world_x"]), float(row["world_y"])
            assert float(row["ortho_x_px"]) == pytest.approx((x - extent["left"]) / GSD[rid], abs=1e-3)
            assert float(row["ortho_y_px"]) == pytest.approx((extent["top"] - y) / GSD[rid], abs=1e-3)


def test_the_preview_is_cropped_to_a_thin_valid_strip(world):
    _edit_chunk(world, FIRST, ortho_valid=THIN_STRIP)
    assert fake_project.run_cli(world) == 0
    step = _result(world, FIRST)["steps"]["preview"]
    left, top, right, bottom = step["crop"]
    assert (right - left, bottom - top) == (step["width_px"], step["height_px"])
    assert step["width_px"] == round(0.9 * step["export_width_px"]) - round(0.1 * step["export_width_px"])
    assert step["height_px"] < step["export_height_px"] / 5
    jpg = world.output / "previews" / f"{FIRST}_preview.jpg"
    body = json.loads(jpg.read_bytes()[3:])
    assert (body["width"], body["height"], body["channels"], body["data_type"]) == \
        (step["width_px"], step["height_px"], "RGB", "U8")
    assert body["first_pixel"] == VALID_RGB8
    a, _d, _b, e, c, f = _world_file(jpg.with_suffix(".jgw"))
    ortho = _result(world, FIRST)["steps"]["ortho"]["extent"]
    assert c - a / 2 == pytest.approx(ortho["left"] + left * a, abs=1e-9)
    assert f - e / 2 == pytest.approx(ortho["top"] + top * e, abs=1e-9)
    assert not list((world.output / "previews").glob(".preview_tmp*"))


def test_a_full_survey_previews_whole(world):
    assert fake_project.run_cli(world) == 0
    step = _result(world, SECOND)["steps"]["preview"]
    assert step["crop"] == [0, 0, step["export_width_px"], step["export_height_px"]]


def test_an_orthomosaic_with_no_valid_pixel_fails_its_row(world):
    _edit_chunk(world, FIRST, ortho_valid=[0, 0, 0, 0])
    assert fake_project.run_cli(world) == 1
    assert [e["label"] for e in _manifest(world)["timepoints"]] == [SECOND]
    assert "holds no valid pixel" in (next((world.source / "console").glob("step2_*.log")).read_text())


def test_a_survey_with_no_dem_fails_alone(world):
    _edit_chunk(world, FIRST, no_dem=True)
    assert fake_project.run_cli(world) == 1
    assert [e["label"] for e in _manifest(world)["timepoints"]] == [SECOND]
    log = next((world.source / "console").glob("step2_*.log")).read_text()
    assert f"{FIRST} failed: no DEM on {FIRST}" in log
    assert not (world.output / "ortho" / FIRST).exists()


def test_an_unscaled_survey_keeps_its_extent_but_no_metres(world):
    _edit_chunk(world, FIRST, scalebars=[])
    assert fake_project.run_cli(world) == 0
    entry = next(e for e in _manifest(world)["timepoints"] if e["label"] == FIRST)
    assert entry["scaled"] is False and entry["scan_scale_class"] == "no_bars"
    assert entry["meters_per_pixel"] is None and entry["dem_meters_per_pixel"] is None
    assert entry["ortho_pixel_size"] == GSD[FIRST] and entry["ortho_extent"]["left"] == pytest.approx(
        FOOTPRINT[FIRST][0], abs=1e-12)


@pytest.mark.parametrize("fault,needle", [("FAKE_MS_ROTATED_WORLD", "rotated"),
                                          ("FAKE_MS_RESAMPLE", "pixels; the grid is"),
                                          ("FAKE_MS_WORLD_PIXEL", "exported at")])
def test_an_export_that_is_rotated_or_resampled_fails_its_row(world, monkeypatch, fault, needle):
    monkeypatch.setenv(fault, FIRST)
    assert fake_project.run_cli(world) == 1
    assert [e["label"] for e in _manifest(world)["timepoints"]] == [SECOND]
    log = next((world.source / "console").glob("step2_*.log")).read_text()
    assert f"{FIRST} failed:" in log and needle in log


def test_a_resume_record_of_the_shared_frame_layout_rebuilds_everything(world, tmp_path, monkeypatch):
    assert fake_project.run_cli(world) == 0
    state_path = world.output / "logs" / "step2_results" / "_run_state.json"
    state = json.loads(state_path.read_text())
    state.pop("layout")
    state.update(frame=[0, 0, 1, 1], footprints={})
    state_path.write_text(json.dumps(state))
    calls = tmp_path / "calls.txt"
    monkeypatch.setenv("FAKE_MS_CALLS", str(calls))
    assert fake_project.run_cli(world) == 0
    made = calls.read_text().splitlines()
    assert sum(c.startswith("buildOrthomosaic") for c in made) == 2 and sum(c.startswith("exportModel") for c in made) == 2
    logs = sorted((world.source / "console").glob("step2_*.log"))
    assert any("exported every survey over one shared frame" in log.read_text() for log in logs)
    assert json.loads(state_path.read_text())["layout"] == "own_extent"


def test_an_output_folder_holding_a_shared_frame_manifest_is_refused_before_metashape(world, tmp_path, monkeypatch,
                                                                                         capsys):
    world.output.mkdir(parents=True, exist_ok=True)
    (world.output / "vigil_manifest.json").write_text(json.dumps({
        "schema_version": "1.2.0", "name": "MRS_T1", "site": "MRS", "transect": "T1", "run_kind": "test",
        "run_id": "TCRMP_V2TEST_X", "grid": {"left": 0, "bottom": 0, "right": 1, "top": 1},
        "timepoints": [{"label": FIRST, "ortho": f"ortho/{FIRST}/{FIRST}_ortho.tif", "run_kind": "test"}]}))
    calls = tmp_path / "calls.txt"
    monkeypatch.setenv("FAKE_MS_CALLS", str(calls))
    before = (world.registry_root / "tcrmp_3d_registry.csv").read_bytes()
    assert run_phase2.main(world.argv()) == run_phase2.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "1.2.0" in err and "shared frame" in err and "move that folder aside" in err
    assert not calls.exists(), "Metashape never started"
    assert (world.registry_root / "tcrmp_3d_registry.csv").read_bytes() == before
