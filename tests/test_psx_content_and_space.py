"""
Module: tests/test_psx_content_and_space.py
Purpose: What the Voyager 2 psx keeps and what the space checks ask for,
    after the MRS_T1 test run of 2026-09-27 saved a 939 GB psx (the
    orthomosaic assets inside it held 932.6 GB): the bundle size without the
    raster asset folders, the psx save removing every orthomosaic and DEM
    asset unless psx.keep_ortho_and_dem is true, the run's space estimate
    carrying the working copy's growth, and the test-run tool saying the
    psx size against psx.upload_cap_gb.
Inputs: tests/fake_project.py worlds and small folders under pytest's tmp_path.
Outputs: none outside tmp_path.
"""
from __future__ import annotations

import json
import os
import shutil
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fake_project  # noqa: E402

sys.path.insert(0, str(fake_project.SRC))
sys.path.insert(0, str(fake_project.CLONE / "tools"))
import params  # noqa: E402
import run_phase2  # noqa: E402
import space_check  # noqa: E402
import step2_export  # noqa: E402
import voyager2_test_run as tool  # noqa: E402

GB = 1_000_000_000
PSX_OUT = "MRS_T1_2023_2025_voyager2.psx"


def _write(path, size: int) -> None:
    """A file of `size` bytes, parents made."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"x" * size)


def _bundle(tmp_path):
    """A psx bundle laid out as Metashape 2.2 keeps one: <chunk>/<frame>/<asset>/ (MRS_T1's own layout)."""
    bundle = tmp_path / "p.files"
    _write(bundle / "project.zip", 3)
    _write(bundle / "0" / "chunk.zip", 2)
    _write(bundle / "0" / "0" / "orthomosaic" / "images0.zip", 100)
    _write(bundle / "0" / "0" / "elevation" / "elevation.zip", 10)
    _write(bundle / "0" / "0" / "model" / "mesh.zip", 5)
    _write(bundle / "1" / "0" / "orthomosaic" / "tile-0-0.tif", 40)
    _write(bundle / "orthomosaic" / "not_an_asset.bin", 7)  # a folder of that name elsewhere counts
    return bundle


# -- the bundle size ------------------------------------------------------------------

def test_bundle_bytes_leaves_out_only_the_raster_asset_folders(tmp_path):
    bundle = _bundle(tmp_path)
    assert step2_export.bundle_bytes(str(bundle), skip_rasters=False) == 167
    assert step2_export.bundle_bytes(str(bundle), skip_rasters=True) == 17


def test_bundle_bytes_of_a_missing_or_empty_bundle_is_zero(tmp_path):
    assert step2_export.bundle_bytes(str(tmp_path / "none.files"), skip_rasters=True) == 0
    (tmp_path / "empty.files").mkdir()
    assert step2_export.bundle_bytes(str(tmp_path / "empty.files"), skip_rasters=False) == 0


def test_bundle_bytes_never_follows_a_link_out_of_the_bundle(tmp_path):
    bundle = _bundle(tmp_path)
    _write(tmp_path / "huge.bin", 5000)
    (bundle / "0" / "0" / "model" / "link.bin").symlink_to(tmp_path / "huge.bin")
    assert step2_export.bundle_bytes(str(bundle), skip_rasters=True) < 5000


# -- the raster assets of a chunk -------------------------------------------------------

class _Asset:
    """A stand-in asset object."""


class _ListChunk:
    """A Metashape 2 chunk: asset lists plus the default single attribute."""

    def __init__(self):
        self.orthomosaics = [_Asset(), _Asset()]
        self.elevations = [_Asset()]
        self.orthomosaic, self.elevation = self.orthomosaics[0], self.elevations[0]
        self.removed = []

    def remove(self, items):
        self.removed.extend(items)


class _SingleChunk:
    """An older chunk with only the single attributes."""

    def __init__(self, ortho=True, dem=True):
        self.orthomosaic = _Asset() if ortho else None
        self.elevation = _Asset() if dem else None
        self.removed = []

    def remove(self, items):
        self.removed.extend(items)


def test_raster_assets_take_every_listed_asset_or_the_single_ones():
    listed = _ListChunk()
    assert step2_export.raster_assets(listed) == listed.orthomosaics + listed.elevations
    single = _SingleChunk()
    assert step2_export.raster_assets(single) == [single.orthomosaic, single.elevation]
    assert step2_export.raster_assets(_SingleChunk(ortho=False, dem=False)) == []


# -- save_psx on a stub document ---------------------------------------------------------

class _Doc:
    """A working copy: its chunks and the save calls it received."""

    def __init__(self, chunks):
        self.chunks = chunks
        self.saved = []

    def save(self, path=None):
        self.saved.append(path)


def _exporter(tmp_path, keep: bool, chunks):
    """An Exporter over a stub document whose working copy bundle is _bundle()."""
    bundle = _bundle(tmp_path)
    plan = {"psx": str(bundle)[:-len(".files")] + ".psx", "output_folder": str(tmp_path / "out"),
            "ids": ["A"], "psx_out": str(tmp_path / "out" / "psx" / PSX_OUT),
            "params": {"min_free_disk_gb": 0, "psx": {"save": True, "keep_ortho_and_dem": keep}}}
    exporter = step2_export.Exporter(object(), plan)
    exporter.doc = _Doc(chunks)
    exporter.verify_saved_psx = lambda path: 0
    return exporter


def test_save_psx_removes_every_orthomosaic_and_dem_and_asks_for_the_bundle_without_them(tmp_path, monkeypatch):
    needs = []
    monkeypatch.setattr(space_check, "require_free", lambda path, need, floor, what: needs.append((need, what)))
    chunks = [_ListChunk(), _SingleChunk()]
    result = _exporter(tmp_path, False, chunks).save_psx()
    assert result["note"] is None and result["path"].endswith(PSX_OUT)
    assert chunks[0].removed == chunks[0].orthomosaics + chunks[0].elevations
    assert len(chunks[1].removed) == 2
    assert needs == [(17, "the Voyager 2 psx")]


def test_save_psx_keeps_both_when_the_setting_says_so(tmp_path, monkeypatch):
    needs = []
    monkeypatch.setattr(space_check, "require_free", lambda path, need, floor, what: needs.append(need))
    chunks = [_ListChunk()]
    _exporter(tmp_path, True, chunks).save_psx()
    assert chunks[0].removed == [] and needs == [167]


def test_a_removal_that_fails_is_a_note_and_the_save_still_happens(tmp_path, monkeypatch):
    monkeypatch.setattr(space_check, "require_free", lambda *a: None)

    class Stuck(_SingleChunk):
        def remove(self, items):
            raise RuntimeError("asset in use")

    exporter = _exporter(tmp_path, False, [Stuck()])
    result = exporter.save_psx()
    assert "could not be removed" in result["note"] and "asset in use" in result["note"]
    assert exporter.doc.saved == [str(tmp_path / "out" / "psx" / PSX_OUT)]


def test_a_saved_psx_still_holding_rasters_is_a_note(tmp_path, monkeypatch):
    monkeypatch.setattr(space_check, "require_free", lambda *a: None)
    exporter = _exporter(tmp_path, False, [_SingleChunk()])
    exporter.verify_saved_psx = lambda path: 2
    assert "2 chunks" in exporter.save_psx()["note"]


# -- the run's space estimate ------------------------------------------------------------

def test_the_run_estimate_adds_the_products_and_the_working_copy_growth():
    values = {"output_estimate_gb_per_timepoint": 20, "working_estimate_gb_per_timepoint": 300}
    assert params.run_estimate_bytes(values, 4) == 4 * 320 * GB
    with pytest.raises(ValueError):
        params.run_estimate_bytes(values, -1)


def test_the_preflight_asks_for_both_estimates_per_timepoint(tmp_path, monkeypatch):
    world = fake_project.make_world(tmp_path, monkeypatch)
    world.params_file.write_text(fake_project.PARAMS_YAML.replace("working_estimate_gb_per_timepoint: 0.001",
                                                                  "working_estimate_gb_per_timepoint: 0.002"))
    seen = []
    real = space_check.require_free

    def spy(path, need, floor, what):
        seen.append((what, need))
        return real(path, need, floor, what)
    monkeypatch.setattr(space_check, "require_free", spy)
    assert fake_project.run_cli(world) == 0
    run_need = [need for what, need in seen if what == "the run"]
    assert run_need == [int(len(fake_project.IDS) * 0.003 * GB)], seen


# -- the whole run through the fake Metashape ----------------------------------------------

def _saved_chunks(world):
    """The chunks of the saved Voyager 2 psx (the fake stores a project as JSON)."""
    return json.loads((world.output / "psx" / PSX_OUT).read_text())["chunks"]


def test_the_saved_psx_carries_the_edited_model_and_markers_only(tmp_path, monkeypatch):
    world = fake_project.make_world(tmp_path, monkeypatch)
    assert fake_project.run_cli(world) == 0
    for chunk in _saved_chunks(world):
        assert "orthomosaic" not in chunk and "elevation" not in chunk, chunk["label"]
        assert chunk["faces"] > 0 and chunk["markers"]
    working = json.loads(world.psx.read_text())["chunks"]
    assert all("orthomosaic" in c and "elevation" in c for c in working), "the working copy keeps them for resume"


def test_keep_ortho_and_dem_true_keeps_both_in_the_saved_psx(tmp_path, monkeypatch):
    world = fake_project.make_world(tmp_path, monkeypatch)
    world.params_file.write_text(fake_project.PARAMS_YAML + "  psx:\n    keep_ortho_and_dem: true\n")
    assert fake_project.run_cli(world) == 0
    assert all("orthomosaic" in c and "elevation" in c for c in _saved_chunks(world))


# -- the test-run tool and the upload cap ---------------------------------------------------

def test_psx_report_under_over_and_absent(tmp_path):
    out = tmp_path / "MRS_T1_3doutput"
    assert tool.psx_report(out, 50) == ("VOYAGER 2 test run: no Voyager 2 psx was saved in "
                                        f"{out / 'psx'}.", False)
    _write(out / "psx" / PSX_OUT, 100)
    _write(out / "psx" / "MRS_T1_2023_2025_voyager2.files" / "0" / "chunk.zip", 50)
    line, over = tool.psx_report(out, 50)
    assert not over and "0.0 GB" in line and "within the 50 GB upload cap" in line
    line, over = tool.psx_report(out, 0.0000001)
    assert over and "over the 1e-07 GB upload cap" in line and "--allow-large-psx" in line


def test_the_tool_says_the_psx_size_after_the_run(tmp_path, monkeypatch, capsys):
    world = fake_project.make_world(tmp_path, monkeypatch)
    bench = tmp_path / "editbench" / "MRS_T1_3D"
    shutil.copytree(world.source, bench)
    shutil.rmtree(world.source.parent)
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"scale_error_max_mm": 4.94, "scale_error_max_percent": 0.66,
                                    "align_spread_max_mm": 8.65, "saved_at": "2026-09-26T21:54:25-04:00",
                                    "saved_by": "LO"}))
    for rid in fake_project.IDS:
        world.registry().upsert(rid, {"processing_location": str(bench)}, actor="test")
    world.params_file.write_text(fake_project.PARAMS_YAML + "  psx:\n    upload_cap_gb: 0.0000001\n")
    assert tool.main(["--copy-from", str(bench), "--settings-file", str(settings),
                      "--params-file", str(world.params_file)]) == 0
    err = capsys.readouterr().err
    assert "over the 1e-07 GB upload cap (psx.upload_cap_gb)" in err and "--allow-large-psx" in err


def test_the_tool_says_the_psx_size_when_the_frames_changed(tmp_path, monkeypatch, capsys):
    world = fake_project.make_world(tmp_path, monkeypatch)
    bench = tmp_path / "editbench" / "MRS_T1_3D"
    shutil.copytree(world.source, bench)
    shutil.rmtree(world.source.parent)
    settings = tmp_path / "settings.json"
    settings.write_text(json.dumps({"scale_error_max_mm": 4.94, "scale_error_max_percent": 0.66,
                                    "align_spread_max_mm": 8.65, "saved_at": "2026-09-26T21:54:25-04:00",
                                    "saved_by": "LO"}))
    for rid in fake_project.IDS:
        world.registry().upsert(rid, {"processing_location": str(bench)}, actor="test")
    world.params_file.write_text(fake_project.PARAMS_YAML + "  psx:\n    upload_cap_gb: 0.0000001\n")
    monkeypatch.setattr(tool, "frame_changes", lambda before, after: (["frames/x.tiff"], []))
    assert tool.main(["--copy-from", str(bench), "--settings-file", str(settings),
                      "--params-file", str(world.params_file)]) == tool.EXIT_FRAMES_CHANGED
    err = capsys.readouterr().err
    assert "frame records changed" in err
    assert "over the 1e-07 GB upload cap (psx.upload_cap_gb)" in err and "--allow-large-psx" in err
