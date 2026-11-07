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
from pathlib import Path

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
    """A Metashape 2 chunk: asset lists plus the default single attribute; remove takes them away."""

    def __init__(self, label="A"):
        self.label = label
        self.orthomosaics = [_Asset(), _Asset()]
        self.elevations = [_Asset()]
        self.orthomosaic, self.elevation = self.orthomosaics[0], self.elevations[0]
        self.removed = []

    def remove(self, items):
        self.removed.extend(items)
        self.orthomosaics = [a for a in self.orthomosaics if a not in items]
        self.elevations = [a for a in self.elevations if a not in items]
        self.orthomosaic = self.orthomosaics[0] if self.orthomosaics else None
        self.elevation = self.elevations[0] if self.elevations else None


class _SingleChunk:
    """An older chunk with only the single attributes; remove takes them away."""

    def __init__(self, ortho=True, dem=True, label="B"):
        self.label = label
        self.orthomosaic = _Asset() if ortho else None
        self.elevation = _Asset() if dem else None
        self.removed = []

    def remove(self, items):
        self.removed.extend(items)
        if self.orthomosaic in items:
            self.orthomosaic = None
        if self.elevation in items:
            self.elevation = None


class _Stuck(_SingleChunk):
    """A chunk whose remove raises."""

    def remove(self, items):
        raise RuntimeError("asset in use")


class _Deaf(_SingleChunk):
    """A chunk whose remove returns having removed nothing."""

    def remove(self, items):
        self.removed.extend(items)


def test_raster_assets_take_every_listed_asset_or_the_single_ones():
    listed = _ListChunk()
    assert step2_export.raster_assets(listed) == listed.orthomosaics + listed.elevations
    single = _SingleChunk()
    assert step2_export.raster_assets(single) == [single.orthomosaic, single.elevation]
    assert step2_export.raster_assets(_SingleChunk(ortho=False, dem=False)) == []


# -- save_psx on a stub document ---------------------------------------------------------

SAVED_PSX_BYTES = 3     # what _Doc.save writes as the psx file; its bundle stays empty


class _Doc:
    """A working copy: its chunks and the save calls it received; a save writes the psx file."""

    def __init__(self, chunks):
        self.chunks = chunks
        self.saved = []

    def save(self, path=None):
        self.saved.append(path)
        Path(path).write_bytes(b"x" * SAVED_PSX_BYTES)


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


def _spy(monkeypatch) -> list:
    """Record every (need, what) the free-space check is asked; never refuse."""
    needs = []
    monkeypatch.setattr(space_check, "require_free", lambda path, need, floor, what: needs.append((need, what)))
    return needs


def test_save_psx_removes_every_orthomosaic_and_dem_and_asks_for_the_bundle_without_them(tmp_path, monkeypatch):
    needs = _spy(monkeypatch)
    chunks = [_ListChunk(), _SingleChunk()]
    removed = [list(step2_export.raster_assets(c)) for c in chunks]
    result = _exporter(tmp_path, False, chunks).save_psx()
    assert result["note"] is None and result["path"].endswith(PSX_OUT)
    assert chunks[0].removed == removed[0] and chunks[1].removed == removed[1]
    assert not any(step2_export.raster_assets(c) for c in chunks)
    assert needs == [(17, "the Voyager 2 psx")]
    assert result["bytes"] == SAVED_PSX_BYTES and result["holds_rasters"] is False


def test_save_psx_keeps_both_when_the_setting_says_so(tmp_path, monkeypatch):
    needs = _spy(monkeypatch)
    chunks = [_ListChunk()]
    result = _exporter(tmp_path, True, chunks).save_psx()
    assert chunks[0].removed == [] and needs == [(167, "the Voyager 2 psx")]
    assert result["holds_rasters"] is True


@pytest.mark.parametrize("chunk,needle", [(_Stuck(), "asset in use"), (_Deaf(), "still there after their removal")])
def test_a_removal_that_fails_counts_the_whole_bundle_again_and_the_save_still_happens(tmp_path, monkeypatch,
                                                                                         chunk, needle):
    needs = _spy(monkeypatch)
    exporter = _exporter(tmp_path, False, [chunk])
    result = exporter.save_psx()
    assert needle in result["note"] and "keeps them" in result["note"]
    assert needs == [(17, "the Voyager 2 psx"),
                     (167, "the Voyager 2 psx with the orthomosaic and DEM assets it could not shed")]
    assert exporter.doc.saved == [str(tmp_path / "out" / "psx" / PSX_OUT)] and result["holds_rasters"] is True


def test_a_failed_removal_with_no_room_for_the_whole_bundle_stops_before_the_save(tmp_path, monkeypatch):
    def short(path, need, floor, what):
        if "could not shed" in what:
            raise space_check.SpaceShort(f"Voyager 2 stopped before {what}")
    monkeypatch.setattr(space_check, "require_free", short)
    exporter = _exporter(tmp_path, False, [_Stuck()])
    with pytest.raises(space_check.SpaceShort, match="could not shed"):
        exporter.save_psx()
    assert exporter.doc.saved == []


def test_a_saved_psx_still_holding_rasters_is_a_note(tmp_path, monkeypatch):
    _spy(monkeypatch)
    exporter = _exporter(tmp_path, False, [_SingleChunk()])
    exporter.verify_saved_psx = lambda path: 2
    result = exporter.save_psx()
    assert "2 chunks" in result["note"] and result["holds_rasters"] is True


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
    # Metashape's internal orthomosaic (every photo kept flattened for seam editing) is 30 to 40 times
    # the exported GeoTIFF; the working copy sheds it as each survey finishes and keeps only the small
    # rebuilt DEM, so a 3D folder after Voyager 2 is the post-edit folder plus about 0.1 GB per survey.
    assert all("orthomosaic" not in c for c in working), "the working copy sheds each internal orthomosaic"
    assert all("elevation" in c for c in working), "the rebuilt DEM stays in the working copy"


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
