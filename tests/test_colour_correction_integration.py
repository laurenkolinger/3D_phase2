"""
Module: tests/test_colour_correction_integration.py
Purpose: The real, end-to-end promises of the colour correction step that
    tests/test_colour_correction_step.py cannot prove with a fake
    interpreter: a real tools/texture_tone_apply.py subprocess under
    vicarius-vanguard actually changes the delivered texture pages and
    orthomosaic in place and keeps the originals at _superseded/<stamp>/;
    the sha256 tally.py reads into the manifest is of the corrected
    bytes, not the ones Metashape first exported; a held-back survey (its
    curve held back by the no-tonal-range guard) is recorded as such
    through the real subprocess; and step_preview's preview_samples
    applies a survey's curve to its own small raster (through
    Exporter._apply_curve_to_raw, which needs numpy, present in Metashape's
    own Python but not in this test's default interpreter) so the preview
    matches the corrected orthomosaic, which Metashape's own live-asset
    re-export never does by itself.
Inputs: a small real survey built the same way
    tests/test_texture_tone_trial.py builds its own (its write_page and
    write_ortho, reused directly rather than duplicated).
Outputs: none outside tmp_path.
Environment: needs numpy, tifffile and imagecodecs (building the test
    fixtures, and Exporter._apply_curve_to_raw's own pure-numpy curve), and
    the vicarius-vanguard interpreter on disk for the real subprocess;
    skips with a stated reason otherwise. Run it with
    VOYAGER2_TEST_PYTHON=/home/bizon/anaconda3/envs/vicarius-vanguard/bin/python bash tests/run_all_tests.sh
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

SKIP_REASON = ("colour correction integration tests need numpy, tifffile and imagecodecs; run them with "
               "VOYAGER2_TEST_PYTHON=/home/bizon/anaconda3/envs/vicarius-vanguard/bin/python")
np = pytest.importorskip("numpy", reason=SKIP_REASON)
tifffile = pytest.importorskip("tifffile", reason=SKIP_REASON)
pytest.importorskip("imagecodecs", reason=SKIP_REASON)

CLONE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CLONE / "src"))
sys.path.insert(0, str(CLONE / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fileio  # noqa: E402
import params as params_module  # noqa: E402
import preview  # noqa: E402
import step2_export  # noqa: E402
import tally  # noqa: E402
import texture_tone as tt  # noqa: E402
import texture_tone_apply  # noqa: E402
from test_texture_tone_trial import write_ortho, write_page  # noqa: E402

VANGUARD_PYTHON = "/home/bizon/anaconda3/envs/vicarius-vanguard/bin/python"
pytestmark = pytest.mark.skipif(not os.path.isfile(VANGUARD_PYTHON),
                                reason=f"the vicarius-vanguard interpreter is not installed at {VANGUARD_PYTHON}")
READABLE_ID = "MRS_T1_2024ann"
FLAT_SIZE = 128
FLAT_BACKGROUND = (slice(100, 128), slice(0, 28))


def make_exporter(tmp_path: Path, **colour_overrides) -> step2_export.Exporter:
    """A real Exporter with colour correction enabled under the real vicarius-vanguard interpreter."""
    full_params, _version = params_module.load()
    full_params["colour_correction"] = dict(full_params["colour_correction"], enabled=True,
                                            interpreter=VANGUARD_PYTHON, **colour_overrides)
    output = tmp_path / "MRS_T1_3doutput"
    output.mkdir(parents=True, exist_ok=True)
    return step2_export.Exporter(ms=None, plan={"params": full_params, "output_folder": str(output)})


def build_survey(exporter: step2_export.Exporter, n_pages: int = 1) -> dict:
    """A real texture page (write_page) and orthomosaic (write_ortho) at exporter's delivered paths."""
    model_dir = Path(exporter.out) / "models" / READABLE_ID
    model_dir.mkdir(parents=True)
    names = [f"{READABLE_ID}.tif"] + [f"{READABLE_ID}{k}.tif" for k in range(1, n_pages)]
    for k, name in enumerate(names):
        write_page(model_dir / name, seed=k)
    (model_dir / f"{READABLE_ID}.mtl").write_text("newmtl Solid\nKd 1 1 1\n\n" + "".join(
        f"newmtl {Path(n).stem}\nmap_Kd {n}\n\n" for n in names), encoding="utf-8")
    ortho_dir = Path(exporter.out) / "ortho" / READABLE_ID
    ortho_dir.mkdir(parents=True)
    ortho_path = ortho_dir / f"{READABLE_ID}_ortho.tif"
    write_ortho(ortho_path, seed=0, valid=True)
    return {"path": str(ortho_path), "resolution_m": 0.0002, "width_px": 8000, "height_px": 600}


# -- the real subprocess changes delivered bytes and keeps originals ---------------------------------------

def test_a_real_correction_changes_the_delivered_files_and_keeps_the_originals(tmp_path):
    exporter = make_exporter(tmp_path)
    ortho = build_survey(exporter)
    page_path = Path(exporter.out) / "models" / READABLE_ID / f"{READABLE_ID}.tif"
    before_page, before_ortho = page_path.read_bytes(), Path(ortho["path"]).read_bytes()

    record = exporter.step_colour_correction(READABLE_ID, ortho, {"steps": {}})

    assert record["curve"] is not None and record["files"]
    assert page_path.read_bytes() != before_page, "the delivered texture page must carry the corrected bytes"
    assert Path(ortho["path"]).read_bytes() != before_ortho, "the delivered orthomosaic must carry the corrected bytes"
    superseded_root = Path(exporter.out) / texture_tone_apply.SUPERSEDED_DIR
    kept_files = [p for p in superseded_root.rglob("*") if p.is_file()]
    assert any(p.name == f"{READABLE_ID}.tif" for p in kept_files), "the original texture page must be kept"
    assert any(p.name == f"{READABLE_ID}_ortho.tif" for p in kept_files), "the original orthomosaic must be kept"
    tone_json = Path(exporter.out) / step2_export.COLOUR_JSON_SUBDIR / f"{READABLE_ID}_tone.json"
    assert tone_json.is_file(), "tone.json must be recorded in the output folder"


# -- the manifest's checksum follows the corrected file -----------------------------------------------------

def test_the_manifest_sha256_is_of_the_corrected_orthomosaic_not_the_original(tmp_path):
    exporter = make_exporter(tmp_path)
    ortho_info = build_survey(exporter)
    ortho_path = Path(ortho_info["path"])
    before_hash = fileio.sha256_of(ortho_path)

    colour = exporter.step_colour_correction(READABLE_ID, ortho_info, {"steps": {}})
    assert colour.get("curve") is not None

    after_hash = fileio.sha256_of(ortho_path)
    assert after_hash != before_hash, "the correction must actually have changed the orthomosaic's bytes"

    result = {"id": READABLE_ID, "scan": {}, "steps": {"ortho": dict(ortho_info, tfw=None, bigtiff=True,
                                                                     extent=None)}}
    entry = tally.manifest_entry(result, str(exporter.out), "2026-01-01", "ref", (None, 0),
                                 {"scale_mm": 1, "scale_pct": 1, "spread_mm": 1})
    assert entry["ortho_sha256"] == after_hash, "the manifest must hash the corrected file, not the original"
    assert entry["ortho_sha256"] != before_hash


# -- a held-back survey, through the real subprocess --------------------------------------------------------

def test_a_held_back_survey_is_recorded_as_such_through_the_real_subprocess(tmp_path):
    exporter = make_exporter(tmp_path)
    model_dir = Path(exporter.out) / "models" / READABLE_ID
    model_dir.mkdir(parents=True)
    path = model_dir / f"{READABLE_ID}.tif"
    block = np.full((FLAT_SIZE, FLAT_SIZE, 3), round(0.5 * 65535), dtype=np.uint16)
    block[FLAT_BACKGROUND] = 0
    tifffile.imwrite(path, block, photometric="rgb", compression="lzw", rowsperstrip=32, metadata=None)
    (model_dir / f"{READABLE_ID}.mtl").write_text(f"newmtl Solid\nKd 1 1 1\n\nnewmtl m\nmap_Kd {path.name}\n\n",
                                                   encoding="utf-8")

    record = exporter.step_colour_correction(READABLE_ID, None, {"steps": {}})

    assert record["held_back"] is True
    assert record["curve"]["exposure_stops"] == 0.0 and record["curve"]["contrast_factor"] == 1.0
    assert "no_tonal_range" in record["curve"]["limited_by"]


# -- step_preview's curve application (Exporter._apply_curve_to_raw) -----------------------------------------

def test_apply_curve_to_raw_matches_tone_lut_and_apply_tone_exactly(tmp_path):
    exporter = make_exporter(tmp_path)
    width, height = 4, 3
    array = np.random.default_rng(0).integers(0, 65535, (height, width, 4), dtype=np.uint16)
    array[..., 3] = 65535
    curve = {"exposure_stops": 0.4, "contrast_factor": 1.2}

    corrected_raw = exporter._apply_curve_to_raw(array.tobytes(), width, height, "RGBA", "U16", curve)

    expected = tt.apply_tone(array, tt.tone_lut(0.4, 1.2, np.uint16))
    assert corrected_raw == expected.tobytes()


@pytest.mark.parametrize("channels,data_type,match", [("RGB", "U8", "RGBA"), ("RGBA", "F32", "U8.*U16|U16.*U8")])
def test_apply_curve_to_raw_refuses_a_layout_or_type_it_does_not_read(tmp_path, channels, data_type, match):
    exporter = make_exporter(tmp_path)
    with pytest.raises(tt.ToneError, match=match):
        exporter._apply_curve_to_raw(b"\0" * 16, 1, 1, channels, data_type,
                                     {"exposure_stops": 0.0, "contrast_factor": 1.0})


class _StandInImage:
    """A minimal stand-in for Metashape's Image: enough for preview_samples (tostring, width, height, ...)."""

    def __init__(self, data: bytes, width: int, height: int, channels: str, data_type: str):
        self._data = data
        self.width, self.height, self.channels, self.data_type = width, height, channels, data_type

    def tostring(self) -> bytes:
        return self._data


class _StandInMetashapeModule:
    """A minimal stand-in for the ms module, just enough for preview_samples's self.ms.Image.open(tmp)."""

    def __init__(self, stored: dict):
        class _ImageNamespace:
            @staticmethod
            def open(path):
                return stored[path]
        self.Image = _ImageNamespace


def test_preview_samples_applies_the_curve_before_cropping(tmp_path):
    exporter = make_exporter(tmp_path)
    width, height = 4, 3
    array = np.zeros((height, width, 4), dtype=np.uint16)
    array[1, 1] = [10000, 20000, 30000, 65535]
    exporter.ms = _StandInMetashapeModule({"tmp.tif": _StandInImage(array.tobytes(), width, height, "RGBA", "U16")})
    curve = {"exposure_stops": 0.5, "contrast_factor": 1.3}

    rgb, _box, _image = exporter.preview_samples("tmp.tif", READABLE_ID, curve)

    corrected = tt.apply_tone(array, tt.tone_lut(0.5, 1.3, np.uint16)).tobytes()
    box = preview.valid_box(corrected, width, height, "RGBA", "U16")
    assert rgb == preview.rgb8_crop(corrected, width, height, "RGBA", "U16", box)


def test_preview_samples_without_a_curve_is_unchanged(tmp_path):
    width, height = 2, 2
    array = np.zeros((height, width, 4), dtype=np.uint16)
    array[0, 0] = [100, 200, 300, 65535]
    exporter = make_exporter(tmp_path)
    exporter.ms = _StandInMetashapeModule({"tmp.tif": _StandInImage(array.tobytes(), width, height, "RGBA", "U16")})

    rgb, _box, _image = exporter.preview_samples("tmp.tif", READABLE_ID, None)

    raw = array.tobytes()
    box = preview.valid_box(raw, width, height, "RGBA", "U16")
    assert rgb == preview.rgb8_crop(raw, width, height, "RGBA", "U16", box)
