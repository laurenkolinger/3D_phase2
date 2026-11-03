"""
Module: tests/test_texture_tone_apply.py
Purpose: tools/texture_tone_apply.py end to end: measuring a survey's
    texture pages and choosing its curve, applying it to every page and to
    the orthomosaic in place, keeping the delivered originals under
    _superseded/<stamp>/, writing tone.json in every case (a finished
    survey, a survey held back by a guard, a survey with no orthomosaic, a
    failure partway through that leaves the pages already corrected
    visible, a bit-depth mismatch that is refused before anything is
    touched, a missing material file, a bad command line), and the
    command-line exit codes.
Inputs: folders made under pytest's tmp_path; the texture pages and
    orthomosaic fixtures of tests/test_texture_tone_trial.py, reused as
    they are (they already build exactly this shape of survey).
Outputs: none outside tmp_path.
Environment: needs numpy, tifffile and imagecodecs, so it skips under the
    default test Python; run it with
    VOYAGER2_TEST_PYTHON=/home/bizon/anaconda3/envs/vicarius-vanguard/bin/python bash tests/run_all_tests.sh
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

SKIP_REASON = ("texture tone apply tests need numpy, tifffile and imagecodecs; run them with "
               "VOYAGER2_TEST_PYTHON=/home/bizon/anaconda3/envs/vicarius-vanguard/bin/python")
np = pytest.importorskip("numpy", reason=SKIP_REASON)
tifffile = pytest.importorskip("tifffile", reason=SKIP_REASON)
pytest.importorskip("imagecodecs", reason=SKIP_REASON)

CLONE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CLONE / "src"))
sys.path.insert(0, str(CLONE / "tools"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import texture_tone as tt  # noqa: E402
import texture_tone_apply as apply_tool  # noqa: E402
from test_texture_tone_trial import write_ortho, write_page  # noqa: E402

SURVEY_ID = "MRS_T1_2024ann"
FULL16 = 65535
FLAT_SIZE = 256
FLAT_BACKGROUND = (slice(200, 256), slice(0, 56))


def make_survey(tmp_path: Path, n_pages: int = 2) -> tuple:
    """A stand-in Voyager 2 output folder with one survey: models/<id>/ and ortho/<id>/.

    Returns:
        (output_root, mtl path, ortho path, [page paths]).
    """
    output_root = tmp_path / "MRS_T1_3doutput"
    model_dir = output_root / "models" / SURVEY_ID
    model_dir.mkdir(parents=True)
    names = [f"{SURVEY_ID}.tif"] + [f"{SURVEY_ID}{k}.tif" for k in range(1, n_pages)]
    pages = []
    for k, name in enumerate(names):
        path = model_dir / name
        write_page(path, seed=k)
        pages.append(path)
    mtl = model_dir / f"{SURVEY_ID}.mtl"
    mtl.write_text("newmtl Solid\nKd 1 1 1\n\n" + "".join(
        f"newmtl {Path(name).stem}\nmap_Kd {name}\n\n" for name in names), encoding="utf-8")
    ortho_dir = output_root / "ortho" / SURVEY_ID
    ortho_dir.mkdir(parents=True)
    ortho = ortho_dir / f"{SURVEY_ID}_ortho.tif"
    write_ortho(ortho, seed=0, valid=True)
    return output_root, mtl, ortho, pages


def write_flat_page(path: Path, level: float = 0.5) -> None:
    """A texture page of one near-uniform colour (no tonal range to correct) with a background corner."""
    value = round(level * FULL16)
    block = np.full((FLAT_SIZE, FLAT_SIZE, 3), value, dtype=np.uint16)
    block[FLAT_BACKGROUND] = 0
    tifffile.imwrite(path, block, photometric="rgb", compression="lzw", rowsperstrip=32, metadata=None)


def write_8bit_ortho(path: Path) -> None:
    """A minimal 8-bit RGBA orthomosaic: only its bit depth matters to the tests that use this."""
    block = np.full((32, 32, 4), 200, dtype=np.uint8)
    tifffile.imwrite(path, block, photometric="rgb", extrasamples=["unassalpha"], compression="lzw", metadata=None)


def superseded_files(output_root: Path) -> list:
    """Every file under output_root/_superseded/, relative to it."""
    root = output_root / apply_tool.SUPERSEDED_DIR
    return sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.is_file()) if root.is_dir() else []


# -- a finished survey -------------------------------------------------------------------------------------

def test_a_survey_is_corrected_start_to_finish(tmp_path):
    output_root, mtl, ortho, pages = make_survey(tmp_path, n_pages=2)
    before_bytes = {page: page.read_bytes() for page in pages}
    ortho_before = ortho.read_bytes()

    record = apply_tool.run(mtl, ortho, output_root, threads=2)

    assert record["error"] is None
    assert record["before"] is not None and record["curve"] is not None
    assert isinstance(record["held_back"], bool)
    assert len(record["pages"]) == len(pages)
    assert record["ortho_record"] is not None
    for page in pages:
        assert page.is_file(), f"{page} must still exist at its delivered path"
        assert page.read_bytes() != before_bytes[page], f"{page} must carry the corrected bytes, not the original"
    assert ortho.read_bytes() != ortho_before
    # every original is kept, nothing lost
    kept = superseded_files(output_root)
    assert len(kept) == len(pages) + 1


def test_main_cli_happy_path_writes_tone_json_and_returns_zero(tmp_path):
    output_root, mtl, ortho, pages = make_survey(tmp_path, n_pages=2)
    tone_json = tmp_path / "colour" / f"{SURVEY_ID}_tone.json"
    code = apply_tool.main(["--mtl", str(mtl), "--ortho", str(ortho), "--output-root", str(output_root),
                           "--tone-json", str(tone_json), "--threads", "2"])
    assert code == apply_tool.EXIT_OK
    record = _read_json(tone_json)
    assert record["error"] is None and record["schema"] == apply_tool.TONE_SCHEMA
    assert len(record["pages"]) == len(pages) and record["ortho_record"] is not None


def test_a_survey_with_no_orthomosaic_corrects_only_the_pages(tmp_path):
    output_root, mtl, _ortho, pages = make_survey(tmp_path, n_pages=2)
    record = apply_tool.run(mtl, None, output_root, threads=2)
    assert record["error"] is None
    assert record["ortho"] is None and record["ortho_record"] is None
    assert len(record["pages"]) == len(pages)
    assert len(superseded_files(output_root)) == len(pages)


# -- a held-back survey ------------------------------------------------------------------------------------

def test_a_held_back_survey_is_recorded_as_such(tmp_path):
    output_root = tmp_path / "MRS_T1_3doutput"
    model_dir = output_root / "models" / SURVEY_ID
    model_dir.mkdir(parents=True)
    path = model_dir / f"{SURVEY_ID}.tif"
    write_flat_page(path)
    mtl = model_dir / f"{SURVEY_ID}.mtl"
    mtl.write_text(f"newmtl Solid\nKd 1 1 1\n\nnewmtl m\nmap_Kd {path.name}\n\n", encoding="utf-8")
    with tt.RasterReader(path) as reader:
        before_pixels = reader.window(0, FLAT_SIZE, 0, FLAT_SIZE)

    record = apply_tool.run(mtl, None, output_root, threads=1)

    assert record["error"] is None
    assert record["held_back"] is True
    assert record["curve"]["exposure_stops"] == 0.0 and record["curve"]["contrast_factor"] == 1.0
    assert "no_tonal_range" in record["curve"]["limited_by"]
    # held back still means corrected (an identity curve written through, original kept): not skipped
    assert len(record["pages"]) == 1
    assert len(superseded_files(output_root)) == 1
    with tt.RasterReader(path) as reader:
        after_pixels = reader.window(0, FLAT_SIZE, 0, FLAT_SIZE)
    assert np.array_equal(before_pixels, after_pixels), "an identity (held-back) curve must change no pixel"


# -- a failure partway through -----------------------------------------------------------------------------

def test_a_later_page_failing_leaves_the_earlier_one_corrected_and_visible(tmp_path, monkeypatch):
    output_root, mtl, ortho, pages = make_survey(tmp_path, n_pages=2)
    original_correct_file = apply_tool.correct_file
    calls = []

    def flaky(path, lut, out_root, stamp, threads):
        calls.append(path)
        if len(calls) == 2:
            raise tt.ToneError(f"a fault was injected for {path}")
        return original_correct_file(path, lut, out_root, stamp, threads)

    monkeypatch.setattr(apply_tool, "correct_file", flaky)
    record = apply_tool.run(mtl, ortho, output_root, threads=2)

    assert record["error"] is not None and "injected" in record["error"]
    assert len(record["pages"]) == 1, "the first page's record must survive the second page's failure"
    assert record["ortho_record"] is None, "the orthomosaic is corrected only after every page succeeds"
    first_page = pages[0]
    assert first_page.is_file()
    assert len(superseded_files(output_root)) == 1, "only the page that actually succeeded is superseded"


# -- refused before anything is touched --------------------------------------------------------------------

def test_a_bit_depth_mismatch_is_refused_before_anything_is_touched(tmp_path):
    output_root, mtl, _ortho16, pages = make_survey(tmp_path, n_pages=1)
    mismatched = output_root / "ortho" / SURVEY_ID / f"{SURVEY_ID}_ortho8.tif"
    write_8bit_ortho(mismatched)
    before_bytes = pages[0].read_bytes()

    record = apply_tool.run(mtl, mismatched, output_root, threads=1)

    assert record["error"] is not None
    assert "uint8" in record["error"] and "uint16" in record["error"]
    assert record["pages"] == [] and record["ortho_record"] is None
    assert pages[0].read_bytes() == before_bytes, "a refused survey must leave its pages untouched"
    assert not (output_root / apply_tool.SUPERSEDED_DIR).exists()


def test_a_missing_material_file_fails_clearly_and_still_has_a_record(tmp_path):
    record = apply_tool.run(tmp_path / "nowhere" / "x.mtl", None, tmp_path, threads=1)
    assert record["error"] is not None and "is not there" in record["error"]
    assert record["before"] is None and record["curve"] is None and record["pages"] == []


def test_a_missing_output_root_fails_clearly(tmp_path):
    _output_root, mtl, _ortho, _pages = make_survey(tmp_path, n_pages=1)
    record = apply_tool.run(mtl, None, tmp_path / "does_not_exist", threads=1)
    assert record["error"] is not None and "output folder" in record["error"]


def test_main_cli_bad_threads_still_writes_tone_json_and_fails(tmp_path):
    output_root, mtl, _ortho, _pages = make_survey(tmp_path, n_pages=1)
    tone_json = tmp_path / "tone.json"
    code = apply_tool.main(["--mtl", str(mtl), "--output-root", str(output_root), "--tone-json", str(tone_json),
                           "--threads", "0"])
    assert code == apply_tool.EXIT_FAILED
    record = _read_json(tone_json)
    assert record["error"] is not None and "threads" in record["error"]


def test_supersede_refuses_a_path_outside_the_output_root(tmp_path):
    outside = tmp_path / "outside.tif"
    outside.write_bytes(b"x")
    root = tmp_path / "root"
    root.mkdir()
    with pytest.raises(tt.ToneError, match="not inside"):
        apply_tool.supersede(outside, root, "20261103-000000")
    assert outside.is_file() and outside.read_bytes() == b"x", "a refused supersede must not touch the file"


# -- small helper -------------------------------------------------------------------------------------------

def _read_json(path: Path) -> dict:
    """The JSON object at `path`."""
    import json
    return json.loads(path.read_text(encoding="utf-8"))
