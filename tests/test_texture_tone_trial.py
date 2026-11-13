"""
Module: tests/test_texture_tone_trial.py
Purpose: tools/texture_tone_trial.py end to end on a stand-in Voyager 2 output
    folder (two surveys, strip texture pages with an empty atlas corner,
    tiled RGBA orthomosaics with overview levels, a VIGIL manifest and a site
    table): the dry run writes nothing; a run writes the adjusted pages (the
    survey's curve applied, read back), the MTL copy and OBJ link, tone.json,
    the cropped orthomosaic preview and its world file, the top-down and crop
    pictures and the contact sheet, while the source stays byte for byte and
    time for time as it was. Also: labels in words, crop choice away from the
    background, the valid-extent crop, refusals, a missing page, an
    orthomosaic with no valid pixel, and a rerun.
Inputs: folders made under pytest's tmp_path.
Outputs: none outside tmp_path.
Environment: needs numpy, tifffile, imagecodecs and Pillow, so it skips under
    the default test Python; run it with
    VOYAGER2_TEST_PYTHON=/home/bizon/anaconda3/envs/vicarius-vanguard/bin/python bash tests/run_all_tests.sh
"""
from __future__ import annotations

import json
import os
import sys
from datetime import date
from pathlib import Path

import pytest

SKIP_REASON = ("the texture tone trial tests need numpy, tifffile, imagecodecs and Pillow; run them with "
               "VOYAGER2_TEST_PYTHON=/home/bizon/anaconda3/envs/vicarius-vanguard/bin/python")
np = pytest.importorskip("numpy", reason=SKIP_REASON)
tifffile = pytest.importorskip("tifffile", reason=SKIP_REASON)
pytest.importorskip("imagecodecs", reason=SKIP_REASON)
Image = pytest.importorskip("PIL.Image", reason=SKIP_REASON)

CLONE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CLONE / "src"))
sys.path.insert(0, str(CLONE / "tools"))
import texture_tone as tt  # noqa: E402
import texture_tone_trial as trial  # noqa: E402



@pytest.fixture(autouse=True)
def _scratch_registry(tmp_path_factory, monkeypatch):
    """A default trial run asks the registry which surveys are set aside; point it at an empty scratch root
    outside the test's own folder (the registry writes its lock file there)."""
    root = tmp_path_factory.mktemp("scratch_registry")
    monkeypatch.setenv("VICARIUS_3D_REGISTRY_ROOT", str(root))


FULL16 = 65535
SURVEYS = {"MRS_T1_2024ann": "2024-11-22", "MRS_T1_2025_pbl": "2025-03-21"}
PAGE = 1536                      # three crop squares a side
BACKGROUND = (slice(1024, 1536), slice(0, 1024))   # an empty atlas corner on every page
ORTHO_SHAPE = (600, 8000)
VALID = (slice(100, 400), slice(2000, 7600))       # the model's extent inside the orthomosaic frame
PIXEL = 0.0002
CORNER = (-4.9, 3.0)


def hazy(rows, cols, seed, low=0.22, high=0.58):
    """A low-contrast RGB texture with fine detail, like the MRS T1 2024 and 2025 surveys."""
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:rows, 0:cols]
    pattern = 0.5 + 0.3 * np.sin(x / 9.0 + seed) * np.cos(y / 11.0) + 0.2 * rng.random((rows, cols))
    level = low + (high - low) * np.clip(pattern, 0, 1)
    rgb = np.stack([level, level * 0.97, level * 0.9], axis=-1)
    return np.round(rgb * FULL16).astype(np.uint16)


def write_page(path, seed):
    """A strip texture page as Metashape writes it, with an empty atlas corner."""
    block = hazy(PAGE, PAGE, seed)
    block[BACKGROUND] = 0
    tifffile.imwrite(path, block, photometric="rgb", compression="lzw", rowsperstrip=32, metadata=None)
    return block


def write_ortho(path, seed, valid=True):
    """A tiled RGBA orthomosaic with two overview levels and GeoTIFF placement."""
    full = np.zeros(ORTHO_SHAPE + (4,), np.uint16)
    if valid:
        full[VALID + (slice(0, 3),)] = hazy(300, 5600, seed)
        full[VALID + (3,)] = FULL16
    tags = [(33550, 12, 3, (PIXEL, PIXEL, 0.0), True), (33922, 12, 6, (0.0, 0.0, 0.0, *CORNER, 0.0), True)]
    with tifffile.TiffWriter(path, bigtiff=True) as writer:
        for level, step in enumerate((1, 2, 4)):
            level_tags = [(33550, 12, 3, (PIXEL * step, PIXEL * step, 0.0), True), tags[1]]
            writer.write(full[::step, ::step], photometric="rgb", extrasamples=["unassalpha"], tile=(64, 64),
                         compression="lzw", subfiletype=1 if level else 0, metadata=None, extratags=level_tags)


def make_source(root, valid_ortho=True):
    """A stand-in MRS_T1_3doutput folder and a site table; returns (source, site table, pages by survey)."""
    source = root / "MRS_T1_3doutput"
    pages = {}
    for number, (survey, when) in enumerate(SURVEYS.items()):
        model = source / "models" / survey
        model.mkdir(parents=True)
        names = [f"{survey}.tif", f"{survey}1.tif"]
        pages[survey] = {name: write_page(model / name, 10 * number + k) for k, name in enumerate(names)}
        (model / f"{survey}.mtl").write_text("newmtl Solid\nKd 1 1 1\n\n" + "".join(
            f"newmtl {Path(name).stem}\nmap_Kd {name}\n\n" for name in names), encoding="utf-8")
        (model / f"{survey}.obj").write_text(f"mtllib {survey}.mtl\nv 0 0 0\n", encoding="utf-8")
        (source / "ortho" / survey).mkdir(parents=True)
        write_ortho(source / "ortho" / survey / f"{survey}_ortho.tif", number, valid=valid_ortho)
    manifest = {"name": "MRS_T1", "timepoints": [{"label": s, "date": d} for s, d in SURVEYS.items()]}
    (source / "vigil_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    table = root / "site_codes.csv"
    table.write_text("site,site_code\nMeri Shoal,MRS\nGreat Pond,GRP\n", encoding="utf-8")
    return source, table, pages


def snapshot(folder):
    """Every path under folder with its size, modification time and link flag."""
    return {str(p.relative_to(folder)): (p.lstat().st_size, p.lstat().st_mtime_ns, p.is_symlink())
            for p in sorted(folder.rglob("*"))}


@pytest.fixture(scope="module")
def finished_run(tmp_path_factory):
    """One full trial run on a stand-in source, shared by the read-only checks below."""
    root = tmp_path_factory.mktemp("trial")
    source, table, pages = make_source(root)
    before = snapshot(source)
    out = root / "trial_out"
    code = trial.main([str(source), str(out), "--site-table", str(table), "--threads", "4"])
    return {"code": code, "source": source, "out": out, "pages": pages, "before": before, "table": table}


# -- end to end ----------------------------------------------------------------------------------------

def test_the_run_finishes_and_leaves_the_source_untouched(finished_run):
    assert finished_run["code"] == trial.EXIT_OK
    assert snapshot(finished_run["source"]) == finished_run["before"]
    assert not list(finished_run["out"].rglob(".*.part"))
    assert (finished_run["out"] / "MRS_T1_tone_overview.jpg").is_file()


@pytest.mark.parametrize("survey", sorted(SURVEYS))
def test_adjusted_pages_are_the_surveys_one_curve(finished_run, survey):
    record = json.loads((finished_run["out"] / survey / "tone.json").read_text(encoding="utf-8"))
    curve = record["curve"]
    lut = tt.tone_lut(curve["exposure_stops"], curve["contrast_factor"], np.uint16)
    for name, block in finished_run["pages"][survey].items():
        written = tifffile.imread(finished_run["out"] / survey / "model" / name)
        assert np.array_equal(written, tt.apply_tone(block, lut)), name
        assert np.all(written[BACKGROUND] == 0)
    assert curve["slope"] > 1.2, "a hazy survey gets more contrast"
    assert record["after"]["high"] - record["after"]["low"] > record["before"]["high"] - record["before"]["low"]
    assert record["after"]["valid_texels"] == record["before"]["valid_texels"]
    assert isinstance(record["bound_reached"], bool) and "notes" in record
    assert record["method"]["low"] == {"luminance_percentile": tt.LOW_PERCENTILE, "target": tt.TARGET_LOW}


@pytest.mark.parametrize("survey", sorted(SURVEYS))
def test_the_model_folder_opens_as_the_adjusted_model(finished_run, survey):
    model_out = finished_run["out"] / survey / "model"
    source_model = finished_run["source"] / "models" / survey
    assert (model_out / f"{survey}.mtl").read_bytes() == (source_model / f"{survey}.mtl").read_bytes()
    link = model_out / f"{survey}.obj"
    assert link.is_symlink() and Path(os.readlink(link)) == source_model / f"{survey}.obj"
    assert tt.texture_pages(model_out / f"{survey}.mtl") == [model_out / f"{survey}.tif", model_out / f"{survey}1.tif"]


@pytest.mark.parametrize("survey", sorted(SURVEYS))
def test_the_preview_is_cropped_to_the_model_and_placed_by_its_world_file(finished_run, survey):
    out = finished_run["out"] / survey
    record = json.loads((out / "tone.json").read_text(encoding="utf-8"))["orthomosaic"]
    assert record["level"] == 1 and record["level_size"] == [300, 4000]
    assert record["valid_box_at_level"] == [50, 200, 1000, 3800]
    preview = Image.open(out / record["preview"])
    assert preview.size == (trial.READABLE_WIDTH_PX, round(150 * trial.READABLE_WIDTH_PX / 2800))
    pixels = np.asarray(preview.convert("RGB")).astype(int)
    for edge in (pixels[0], pixels[-1], pixels[:, 0], pixels[:, -1]):
        assert np.abs(edge - np.array(trial.SURROUND_RGB)).sum(axis=-1).mean() > 60, "padding at an edge"
    world = [float(v) for v in (out / record["world_file"]).read_text(encoding="utf-8").split()]
    size = 2 * PIXEL * 2800 / trial.READABLE_WIDTH_PX
    assert world[:4] == pytest.approx([size, 0.0, 0.0, -size])
    assert world[4] == pytest.approx(CORNER[0] + 2000 * PIXEL + size / 2)
    assert world[5] == pytest.approx(CORNER[1] - 100 * PIXEL - size / 2)


@pytest.mark.parametrize("survey", sorted(SURVEYS))
def test_pictures_are_written_and_crops_avoid_the_background(finished_run, survey):
    out = finished_run["out"] / survey
    record = json.loads((out / "tone.json").read_text(encoding="utf-8"))
    topdown = Image.open(out / f"{survey}_topdown_before_after.jpg")
    assert topdown.width == trial.READABLE_WIDTH_PX + 2 * trial.MARGIN_PX
    assert topdown.height > 2 * record["orthomosaic"]["preview_size"][1]
    assert len(record["crops"]) == trial.CROPS_PER_SURVEY == len(record["crop_pictures"])
    for crop, name in zip(record["crops"], record["crop_pictures"]):
        inside_background = crop["row0"] >= BACKGROUND[0].start and crop["col1"] <= BACKGROUND[1].stop
        assert not inside_background and crop["row1"] - crop["row0"] == trial.CROP_TEXELS
        picture = Image.open(out / name)
        assert picture.width == 2 * trial.CROP_TEXELS + trial.GAP_PX + 2 * trial.MARGIN_PX
    assert {crop["page"] for crop in record["crops"]} == {f"{survey}.tif", f"{survey}1.tif"}


def test_survey_labels_are_words(finished_run):
    record = json.loads((finished_run["out"] / "MRS_T1_2025_pbl" / "tone.json").read_text(encoding="utf-8"))
    assert record["survey"] == "Meri Shoal, transect 1, 2025 post-bleaching survey (21 March 2025)"


# -- parts -------------------------------------------------------------------------------------------------

def test_words_for_surveys_and_transects():
    names = {"MRS": "Meri Shoal"}
    when = {"MRS_T1_2023ann": date(2023, 12, 7)}
    assert trial.survey_words("MRS_T1_2023ann", names, when) == "Meri Shoal, transect 1, 2023 annual survey (7 December 2023)"
    assert trial.survey_words("XYZ_T12_2024_pbl", names, {}) == "site XYZ, transect 12, 2024 post-bleaching survey"
    assert trial.survey_words("not_a_readable_id", names, {}) == "not_a_readable_id"
    assert trial.transect_words("MRS_T1", names) == "Meri Shoal, transect 1"
    assert trial.transect_words("odd", names) == "odd"


def test_unreadable_manifest_and_site_table_fall_back(tmp_path):
    (tmp_path / "vigil_manifest.json").write_text("{not json", encoding="utf-8")
    assert trial.read_survey_dates(tmp_path) == {}
    (tmp_path / "vigil_manifest.json").write_text(json.dumps({"timepoints": [{"label": "A", "date": "nope"}, 7]}),
                                                  encoding="utf-8")
    assert trial.read_survey_dates(tmp_path) == {}
    (tmp_path / "vigil_manifest.json").write_text(json.dumps(["a list"]), encoding="utf-8")
    assert trial.read_survey_dates(tmp_path) == {}
    assert trial.read_site_names(tmp_path / "absent.csv") == {}


def test_crop_choice_prefers_detail_spreads_over_pages_and_never_touches_background():
    scorer = trial.DetailScorer()
    calm = np.full((1024, 1536, 3), 20000, np.uint16)
    busy = hazy(1024, 1536, seed=1)
    busy[0:512, 0:512] = 0               # background in the first square of page 1
    page0 = calm.copy()
    page0[:, 512:1024] = busy[:, 512:1024]
    for number, page in enumerate((page0, busy)):
        for row0 in range(0, 1024, 256):
            scorer(number, row0, page[row0:row0 + 256])
    crops = trial.choose_crops(scorer.candidates())
    assert len(crops) == 3
    assert crops[0]["page"] != crops[1]["page"]
    for crop in crops:
        assert not (crop["page"] == 1 and crop["row0"] == 0 and crop["col0"] == 0)
        if crop["page"] == 0:
            assert crop["col0"] == 512
    same_page = [c for c in crops if c["page"] == crops[2]["page"]]
    if len(same_page) == 2:
        a, b = same_page
        assert max(abs(a["row0"] - b["row0"]), abs(a["col0"] - b["col0"])) >= 2 * trial.CROP_TEXELS


def test_choose_crops_returns_what_there_is():
    assert trial.choose_crops([]) == []
    assert len(trial.choose_crops([(0.5, 0, 0, 0)])) == 1


def test_topdown_crops_to_the_valid_extent_and_never_upscales(tmp_path):
    path = tmp_path / "o.tif"
    write_ortho(path, seed=4)
    view = trial.topdown(path, tt.tone_lut(0.0, 1.0, np.uint16), threads=2)
    assert view.box == (50, 200, 1000, 3800) and view.level == 1
    before = np.asarray(view.before)
    assert not np.any(np.all(before == np.array(trial.SURROUND_RGB, np.uint8), axis=-1)), "no padding anywhere"
    assert view.before.size == view.after.size == (trial.READABLE_WIDTH_PX, round(150 * trial.READABLE_WIDTH_PX / 2800))
    assert trial.choose_level(((10, 100), (5, 50)), (0, 5, 0, 50)) == 0


# -- refusals and failures --------------------------------------------------------------------------------

def test_dry_run_lists_and_writes_nothing(tmp_path, capsys):
    source, table, _ = make_source(tmp_path)
    before = snapshot(tmp_path)
    out = tmp_path / "dry"
    assert trial.main([str(source), str(out), "--site-table", str(table), "--dry-run"]) == trial.EXIT_OK
    printed = capsys.readouterr().out
    assert "Meri Shoal, transect 1, 2024 annual survey (22 November 2024)" in printed
    assert "nothing written" in printed and "would write" in printed
    assert not out.exists() and snapshot(tmp_path) == before


@pytest.mark.parametrize("case", ["missing source", "inside source", "output is a file", "threads",
                                  "unknown survey", "no models"])
def test_refusals_write_nothing(tmp_path, case):
    source, table, _ = make_source(tmp_path)
    out = tmp_path / "out"
    extra = []
    if case == "missing source":
        source = tmp_path / "absent_3doutput"
    elif case == "inside source":
        out = source / "trial"
    elif case == "output is a file":
        out.write_text("x", encoding="utf-8")
    elif case == "threads":
        extra = ["--threads", str(tt.MAX_THREADS + 1)]
    elif case == "unknown survey":
        extra = ["--surveys", "MRS_T1_2024ann,MRS_T1_1999ann"]
    else:
        empty = tmp_path / "EMPTY_T1_3doutput"
        empty.mkdir()
        source = empty
    before = snapshot(tmp_path)
    assert trial.main([str(source), str(out), "--site-table", str(table)] + extra) == trial.EXIT_REFUSED
    assert snapshot(tmp_path) == before


def test_a_missing_page_stops_only_its_survey(tmp_path):
    source, table, _ = make_source(tmp_path)
    (source / "models" / "MRS_T1_2024ann" / "MRS_T1_2024ann1.tif").unlink()
    out = tmp_path / "out"
    assert trial.main([str(source), str(out), "--site-table", str(table)]) == trial.EXIT_INCOMPLETE
    failed = json.loads((out / "MRS_T1_2024ann" / "tone.json").read_text(encoding="utf-8"))
    assert "MRS_T1_2024ann1.tif" in failed["error"] and "missing" in failed["error"]
    assert (out / "MRS_T1_2025_pbl" / "MRS_T1_2025_pbl_topdown_before_after.jpg").is_file()
    assert (out / "MRS_T1_tone_overview.jpg").is_file()


def test_an_orthomosaic_with_no_valid_pixel_is_reported(tmp_path):
    source, table, _ = make_source(tmp_path, valid_ortho=False)
    out = tmp_path / "out"
    assert trial.main([str(source), str(out), "--site-table", str(table), "--surveys", "MRS_T1_2024ann"]) \
        == trial.EXIT_INCOMPLETE
    record = json.loads((out / "MRS_T1_2024ann" / "tone.json").read_text(encoding="utf-8"))
    assert "no valid pixel" in record["error"]
    assert (out / "MRS_T1_2024ann" / "model" / "MRS_T1_2024ann.tif").is_file()
    assert len(record["crop_pictures"]) == 3
    assert not (out / "MRS_T1_2024ann" / "MRS_T1_2024ann_topdown_before_after.jpg").exists()
    assert not (out / "MRS_T1_tone_overview.jpg").exists()


def test_a_rerun_replaces_every_output_cleanly(tmp_path):
    source, table, _ = make_source(tmp_path)
    out = tmp_path / "out"
    args = [str(source), str(out), "--site-table", str(table), "--surveys", "MRS_T1_2025_pbl", "--threads", "2"]
    assert trial.main(args) == trial.EXIT_OK
    first = sorted(str(p.relative_to(out)) for p in out.rglob("*"))
    assert trial.main(args) == trial.EXIT_OK
    assert sorted(str(p.relative_to(out)) for p in out.rglob("*")) == first
    assert not list(out.rglob(".*.part"))
