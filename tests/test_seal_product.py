"""
Module: tests/test_seal_product.py
Purpose: The seal step (src/seal_product.py): the shared seal plan it
    re-exports, the executor that cuts one season's products out of a
    Voyager 2 output folder into a sealed, flat product folder by renames on
    one disk, the transect manifest over sealed folders, and a run on the new
    places end to end against the fake Metashape (never publishing, then
    sealed, the model still opening). Hostile cases: unsafe names, a second
    seal, a changed or grown sealed folder, a seal stopped half way and run
    again, two seals at once, two disks, a huge folder under a time bound.
Inputs: output folders made under tmp_path; tests/fake_project.py worlds.
Outputs: none outside tmp_path.
"""
from __future__ import annotations

import builtins
import dataclasses
import fcntl
import hashlib
import importlib.util
import json
import os
import pickle
import subprocess
import sys
import time
import types
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fake_places  # noqa: E402
import fake_project  # noqa: E402

sys.path.insert(0, str(fake_project.SRC))
import seal_product  # noqa: E402

layout3d = seal_product.layout3d
SID, OTHER = fake_project.IDS
CODE = {"repository": "laurenkolinger/3D_phase2", "branch": "main", "commit": "0" * 40, "dirty": False,
        "module_version": "3.0.0", "desktop_commit": "1" * 40}
BLOCKS = {"seal": CODE, "voyager2": CODE}
MTL_HIGH = f"newmtl material_0\nKa 1 1 1\nmap_Kd {SID}.tif\n\nnewmtl material_1\nmap_Kd {SID}_1.tif\n"
MTL_LOW = f"newmtl m\nmap_Kd {SID}_sketchfab.jpg\n"
OBJ_HIGH = f"# Metashape\nmtllib {SID}.mtl\nv 0 0 0\nv 1 0 0\nv 0 1 0\nusemtl material_0\nf 1 2 3\n"
OBJ_LOW = f"mtllib {SID}_sketchfab.mtl\nv 0 0 0\r\nf 1 1 1\r\n"
LEFTOVERS = ("vigil_manifest.json", f"logs/step2_results/{SID}.json", f"colour/{SID}_ortho_original.tif",
             "colour/it's a \"quoted\" name.txt")
RENAMES_IN_OUTPUT = 13               # the planned renames make_output gives one season
KILLED = 77                          # the exit status of a seal ended on purpose in a child process
KILL_POINTS = [str(n) for n in range(RENAMES_IN_OUTPUT)] + ["relinks", "small_files", "manifest", "finish"]
# A child process that runs one seal and ends itself (os._exit, no cleanup) at a named point:
# a number N ends it after N renames out of the output folder, a step name just before that step.
KILL_SCRIPT = r"""
import os, pickle, sys
sys.path.insert(0, sys.argv[1])
import seal_product
with open(sys.argv[2], "rb") as fh:
    plan = pickle.load(fh)
output, root, point, killed = sys.argv[3], sys.argv[4], sys.argv[5], int(sys.argv[6])
real_rename, done = os.rename, [0]
def rename(src, dst, *args, **kwargs):
    if str(src).startswith(output + os.sep):
        if point.isdigit() and done[0] == int(point):
            os._exit(killed)
        done[0] += 1
    return real_rename(src, dst, *args, **kwargs)
os.rename = rename
end = lambda *args, **kwargs: os._exit(killed)
if point == "relinks":
    seal_product._write_relinks = end
if point == "small_files":
    seal_product._write_small_files = end
if point == "manifest":
    seal_product.layout3d.seal = end
if point == "finish":
    seal_product._finish = end
seal_product.execute_seal(plan, seal_product.Path(output), seal_product.Path(root))
os._exit(0)
"""
VIGIL_READER = (Path(seal_product.DEFAULT_VICARIUS_ROOT) / "modules" / "tagfab" / "github_repo" / "tagfab"
                / "metashape" / "vigil_manifest.py")
HUGE_FILE_COUNT = 20_000
HUGE_TIME_LIMIT_S = 60


def _write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data if isinstance(data, bytes) else data.encode("utf-8"))


def make_output(base: Path, sid: str = SID, with_ortho: bool = True) -> Path:
    """A Voyager 2 output folder of one transect with every product of `sid`, a second season and leftovers."""
    out = base / "MRS_T1_3doutput"
    files = {f"dems/{sid}/{sid}_dem.tif": b"dem", f"dems/{sid}/{sid}_dem.tfw": "0.002\n0\n0\n-0.002\n0\n0\n",
             f"previews/{sid}_preview.jpg": b"jpg", f"previews/{sid}_preview.jgw": "1\n0\n0\n-1\n0\n0\n",
             f"models/{sid}/{sid}.obj": OBJ_HIGH, f"models/{sid}/{sid}.mtl": MTL_HIGH,
             f"models/{sid}/{sid}.tif": b"page one", f"models/{sid}/{sid}_1.tif": b"page two",
             f"sketchfab/{sid}/{sid}_sketchfab.obj": OBJ_LOW, f"sketchfab/{sid}/{sid}_sketchfab.mtl": MTL_LOW,
             f"sketchfab/{sid}/{sid}_sketchfab.jpg": b"low texture",
             f"markers/{sid}_markers.csv": "label,x\n", f"reports/{sid}_step2.pdf": b"%PDF 2",
             f"reports/{sid}_step1.pdf": b"%PDF 1", f"reports/{sid}_manual_edit.pdf": b"%PDF me",
             f"ortho/{OTHER}/{OTHER}_ortho.tif": b"other season"}
    if with_ortho:
        files.update({f"ortho/{sid}/{sid}_ortho.tif": b"orthomosaic bytes",
                      f"ortho/{sid}/{sid}_ortho.tfw": "0.002\n0\n0\n-0.002\n0.5\n0.5\n"})
    files.update({rel: b"left" for rel in LEFTOVERS})
    for rel, data in files.items():
        _write(out / rel, data)
    return out


def listing_of(folder: Path):
    """(relative path, bytes) of every file under `folder`, as the driver lists it."""
    return sorted((p.relative_to(folder).as_posix(), p.stat().st_size) for p in folder.rglob("*") if p.is_file())


def texts_of(folder: Path, listing, sid: str = SID):
    """{relative path: text} of every material file of `sid`."""
    return {rel: (folder / rel).read_text(encoding="utf-8") for rel, _n in listing
            if rel.endswith(".mtl") and sid in rel.split("/")}


def plan_for(folder: Path, sid: str = SID):
    listing = listing_of(folder)
    return seal_product.plan_seal(listing, sid, texts_of(folder, listing, sid), BLOCKS)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assert_model_opens(folder: Path, word: str) -> None:
    """The sealed model names a material file in its folder, and each texture page that names is there."""
    obj = folder / layout3d.product_file_name(folder.name, word, ".obj")
    mtllib = [line.split(None, 1)[1].strip() for line in obj.read_text(encoding="utf-8").splitlines()
              if line.startswith("mtllib")]
    assert mtllib == [layout3d.product_file_name(folder.name, word, ".mtl")]
    mtl = folder / mtllib[0]
    pages = [line.split(None, 1)[1].strip() for line in mtl.read_text(encoding="utf-8").splitlines()
             if line.lower().startswith("map_kd")]
    assert pages and all((folder / page).is_file() for page in pages), pages


@pytest.fixture
def output(tmp_path):
    return make_output(tmp_path / "turn")


@pytest.fixture
def root(tmp_path):
    folder = tmp_path / "processing" / "product"
    folder.parent.mkdir(parents=True)
    return folder


# -- the plan, re-exported from the shared seal plan (S4's six) ---------------------------------------


def test_plan_is_the_shared_seal_plan():
    import seal_plan
    assert seal_product.plan_seal is seal_plan.plan_seal and seal_product.SealPlan is seal_plan.SealPlan


def test_plan_is_pure(output, monkeypatch):
    listing, texts = listing_of(output), texts_of(output, listing_of(output))

    def refuse(*_a, **_k):
        raise AssertionError("plan_seal opened a file")
    monkeypatch.setattr(builtins, "open", refuse)
    monkeypatch.setattr(os, "open", refuse)
    plan = seal_product.plan_seal(listing, SID, texts, BLOCKS)
    assert plan.short_id == SID


def test_plan_same_for_local_and_server(output):
    listing = listing_of(output)
    server = [("./" + rel, n) for rel, n in reversed(listing)]
    texts = texts_of(output, listing)
    assert seal_product.plan_seal(server, SID, texts, BLOCKS) == seal_product.plan_seal(listing, SID, texts, BLOCKS)


def test_every_product_word_named(output):
    plan = plan_for(output)
    names = {n for _r, n in plan.renames} | {r[1] for r in plan.relinks} | {n for n, _t in plan.rewrites}
    words = {w for w in layout3d.PRODUCT_WORDS if any(n.startswith(f"{SID}_{w}") for n in names)}
    assert words == set(layout3d.PRODUCT_WORDS) - {"stats", "record"}
    assert json.loads(plan.product_json)["missing_words"] == ["record", "stats"]


def test_mtl_points_at_renamed_pages(output):
    plan = plan_for(output)
    text = dict(plan.rewrites)[f"{SID}_model_high.mtl"]
    assert f"map_Kd {SID}_model_high_page1.tif" in text and f"map_Kd {SID}_model_high_page2.tif" in text
    renamed = dict(plan.renames)
    assert renamed[f"models/{SID}/{SID}.tif"] == f"{SID}_model_high_page1.tif"
    assert renamed[f"models/{SID}/{SID}_1.tif"] == f"{SID}_model_high_page2.tif"


def test_missing_orthomosaic_refused(tmp_path):
    out = make_output(tmp_path, with_ortho=False)
    with pytest.raises(seal_product.SealPlanError, match="orthomosaic"):
        plan_for(out)


def test_intermediates_listed_as_leftovers(output):
    plan = plan_for(output)
    assert set(LEFTOVERS) <= set(plan.leftovers)
    assert f"ortho/{OTHER}/{OTHER}_ortho.tif" not in plan.leftovers


# -- the executor ----------------------------------------------------------------------------------------


def test_execute_seal_renames_no_bytes_copied(output, root):
    plan = plan_for(output)
    inodes = {name: os.lstat(output / rel).st_ino for rel, name in plan.renames}
    folder = seal_product.execute_seal(plan, output, root)
    assert folder == root / SID and layout3d.check_seal(str(folder)).passed
    for rel, name in plan.renames:
        assert os.lstat(folder / name).st_ino == inodes[name] and not os.path.lexists(output / rel)
    assert sorted(p.name for p in folder.iterdir()) == sorted(
        set(inodes) | {r[1] for r in plan.relinks} | {n for n, _t in plan.rewrites}
        | {"README.txt", "product.json", "MANIFEST.sha256"})
    assert (output / f"models/{SID}/{SID}.obj").read_text() == OBJ_HIGH      # the model source stays
    sealed = (folder / f"{SID}_model_high.obj").read_text()
    assert sealed == OBJ_HIGH.replace(f"mtllib {SID}.mtl", f"mtllib {SID}_model_high.mtl")
    assert (folder / f"{SID}_model_low.obj").read_bytes() == OBJ_LOW.replace(
        f"{SID}_sketchfab.mtl", f"{SID}_model_low.mtl").encode()           # line endings kept
    for left in LEFTOVERS:
        assert (output / left).read_bytes() == b"left"
    assert (output / f"ortho/{OTHER}/{OTHER}_ortho.tif").exists()
    assert_model_opens(folder, "model_high")
    assert_model_opens(folder, "model_low")
    assert json.loads((folder / "product.json").read_text())["code"]["seal"] == CODE


def test_reseal_refused(output, root):
    plan = plan_for(output)
    folder = seal_product.execute_seal(plan, output, root)
    before = (folder / "MANIFEST.sha256").read_bytes()
    with pytest.raises(seal_product.SealError, match="already there and sealed"):
        seal_product.execute_seal(plan, output, root)
    assert (folder / "MANIFEST.sha256").read_bytes() == before and layout3d.check_seal(str(folder)).passed


def test_existing_unsealed_product_folder_refused(output, root):
    (root / SID).mkdir(parents=True)
    with pytest.raises(seal_product.SealError, match="never written into again"):
        seal_product.execute_seal(plan_for(output), output, root)
    assert list((root / SID).iterdir()) == []


def test_seal_refuses_missing_orthomosaic(output, root):
    """A plan whose orthomosaic is gone from the folder (and not renamed earlier) stops; nothing is sealed."""
    plan = plan_for(output)
    (output / f"ortho/{SID}/{SID}_ortho.tif").unlink()
    with pytest.raises(seal_product.SealError, match="is gone"):
        seal_product.execute_seal(plan, output, root)
    assert not (root / SID).exists()


def snapshot(folder: Path):
    """{relative path: (bytes, inode)} of every file under `folder`."""
    return {p.relative_to(folder).as_posix(): (p.read_bytes(), os.lstat(p).st_ino)
            for p in folder.rglob("*") if p.is_file()}


def test_size_differing_before_any_rename_leaves_output_untouched(output, root):
    plan = plan_for(output)
    _write(output / f"ortho/{SID}/{SID}_ortho.tif", b"a copy of another size")
    before = snapshot(output)
    with pytest.raises(seal_product.SealError, match=r"_ortho.tif is 22 bytes where the seal plan of .* gives 17"):
        seal_product.execute_seal(plan, output, root)
    assert snapshot(output) == before
    assert not root.exists() or list(root.iterdir()) == []


def test_relinked_model_of_another_size_refused_before_any_rename(output, root):
    plan = plan_for(output)
    _write(output / f"models/{SID}/{SID}.obj", OBJ_HIGH + "v 2 2 2\n")
    before = snapshot(output)
    with pytest.raises(seal_product.SealError, match=r"\.obj is \d+ bytes where the seal plan"):
        seal_product.execute_seal(plan, output, root)
    assert snapshot(output) == before


def test_products_stuck_by_the_old_order_are_put_back(output, root):
    """A seal of the old order moved every product, then refused a size; the retry puts them back."""
    plan = plan_for(output)
    _write(output / f"previews/{SID}_preview.jpg", b"a jpeg of another size")
    changed = snapshot(output)
    partial = root / layout3d.partial_name(SID, "20261225-101500")
    partial.mkdir(parents=True)
    for rel, name in plan.renames:
        os.rename(output / rel, partial / name)
    (partial / "README.txt").write_text(plan.readme_text)
    (partial / f".seal-tmp-{SID}_model_high.obj").write_text("half")
    with pytest.raises(seal_product.SealError, match="bytes where the seal plan"):
        seal_product.execute_seal(plan, output, root)
    assert snapshot(output) == changed and not partial.exists()
    folder = seal_product.execute_seal(plan_for(output), output, root)
    assert layout3d.check_seal(str(folder)).passed


@pytest.mark.parametrize("point", KILL_POINTS)
def test_seal_ended_at_any_point_then_run_again_seals_the_same(tmp_path, point):
    reference_output = make_output(tmp_path / "reference")
    reference = seal_product.execute_seal(plan_for(reference_output), reference_output, tmp_path / "reference_product")
    out, root = make_output(tmp_path / "turn"), tmp_path / "product"
    plan = plan_for(out)
    assert len(plan.renames) == RENAMES_IN_OUTPUT
    plan_file = tmp_path / "plan.pickle"
    plan_file.write_bytes(pickle.dumps(plan))
    child = subprocess.run([sys.executable, "-c", KILL_SCRIPT, str(fake_project.SRC), str(plan_file), str(out),
                            str(root), point, str(KILLED)], capture_output=True, text=True, timeout=120)
    assert child.returncode == KILLED, child.stderr
    assert not (root / SID).exists()
    folder = seal_product.execute_seal(plan, out, root)
    assert (folder / "MANIFEST.sha256").read_bytes() == (reference / "MANIFEST.sha256").read_bytes()
    assert sorted(p.name for p in folder.iterdir()) == sorted(p.name for p in reference.iterdir())
    assert listing_of(out) == listing_of(reference_output) and list(root.iterdir()) == [folder]


def run_manifest_of(output: Path, *labels, **change) -> Path:
    """A run's own vigil_manifest.json in `output` for `labels`, its orthomosaic facts read from the files."""
    entries = []
    for label in labels:
        ortho = output / f"ortho/{label}/{label}_ortho.tif"
        entries.append({"label": label, "date": "2024-06-01", "ortho": f"ortho/{label}/{label}_ortho.tif",
                        "ortho_world": f"ortho/{label}/{label}_ortho.tfw", "dem": f"dems/{label}/{label}_dem.tif",
                        "ortho_bytes": ortho.stat().st_size, "ortho_sha256": sha(ortho), "ortho_bigtiff": True,
                        "scaled": True, "meters_per_pixel": 0.002, "run_kind": "driver", **change})
    target = output / "vigil_manifest.json"
    target.write_text(json.dumps({"schema_version": "2.0.0", "name": "MRS_T1", "site": "MRS", "transect": "T1",
                                  "pixel_origin": "top-left corner of the top-left pixel", "markers_pixels": True,
                                  "run_id": "run_x", "run_kind": "driver", "psx": "psx/x.psx",
                                  "timepoints": entries}))
    return target


def test_manifest_mismatch_and_added_file_seen(output, root):
    run = run_manifest_of(output, SID)
    folder = seal_product.execute_seal(plan_for(output), output, root)
    (folder / f"{SID}_markers.csv").write_text("changed")
    (folder / "added.txt").write_text("late")
    check = layout3d.check_seal(str(folder))
    assert check.changed == (f"{SID}_markers.csv",) and check.added == ("added.txt",)
    with pytest.raises(seal_product.SealError, match="does not match its manifest"):
        seal_product.transect_vigil_manifest([folder], root, run_manifests=[run])


def test_seal_stopped_half_way_then_run_again(output, root, monkeypatch):
    plan = plan_for(output)
    real_rename, calls = os.rename, []

    def stop_on_third(src, dst):
        calls.append(src)
        if len(calls) == 3:
            raise OSError(5, "Input/output error")
        real_rename(src, dst)
    monkeypatch.setattr(seal_product.os, "rename", stop_on_third)
    with pytest.raises(seal_product.SealError, match="could not be renamed"):
        seal_product.execute_seal(plan, output, root)
    monkeypatch.setattr(seal_product.os, "rename", real_rename)
    partials = [p for p in root.iterdir() if ".partial-" in p.name]
    assert len(partials) == 1 and not (root / SID).exists()
    folder = seal_product.execute_seal(plan, output, root)
    assert layout3d.check_seal(str(folder)).passed and not list(root.glob("*.partial-*"))
    assert sorted(n for _r, n in plan.renames) == sorted(n for _r, n in plan.renames if (folder / n).is_file())


def test_seal_stopped_after_its_manifest_then_run_again(output, root, monkeypatch):
    plan = plan_for(output)
    real_finish = seal_product._finish
    monkeypatch.setattr(seal_product, "_finish", lambda partial, final: (_ for _ in ()).throw(OSError("power")))
    with pytest.raises(OSError):
        seal_product.execute_seal(plan, output, root)
    monkeypatch.setattr(seal_product, "_finish", real_finish)
    partial = next(root.glob("*.partial-*"))
    assert (partial / "MANIFEST.sha256").exists()
    folder = seal_product.execute_seal(plan, output, root)
    assert layout3d.check_seal(str(folder)).passed


def test_stopped_temporary_files_cleared_on_rerun(output, root):
    plan = plan_for(output)
    partial = root / layout3d.partial_name(SID, "20261225-101500")
    partial.mkdir(parents=True)
    (partial / f".seal-tmp-{SID}_model_high.obj").write_text("half")
    (partial / ".MANIFEST.sha256.tmp4242").write_text("half")
    folder = seal_product.execute_seal(plan, output, root)
    assert layout3d.check_seal(str(folder)).passed and not any(p.name.startswith(".") for p in folder.iterdir())


def test_two_seals_at_once_refused(output, root):
    root.mkdir()
    fd = os.open(str(root), os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        with pytest.raises(seal_product.SealError, match="Another seal is writing"):
            seal_product.execute_seal(plan_for(output), output, root)
    finally:
        os.close(fd)
    assert list(root.iterdir()) == []


def test_two_disks_refused(output, root, monkeypatch):
    root.mkdir()
    real_stat = os.stat

    class Other:
        """The root's stat with another device number."""
        def __init__(self, st):
            self._st, self.st_dev = st, st.st_dev + 1

        def __getattr__(self, name):
            return getattr(self._st, name)

    monkeypatch.setattr(seal_product.os, "stat", lambda p, *a, **k: Other(real_stat(p)) if str(p) == str(root)
                        else real_stat(p, *a, **k))
    with pytest.raises(seal_product.SealError, match="on two disks"):
        seal_product.execute_seal(plan_for(output), output, root)


def test_product_folder_given_itself_is_the_same_folder(output, root):
    """The driver names the product folder itself (layout3d.local_product_folder); the move tool names its parent."""
    folder = seal_product.execute_seal(plan_for(output), output, root / SID)
    assert folder == root / SID and layout3d.check_seal(str(folder)).passed
    assert sorted(p.name for p in root.iterdir()) == [SID]


def test_root_inside_output_refused(output):
    with pytest.raises(seal_product.SealError, match="inside the output folder"):
        seal_product.execute_seal(plan_for(output), output, output / "product")


def test_root_without_parent_refused(output, tmp_path):
    with pytest.raises(seal_product.SealError, match="neither does its parent"):
        seal_product.execute_seal(plan_for(output), output, tmp_path / "no" / "such" / "product")


def test_link_as_output_folder_refused(output, root, tmp_path):
    link = tmp_path / "linked_output"
    link.symlink_to(output)
    with pytest.raises(seal_product.SealError, match="is a link"):
        seal_product.execute_seal(plan_for(output), link, root)


def test_link_as_renamed_source_refused(output, root, tmp_path):
    plan = plan_for(output)
    marker = output / f"markers/{SID}_markers.csv"
    marker.unlink()
    marker.symlink_to(tmp_path / "elsewhere.csv")
    with pytest.raises(seal_product.SealError, match="is a link or not a file"):
        seal_product.execute_seal(plan, output, root)


@pytest.mark.parametrize("change", [
    {"renames": (("../escape.tif", f"{SID}_orthomosaic.tif"),)},
    {"renames": ((f"ortho/{SID}/{SID}_ortho.tif", f"sub/{SID}_orthomosaic.tif"),)},
    {"renames": ((f"ortho/{SID}/{SID}_ortho.tif", f"{SID}_ortho\nmosaic.tif"),)},
    {"renames": ((f"ortho/{SID}/{SID}_ortho.tif", "OTHER_orthomosaic.tif"),)},
    {"short_id": "not an id"},
    {"product_json": "{not json"},
])
def test_hostile_plan_refused(output, root, change):
    plan = dataclasses.replace(plan_for(output), **change)
    with pytest.raises(seal_product.SealError):
        seal_product.execute_seal(plan, output, root)
    assert not (root / SID).exists()


def test_hostile_listing_name_refused_by_the_plan(output):
    _write(output / "colour" / "bad\nname.txt", b"x")
    with pytest.raises(seal_product.SealPlanError, match="control character"):
        plan_for(output)


def test_plan_from_another_import_taken(output, root):
    """The move tool imports the seal plan and this file each on its own: a plan of the other import is taken."""
    spec = importlib.util.spec_from_file_location("seal_plan_other_import", str(fake_project.LIB / "seal_plan.py"))
    other = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = other
    try:
        spec.loader.exec_module(other)
        listing = listing_of(output)
        plan = other.plan_seal(listing, SID, texts_of(output, listing), BLOCKS)
        assert type(plan) is not seal_product.SealPlan
        assert layout3d.check_seal(str(seal_product.execute_seal(plan, output, root))).passed
    finally:
        sys.modules.pop(spec.name, None)


def test_move_tool_loader_finds_execute_seal():
    """The move tool loads this file by path under its own name; execute_seal is there."""
    spec = importlib.util.spec_from_file_location("seal_product_for_move3d", str(fake_project.SRC / "seal_product.py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    try:
        spec.loader.exec_module(module)
        assert callable(module.execute_seal) and callable(module.plan_seal)
    finally:
        sys.modules.pop(spec.name, None)


def test_huge_file_count_within_time(output, root):
    for n in range(HUGE_FILE_COUNT):
        _write(output / "logs" / "many" / f"{n:05d}.json", b"{}")
    started = time.monotonic()
    folder = seal_product.execute_seal(plan_for(output), output, root)
    assert time.monotonic() - started < HUGE_TIME_LIMIT_S and layout3d.check_seal(str(folder)).passed


# -- the sealed folder is what module.yaml and its descriptor (3D_phase2_product_folder) say ----------------------

PRODUCT_FOLDER_DATASET = "3D_phase2_product_folder"
PRODUCT_JSON_KEYS = {"format", "short_id", "site", "transect", "season", "layout_version", "products",
                     "missing_words", "code"}
PRODUCT_KEYS = {"name", "word", "bytes", "from", "how"}
PRODUCT_HOWS = {"renamed", "rewritten", "relinked"}
CODE_STEPS = {"voyager1", "manual_edit", "voyager2", "seal"}
MANIFEST_LINE = r"[0-9a-f]{64}  (?P<name>[^\n]+)"
README_FILE_LINE = r"  (?P<name>\S+)  \((?P<word>[a-z0-9_-]+), (?P<bytes>[0-9]+) bytes\)"


def test_module_yaml_binds_the_sealed_folder_where_execute_seal_writes_it(output, root):
    import re
    import yaml
    entries = [o for o in yaml.safe_load((fake_project.CLONE / "module.yaml").read_text())["outputs"]
               if o["dataset"] == PRODUCT_FOLDER_DATASET]
    assert len(entries) == 1 and entries[0]["eml"] is True
    template = entries[0]["path_template"]
    folder = seal_product.execute_seal(plan_for(output), output, root)
    assert Path(template.replace("${product_root}", str(root)).replace("{readable_id}", SID)) == folder
    assert re.fullmatch(r"\$\{product_root\}/\{readable_id\}/", template)


def test_sealed_folder_holds_what_its_descriptor_says(output, root):
    import re
    folder = seal_product.execute_seal(plan_for(output), output, root)
    names = sorted(p.name for p in folder.iterdir())
    assert all(p.is_file() and not p.is_symlink() for p in folder.iterdir())
    products = [n for n in names if n not in ("README.txt", "product.json", "MANIFEST.sha256")]
    assert all(n.startswith(SID + "_") for n in products)
    for name in products:
        stem, ext = name[len(SID) + 1:].rsplit(".", 1)
        if re.fullmatch(r"model_high_page[1-9][0-9]*", stem):
            assert ext in ("tif", "png", "jpg"), name
        else:
            assert "." + ext in layout3d.PRODUCT_WORDS[stem], name
    record = json.loads((folder / "product.json").read_text())
    assert set(record) == PRODUCT_JSON_KEYS and record["format"] == 1 and record["layout_version"] == 2
    assert (record["short_id"], record["site"], record["transect"], record["season"]) == (SID, "MRS", "T1", "2023ann")
    assert sorted(p["name"] for p in record["products"]) == products
    for product in record["products"]:
        assert set(product) == PRODUCT_KEYS and product["how"] in PRODUCT_HOWS
        assert product["bytes"] == (folder / product["name"]).stat().st_size and product["word"] in layout3d.PRODUCT_WORDS
    assert record["missing_words"] == sorted(w for w in layout3d.PRODUCT_WORDS if w not in {p["word"] for p in record["products"]})
    assert set(record["code"]) == CODE_STEPS and record["code"]["seal"] == CODE and record["code"]["voyager1"] is None
    readme = (folder / "README.txt").read_text().splitlines()
    assert readme[0] == f"{SID}: the sealed products of one season of one transect."
    listed = [re.fullmatch(README_FILE_LINE, line) for line in readme[readme.index("Files:") + 1:] if line.strip()]
    assert all(listed) and [m["name"] for m in listed] == products
    by_name = {p["name"]: p for p in record["products"]}
    assert all((m["word"], int(m["bytes"])) == (by_name[m["name"]]["word"], by_name[m["name"]]["bytes"]) for m in listed)
    lines = (folder / "MANIFEST.sha256").read_text().splitlines()
    found = [re.fullmatch(MANIFEST_LINE, line)["name"] for line in lines]
    assert found == sorted(n for n in names if n != "MANIFEST.sha256")
    assert all(line.split("  ", 1)[0] == sha(folder / line.split("  ", 1)[1]) for line in lines)


# -- the transect manifest -------------------------------------------------------------------------------------


def test_transect_manifest_matches_product_checksums(tmp_path, root):
    out = make_output(tmp_path / "turn")
    _write(out / f"ortho/{OTHER}/{OTHER}_ortho.tfw", "0.001\n0\n0\n-0.001\n0\n0\n")
    run = run_manifest_of(out, SID, OTHER)
    first = seal_product.execute_seal(plan_for(out), out, root)
    second = seal_product.execute_seal(plan_for(out, OTHER), out, root)
    target = seal_product.transect_vigil_manifest([second, first], root, run_manifests=[run])
    data = json.loads(target.read_text())
    assert [t["label"] for t in data["timepoints"]] == [SID, OTHER] and data["name"] == "MRS_T1"
    assert data["schema_version"] == "2.1.0" and data["markers_pixels"] is True and "psx" not in data
    for entry, folder in zip(data["timepoints"], (first, second)):
        lines = dict(reversed(line.split("  ", 1)) for line in (folder / "MANIFEST.sha256").read_text().splitlines())
        ortho = root / entry["ortho"]
        assert entry["ortho_sha256"] == lines[ortho.name] == sha(ortho)
        assert entry["manifest_sha256"] == sha(folder / "MANIFEST.sha256")
        assert all((root / entry[k]).is_file() for k in ("ortho", "ortho_world") if entry[k])
        assert entry["date"] == "2024-06-01" and entry["ortho_bigtiff"] is True and entry["scaled"] is True
    assert data["timepoints"][0]["dem"] == f"{SID}/{SID}_elevation.tif"
    assert data["timepoints"][1]["dem"] is None


@pytest.mark.parametrize("bad", ["other_checksum", "not_listed", "test_run", "schema_1"])
def test_transect_manifest_refuses_a_run_entry_it_cannot_trust(tmp_path, root, bad):
    out = make_output(tmp_path / "turn")
    change = {"other_checksum": {"ortho_sha256": "0" * 64}, "test_run": {"run_kind": "test"}}.get(bad, {})
    run = run_manifest_of(out, *([] if bad == "not_listed" else [SID]), **change)
    if bad == "schema_1":
        run.write_text(run.read_text().replace('"2.0.0"', '"1.4.0"'))
    folder = seal_product.execute_seal(plan_for(out), out, root)
    with pytest.raises(seal_product.SealError):
        seal_product.transect_vigil_manifest([folder], root, run_manifests=[run])
    assert not (root / "vigil_manifest.json").exists()


@pytest.mark.parametrize("bad", ["two_transects", "twice", "unsealed", "none"])
def test_transect_manifest_refusals(tmp_path, root, bad):
    out = make_output(tmp_path / "turn")
    run = run_manifest_of(out, SID)
    first = seal_product.execute_seal(plan_for(out), out, root)
    folders = {"two_transects": [first, root / "MRS_T2_2023ann"], "twice": [first, first],
               "unsealed": [root / OTHER], "none": []}[bad]
    for folder in folders:
        folder.mkdir(exist_ok=True)
    with pytest.raises(seal_product.SealError):
        seal_product.transect_vigil_manifest(folders, root, run_manifests=[run])


# -- a run on the new places, end to end on the fake Metashape --------------------------------------------------


@pytest.fixture
def new_places_world(tmp_path, monkeypatch):
    """A driver-run world whose copy sits on the new places: <processing>/voyager2/<batch>/MRS_T1/MRS_T1_3D."""
    fake_places.write_places(tmp_path / "stage", monkeypatch)
    monkeypatch.setattr(fake_project, "TURN_FOLDER", fake_places.PROCESSING_REL + (
        "voyager2", fake_places.BATCH_FOLDER, "MRS_T1"))
    world = fake_project.make_world(tmp_path, monkeypatch, real=True)
    monkeypatch.setenv("FAKE_MS_CALLS", str(tmp_path / "calls.log"))
    monkeypatch.setenv("FAKE_MS_MTLLIB", "1")
    return world


def test_layout2_run_never_publishes(new_places_world, tmp_path):
    world = new_places_world
    shelf = f"{fake_places.SERVER_HOST}:{fake_places.WORKING_SHARE_ROOT}/MRS_T1/MRS_T1_3D"
    argv = [a if a != fake_project.SHELF_SOURCE else shelf for a in world.real_argv("--sketchfab", "on")]
    import run_phase2
    assert run_phase2.main(argv) == 0
    calls = (tmp_path / "calls.log").read_text()
    assert "publishData" not in calls
    plan = json.loads((world.run_dir / run_phase2.PLAN_NAME).read_text())
    assert plan["layout_version"] == 2 and plan["low_model_only"] is True
    assert plan["params"]["sketchfab"]["enabled"] is False
    assert json.loads((world.run_dir / "project.json").read_text())["sketchfab"] == "off"
    for rid in fake_project.IDS:
        assert world.registry().get(rid)["step2_status"] == "complete", rid
    # The run's own output seals, season by season, and each model still opens.
    output, product_root = world.output, tmp_path / "stage" / "tear" / "3d" / "processing" / "product"
    for rid in fake_project.IDS:
        listing = listing_of(output)
        plan_r = seal_product.plan_seal(listing, rid, texts_of(output, listing, rid), BLOCKS)
        folder = seal_product.execute_seal(plan_r, output, product_root)
        assert layout3d.check_seal(str(folder)).passed
        assert_model_opens(folder, "model_high")
    # VIGIL's own reader takes the transect manifest over the sealed folders.
    folders = [product_root / rid for rid in fake_project.IDS]
    target = seal_product.transect_vigil_manifest(folders, product_root,
                                                  run_manifests=[output / "vigil_manifest.json"])
    reader = vigil_reader()
    manifest = reader.load_vigil_manifest(str(target))
    problems = reader.verify_manifest_files(str(target), manifest)
    assert not [p for p in problems if "could not check" in p or "no ortho_extent" in p], problems
    assert all(t["ortho_extent"] for t in manifest["timepoints"])


def vigil_reader():
    """VIGIL's own manifest reader (tagfab), loaded with stand-ins for the two imports its checks never need
    for a manifest: rasterio (only _check_raster_size opens the raster: the stand-in reads the size from the
    TIFF header with Voyager 2's own tiff_check) and tagfab.domain.tracking (only survey_name uses it)."""
    if not VIGIL_READER.is_file():
        pytest.skip(f"VIGIL's reader {VIGIL_READER} is not on this machine")
    import tiff_check

    class Raster:
        def __init__(self, path):
            summary = tiff_check.bigtiff_summary(path)
            self.width, self.height = summary["width"], summary["height"]

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    errors = types.ModuleType("rasterio.errors")
    errors.RasterioError = type("RasterioError", (Exception,), {})
    rasterio = types.ModuleType("rasterio")
    rasterio.open, rasterio.errors = Raster, errors
    tracking = types.ModuleType("tagfab.domain.tracking")
    tracking.season_from_token = lambda token: token
    stand_ins = {"rasterio": rasterio, "rasterio.errors": errors, "tagfab": types.ModuleType("tagfab"),
                 "tagfab.domain": types.ModuleType("tagfab.domain"), "tagfab.domain.tracking": tracking}
    saved = {name: sys.modules.get(name) for name in stand_ins}
    sys.modules.update(stand_ins)
    try:
        spec = importlib.util.spec_from_file_location("vigil_manifest_for_voyager2_test", str(VIGIL_READER))
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name, old in saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old
    return module


def test_layout2_low_model_built_without_publishing(monkeypatch):
    """On the new places the Sketchfab step builds and checks the low model with publishing off."""
    import step2_export
    seen = {}
    monkeypatch.setattr(step2_export.sketchfab_copy, "run_sketchfab_copy",
                        lambda ms, doc, plan: seen.update(plan) or {"enabled": True, "published": False})
    settings = {"enabled": False, "tags": [], "max_faces": 1, "texture_size_px": 1, "description_template": None}
    exporter = step2_export.Exporter(object(), {"output_folder": "/x", "ids": ["MRS_T1_2025ann"], "run_kind": "driver",
                                                "low_model_only": True,
                                                "params": {"min_free_disk_gb": 0, "sketchfab": settings}})
    exporter.step_sketchfab("MRS_T1_2025ann", {"path": "/x/m.obj"}, {})
    assert seen["publish"] is False and seen["settings"]["enabled"] is True


def test_layout2_excluded_season_still_gets_no_low_model(monkeypatch):
    """The two seasons kept off Sketchfab by ruling get no low model on the new places either."""
    import step2_export
    monkeypatch.setattr(step2_export.sketchfab_copy, "run_sketchfab_copy",
                        lambda *a: (_ for _ in ()).throw(AssertionError("built an excluded season")))
    settings = {"enabled": False, "tags": [], "max_faces": 1, "texture_size_px": 1, "description_template": None}
    exporter = step2_export.Exporter(object(), {"output_folder": "/x", "ids": [SID], "run_kind": "driver",
                                                "low_model_only": True,
                                                "params": {"min_free_disk_gb": 0, "sketchfab": settings}})
    record = exporter.step_sketchfab(SID, {"path": "/x/m.obj"}, {})
    assert record["published"] is False and "skipped" in record["note"]


def test_layout1_run_unchanged(tmp_path, monkeypatch):
    """A run on the old places names nothing of the new: no layout keys in its plan, sketchfab as sent."""
    world = fake_project.make_world(tmp_path, monkeypatch, real=True)
    monkeypatch.setenv(fake_places.PLACES_ENV, str(tmp_path / "no_such_places.json"))
    import run_phase2
    assert fake_project.run_real(world, "--sketchfab", "off") == 0
    plan = json.loads((world.run_dir / run_phase2.PLAN_NAME).read_text())
    assert not {"layout_version", "low_model_only", "seasons_lib_dir"} & set(plan)
