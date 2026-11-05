"""
Module: tests/fake_project.py
Purpose: Build a throwaway Voyager 2 world under a temporary folder: a
    VICARIUS root whose registry library and Voyager 1 scale_utils are links
    to the real ones, a scratch registry holding one transect's rows, a
    Voyager 2 stage with a test copy (fake psx, frames, reports, status.csv,
    analysis_params.yaml) or, for a real run, a driver turn copy
    batch_v2_<stamp>/turn001/, a minted run folder, a parameter file sized for
    tiny rasters, and an empty fake process table (so no Metashape running on
    this machine changes a result). Every path the run touches is inside the
    temporary folder.
Inputs: a temporary folder (pytest's tmp_path).
Outputs: a World with the paths, the environment to run under and helpers.
"""
from __future__ import annotations

import importlib
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

TESTS = Path(__file__).resolve().parent
CLONE = TESTS.parent
SRC = CLONE / "src"
FAKE_BIN = TESTS / "fake_metashape" / "metashape"
REAL_ROOT = Path(os.environ.get("VICARIUS_ROOT") or "/mnt/rip/vicarius_drive/vicarius")
LIB = REAL_ROOT / "_METADATA" / "3d"
PHASE1_SRC = REAL_ROOT / "modules" / "3D_phase_1" / "github_repo" / "src"
SITE, TRANSECT = "MRS", "T1"
IDS = ("MRS_T1_2023ann", "MRS_T1_2024_pbl")
PSX_NAME = "MRS_T1_2023_2025.psx"
STAMP_FOLDER = "test_20260927-010000"
TURN_FOLDER = ("batch_v2_20260927-010000", "turn001")
SHELF_SOURCE = "146.226.147.140:/volume6/Archive8_12TB/driver_deposits/TCRMP_TEST/MRS_T1_3D"
STEP1_FINISHED = "2026-09-08 15:03:05"

# Two surveys with different extents and pixel sizes; neither footprint sits on a
# multiple of its pixel size, so a grid that were snapped or shared would show.
CHUNKS = [
    {"label": "MRS_T1_2023ann", "faces": 1000, "textures": 2, "gsd": 0.002, "scale": 1.0,
     "footprint": [0.0013, 0.0021, 1.0007, 0.5009], "area": 0.5,
     "markers": [{"label": "point 1", "position": [0.1, 0.1, 0.0]}, {"label": "point 2", "position": [0.4, 0.1, 0.0]},
                 {"label": "megtooth", "position": [0.5, 0.25, 0.0]}, {"label": "sponge", "position": [0.9, 0.4, 0.0]},
                 {"label": "lost", "position": None}],
     "scalebars": [{"p0": "point 1", "p1": "point 2", "distance": 0.3}]},
    {"label": "MRS_T1_2024_pbl", "faces": 2000, "textures": 1, "gsd": 0.001, "scale": 1.0,
     "footprint": [-0.2037, 0.1011, 1.1953, 0.6029], "area": 0.7,
     "markers": [{"label": "target 1000", "position": [0.0, 0.2, 0.0]},
                 {"label": "target 1010", "position": [0.75, 0.2, 0.0]},
                 {"label": "target 1020", "position": [0.0, 0.5, 0.0]},
                 {"label": "target 1030", "position": [0.7505, 0.5, 0.0]},
                 {"label": "megtooth", "position": [0.503, 0.254, 0.0]},
                 {"label": "sponge", "position": [0.9, 0.4, 0.0]}],
     "scalebars": [{"p0": "target 1000", "p1": "target 1010", "distance": 0.75},
                   {"p0": "target 1020", "p1": "target 1030", "distance": 0.75}]},
]

PARAMS_YAML = """# params_version: 9.9.9-test
voyager2:
  min_free_disk_gb: 0
  output_estimate_gb_per_timepoint: 0.001
  working_estimate_gb_per_timepoint: 0.001
  compute:
    gpu_mask: 0
    min_available_gb: 0
  colour_correction:
    enabled: false
"""


@dataclass
class World:
    """Paths and environment of one fake Voyager 2 world."""

    tmp: Path
    root: Path
    registry_root: Path
    stage: Path
    source: Path
    run_dir: Path
    params_file: Path
    proc: Path
    env: dict = field(default_factory=dict)

    @property
    def output(self) -> Path:
        """The output folder beside the test copy."""
        return self.source.parent / f"{SITE}_{TRANSECT}_3doutput"

    @property
    def psx(self) -> Path:
        """The test copy's psx."""
        return self.source / PSX_NAME

    def argv(self, *extra) -> list:
        """A complete test-run command line for run_phase2.main, plus `extra`."""
        return ["--test-run", "--source-folder", str(self.source), "--run-dir", str(self.run_dir),
                "--ids", ",".join(IDS), "--limit-scale-mm", "4.94", "--limit-scale-pct", "0.66",
                "--limit-spread-mm", "8.65", "--settings-saved-at", "2026-09-26T21:54:25-04:00",
                "--settings-saved-by", "LO", "--params-file", str(self.params_file), "--cpu-only",
                "--run-id", "TCRMP_V2TEST_27sep26_LO_MRS1_23ann-24pbl", "--yes", *extra]

    def real_argv(self, *extra) -> list:
        """A complete driver-run command line: no --test-run or --source-folder, plus --shelf-source."""
        argv = [a for a in self.argv() if a != "--test-run"]
        index = argv.index("--source-folder")
        del argv[index:index + 2]
        return argv + ["--shelf-source", SHELF_SOURCE, *extra]

    def add_process(self, pid: int, argv: list, open_paths=(), readable: bool = True) -> None:
        """Put a process into the fake process table: comm, cmdline and fd links (fd unreadable when not readable)."""
        folder = self.proc / str(pid)
        folder.mkdir(parents=True)
        (folder / "comm").write_text(os.path.basename(argv[0])[:15] + "\n")
        (folder / "cmdline").write_bytes(b"\0".join(a.encode() for a in argv) + b"\0")
        if readable:
            (folder / "fd").mkdir()
            for n, path in enumerate(open_paths):
                (folder / "fd" / str(n)).symlink_to(path)

    def apply_env(self, monkeypatch) -> None:
        """Set this world's environment for one test (undone by pytest afterwards)."""
        for key, value in self.env.items():
            monkeypatch.setenv(key, value)

    def registry(self):
        """The registry module, reloaded against the scratch registry (apply_env first)."""
        if str(LIB) not in sys.path:
            sys.path.insert(0, str(LIB))
        import registry
        return importlib.reload(registry)


def _link(target: Path, link: Path) -> None:
    """Create a symbolic link, making its parent first."""
    link.parent.mkdir(parents=True, exist_ok=True)
    link.symlink_to(target)


def _write_source(source: Path) -> None:
    """The test copy: frames, the fake psx, reports, status.csv and analysis_params.yaml."""
    chunks = json.loads(json.dumps(CHUNKS))
    for chunk in chunks:
        frames = source / "frames" / chunk["label"]
        frames.mkdir(parents=True)
        for n in range(3):
            (frames / f"f{n}.tiff").write_bytes(b"frame")
        chunk["cameras"] = [f"frames/{chunk['label']}/f{n}.tiff" for n in range(3)]
    (source / PSX_NAME).write_text(json.dumps({"chunks": chunks}), encoding="utf-8")
    (source / (PSX_NAME[:-4] + ".files")).mkdir()
    (source / (PSX_NAME[:-4] + ".files") / "project.zip").write_text("bundle", encoding="ascii")
    reports = source / "reports"
    reports.mkdir()
    (reports / f"{IDS[0]}_manual_edit.pdf").write_bytes(b"%PDF manual edit")
    header = ("original_videos,readable_id,Model ID,Status,Step 2 complete,Step 2 site,Step 2 consolidation time,"
              "Step 3 complete,Step 3 scale method,Step 3 scale applied,Step 3 ortho exported,"
              "Step 3 model exported,Step 3 processing time,Notes\n")
    rows = "".join(f"v.MP4,{i},{i},Step 1 complete,,,,,,,,,,\n" for i in IDS)
    (source / "status.csv").write_text(header + rows, encoding="utf-8")
    (source / "analysis_params.yaml").write_text("# voyager 1 params\nprocessing:\n  tcrmp: true\n",
                                                 encoding="utf-8")


def make_world(tmp: Path, monkeypatch, real: bool = False) -> World:
    """Build the whole world, apply its environment, and seed the scratch registry with the transect's rows.

    With `real`, the copy is a driver turn copy (batch_v2_<stamp>/turn001/)
    that a real run accepts; otherwise it is a test copy (test_<stamp>/).
    """
    root = tmp / "vicarius"
    _link(LIB, root / "_METADATA" / "3d")
    _link(PHASE1_SRC, root / "modules" / "3D_phase_1" / "github_repo" / "src")
    registry_root = tmp / "registry"
    registry_root.mkdir()
    stage = tmp / "stage"
    source = stage.joinpath(*(TURN_FOLDER if real else (STAMP_FOLDER,))) / f"{SITE}_{TRANSECT}_3D"
    source.mkdir(parents=True)
    _write_source(source)
    run_dir = root / "modules" / "3D_phase2" / "inprocess" / "run_20260927-010000_test"
    run_dir.mkdir(parents=True)
    (run_dir / "project.json").write_text(json.dumps({"id": run_dir.name, "steps": {}, "access_log": []}),
                                          encoding="utf-8")
    params_file = tmp / "params.yaml"
    params_file.write_text(PARAMS_YAML, encoding="utf-8")
    env = {"VICARIUS_ROOT": str(root), "VICARIUS_3D_REGISTRY_ROOT": str(registry_root),
           "VOYAGER2_STAGE_ROOT": str(stage), "METASHAPE_PATH": str(FAKE_BIN), "VICARIUS_GPU_BYPASS": "1",
           # Off the real ~/.local/state/vicarius/voyager2/: tests/conftest.py's autouse fixture
           # already does this for every test, but a world keeps its own copy under this same tmp
           # root too (round 2, D4), so a reader of this fixture sees the isolation is deliberate.
           "VOYAGER2_PROGRESS_STATE_DIR": str(tmp / "progress_state")}
    proc = tmp / "proc"
    proc.mkdir()
    world = World(tmp, root, registry_root, stage, source, run_dir, params_file, proc, env)
    world.apply_env(monkeypatch)
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    import metashape_procs
    monkeypatch.setattr(metashape_procs, "PROC_ROOT", str(proc))
    registry = world.registry()
    videos = {IDS[0]: "TCRMP20231207_demo_MRS_T1.MP4", IDS[1]: "TCRMP20240422_demo_MRS_T1_1.MP4"}
    for readable_id in IDS:
        registry.upsert(readable_id, {"site": SITE, "transect": TRANSECT, "original_videos": videos[readable_id],
                                      "processing_location": str(source), "psx_file": str(source / PSX_NAME),
                                      "step1_status": "complete", "step1_finished": STEP1_FINISHED,
                                      "stage": "done"}, actor="test")
    _store_manual_edit_status(registry, IDS, "editing")
    return world


def _store_manual_edit_status(registry, readable_ids, status: str) -> None:
    """Write a manual edit status straight into the scratch registry CSV, as rows already at it.

    The registry's upsert guard refuses a plain upsert that moves a status
    past awaiting, so the fixture stores the cell under the registry lock
    with no writer and no event.
    """
    with registry._Locked():
        rows = registry._read_rows()
        for row in rows:
            if row["readable_id"] in readable_ids:
                row["manual_edit_status"] = status
        registry._write_rows(rows)


def run_cli(world: World, *extra) -> int:
    """Run run_phase2.main in this process (environment already applied); returns the exit code."""
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    import run_phase2
    return run_phase2.main(world.argv(*extra))


def run_real(world: World, *extra) -> int:
    """Run run_phase2.main as a driver run in this process (a world made with real=True)."""
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))
    import run_phase2
    return run_phase2.main(world.real_argv(*extra))
