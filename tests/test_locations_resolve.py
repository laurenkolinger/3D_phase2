"""
Module: tests/test_locations_resolve.py
Purpose: Every folder Voyager 2 uses outside its clone is declared in
    module.yaml `locations` with its environment variable and today's path as
    the default. With nothing set, each computed path equals that default;
    with the variable set, the code follows it. Nothing in the module names
    the retired build area.
Inputs: module.yaml, src/locations.py, tools/flyover_batch.py,
    tools/sketchfab_publish.py, and the text of every source, tool, test and
    configuration file of this clone.
Outputs: none outside pytest's tmp_path.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import yaml

CLONE = Path(__file__).resolve().parents[1]
for folder in ("src", "tools"):
    if str(CLONE / folder) not in sys.path:
        sys.path.insert(0, str(CLONE / folder))

import flyover_batch  # noqa: E402
import locations  # noqa: E402
import sketchfab_publish  # noqa: E402

DECLARED = yaml.safe_load((CLONE / "module.yaml").read_text(encoding="utf-8"))["locations"]
# Today's paths, written out once more here on purpose: this is the list the defaults must equal.
TODAY = {"platform_root": "/mnt/rip/vicarius_drive/vicarius",
         "voyager2_stage": "/mnt/rip/driver_staging/voyager2_stage",
         "flyover_output": "/mnt/rip/driver_staging/flyover",
         "sketchfab_output": "/mnt/rip/driver_staging/sketchfab",
         "scratch": "/mnt/rip/vicarius_scratch/3D_phase2"}
WORKBENCH_TODAY = "/mnt/rip/driver_staging"
# Built from two pieces so this file does not itself hold the name it searches for.
RETIRED_AREA = "chain" + "_build"
SEARCHED = ("src", "tools", "tests", "config", "deploy")
SEARCHED_SUFFIXES = (".py", ".yaml", ".yml", ".sh", ".json")


def platform_tree(tmp_path: Path) -> Path:
    """A platform tree whose driver configuration names today's workbench root, as the real one does."""
    nas = tmp_path.joinpath("root", *locations.NAS_YAML_REL)
    nas.parent.mkdir(parents=True)
    nas.write_text(f"defaults:\n  workbench_root: {WORKBENCH_TODAY}\n", encoding="utf-8")
    return tmp_path / "root"


def computed(name: str, tmp_path: Path) -> Path:
    """The path the code computes for a declared location, reading the driver configuration from a temporary tree."""
    if name == "platform_root":
        return locations.vicarius_root()
    if name == "scratch":
        return locations.scratch_root()
    root = platform_tree(tmp_path)
    if name == "voyager2_stage":
        return locations.stage_root(root)
    if name == "flyover_output":
        return flyover_batch.output_root()
    return sketchfab_publish.sketchfab_output_root()


@pytest.fixture
def nothing_set(monkeypatch):
    """No location variable in the environment."""
    for location in DECLARED.values():
        monkeypatch.delenv(location["env"], raising=False)


def test_every_declared_location_is_one_this_test_knows():
    assert set(DECLARED) == set(TODAY)
    assert {name: block["default"] for name, block in DECLARED.items()} == TODAY


def test_the_code_reads_the_variables_the_contract_declares():
    assert DECLARED["voyager2_stage"]["env"] == locations.STAGE_ENV
    assert DECLARED["scratch"]["env"] == locations.SCRATCH_ENV
    assert DECLARED["flyover_output"]["env"] == flyover_batch.OUTPUT_ENV
    assert DECLARED["sketchfab_output"]["env"] == sketchfab_publish.SKETCHFAB_OUTPUT_ENV
    assert DECLARED["platform_root"]["default"] == locations.DEFAULT_VICARIUS_ROOT
    assert DECLARED["scratch"]["default"] == locations.DEFAULT_SCRATCH_ROOT
    assert Path(DECLARED["flyover_output"]["default"]).name == flyover_batch.OUTPUT_SUBFOLDER
    assert Path(DECLARED["sketchfab_output"]["default"]).name == sketchfab_publish.SKETCHFAB_OUTPUT_SUBFOLDER


@pytest.mark.parametrize("name", sorted(TODAY))
def test_with_nothing_set_every_computed_path_equals_todays(name, nothing_set, tmp_path, monkeypatch):
    if name in ("sketchfab_output", "flyover_output"):
        monkeypatch.setenv("VICARIUS_ROOT", str(platform_tree(tmp_path)))
        derived = {"sketchfab_output": sketchfab_publish.sketchfab_output_root,
                   "flyover_output": flyover_batch.output_root}[name]
        assert derived() == Path(TODAY[name])
        return
    assert computed(name, tmp_path) == Path(TODAY[name])


@pytest.mark.parametrize("name", sorted(TODAY))
def test_a_set_variable_is_followed(name, nothing_set, tmp_path, monkeypatch):
    elsewhere = tmp_path / "elsewhere" / name
    monkeypatch.setenv(DECLARED[name]["env"], str(elsewhere))
    assert computed(name, tmp_path) == elsewhere


def test_an_empty_variable_reads_as_not_set(nothing_set, monkeypatch):
    monkeypatch.setenv(locations.SCRATCH_ENV, "")
    assert locations.scratch_root() == Path(TODAY["scratch"])


def test_nothing_the_module_runs_or_tests_names_the_retired_build_area():
    hits = []
    for folder in SEARCHED:
        for path in sorted((CLONE / folder).rglob("*")):
            if path.is_file() and path.suffix in SEARCHED_SUFFIXES and "__pycache__" not in path.parts:
                for number, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
                    if RETIRED_AREA in line:
                        hits.append(f"{path.relative_to(CLONE)}:{number}")
    for name in ("module.yaml", "README.md"):
        for number, line in enumerate((CLONE / name).read_text(encoding="utf-8").splitlines(), 1):
            if RETIRED_AREA in line:
                hits.append(f"{name}:{number}")
    assert not hits, hits


SITE_TABLE_PARTS = ("modules", "reef_point_seg", "github_repo", "supporting_data", "site_codes.csv")
FLYOVER_REQUIRED_ARGS = ["--out", "x.mp4", "--readable-id", "MRS_T1_2023ann", "--result-json", "r.json"]


def test_the_site_table_follows_the_platform_root(monkeypatch, tmp_path):
    import flyover
    monkeypatch.setenv("VICARIUS_ROOT", str(tmp_path))
    expected = tmp_path.joinpath(*SITE_TABLE_PARTS)
    assert flyover.default_site_table() == expected
    assert flyover.build_parser().parse_args(FLYOVER_REQUIRED_ARGS).site_table == str(expected)


def test_the_site_table_with_nothing_set_is_todays(monkeypatch):
    import flyover
    monkeypatch.delenv("VICARIUS_ROOT", raising=False)
    assert flyover.default_site_table() == Path(TODAY["platform_root"]).joinpath(*SITE_TABLE_PARTS)


def test_no_frozen_site_table_path_is_left_for_a_caller_to_read():
    import flyover
    assert not hasattr(flyover, "DEFAULT_SITE_TABLE")


def test_the_step2_reports_folder_follows_the_platform_root(monkeypatch, tmp_path):
    monkeypatch.delenv(locations.REGISTRY_ROOT_ENV, raising=False)
    monkeypatch.setenv("VICARIUS_ROOT", str(tmp_path))
    assert flyover_batch.default_snapshots_root() == tmp_path / "_METADATA" / "3d" / "snapshots"


def test_the_step2_reports_folder_follows_the_registry_root_the_writer_follows(monkeypatch, tmp_path):
    monkeypatch.setenv(locations.REGISTRY_ROOT_ENV, str(tmp_path / "registry"))
    assert flyover_batch.default_snapshots_root() == tmp_path / "registry" / "snapshots"


def test_the_step2_reports_folder_with_nothing_set_is_todays(monkeypatch):
    monkeypatch.delenv(locations.REGISTRY_ROOT_ENV, raising=False)
    monkeypatch.delenv("VICARIUS_ROOT", raising=False)
    assert flyover_batch.default_snapshots_root() == Path(TODAY["platform_root"]) / "_METADATA" / "3d" / "snapshots"


def test_the_altitude_lookup_reads_the_resolved_reports_folder(monkeypatch, tmp_path):
    monkeypatch.setenv(locations.REGISTRY_ROOT_ENV, str(tmp_path / "registry"))
    _altitude, note = flyover_batch.diver_altitude_from_step2_report("NO_SUCH_SURVEY")
    assert str(tmp_path / "registry" / "snapshots") in note
