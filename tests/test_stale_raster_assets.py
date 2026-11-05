"""
Module: tests/test_stale_raster_assets.py
Purpose: step2_export.discard_stale_assets, the fix for survey-4
    T20261104-154151 (MRS_T1_2024ann's working copy kept a 22 GB orthomosaic
    from a killed CPU build beside the 351 GB orthomosaic.1 the resumed run
    built): before build_dem/build_ortho rebuild a chunk's DEM or
    orthomosaic, every existing asset of that one kind is cleared from that
    one chunk first, so a resumed chunk never ends up with two generations.
    Unit tests use a minimal local chunk double (one, two and zero existing
    assets; a second chunk that must never be touched; the plural-list
    absent fallback; remove() raising or silently doing nothing). The
    integration test uses the real fake Metashape executable through
    fake_project, seeding an orphan orthomosaic asset directly into a
    chunk's saved spec (modelling the asset a separate, earlier killed
    process left behind), and proves a forced rebuild still ends with
    exactly one orthomosaic asset, never another chunk's touched.
Inputs: local doubles for the unit tests; tests/fake_project.py worlds
    under pytest's tmp_path for the integration test.
Outputs: none outside tmp_path.
"""
from __future__ import annotations

import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fake_project  # noqa: E402

SRC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import events  # noqa: E402
import step2_export  # noqa: E402

FIRST, SECOND = fake_project.IDS


class _Asset:
    """A stand-in for one Metashape raster asset: distinct identity only, nothing else is read."""

    def __init__(self, name):
        self.name = name

    def __repr__(self):
        return f"_Asset({self.name!r})"


class _FakeChunk:
    """A minimal chunk double: enough attributes for _assets_of_kind and discard_stale_assets.

    With use_plural=True (Metashape 2's shape) orthomosaics/elevations are
    real list properties; with use_plural=False only the single default
    orthomosaic/elevation attribute exists, so _assets_of_kind must fall
    back to it (the pre-Metashape-2 shape raster_assets already handles).
    """

    def __init__(self, label: str, use_plural: bool = True):
        self.label = label
        self.use_plural = use_plural
        self._orthomosaics: list = []
        self._elevations: list = []
        self.orthomosaic = None
        self.elevation = None
        self.remove_calls: list = []
        self.remove_mode = None  # None (removes normally), "raise", "ignore"

    def seed_orthomosaics(self, *assets) -> None:
        """Pre-load this chunk with existing orthomosaic assets, as an earlier run would have left."""
        self._orthomosaics = list(assets)
        self.orthomosaic = assets[-1] if assets else None

    def seed_elevations(self, *assets) -> None:
        """Pre-load this chunk with existing elevation (DEM) assets."""
        self._elevations = list(assets)
        self.elevation = assets[-1] if assets else None

    @property
    def orthomosaics(self):
        if not self.use_plural:
            raise AttributeError("orthomosaics")
        return list(self._orthomosaics)

    @property
    def elevations(self):
        if not self.use_plural:
            raise AttributeError("elevations")
        return list(self._elevations)

    def remove(self, items) -> None:
        self.remove_calls.append(list(items))
        if self.remove_mode == "raise":
            raise RuntimeError(f"injected failure removing the assets of {self.label}")
        if self.remove_mode == "ignore":
            return
        for item in items:
            if item in self._orthomosaics:
                self._orthomosaics.remove(item)
                if self.orthomosaic is item:
                    self.orthomosaic = None
            elif item in self._elevations:
                self._elevations.remove(item)
                if self.elevation is item:
                    self.elevation = None
            elif item is not None and item is self.orthomosaic:
                self.orthomosaic = None   # the single-attribute shape: no plural list to also update
            elif item is not None and item is self.elevation:
                self.elevation = None


@pytest.fixture
def notes(monkeypatch):
    """Every "note" event text emitted while this fixture is active."""
    collected = []
    monkeypatch.setattr(events, "emit",
                        lambda kind, **f: collected.append(f["text"]) if kind == "note" else None)
    return collected


# -- the plain unit contract: one, two, zero assets, never another chunk's ----------------------


def test_a_single_existing_orthomosaic_asset_is_removed(notes):
    chunk = _FakeChunk("MRS_T1_2024ann")
    chunk.seed_orthomosaics(_Asset("stale"))
    removed = step2_export.discard_stale_assets(chunk, "orthomosaics", "orthomosaic", "MRS_T1_2024ann",
                                                "orthomosaic")
    assert removed == 1
    assert chunk.orthomosaics == []
    assert chunk.orthomosaic is None
    assert any("before this rebuild" in n for n in notes)


def test_two_stale_orthomosaic_assets_are_both_removed(notes):
    """The exact shape of the real bug: a killed build's asset plus the resumed run's own."""
    chunk = _FakeChunk("MRS_T1_2024ann")
    chunk.seed_orthomosaics(_Asset("killed_cpu_build"), _Asset("resumed_build"))
    removed = step2_export.discard_stale_assets(chunk, "orthomosaics", "orthomosaic", "MRS_T1_2024ann",
                                                "orthomosaic")
    assert removed == 2
    assert chunk.orthomosaics == []
    assert len(chunk.remove_calls) == 1 and len(chunk.remove_calls[0]) == 2


def test_zero_existing_assets_never_calls_remove(notes):
    chunk = _FakeChunk("MRS_T1_2023ann")
    removed = step2_export.discard_stale_assets(chunk, "orthomosaics", "orthomosaic", "MRS_T1_2023ann",
                                                "orthomosaic")
    assert removed == 0
    assert chunk.remove_calls == []
    assert notes == []   # the common case (nothing stale) is silent, not a note on every build


def test_elevation_assets_are_cleared_independently_of_orthomosaic_assets():
    chunk = _FakeChunk("MRS_T1_2023ann")
    chunk.seed_orthomosaics(_Asset("kept_ortho"))
    chunk.seed_elevations(_Asset("stale_dem"))
    removed = step2_export.discard_stale_assets(chunk, "elevations", "elevation", "MRS_T1_2023ann", "DEM")
    assert removed == 1
    assert chunk.elevations == []
    assert chunk.orthomosaics == [chunk.orthomosaic]  # the untouched kind survives


def test_never_touches_another_chunks_assets():
    target = _FakeChunk("MRS_T1_2024ann")
    target.seed_orthomosaics(_Asset("stale"))
    other = _FakeChunk("MRS_T1_2025_pbl")
    other.seed_orthomosaics(_Asset("someone_elses_asset"))
    step2_export.discard_stale_assets(target, "orthomosaics", "orthomosaic", "MRS_T1_2024ann", "orthomosaic")
    assert target.orthomosaics == []
    assert other.remove_calls == []
    assert len(other.orthomosaics) == 1 and other.orthomosaics[0].name == "someone_elses_asset"


def test_the_single_attribute_fallback_is_used_when_no_plural_list_exists():
    """A chunk shape with only the default attribute, no Metashape-2 asset list."""
    chunk = _FakeChunk("MRS_T1_2023ann", use_plural=False)
    stale = _Asset("stale")
    chunk.orthomosaic = stale
    removed = step2_export.discard_stale_assets(chunk, "orthomosaics", "orthomosaic", "MRS_T1_2023ann",
                                                "orthomosaic")
    assert removed == 1
    assert chunk.orthomosaic is None
    assert chunk.remove_calls == [[stale]]


# -- adversarial: remove() raises, or silently removes nothing -----------------------------------


def test_a_raising_remove_is_swallowed_reported_and_never_propagates(notes):
    chunk = _FakeChunk("MRS_T1_2024ann")
    chunk.seed_orthomosaics(_Asset("stale"))
    chunk.remove_mode = "raise"
    removed = step2_export.discard_stale_assets(chunk, "orthomosaics", "orthomosaic", "MRS_T1_2024ann",
                                                "orthomosaic")  # must not raise
    assert removed == 0
    assert any("could not be removed" in n for n in notes)


def test_remove_that_silently_removes_nothing_is_caught_by_the_after_check(notes):
    """chunk.remove() neither raises nor removes: the post-removal re-read catches it, same as drop_rasters."""
    chunk = _FakeChunk("MRS_T1_2024ann")
    chunk.seed_orthomosaics(_Asset("stale"))
    chunk.remove_mode = "ignore"
    removed = step2_export.discard_stale_assets(chunk, "orthomosaics", "orthomosaic", "MRS_T1_2024ann",
                                                "orthomosaic")
    assert removed == 0
    assert len(chunk.orthomosaics) == 1   # still there: the function never lied about success
    assert any("still there after its removal" in n for n in notes)


# -- integration: a real kill-and-resume through the fake Metashape executable -------------------


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A fresh fake world per test."""
    return fake_project.make_world(tmp_path, monkeypatch)


def _seed_orphan_orthomosaic(world, readable_id: str) -> None:
    """Replace one chunk's orthomosaic with an orphan of the same shape, in the saved working copy.

    Models survey-4 T20261104-154151's exact shape: a previous, separate
    Metashape process (the killed CPU build) left an asset in the bundle
    that was never promoted to the chunk's own default attribute (the
    build never reached the point that would have set it), so after the
    kill the chunk has only the orphan: nothing "active" for a later
    replace_asset=True to replace. Clearing "orthomosaic" here, not just
    adding the orphan beside it, is what makes that true for the chunk
    this seeds.
    """
    data = json.loads(world.psx.read_text())
    for chunk in data["chunks"]:
        if chunk["label"] == readable_id:
            chunk["orphan_orthomosaics"] = [dict(chunk["orthomosaic"])]
            del chunk["orthomosaic"]
    world.psx.write_text(json.dumps(data))


def test_a_pre_existing_orphan_is_discarded_so_only_one_asset_survives_the_rebuild(world):
    """Reproduces survey-4 T20261104-154151's exact shape against the real pipeline.

    Run 1 builds FIRST and SECOND normally. Before run 2, FIRST's saved
    working copy is edited so its chunk holds only an orphan orthomosaic
    asset (as a separate, earlier killed process would have left one,
    with nothing promoted to the chunk's own default attribute); the
    edited psx content changing also changes its modification time, so
    resume_mode is never "ours" and FIRST's orthomosaic rebuilds. The note
    step2_export.py emits, carrying both FIRST's id and the exact count
    1, proves discard found and removed exactly the one orphan before
    building the replacement: without that, Metashape's own
    replace_asset=True finds nothing active to replace (survey-4's own
    finding) and the chunk would end the run holding the orphan beside
    the freshly built asset instead of just the one.
    """
    assert fake_project.run_cli(world) == 0
    _seed_orphan_orthomosaic(world, FIRST)
    assert fake_project.run_cli(world) == 0
    log_lines = "".join(p.read_text() for p in (world.source / "console").glob("step2_*.log")).splitlines()
    assert any(f'"id": "{FIRST}"' in line and "removed 1 stale orthomosaic asset(s)" in line for line in log_lines)


def test_a_fresh_first_build_calls_remove_only_for_the_final_psx_strip_never_for_a_discard(world, tmp_path,
                                                                                            monkeypatch):
    """drop_rasters (unrelated, pre-existing) still strips every built asset once per chunk before the psx
    save; discard_stale_assets contributes nothing on a chunk's very first build, since there is nothing
    stale yet, which the absence of its own note (unlike the orphan test above) proves directly."""
    calls = tmp_path / "calls.txt"
    monkeypatch.setenv("FAKE_MS_CALLS", str(calls))
    assert fake_project.run_cli(world) == 0
    made = calls.read_text().splitlines()
    assert made.count(f"remove:{FIRST}") == 1
    assert made.count(f"remove:{SECOND}") == 1
    log_text = "".join(p.read_text() for p in (world.source / "console").glob("step2_*.log"))
    assert "stale orthomosaic asset" not in log_text
    assert "stale DEM asset" not in log_text
