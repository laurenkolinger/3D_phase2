"""
Module: tests/fake_places.py
Purpose: Made-up 3D places settings for the new-places tests: the 3D path
    library's own format 2 fixture (every share and volume invented), with its
    local roots moved under the test's temporary folder, written to a file the
    library reads through VICARIUS_3D_PLACES_FILE.
Inputs: the library fixture tests/fixtures/places3d_format2.json beside layout3d.py.
Outputs: places3d.json under the test's tmp folder; nothing else.
"""
from __future__ import annotations

import sys
from pathlib import Path

import fake_project

FIXTURE = fake_project.LIB / "tests" / "fixtures" / "places3d_format2.json"
TMP_MARK = "/FIXTURE_TMP"
PLACES_ENV = "VICARIUS_3D_PLACES_FILE"
# The local processing root the fixture names, below the folder given to write_places.
PROCESSING_REL = ("tear", "3d", "processing")
BATCH_FOLDER = "20261225-0800_MRS_T1_2023ann_to_2024_pbl_LO"
WORKING_SHARE_ROOT = "/volume95/TCRMP_3D_working"
FINISHED_TREE = "/volume92/ArchiveA_TEST/TCRMP_3D_processing"
SERVER_HOST = "192.0.2.10"


def write_places(base: Path, monkeypatch) -> Path:
    """Write the fixture with its local roots under `base`, point the library at it; the processing root."""
    text = FIXTURE.read_text(encoding="utf-8").replace(TMP_MARK, str(base))
    target = base / "places3d.json"
    base.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    monkeypatch.setenv(PLACES_ENV, str(target))
    return base.joinpath(*PROCESSING_REL)


def library():
    """The real 3D path library, imported from the folder fake_project links into every world."""
    if str(fake_project.LIB) not in sys.path:
        sys.path.insert(0, str(fake_project.LIB))
    import layout3d
    return layout3d


def new_turn_copy(processing_root: Path, site: str = fake_project.SITE, transect: str = fake_project.TRANSECT,
                  batch: str = BATCH_FOLDER) -> Path:
    """<processing root>/voyager2/<batch>/<SITE>_<T#>/<SITE>_<T#>_3D, made empty; the processing folder."""
    folder = processing_root / "voyager2" / batch / f"{site}_{transect}" / f"{site}_{transect}_3D"
    folder.mkdir(parents=True)
    return folder
