"""
Module: tests/test_registry_client_sketchfab.py
Purpose: registry_client.py's two read-only additions for the retroactive
    Sketchfab tool: fact_value() (has this survey already been published?)
    and finished_voyager2_rows() (every survey eligible for one), against a
    real scratch copy of the TCRMP 3D registry library (tests/fake_project.py),
    never the live registry.
Inputs: tests/fake_project.py's World, under pytest's tmp_path.
Outputs: none outside tmp_path.
Environment: runs under the default test Python
    (/mnt/rip/vicarius_drive/vicarius_ui_os/.venv/bin/python).
"""
from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fake_project  # noqa: E402

sys.path.insert(0, str(fake_project.SRC))
import registry_client  # noqa: E402

READABLE_ID = fake_project.IDS[0]
OTHER_ID = fake_project.IDS[1]


def test_fact_value_is_none_before_anything_is_recorded(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    assert registry_client.fact_value(READABLE_ID, "sketchfab_url") is None


def test_fact_value_reads_back_what_facts_wrote(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    registry_client.facts(READABLE_ID, {"sketchfab_url": "https://sketchfab.com/3d-models/abc123"})
    assert registry_client.fact_value(READABLE_ID, "sketchfab_url") == "https://sketchfab.com/3d-models/abc123"


def test_fact_value_is_none_for_a_different_key_on_the_same_row(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    registry_client.facts(READABLE_ID, {"sketchfab_url": "https://x"})
    assert registry_client.fact_value(READABLE_ID, "sketchfab_uid") is None


def test_fact_value_is_scoped_to_the_facts_section_a_test_run_would_use(tmp_path, monkeypatch):
    """A test run's facts never leak into the real voyager2 section's fact_value reading."""
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=True)
    registry_client.facts(READABLE_ID, {"sketchfab_url": "https://test-only"})
    registry_client.configure(test_run=False)
    assert registry_client.fact_value(READABLE_ID, "sketchfab_url") is None


def test_finished_voyager2_rows_is_empty_before_any_row_completes(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    assert registry_client.finished_voyager2_rows() == []


def test_finished_voyager2_rows_lists_only_complete_rows_in_sort_order(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    registry_client.update(OTHER_ID, step2_status="complete")
    registry_client.update(READABLE_ID, step2_status="failed")

    rows = registry_client.finished_voyager2_rows()

    assert [r["readable_id"] for r in rows] == [OTHER_ID]


def test_finished_voyager2_rows_excludes_a_running_or_failed_row(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    registry_client.update(READABLE_ID, step2_status="running")
    registry_client.update(OTHER_ID, step2_status="failed")

    assert registry_client.finished_voyager2_rows() == []


def test_finished_voyager2_rows_lists_both_ids_in_naming_sort_order_when_both_complete(tmp_path, monkeypatch):
    fake_project.make_world(tmp_path, monkeypatch)
    registry_client.configure(test_run=False)
    registry_client.update(READABLE_ID, step2_status="complete")
    registry_client.update(OTHER_ID, step2_status="complete")

    rows = registry_client.finished_voyager2_rows()

    naming = registry_client.naming()
    assert [r["readable_id"] for r in rows] == sorted(fake_project.IDS, key=naming.sort_key)


def test_fact_value_without_configure_is_refused(monkeypatch):
    monkeypatch.setattr(registry_client, "_registry", None)
    try:
        registry_client.fact_value(READABLE_ID, "sketchfab_url")
        raised = False
    except registry_client.RegistryUnavailable:
        raised = True
    assert raised
