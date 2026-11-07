"""
Module: tests/test_run_phase2_sketchfab_link.py
Purpose: run_phase2.py's own half of the Sketchfab link lookup (Run._resolve_sketchfab_link),
    called from Run.tally for each survey that turn's Metashape child published. The lookup
    itself (the stubbed urllib opener) is tested in tests/test_sketchfab_lookup.py; this file
    covers the wiring: best effort, mutates the step dict in place on success, a note on
    failure, never raises, and the token is read only when a lookup is actually needed. Review:
    Metashape's own embedded Python has no ssl module for an https:// call, which is why this
    runs in run_phase2.py (an ordinary Python), only after step 2's Metashape child has already
    exited, never while it holds a card.
Inputs: a minimal stand-in for run_phase2.Run (this method needs only self.params and self.say;
    building a full Run needs a real processing folder, unrelated to what this file checks).
Outputs: none outside tmp_path.
Environment: runs under the default test Python
    (/mnt/rip/vicarius_drive/vicarius_ui_os/.venv/bin/python).
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

CLONE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CLONE / "src"))

import run_phase2  # noqa: E402
import sketchfab_copy  # noqa: E402
import sketchfab_lookup  # noqa: E402


class StandInRun:
    """Enough of a run_phase2.Run for _resolve_sketchfab_link to run against."""

    def __init__(self, params: dict):
        self.params = params
        self.said: list = []
        self._resolve_sketchfab_link = types.MethodType(run_phase2.Run._resolve_sketchfab_link, self)

    def say(self, text: str) -> None:
        self.said.append(text)
        print(text, flush=True)


def params_with(keyring_entry: str = "sketchfab_token") -> dict:
    return {"sketchfab": {"keyring_entry": keyring_entry}}


def write_keyring(tmp_path: Path, entries: dict) -> Path:
    path = tmp_path / "keyring.yaml"
    body = "secrets:\n" + "".join(f"  {k}: {v}\n" for k, v in entries.items()) if entries else "secrets: {}\n"
    path.write_text(body, encoding="utf-8")
    return path


def published_step(**overrides) -> dict:
    step = {"published": True, "sketchfab_uid": None, "sketchfab_url": None,
           "sketchfab_uploaded_at": "2026-11-06T12:00:00-04:00"}
    step.update(overrides)
    return step


def test_a_step_that_never_published_is_left_untouched(tmp_path, monkeypatch):
    def must_not_be_called(token, title, **kwargs):
        raise AssertionError("find_uploaded_model must not run for a step that never published")
    monkeypatch.setattr(sketchfab_lookup, "find_uploaded_model", must_not_be_called)
    run = StandInRun(params_with())
    step = {"published": False, "note": "the Sketchfab copy is switched off"}

    run._resolve_sketchfab_link("MRS_T1_2024ann", step)

    assert step == {"published": False, "note": "the Sketchfab copy is switched off"}


def test_a_step_already_carrying_a_link_is_never_looked_up_again(tmp_path, monkeypatch):
    def must_not_be_called(token, title, **kwargs):
        raise AssertionError("find_uploaded_model must not run when sketchfab_url is already set")
    monkeypatch.setattr(sketchfab_lookup, "find_uploaded_model", must_not_be_called)
    run = StandInRun(params_with())
    step = published_step(sketchfab_url="https://sketchfab.com/3d-models/already", sketchfab_uid="already")

    run._resolve_sketchfab_link("MRS_T1_2024ann", step)

    assert step["sketchfab_url"] == "https://sketchfab.com/3d-models/already"


def test_a_successful_lookup_mutates_the_step_with_uid_and_url(tmp_path, monkeypatch):
    """With no sketchfab_title already on the step, the first candidate tried is the current
    human title (sketchfab_metadata.build_title), not the bare readable_id: review, T20261107,
    every lookup here once searched by readable_id alone and never found a survey published
    under its own human title instead, since 53098d8."""
    monkeypatch.setenv("VICARIUS_KEYRING", str(write_keyring(tmp_path, {"sketchfab_token": "tok-xyz"})))
    captured = {}

    def fake_find_uploaded_model(token, title, **kwargs):
        captured["token"], captured["title"] = token, title
        captured["created_after"] = kwargs.get("created_after")
        return {"uid": "resolved-321"}
    monkeypatch.setattr(sketchfab_lookup, "find_uploaded_model", fake_find_uploaded_model)
    run = StandInRun(params_with())
    step = published_step()

    run._resolve_sketchfab_link("MRS_T1_2024ann", step)

    assert step["sketchfab_uid"] == "resolved-321"
    assert step["sketchfab_url"] == sketchfab_lookup.SKETCHFAB_PAGE_URL.format(uid="resolved-321")
    assert step["sketchfab_title"] == "MRS T1 TCRMP, 2024 Annual"
    assert captured["token"] == "tok-xyz"
    assert captured["title"] == "MRS T1 TCRMP, 2024 Annual"
    assert captured["created_after"] == "2026-11-06T16:00:00"  # 12:00 AST == 16:00 UTC
    assert run.said == []  # a working lookup never says anything


def test_a_recorded_title_is_tried_first_and_alone(tmp_path, monkeypatch):
    """When the step already carries the exact title it was published under (sketchfab_copy.py's
    own result, the normal case since this review), that is the only title tried: no guessing."""
    monkeypatch.setenv("VICARIUS_KEYRING", str(write_keyring(tmp_path, {"sketchfab_token": "tok-xyz"})))
    titles_tried = []

    def fake_find_uploaded_model(token, title, **kwargs):
        titles_tried.append(title)
        return {"uid": "resolved-321"}
    monkeypatch.setattr(sketchfab_lookup, "find_uploaded_model", fake_find_uploaded_model)
    run = StandInRun(params_with())
    step = published_step(sketchfab_title="Meri Shoal T1 TCRMP, 2024 Annual")

    run._resolve_sketchfab_link("MRS_T1_2024ann", step)

    assert titles_tried == ["Meri Shoal T1 TCRMP, 2024 Annual"]


def test_a_survey_published_before_the_human_title_falls_back_to_readable_id(tmp_path, monkeypatch):
    """A survey published before 53098d8 went up titled with its own readable_id; the human
    title sketchfab_metadata.build_title now computes for it never matches on Sketchfab, so the
    lookup must still reach readable_id as its own last candidate."""
    monkeypatch.setenv("VICARIUS_KEYRING", str(write_keyring(tmp_path, {"sketchfab_token": "tok-xyz"})))
    titles_tried = []

    def fake_find_uploaded_model(token, title, **kwargs):
        titles_tried.append(title)
        if title == "MRS_T1_2024ann":
            return {"uid": "resolved-old-title"}
        raise sketchfab_copy.SketchfabCopyError(f"no Sketchfab model named {title!r} was found")
    monkeypatch.setattr(sketchfab_lookup, "find_uploaded_model", fake_find_uploaded_model)
    run = StandInRun(params_with())
    step = published_step()

    run._resolve_sketchfab_link("MRS_T1_2024ann", step)

    assert titles_tried == ["MRS T1 TCRMP, 2024 Annual", "MRS_T1_2024ann"]
    assert step["sketchfab_uid"] == "resolved-old-title"
    assert step["sketchfab_title"] == "MRS_T1_2024ann"


def test_a_lookup_that_still_fails_is_a_note_never_a_raise(tmp_path, monkeypatch):
    monkeypatch.setenv("VICARIUS_KEYRING", str(write_keyring(tmp_path, {"sketchfab_token": "tok-xyz"})))

    def refuse(token, title, **kwargs):
        raise sketchfab_copy.SketchfabCopyError("no Sketchfab model named 'x' was found")
    monkeypatch.setattr(sketchfab_lookup, "find_uploaded_model", refuse)
    run = StandInRun(params_with())
    step = published_step()

    run._resolve_sketchfab_link("MRS_T1_2024ann", step)

    assert step["sketchfab_uid"] is None
    assert step["sketchfab_url"] is None
    assert "published, link pending" in step["note"]
    assert any("MRS_T1_2024ann" in line for line in run.said)


def test_a_missing_keyring_entry_is_a_note_never_a_raise(tmp_path, monkeypatch):
    """read_sketchfab_token's own Refusal (a missing or malformed keyring entry) must be caught
    here too, not only a SketchfabCopyError from the lookup itself."""
    monkeypatch.setenv("VICARIUS_KEYRING", str(write_keyring(tmp_path, {})))

    def must_not_be_called(token, title, **kwargs):
        raise AssertionError("find_uploaded_model must not run without a token")
    monkeypatch.setattr(sketchfab_lookup, "find_uploaded_model", must_not_be_called)
    run = StandInRun(params_with())
    step = published_step()

    run._resolve_sketchfab_link("MRS_T1_2024ann", step)

    assert step["sketchfab_url"] is None
    assert "published, link pending" in step["note"]


def test_the_token_never_reaches_say(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("VICARIUS_KEYRING", str(write_keyring(tmp_path, {"sketchfab_token": "tok-print-check"})))

    def refuse(token, title, **kwargs):
        raise sketchfab_copy.SketchfabCopyError(f"no Sketchfab model named {title!r} was found")
    monkeypatch.setattr(sketchfab_lookup, "find_uploaded_model", refuse)
    run = StandInRun(params_with())
    step = published_step()

    run._resolve_sketchfab_link("MRS_T1_2024ann", step)

    assert "tok-print-check" not in " ".join(run.said)
    assert "tok-print-check" not in capsys.readouterr().out
