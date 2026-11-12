"""
Module: tests/test_set_aside_tone_trial.py
Purpose: tools/texture_tone_trial.py leaves a set-aside (or lifted, not yet
    checked) survey out of its default run and says so, keeps one a person
    named with --surveys, and refuses with one sentence when the registry
    library cannot answer. The registry is a scratch root
    (tests/fake_project.py), never the live one.
Inputs: tests/fake_project.py worlds under pytest's tmp_path.
Outputs: none outside tmp_path.
Environment: needs numpy, tifffile, imagecodecs and Pillow, so it skips under
    the default test Python and runs under /usr/bin/python3.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SKIP_REASON = "needs numpy, tifffile, imagecodecs and Pillow (run with /usr/bin/python3)"
pytest.importorskip("numpy", reason=SKIP_REASON)
pytest.importorskip("tifffile", reason=SKIP_REASON)
pytest.importorskip("imagecodecs", reason=SKIP_REASON)
pytest.importorskip("PIL.Image", reason=SKIP_REASON)

CLONE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import fake_project  # noqa: E402

sys.path.insert(0, str(fake_project.SRC))
sys.path.insert(0, str(CLONE / "tools"))
import registry_client  # noqa: E402
import texture_tone_trial as trial  # noqa: E402

FIRST, SECOND = fake_project.IDS


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A test-run world with its scratch registry."""
    return fake_project.make_world(tmp_path, monkeypatch)


def _set_aside(world, rid):
    world.registry().set_aside(rid, "the build is warped", "manual_edit:LO")


def _models(tmp_path, *names):
    source = tmp_path / "trialsrc"
    for name in names:
        (source / "models" / name).mkdir(parents=True)
    return source


def test_trial_skips_a_left_out_survey_and_says_so(world, tmp_path, capsys):
    source = _models(tmp_path, FIRST, SECOND)
    _set_aside(world, FIRST)
    surveys = trial.find_surveys(source, [], {}, {})
    kept = trial.skip_left_out(surveys, [])
    assert [s.readable_id for s in kept] == [SECOND]
    assert f"{FIRST} is set aside; the tone trial leaves it out" in capsys.readouterr().out


def test_trial_keeps_a_survey_the_person_named(world, tmp_path):
    source = _models(tmp_path, FIRST, SECOND)
    _set_aside(world, FIRST)
    surveys = trial.find_surveys(source, [FIRST], {}, {})
    assert [s.readable_id for s in trial.skip_left_out(surveys, [FIRST])] == [FIRST]


def test_trial_refuses_when_every_survey_is_left_out(world, tmp_path):
    source = _models(tmp_path, FIRST)
    _set_aside(world, FIRST)
    with pytest.raises(trial.TrialRefusal):
        trial.skip_left_out(trial.find_surveys(source, [], {}, {}), [])


def test_trial_refuses_with_one_sentence_when_the_registry_cannot_be_read(world, tmp_path, monkeypatch):
    source = _models(tmp_path, FIRST)
    older = SimpleNamespace(get=lambda rid: None, load=lambda: [])
    monkeypatch.setattr(registry_client, "configure", lambda test_run: None)
    monkeypatch.setattr(registry_client, "_registry", older)
    with pytest.raises(trial.TrialRefusal) as caught:
        trial.skip_left_out(trial.find_surveys(source, [], {}, {}), [])
    assert "--surveys" in str(caught.value)
