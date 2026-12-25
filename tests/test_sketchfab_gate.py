"""
Module: tests/test_sketchfab_gate.py
Purpose: No code path of a VOYAGER 2 run makes any request to Sketchfab
    (lookup, set public, upload, anything) unless that run itself was sent
    --sketchfab on. A result record an earlier run left saying "published, no
    link yet" changes nothing for a later run that was not told on. Every key
    read goes through the one checked reader, and every call of the Sketchfab
    client in a run sits behind the one gate, Run.sketchfab_token.
Inputs: the fake world of tests/fake_project.py, a stand-in keyring reader, a
    throwaway git repository holding a made-up key in its history, and a
    stand-in transport in place of urllib.request.urlopen that records every
    request and answers none.
Outputs: none outside pytest's tmp_path. No request leaves the machine.
"""
from __future__ import annotations

import ast
import inspect
import json
import subprocess
import sys
import types
import urllib.error
import urllib.request
from pathlib import Path

import pytest

CLONE = Path(__file__).resolve().parents[1]
for folder in ("tests", "src"):
    if str(CLONE / folder) not in sys.path:
        sys.path.insert(0, str(CLONE / folder))

import fake_project  # noqa: E402
import run_phase2  # noqa: E402
import sketchfab_copy  # noqa: E402
import sketchfab_key  # noqa: E402
import sketchfab_lookup  # noqa: E402

ENTRY = "sketchfab_token"
PUBLIC_VALUE = "made-up-public-key-not-real-444555"
FRESH_VALUE = "made-up-fresh-key-not-real-666777"
SKETCHFAB_HOST = "sketchfab.com"
OTHER_RUN_ID = "TCRMP_V2TEST_28sep26_LO_MRS1_23ann-24pbl"
GATE = "sketchfab_token"
# The functions of the Sketchfab client that send a request: each takes the key.
CLIENT_CALLS = {name for name, function in inspect.getmembers(sketchfab_lookup, inspect.isfunction)
                if "token" in inspect.signature(function).parameters}


# -- stand-ins ---------------------------------------------------------------------------------------

class Watch:
    """What a run did that could reach Sketchfab: requests sent, keyring entries read, keys handed to a child."""

    def __init__(self):
        self.requests, self.asked, self.handed = [], [], []

    def sketchfab_requests(self) -> list:
        return [request for request in self.requests if SKETCHFAB_HOST in request[1]]

    def nothing_reached_sketchfab(self) -> bool:
        return not self.sketchfab_requests() and not self.asked and not any(self.handed)


@pytest.fixture
def watch(tmp_path, monkeypatch) -> Watch:
    """Record every request, every keyring read and every child's environment; the saved key is PUBLIC_VALUE."""
    seen = Watch()

    def recording_urlopen(request, *_args, **_kwargs):
        seen.requests.append((request.get_method(), request.full_url))
        raise urllib.error.URLError("stand-in transport: no request leaves a test")

    monkeypatch.setattr(urllib.request, "urlopen", recording_urlopen)

    real_popen = subprocess.Popen

    class RecordingPopen(real_popen):
        def __init__(self, *args, **kwargs):
            seen.handed.append(sketchfab_copy.SKETCHFAB_TOKEN_ENV in (kwargs.get("env") or {}))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(subprocess, "Popen", RecordingPopen)

    repo = tmp_path / "history_repo"
    repo.mkdir()
    params = repo / "analysis_params.yaml"
    params.write_text(f'sketchfab:\n  token: "{PUBLIC_VALUE}"  # Sketchfab API token\n', encoding="utf-8")
    for args in (("init", "-q"), ("add", "analysis_params.yaml"), ("commit", "-q", "-m", "a key in plain text"),
                 ("rm", "-q", "analysis_params.yaml"), ("commit", "-q", "-m", "the key removed")):
        real_popen(["git", "-C", str(repo), "-c", "user.name=test", "-c", "user.email=test@example.invalid",
                    *args], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL).wait()
    monkeypatch.setattr(sketchfab_key, "MODULE_ROOT", repo)
    seen.handed.clear()
    seen.keys = {ENTRY: PUBLIC_VALUE}

    keyring = types.ModuleType("vicarius_keyring")

    class KeyringError(Exception):
        """The stand-in's own error, as the platform reader names its error."""

    def secret(name, path=None):
        seen.asked.append(name)
        if not seen.keys.get(name):
            raise KeyringError(f"no entry {name}")
        return seen.keys[name]

    keyring.KeyringError, keyring.secret = KeyringError, secret
    monkeypatch.setitem(sys.modules, "vicarius_keyring", keyring)
    return seen


@pytest.fixture
def real(tmp_path, monkeypatch):
    """A driver-run world."""
    return fake_project.make_world(tmp_path / "world", monkeypatch, real=True)


def seed_published_records(world) -> None:
    """Make every saved result record say what an earlier run told on leaves: published, no link yet."""
    seeded = 0
    for path in sorted((world.output / "logs" / "step2_results").glob("*.json")):
        if path.name.startswith("_"):
            continue
        record = json.loads(path.read_text(encoding="utf-8"))
        record.setdefault("steps", {})["sketchfab"] = {
            "ok": True, "published": True, "sketchfab_uid": None, "sketchfab_url": None, "zip_path": None,
            "sketchfab_uploaded_at": "2026-11-06T12:00:00-04:00", "sketchfab_title": "a made-up title"}
        path.write_text(json.dumps(record), encoding="utf-8")
        seeded += 1
    assert seeded == len(fake_project.IDS)


def saved_sketchfab_steps(world) -> dict:
    """{readable id: the sketchfab step of its saved result record, or None}."""
    folder = world.output / "logs" / "step2_results"
    return {path.stem: json.loads(path.read_text(encoding="utf-8")).get("steps", {}).get("sketchfab")
            for path in sorted(folder.glob("*.json")) if not path.name.startswith("_")}


# -- a run that was sent nothing, or off ---------------------------------------------------------------

@pytest.mark.parametrize("sent", [(), ("--sketchfab", "off")], ids=["sent nothing", "sent off"])
def test_a_fresh_run_not_told_on_never_reaches_sketchfab(real, watch, sent):
    assert fake_project.run_real(real, *sent) == run_phase2.EXIT_OK
    assert watch.nothing_reached_sketchfab(), (watch.sketchfab_requests(), watch.asked, watch.handed)
    assert watch.handed, "the Metashape child was started, so its environment was looked at"


LATER_RUNS = {"resume, sent nothing": (), "repeat, sent nothing": ("--run-id", OTHER_RUN_ID),
              "resume, sent off": ("--sketchfab", "off"),
              "repeat, sent off": ("--sketchfab", "off", "--run-id", OTHER_RUN_ID)}


@pytest.mark.parametrize("sent", list(LATER_RUNS.values()), ids=list(LATER_RUNS))
def test_a_record_an_earlier_run_left_changes_nothing_for_a_later_run_not_told_on(real, watch, sent):
    """The same run id is a resume; another run id over the same folder is a repeat."""
    assert fake_project.run_real(real) == run_phase2.EXIT_OK
    seed_published_records(real)
    before = saved_sketchfab_steps(real)

    assert fake_project.run_real(real, *sent) == run_phase2.EXIT_OK

    assert watch.nothing_reached_sketchfab(), (watch.sketchfab_requests(), watch.asked, watch.handed)
    assert saved_sketchfab_steps(real) == before          # the earlier run's record is left as it was
    assert all(step and step["published"] for step in before.values())


# -- a run that was sent on ---------------------------------------------------------------------------------

def test_a_later_run_told_on_with_a_usable_key_reads_it_through_the_gate_and_hands_it_to_the_child(real, watch):
    """The positive case, end to end: the same folder and records, this run sent --sketchfab on.

    Both timepoints of the fake world are of seasons kept off Sketchfab, so the child skips its
    upload and no lookup follows; the request itself is proven at the link step in the next test.
    """
    assert fake_project.run_real(real) == run_phase2.EXIT_OK
    seed_published_records(real)
    watch.keys[ENTRY] = FRESH_VALUE

    assert fake_project.run_real(real, "--sketchfab", "on") == run_phase2.EXIT_OK

    assert set(watch.asked) == {ENTRY}
    assert any(watch.handed)


def told_on_run(enabled: bool = True):
    """Enough of a run for the link step: its parameters, its console, and the real gate."""
    run = types.SimpleNamespace(params={"sketchfab": {"enabled": enabled, "keyring_entry": ENTRY,
                                                      "reencode_interpreter": "/fake/python"}},
                                said=[])
    run.say = run.said.append
    run.sketchfab_token = types.MethodType(run_phase2.Run.sketchfab_token, run)
    return run


def published_step() -> dict:
    return {"published": True, "sketchfab_url": None, "sketchfab_uploaded_at": "2026-11-06T12:00:00-04:00"}


def test_the_link_step_of_a_run_told_on_with_a_usable_key_sends_its_lookup(watch):
    watch.keys[ENTRY] = FRESH_VALUE
    step = published_step()

    run_phase2.Run._resolve_sketchfab_link(told_on_run(), "MRS_T1_2024ann", step)

    assert watch.sketchfab_requests() and {method for method, _url in watch.requests} == {"GET"}
    assert "link pending" in step["note"]            # the stand-in transport answers nothing


def test_the_link_step_of_a_run_not_told_on_sends_nothing_and_reads_no_key(watch):
    watch.keys[ENTRY] = FRESH_VALUE
    step = published_step()

    run_phase2.Run._resolve_sketchfab_link(told_on_run(enabled=False), "MRS_T1_2024ann", step)

    assert watch.nothing_reached_sketchfab() and step == published_step()


def test_a_later_run_told_on_with_the_public_key_stops_before_any_request(real, watch):
    assert fake_project.run_real(real) == run_phase2.EXIT_OK
    seed_published_records(real)

    assert fake_project.run_real(real, "--sketchfab", "on") == run_phase2.EXIT_SKETCHFAB_KEY

    assert not watch.sketchfab_requests() and not any(watch.handed)


def test_the_link_step_reads_the_key_through_the_checked_reader(watch):
    """A run told on whose saved key is the public one: the link step makes no request with it."""
    run, step = told_on_run(), published_step()

    run_phase2.Run._resolve_sketchfab_link(run, "MRS_T1_2024ann", step)

    assert not watch.requests
    assert sketchfab_key.EXPOSED_SENTENCE in step["note"]
    assert PUBLIC_VALUE not in " ".join(run.said) and PUBLIC_VALUE not in json.dumps(step)


def test_the_gate_refuses_a_run_that_was_not_told_on_without_reading_the_key(watch):
    run = types.SimpleNamespace(params={"sketchfab": {"enabled": False, "keyring_entry": ENTRY}})
    with pytest.raises(run_phase2.SketchfabOff):
        run_phase2.Run.sketchfab_token(run)
    assert not watch.asked


# -- the guard: one gate, one checked reader --------------------------------------------------------------

def functions(path: Path) -> list:
    """Every function definition of a source file."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return [node for node in ast.walk(tree) if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]


def called(function: ast.AST) -> set:
    """{(owner name or None, called name)} for every call inside a function."""
    found = set()
    for node in ast.walk(function):
        if isinstance(node, ast.Call):
            target = node.func
            if isinstance(target, ast.Attribute):
                owner = target.value.id if isinstance(target.value, ast.Name) else None
                found.add((owner, target.attr))
            elif isinstance(target, ast.Name):
                found.add((None, target.id))
    return found


def callers(path: Path, name: str) -> set:
    """The names of the functions of a file that call `name`."""
    return {function.name for function in functions(path) if name in {call[1] for call in called(function)}}


def test_every_sketchfab_client_call_of_a_run_sits_behind_the_one_gate():
    source = CLONE / "src" / "run_phase2.py"
    ungated = [function.name for function in functions(source)
               if {call for call in called(function) if call[0] == "sketchfab_lookup" and call[1] in CLIENT_CALLS}
               and ("self", GATE) not in called(function)]
    assert not ungated, f"these functions reach the Sketchfab client without Run.{GATE}: {ungated}"
    hands_the_key = [function.name for function in functions(source)
                     if any(isinstance(node, ast.Dict) and any(
                         isinstance(key, ast.Attribute) and key.attr == "SKETCHFAB_TOKEN_ENV" for key in node.keys)
                         for node in ast.walk(function)) and ("self", GATE) not in called(function)]
    assert not hands_the_key, f"these functions hand the key to a child without Run.{GATE}: {hands_the_key}"


def test_every_key_read_goes_through_the_one_checked_reader():
    source = CLONE / "src" / "run_phase2.py"
    assert callers(source, "usable_sketchfab_token") == {GATE}
    assert callers(source, "read_sketchfab_token") == {"usable_sketchfab_token"}
    reads_the_keyring = {function.name for function in functions(source)
                         if any(isinstance(node, ast.Name) and node.id == "vicarius_keyring"
                                for node in ast.walk(function))}
    assert reads_the_keyring == {"read_sketchfab_token"}
    for path in sorted((CLONE / "src").glob("*.py")) + sorted((CLONE / "tools").glob("*.py")):
        text = path.read_text(encoding="utf-8")
        if path != source:
            assert "vicarius_keyring" not in text, f"{path.name} reads the keyring itself"
            assert "run_phase2.read_sketchfab_token" not in text, f"{path.name} skips the checked reader"


def test_only_the_run_script_and_the_publish_tool_load_the_sketchfab_client():
    loads = sorted(path.relative_to(CLONE).as_posix()
                   for folder in ("src", "tools") for path in (CLONE / folder).glob("*.py")
                   if any(isinstance(node, ast.Import) and any(alias.name == "sketchfab_lookup" for alias in node.names)
                          or isinstance(node, ast.ImportFrom) and node.module == "sketchfab_lookup"
                          for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))))
    assert loads == ["src/run_phase2.py", "tools/sketchfab_publish.py"]
    sends = sorted(path.relative_to(CLONE).as_posix()
                   for folder in ("src", "tools") for path in (CLONE / folder).glob("*.py")
                   if "urlopen" in path.read_text(encoding="utf-8"))
    assert sends == ["src/gpu_claim.py", "src/sketchfab_lookup.py"]
    assert "sketchfab" not in (CLONE / "src" / "gpu_claim.py").read_text(encoding="utf-8").lower()


def test_the_upload_step_is_called_only_where_the_runs_own_switch_is_read():
    """step_sketchfab (the upload, inside Metashape) has one call site, under `if sketchfab enabled`.

    A run on the new places (plan low_model_only) also reaches it, to build the low model, and its
    upload is switched off inside: publish needs a driver run that is not low_model_only.
    """
    tree = ast.parse((CLONE / "src" / "step2_export.py").read_text(encoding="utf-8"))
    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    sites = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
             and isinstance(node.func, ast.Attribute) and node.func.attr == "step_sketchfab"]
    assert len(sites) == 1
    node, guards = sites[0], []
    while node in parents:
        node = parents[node]
        if isinstance(node, ast.If):
            guards.append(ast.unparse(node.test))
    assert "self.params['sketchfab']['enabled'] or self.plan.get('low_model_only')" in guards
    step = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "step_sketchfab")
    publish = [ast.unparse(value) for n in ast.walk(step) if isinstance(n, ast.Dict)
               for key, value in zip(n.keys, n.values) if isinstance(key, ast.Constant) and key.value == "publish"]
    assert publish == ["self.plan.get('run_kind') == DRIVER_RUN_KIND and (not self.plan.get('low_model_only'))"]
    publishes = [path.name for path in (CLONE / "src").glob("*.py") if ".publishData(" in path.read_text(encoding="utf-8")]
    assert publishes == ["sketchfab_copy.py"]
