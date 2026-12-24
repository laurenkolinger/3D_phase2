"""
Module: sketchfab_key.py
Purpose: Say whether the saved Sketchfab key may be used to publish. A run
    that was told to publish stops before any upload when no key is saved, or
    when the saved key equals a value anyone can read in this repository's git
    history (an old parameter file once held a key in plain text, and the
    repository is public).
Inputs: the key as the caller read it from the VICARIUS keyring, and the
    module folder's own git history (`git log -p` of its YAML parameter
    files, every branch and tag).
Outputs: the key when it is usable, else KeyStop carrying the one sentence a
    person reads. Nothing is stored or printed: the comparison happens in
    memory, and a folder with no git history skips it silently.
"""
from __future__ import annotations

import hmac
import os
import re
import shutil
import subprocess
from pathlib import Path

MODULE_ROOT = Path(__file__).resolve().parents[1]
# The keyring entry (Admin, Open the keyring) the Sketchfab key is saved under.
KEYRING_ENTRY = "sketchfab_token"
MISSING_SENTENCE = "No Sketchfab key is saved. Open the Keyring window, import the key, then start again."
EXPOSED_SENTENCE = ("The saved Sketchfab key is readable in this repository's public history. Make a new key "
                    "on Sketchfab, import it in the Keyring window, then start again.")
# run_phase2.py's exit code for either sentence: its own, so a launcher can tell
# "import a key" apart from done (0), failed (1), refused (3) and paused (42).
EXIT_CODE = 6
GIT_TIMEOUT_S = 20.0
# The parameter files whose history is read: every YAML file the repository ever held.
HISTORY_PATHSPECS = (":(glob)**/*.yaml", ":(glob)**/*.yml")
# An added or removed `key: value` line of a patch (never the +++ and --- file headers).
CHANGED_KEY_LINE = re.compile(r"^[+-](?![+-])\s*[\w.-]+\s*:\s*(?P<rest>\S.*)$")
# A line is a key line when its key or its comment names one of these.
KEY_WORDS = re.compile(r"sketchfab|token|api[_-]?key|secret|password", re.IGNORECASE)


class KeyStop(RuntimeError):
    """A run told to publish that has no usable Sketchfab key; the message is the sentence a person reads."""


def _line_value(rest: str) -> str:
    """The scalar a YAML `key: value` line holds, without its quotes or a trailing comment."""
    rest = rest.strip()
    if rest[:1] in ("'", '"'):
        end = rest.find(rest[0], 1)
        return rest[1:end] if end > 0 else rest[1:]
    return rest.split(" #", 1)[0].strip()


def values_in_patch(patch_text: str) -> set:
    """Every value a key line shows in `git log -p` text, added or removed.

    Parameters:
        patch_text: the output of `git log -p` for the parameter files.

    Returns:
        The set of non-empty values on changed lines that name a key, a
        token, a secret, a password or Sketchfab.
    """
    values = set()
    for line in patch_text.splitlines():
        match = CHANGED_KEY_LINE.match(line)
        if not match or not KEY_WORDS.search(line):
            continue
        value = _line_value(match.group("rest"))
        if value:
            values.add(value)
    return values


def history_values(repo=None, timeout: float = GIT_TIMEOUT_S):
    """The key values readable in the git history of `repo`, or None when it has no history to read.

    Parameters:
        repo: the module folder (its own git checkout); None means MODULE_ROOT.
        timeout: seconds git may take.

    Returns:
        A set of strings, or None when `repo` is not a git checkout of its
        own, git is not installed, git fails or git runs past the limit. A
        parent folder's repository is never read (GIT_CEILING_DIRECTORIES).
    """
    git = shutil.which("git")
    repo = Path(MODULE_ROOT if repo is None else repo)
    if not git or not repo.is_dir():
        return None
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0", GIT_TERMINAL_PROMPT="0", LC_ALL="C",
               GIT_CEILING_DIRECTORIES=str(repo.resolve().parent))
    command = [git, "-C", str(repo), "--no-optional-locks", "log", "--all", "-p", "--no-color", "--no-ext-diff",
               "--no-textconv", "--format=", "--", *HISTORY_PATHSPECS]
    try:
        done = subprocess.run(command, capture_output=True, timeout=timeout, env=env, stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if done.returncode != 0:
        return None
    return values_in_patch(done.stdout.decode("utf-8", errors="replace"))


def exposed(key: str, repo=None) -> bool:
    """True when `key` equals a value readable in the git history of `repo` (compared in memory)."""
    values = history_values(repo)
    if not values:
        return False
    probe = key.encode("utf-8")
    return any(hmac.compare_digest(probe, value.encode("utf-8")) for value in values)


def usable(key, repo=None) -> str:
    """The key, when a run may publish with it.

    Parameters:
        key: the saved key as the keyring reader returned it.
        repo: the module folder whose history is compared; None means MODULE_ROOT.

    Raises:
        KeyStop: with MISSING_SENTENCE for a blank key, or EXPOSED_SENTENCE
            for a key readable in the history of `repo`.
    """
    if not isinstance(key, str) or not key.strip():
        raise KeyStop(MISSING_SENTENCE)
    if exposed(key.strip(), repo):
        raise KeyStop(EXPOSED_SENTENCE)
    return key
