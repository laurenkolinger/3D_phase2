"""
Module: sketchfab_key.py
Purpose: Say whether the saved Sketchfab key may be used to publish. A run
    that was told to publish stops before any upload when no key is saved,
    when the saved key equals a value anyone can read in this repository's git
    history (an old parameter file once held a key in plain text, and the
    repository is public), or when that history cannot be read.
Inputs: the key as the caller read it from the VICARIUS keyring, and the
    module folder's own git history (`git log -p` of its YAML parameter
    files, every branch and tag).
Outputs: the key when it is usable, else KeyStop carrying the one sentence a
    person reads. Nothing is stored or printed: the comparison happens in
    memory. A history that cannot be read in full (no git, no repository, no
    commit, a shallow copy, git failing or running past its limit) refuses
    the key: nothing then proves it is not public.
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
UNREAD_SENTENCE = ("VOYAGER 2 could not read this repository's history to make sure the saved Sketchfab key is "
                   "not public, so nothing was published. Run VOYAGER 2 from its folder in VICARIUS Drive, "
                   "which holds the full history, then start again.")
# run_phase2.py's exit code for any of the three sentences: its own, so a launcher can tell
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


class HistoryUnread(RuntimeError):
    """The git history of the module folder could not be read in full; the message says why and names no key."""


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


def _git_text(git: str, repo: Path, env: dict, timeout: float, *args: str) -> str:
    """The standard output of one read-only git command in `repo`.

    Raises:
        HistoryUnread: git could not start, ran past `timeout` seconds or exited with an error.
    """
    command = [git, "-C", str(repo), "--no-optional-locks", *args]
    try:
        done = subprocess.run(command, capture_output=True, timeout=timeout, env=env, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        raise HistoryUnread(f"git {args[0]} ran past {timeout:g} seconds in {repo}") from None
    except OSError as exc:
        raise HistoryUnread(f"git {args[0]} could not start in {repo}: {type(exc).__name__}") from None
    if done.returncode != 0:
        raise HistoryUnread(f"git {args[0]} exited with code {done.returncode} in {repo}")
    return done.stdout.decode("utf-8", errors="replace")


def history_values(repo=None, timeout: float = GIT_TIMEOUT_S) -> set:
    """The key values readable in the whole git history of `repo`.

    Parameters:
        repo: the module folder (its own git checkout); None means MODULE_ROOT.
        timeout: seconds each git command may take.

    Returns:
        A set of strings; empty when the history was read and shows no key.

    Raises:
        HistoryUnread: git is not installed, `repo` is missing or is not a
            git checkout of its own (a parent folder's repository is never
            read: GIT_CEILING_DIRECTORIES), it holds no commit, it is a
            shallow copy whose older commits are missing, or git failed or
            ran past the limit. A history that cannot be read in full proves
            nothing about a key, so the caller refuses the key.
    """
    git = shutil.which("git")
    repo = Path(MODULE_ROOT if repo is None else repo)
    if not git:
        raise HistoryUnread("git is not installed")
    if not repo.is_dir():
        raise HistoryUnread(f"the folder {repo} is missing")
    env = dict(os.environ, GIT_OPTIONAL_LOCKS="0", GIT_TERMINAL_PROMPT="0", LC_ALL="C",
               GIT_CEILING_DIRECTORIES=str(repo.resolve().parent))
    if _git_text(git, repo, env, timeout, "rev-parse", "--is-shallow-repository").strip() != "false":
        raise HistoryUnread(f"{repo} is a shallow copy: its older commits are missing")
    if not _git_text(git, repo, env, timeout, "rev-list", "--all", "--max-count=1").strip():
        raise HistoryUnread(f"{repo} holds no commit")
    return values_in_patch(_git_text(git, repo, env, timeout, "log", "--all", "-p", "--no-color", "--no-ext-diff",
                                     "--no-textconv", "--format=", "--", *HISTORY_PATHSPECS))


def exposed(key: str, repo=None) -> bool:
    """True when `key` equals a value readable in the git history of `repo` (compared in memory).

    Raises:
        HistoryUnread: the history could not be read in full (history_values).
    """
    probe = key.encode("utf-8")
    return any(hmac.compare_digest(probe, value.encode("utf-8")) for value in history_values(repo))


def usable(key, repo=None) -> str:
    """The key, when a run may publish with it.

    Parameters:
        key: the saved key as the keyring reader returned it.
        repo: the module folder whose history is compared; None means MODULE_ROOT.

    Raises:
        KeyStop: with MISSING_SENTENCE for a blank key, EXPOSED_SENTENCE for
            a key readable in the history of `repo`, or UNREAD_SENTENCE when
            that history cannot be read in full (the key is never taken on
            trust).
    """
    if not isinstance(key, str) or not key.strip():
        raise KeyStop(MISSING_SENTENCE)
    try:
        public = exposed(key.strip(), repo)
    except HistoryUnread:
        raise KeyStop(UNREAD_SENTENCE) from None
    if public:
        raise KeyStop(EXPOSED_SENTENCE)
    return key
