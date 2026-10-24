"""
Module: metashape_procs.py
Purpose: Decide whether Metashape's project lock (<psx stem>.files/lock) is
    held by a running Metashape on this machine or was left behind by a
    session that ended. Metashape writes the lock when it opens a project
    writable and removes it on a clean close; a session that is killed,
    crashes or loses power leaves it, and the lock names only the host and
    the user, never a process (the manual edit window met this on 2026-09-23,
    manualedit/sessions.py). Without this test a Voyager 2 run killed partway
    could never resume on its own.
Inputs: the process table (/proc, or a fake tree in the tests) and a lock path.
Outputs: the process id that accounts for a lock, or None.

The test is conservative: a Metashape counts as holding the lock when its
command line names the project or its folder, when a file it holds open lies
in the project's folder, when its open files cannot be read (another
account), or when it is a desktop session started without a project on its
command line (a project opened through the program's own dialog leaves no
other trace). Only a lock no running Metashape can account for is stale.
"""
from __future__ import annotations

import os

PROC_ROOT = "/proc"
METASHAPE_PROCESS_NAME = "metashape"
CMDLINE_BYTES = 4096
COMM_BYTES = 256
PSX_SUFFIX = ".psx"
SCRIPT_FLAG = "-r"
FILES_SUFFIX = ".files"


def _read(path: str, limit: int) -> str:
    """The first `limit` bytes of a process file as text, or "" when unreadable."""
    try:
        with open(path, "rb") as handle:
            return handle.read(limit).decode("utf-8", "replace")
    except OSError:
        return ""


def _open_paths(proc_dir: str):
    """Every path a process holds open, or None when its fd folder cannot be read."""
    fd_dir = os.path.join(proc_dir, "fd")
    try:
        names = os.listdir(fd_dir)
    except OSError:
        return None
    paths = []
    for name in names:
        try:
            paths.append(os.readlink(os.path.join(fd_dir, name)))
        except OSError:
            continue
    return paths


def _is_metashape(proc_dir: str, argv: list) -> bool:
    """True when the program itself is Metashape (its name, or the program its first argument names)."""
    comm = _read(os.path.join(proc_dir, "comm"), COMM_BYTES).strip().lower()
    if METASHAPE_PROCESS_NAME in comm:
        return True
    return bool(argv) and METASHAPE_PROCESS_NAME in os.path.basename(argv[0]).lower()


def sessions(proc_root: str | None = None) -> list:
    """Every Metashape running on this machine.

    Parameters:
        proc_root: the process table; None reads PROC_ROOT at call time.

    Returns:
        [{"pid", "argv", "open_paths"}] in process id order; `open_paths` is
        None when the process's open files cannot be read.
    """
    root = proc_root or PROC_ROOT
    try:
        pids = sorted(int(name) for name in os.listdir(root) if name.isdigit())
    except OSError:
        return []
    found = []
    for pid in pids:
        proc_dir = os.path.join(root, str(pid))
        argv = [a for a in _read(os.path.join(proc_dir, "cmdline"), CMDLINE_BYTES).split("\0") if a]
        if _is_metashape(proc_dir, argv):
            found.append({"pid": pid, "argv": argv, "open_paths": _open_paths(proc_dir)})
    return found


def _inside(path: str, folder: str) -> bool:
    """True when `path` is `folder` or lies below it."""
    return path == folder or path.startswith(folder.rstrip(os.sep) + os.sep)


def _holds(session: dict, psx: str, folder: str) -> bool:
    """True when this Metashape session may hold the lock of `psx` in `folder` (see the module docstring)."""
    argv = session["argv"]
    if any(psx in arg or _inside(arg, folder) for arg in argv[1:]):
        return True
    paths = session["open_paths"]
    if paths is None or any(_inside(p, folder) for p in paths):
        return True
    names_a_project = any(a.lower().endswith(PSX_SUFFIX) for a in argv[1:])
    return not names_a_project and SCRIPT_FLAG not in argv[1:]


def lock_holder(lock_path, proc_root: str | None = None):
    """The process id of a running Metashape that may hold `lock_path`, or None when the lock is stale.

    Parameters:
        lock_path: <psx stem>.files/lock.
        proc_root: the process table; None reads PROC_ROOT at call time.

    Raises:
        ValueError: when lock_path is not inside a <stem>.files folder.
    """
    lock = os.path.abspath(os.fspath(lock_path))
    files_dir = os.path.dirname(lock)
    if not files_dir.endswith(FILES_SUFFIX):
        raise ValueError(f"{lock} is not a Metashape project lock (<stem>.files/lock)")
    psx = files_dir[:-len(FILES_SUFFIX)] + PSX_SUFFIX
    folder = os.path.dirname(files_dir)
    for session in sessions(proc_root):
        if _holds(session, psx, folder):
            return session["pid"]
    return None
