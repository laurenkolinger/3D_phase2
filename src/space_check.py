"""
Module: space_check.py
Purpose: Live free-space and free-memory readings for Voyager 2's failsafe
    checks: before the run starts and before every heavy write, the real free
    bytes of the output disk are read (never a tracked figure) and compared
    with what the write needs plus the floor. Pure Python 3.9, usable inside
    Metashape.
Inputs: a folder path, byte counts, /proc/meminfo.
Outputs: readings, or SpaceShort / MemoryShort with the sentence to show.
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

GB = 1_000_000_000
KIB = 1024
MEMINFO = "/proc/meminfo"
MEM_AVAILABLE = "MemAvailable:"
AST = timezone(timedelta(hours=-4))


class SpaceShort(RuntimeError):
    """The disk lacks the room a write needs; the message says how much and where."""


class MemoryShort(RuntimeError):
    """The machine lacks the memory a run needs at start; the message gives both figures."""


def free_bytes(path) -> int:
    """Free bytes available to this user on the disk holding `path` (or its nearest existing ancestor).

    Raises:
        OSError: when no ancestor can be read, naming the path.
    """
    current = os.path.abspath(str(path))
    while not os.path.exists(current):
        parent = os.path.dirname(current)
        if parent == current:
            break
        current = parent
    try:
        stats = os.statvfs(current)
    except OSError as exc:
        raise OSError(f"the free space of the disk holding {path} could not be read: {exc}") from exc
    return stats.f_bavail * stats.f_frsize


def require_free(path, need_bytes: int, floor_bytes: int, what: str) -> dict:
    """Refuse when free space minus `need_bytes` would fall under `floor_bytes`.

    Parameters:
        path: a folder on the disk that will receive the bytes.
        need_bytes: what the write is expected to add (0 or more).
        floor_bytes: what must stay free afterwards (0 disables the floor).
        what: the write, for the sentence ("the orthomosaic of MRS_T1_2024ann").

    Returns:
        {"path", "free_bytes", "need_bytes", "floor_bytes", "read_at"} for the log.

    Raises:
        SpaceShort: with "Voyager 2 stopped before <what>: <disk> has X GB
            free and needs Y GB." when the room is not there.
        ValueError: for a negative or non-integer byte count.
    """
    for name, value in (("need_bytes", need_bytes), ("floor_bytes", floor_bytes)):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{name} must be a whole number of bytes, 0 or more, got {value!r}")
    free = free_bytes(path)
    reading = {"path": str(path), "free_bytes": free, "need_bytes": need_bytes,
               "floor_bytes": floor_bytes, "read_at": datetime.now(AST).strftime("%Y-%m-%d %H:%M:%S AST")}
    if free - need_bytes < floor_bytes:
        raise SpaceShort(f"Voyager 2 stopped before {what}: the disk holding {path} has "
                         f"{free / GB:,.1f} GB free and needs {(need_bytes + floor_bytes) / GB:,.1f} GB "
                         f"({need_bytes / GB:,.1f} GB for the write plus {floor_bytes / GB:,.1f} GB kept free).")
    return reading


def mem_available_gb(meminfo: str = MEMINFO):
    """MemAvailable from /proc/meminfo in GB, or None when it cannot be read or parsed."""
    try:
        with open(meminfo, encoding="ascii") as handle:
            for line in handle:
                if line.startswith(MEM_AVAILABLE):
                    return int(line.split()[1]) * KIB / GB
    except (OSError, ValueError, IndexError, UnicodeDecodeError):
        return None
    return None


def require_memory(need_gb: float, what: str, meminfo: str = MEMINFO) -> float:
    """Refuse to start when available memory is under `need_gb` or cannot be read (never fail open).

    Returns:
        The available GB read.

    Raises:
        MemoryShort: naming both figures, or saying the figure could not be read.
    """
    available = mem_available_gb(meminfo)
    if available is None:
        raise MemoryShort(f"{what} did not start: the machine's available memory could not be read from {meminfo}.")
    if available < need_gb:
        raise MemoryShort(f"{what} did not start: the machine has {available:,.1f} GB of memory available "
                          f"and a CPU run needs {need_gb:,.1f} GB.")
    return available
