"""
Module: fileio.py
Purpose: Atomic text writes and streaming hashes shared by the Voyager 2
    writers. Pure Python 3.9 so step2_export.py can use it inside Metashape.
Inputs: a destination path and text, or a file to hash.
Outputs: the file written by rename (a reader sees the old file or the new
    one, never half), or a hex digest.
"""
from __future__ import annotations

import hashlib
import os
import tempfile

HASH_CHUNK_BYTES = 8 * 1024 * 1024
TMP_SUFFIX = ".tmp"


def atomic_write_text(path, text: str, encoding: str = "utf-8") -> None:
    """Write `text` to `path` through a temporary file in the same folder and a rename.

    Parameters:
        path: destination; its folder is created.
        text: the whole content.
        encoding: text encoding.

    Raises:
        OSError: with the path in the message when the folder or file cannot
            be written; the temporary file is removed first.
    """
    folder = os.path.dirname(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=folder, suffix=TMP_SUFFIX)
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="") as handle:
            handle.write(text)
        os.replace(tmp, path)
    except OSError as exc:
        try:
            os.unlink(tmp)
        except OSError:
            pass  # the temporary file is already gone; the original error is raised below
        raise OSError(f"could not write {path}: {exc}") from exc


def sha256_of(path, chunk_bytes: int = HASH_CHUNK_BYTES) -> str:
    """SHA-256 hex digest of a file, read in chunks so a many-GB GeoTIFF never sits in memory.

    Raises:
        OSError: with the path when the file cannot be read.
    """
    digest = hashlib.sha256()
    try:
        with open(path, "rb") as handle:
            for block in iter(lambda: handle.read(chunk_bytes), b""):
                digest.update(block)
    except OSError as exc:
        raise OSError(f"could not read {path} to hash it: {exc}") from exc
    return digest.hexdigest()
