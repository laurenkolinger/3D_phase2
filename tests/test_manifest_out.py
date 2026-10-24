"""
Module: tests/test_manifest_out.py
Purpose: The streaming SHA-256 of a large orthomosaic (spec A1.14: a 200 MB
    scratch file hashed in chunks, never held in memory) and the hash cache
    that spares a resumed tally from re-reading an unchanged orthomosaic.
Inputs: scratch files under pytest's tmp_path.
Outputs: none outside tmp_path.
"""
from __future__ import annotations

import hashlib
import os
import sys
import tracemalloc

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import fileio  # noqa: E402
import tally  # noqa: E402

MB = 1024 * 1024
BIG_MB = 200
PEAK_LIMIT = 32 * MB


def test_sha256_streams_a_200_mb_file_without_holding_it(tmp_path):
    path = tmp_path / "big.tif"
    block = bytes(range(256)) * (MB // 256)
    expected = hashlib.sha256()
    with open(path, "wb") as handle:
        for _ in range(BIG_MB):
            handle.write(block)
            expected.update(block)
    tracemalloc.start()
    try:
        digest = fileio.sha256_of(path)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert digest == expected.hexdigest()
    assert peak < PEAK_LIMIT, f"hashing held {peak / MB:.0f} MB"


def test_the_ortho_hash_is_reused_while_the_file_is_unchanged(tmp_path, monkeypatch):
    out = tmp_path / "MRS_T1_3doutput"
    ortho = out / "ortho" / "a" / "a_ortho.tif"
    ortho.parent.mkdir(parents=True)
    ortho.write_bytes(b"first")
    first = tally.ortho_sha256(str(ortho), str(out))
    assert first == hashlib.sha256(b"first").hexdigest()

    def refuse(_path):
        raise AssertionError("an unchanged orthomosaic was hashed again")
    monkeypatch.setattr(tally, "sha256_of", refuse)
    assert tally.ortho_sha256(str(ortho), str(out)) == first
    monkeypatch.undo()
    ortho.write_bytes(b"second, longer")
    assert tally.ortho_sha256(str(ortho), str(out)) == hashlib.sha256(b"second, longer").hexdigest()


def test_a_corrupt_hash_cache_is_rebuilt(tmp_path):
    out = tmp_path / "out"
    ortho = out / "o.tif"
    ortho.parent.mkdir(parents=True)
    ortho.write_bytes(b"x")
    cache = out / tally.RESULTS_SUBDIR / tally.SHA_CACHE
    cache.parent.mkdir(parents=True)
    cache.write_text("[not a mapping")
    assert tally.ortho_sha256(str(ortho), str(out)) == hashlib.sha256(b"x").hexdigest()
