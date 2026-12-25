"""
Module: tests/test_code_rules.py
Purpose: House rules for the Python in this clone: no prompt (input or
    getpass) anywhere, no path on the retired /mnt/vicarius_drive mount, every
    module opens with a docstring and every function and class carries one,
    and the files Metashape imports stay free of syntax newer than its
    Python 3.9.
Inputs: every .py file under src/, tools/ and tests/.
Outputs: none.
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

CLONE = Path(__file__).resolve().parents[1]
FILES = sorted(p for d in ("src", "tools", "tests") for p in (CLONE / d).rglob("*.py"))
# The files step2_export.py imports inside Metashape's own Python 3.9, plus
# tools/probe_own_extent.py, which Metashape also runs via -r. texture_tone.py
# joined this list in W3b: step_preview imports it for the pure-numpy curve
# (tone_lut, apply_tone), which needs no tifffile or imagecodecs; its TIFF
# reading and writing, which does, is never reached from inside Metashape.
METASHAPE_SIDE = ("step2_export.py", "events.py", "measures.py", "markers_out.py", "space_check.py",
                  "tiff_check.py", "fileio.py", "raster_extent.py", "preview.py", "texture_tone.py",
                  "sketchfab_copy.py", "seal_product.py")
TOOLS_METASHAPE_SIDE = ("probe_own_extent.py",)
RETIRED_MOUNT = "/mnt/" + "vicarius_drive"
# src/gpu_claim.py is a verbatim copy of the platform's reference client
# (vicarius_ui_os/gpu_claim_client.py) shared by six modules; it is kept
# byte-identical to its siblings rather than edited here.
VERBATIM_COPIES = ("gpu_claim.py",)


@pytest.mark.parametrize("path", FILES, ids=lambda p: str(p.relative_to(CLONE)))
def test_no_prompt_no_retired_path_and_docstrings(path):
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    assert ast.get_docstring(tree), f"{path.name} has no module docstring"
    assert RETIRED_MOUNT + "/" not in text.replace("/mnt/rip/vicarius_drive", "")
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in ("input", "getpass"), f"{path.name}:{node.lineno} prompts"
        if path.parts[-2] == "src" and path.name not in VERBATIM_COPIES and isinstance(
                node, (ast.FunctionDef, ast.ClassDef)):
            assert ast.get_docstring(node), f"{path.name}:{node.lineno} {node.name} has no docstring"


@pytest.mark.parametrize("path", [CLONE / "src" / n for n in METASHAPE_SIDE]
                         + [CLONE / "tools" / n for n in TOOLS_METASHAPE_SIDE],
                         ids=lambda p: str(p.relative_to(CLONE)))
def test_metashape_side_files_parse_as_python_3_9(path):
    source = path.read_text(encoding="utf-8")
    ast.parse(source, feature_version=(3, 9))
    assert "from __future__ import annotations" in source
    assert "match " not in [line.strip()[:6] for line in source.splitlines()]
