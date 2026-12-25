"""
Module: tests/test_helper_requirements.py
Purpose: The helper interpreter (config/voyager2_defaults.yaml
    colour_correction.interpreter, flyover.interpreter and
    sketchfab.reencode_interpreter) is installable from this clone:
    module.yaml runtime.helper_env names a requirements file, and that file
    lists every third-party package the three helper scripts import,
    directly or through this clone's own modules.
Inputs: module.yaml, the requirements file it names, and the source of the
    helper scripts and the local modules they import.
Outputs: none.
"""
from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import yaml

CLONE = Path(__file__).resolve().parents[1]
CONTRACT = yaml.safe_load((CLONE / "module.yaml").read_text(encoding="utf-8"))
# The three scripts config/voyager2_defaults.yaml runs under the helper interpreter.
HELPER_SCRIPTS = ("tools/texture_tone_apply.py", "src/flyover.py", "src/sketchfab_reencode.py")
LOCAL_FOLDERS = ("src", "tools")
# Import names whose package is published under another name.
PACKAGE_OF = {"PIL": "pillow", "yaml": "pyyaml"}
# The TCRMP 3D registry library under <VICARIUS_ROOT>/_METADATA/3d: put on the path at run time, never installed.
PLATFORM_MODULES = {"layout3d", "naming3d", "registry"}
REQUIREMENT_NAME = re.compile(r"^\s*([A-Za-z0-9][A-Za-z0-9._-]*)")


def local_module(name: str):
    """The clone's own file for an imported top-level name, or None when the name is not local."""
    for folder in LOCAL_FOLDERS:
        path = CLONE / folder / f"{name}.py"
        if path.is_file():
            return path
    return None


def third_party_imports() -> set:
    """Every third-party top-level name the helper scripts import, following the clone's own modules."""
    found, seen, queue = set(), set(), [CLONE / script for script in HELPER_SCRIPTS]
    while queue:
        path = queue.pop()
        if path in seen:
            continue
        seen.add(path)
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                names = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module.split(".")[0]]
            else:
                continue
            for name in names:
                if local_module(name):
                    queue.append(local_module(name))
                elif name not in sys.stdlib_module_names | PLATFORM_MODULES | {"__future__"}:
                    found.add(name)
    return found


def requirement_names(path: Path) -> set:
    """The lower-cased package names a requirements file lists."""
    names = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0]
        match = REQUIREMENT_NAME.match(line)
        if match:
            names.add(match.group(1).lower())
    return names


def test_module_yaml_names_the_helper_requirements_file():
    helper = CONTRACT["runtime"]["helper_env"]
    assert (CLONE / helper["requirements"]).is_file()
    assert helper["python"] == CONTRACT["runtime"]["python_version"]


def test_every_package_the_helper_scripts_import_is_listed():
    listed = requirement_names(CLONE / CONTRACT["runtime"]["helper_env"]["requirements"])
    needed = {PACKAGE_OF.get(name, name).lower() for name in third_party_imports()}
    assert needed, "the import scan found nothing, so it is not reading the helper scripts"
    assert needed <= listed, sorted(needed - listed)
