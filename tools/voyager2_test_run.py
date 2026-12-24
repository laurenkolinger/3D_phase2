#!/usr/bin/env python3
"""
Module: tools/voyager2_test_run.py
Purpose: One Voyager 2 test run on a copy, never on the edited original:
    make (or adopt) the test copy on the Voyager 2 stage, mint the run folder,
    read the manual edit limits as recorded on disk, launch
    src/run_phase2.py --test-run, and prove afterwards that no hard-linked
    frame changed. A test run writes only the voyager2_test facts of its
    rows, and is refused while a real Voyager 2 turn reserves the transect
    or reads step 2 running on it.
Inputs: one of
    --copy-from <processing folder>  copy the psx bundle, reports/, status.csv and
                                     analysis_params.yaml; hard-link frames/
    --adopt <stage>/<SITE>_<T#>_3D   move a copy already at the top of the stage into test_<stamp>/
    --source-folder <stage>/test_<stamp>/<SITE>_<T#>_3D   use an existing test copy
    plus --ids (default: every registry row of the transect), --initials,
    --params-file, --settings-file, --force, --gpu (default is CPU only).
Outputs: <stage>/test_<YYYYMMDD-HHMMSS>/<SITE>_<T#>_3D (the copy, with
    copy_record.json and frames_inode_record.txt beside it), the run folder
    <VICARIUS_ROOT>/modules/3D_phase2/inprocess/run_<stamp>_<run_id>_test/, and
    whatever run_phase2.py writes. Exit code: run_phase2.py's, or 3 when the
    tool refuses (before anything is copied, moved or minted when the
    settings or parameters are at fault or a real turn holds the
    transect), or 5 when a hard-linked frame's
    inode, size or modification time changed. A change in a frame's link
    count alone (another hard-link copy made or removed meanwhile) is a
    printed warning, not a failure. After the run the tool prints the saved
    psx size against psx.upload_cap_gb (over the cap, the driver's test
    deposit, scripts/deposit_voyager2_output.py, refuses it without
    --allow-large-psx) and the Shelf name the test deposit gives the output,
    <SITE>_<T#>_3doutput_test_<stamp>, never the real output folder's name.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

import locations  # noqa: E402
import metashape_procs  # noqa: E402
import params as params_mod  # noqa: E402
import registry_client  # noqa: E402
import run_state  # noqa: E402
import space_check  # noqa: E402

AST = timezone(timedelta(hours=-4))
STAMP = "%Y%m%d-%H%M%S"
FRAMES = "frames"
COPY_RECORD = "copy_record.json"
INODE_RECORD = "frames_inode_record.txt"
# The small files a test copy takes besides the psx bundle (spec A1.10 item 3); nothing else is copied.
COPY_FILES = ("status.csv", "analysis_params.yaml")
COPY_FOLDERS = ("reports",)
SETTINGS_REL = ("_METADATA", "3d", "manual_edit", "settings.json")
SETTING_KEYS = {"scale_error_max_mm": "--limit-scale-mm", "scale_error_max_percent": "--limit-scale-pct",
                "align_spread_max_mm": "--limit-spread-mm", "saved_at": "--settings-saved-at",
                "saved_by": "--settings-saved-by"}
EXIT_REFUSED = 3
EXIT_FRAMES_CHANGED = 5
GB = 1_000_000_000
PSX_SUBDIR = "psx"
DEPOSIT_TOOL = "scripts/deposit_voyager2_output.py"
ALLOW_LARGE_PSX_FLAG = "--allow-large-psx"


class ToolRefusal(RuntimeError):
    """The test run cannot start; the message says why."""


def build_parser() -> argparse.ArgumentParser:
    """The command line."""
    p = argparse.ArgumentParser(description="Run VOYAGER 2 on a test copy on the Voyager 2 stage.")
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--copy-from", help="processing folder to copy (psx bundle copied, frames hard-linked)")
    source.add_argument("--adopt", help="a copy at the top of the stage, moved into a test_<stamp> folder")
    source.add_argument("--source-folder", help="an existing test copy <stage>/test_<stamp>/<SITE>_<T#>_3D")
    p.add_argument("--ids", default="", help="readable ids, comma separated (default: every row of the transect)")
    p.add_argument("--initials", default="LO", help="initials for the run id and the access log")
    p.add_argument("--params-file", default="", help="voyagerparams version file with a voyager2 block")
    p.add_argument("--settings-file", default="", help="the manual edit settings recorded on disk")
    p.add_argument("--force", action="store_true", help="rebuild every product")
    p.add_argument("--gpu", action="store_true", help="let Metashape use the cards the parameters name")
    return p


def recorded_limits(path: Path) -> list:
    """The limit flags from the manual edit settings as recorded; refuse a missing key (never a default)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ToolRefusal(f"the manual edit settings at {path} cannot be read: {exc}") from exc
    missing = [k for k in SETTING_KEYS if data.get(k) in (None, "")]
    if missing:
        raise ToolRefusal(f"the manual edit settings at {path} do not record {', '.join(missing)}")
    flags = []
    for key, flag in SETTING_KEYS.items():
        flags += [flag, str(data[key])]
    return flags


def inode_record(frames: Path) -> list:
    """One line per frame file: inode, link count, size, modification time in ns, path (links never followed)."""
    lines = []
    for root, dirs, files in os.walk(frames):
        dirs.sort()
        for name in sorted(files):
            path = os.path.join(root, name)
            st = os.lstat(path)
            lines.append(f"{st.st_ino} {st.st_nlink} {st.st_size} {st.st_mtime_ns} {path}")
    return lines


def frame_changes(before: list, after: list) -> tuple:
    """(changed, relinked) between two inode records.

    `changed` lists the paths whose inode, size or modification time
    differs, or that appeared or went: a frame the run altered. `relinked`
    lists the paths whose link count alone changed, which another hard-link
    copy made or removed meanwhile causes; it is reported, never a failure.
    """
    def parse(lines):
        """{path: (inode, size, mtime_ns, links)} from record lines."""
        out = {}
        for line in lines:
            ino, links, size, mtime, path = line.split(" ", 4)
            out[path] = (ino, size, mtime, links)
        return out
    old, new = parse(before), parse(after)
    changed = sorted(p for p in set(old) | set(new) if p not in old or p not in new or old[p][:3] != new[p][:3])
    relinked = sorted(p for p in set(old) & set(new) if old[p][:3] == new[p][:3] and old[p][3] != new[p][3])
    return changed, relinked


def _copy_entries(source: Path, psx: Path) -> list:
    """The entries of a processing folder a test copy duplicates: the psx, its bundle and the small files."""
    names = [psx.name, psx.stem + locations.FILES_SUFFIX, *COPY_FILES, *COPY_FOLDERS]
    return [source / n for n in names if (source / n).exists() and not (source / n).is_symlink()]


def bytes_to_copy(source: Path, psx: Path) -> int:
    """Bytes of everything the copy duplicates (frames are hard-linked and take no room)."""
    total = 0
    for entry in _copy_entries(source, psx):
        if entry.is_file():
            total += entry.stat().st_size
            continue
        for root, _dirs, files in os.walk(entry):
            total += sum(os.lstat(os.path.join(root, f)).st_size for f in files)
    return total


def folder_bytes(folder: Path) -> int:
    """Bytes of every file under a folder, links never followed; 0 for a missing folder."""
    total = 0
    for root, _dirs, files in os.walk(folder):
        total += sum(os.lstat(os.path.join(root, f)).st_size for f in files)
    return total


def psx_report(output: Path, cap_gb: float) -> tuple:
    """(the line to print, over the cap) for the saved Voyager 2 psx in <output>/psx/.

    Parameters:
        output: the run's output folder <SITE>_<T#>_3doutput.
        cap_gb: psx.upload_cap_gb from the run's parameters.
    """
    folder = output / PSX_SUBDIR
    if not folder.is_dir():
        return f"VOYAGER 2 test run: no Voyager 2 psx was saved in {folder}.", False
    size = folder_bytes(folder)
    if size > cap_gb * GB:
        return (f"VOYAGER 2 test run: the saved psx in {folder} is {size / GB:,.1f} GB, over the {cap_gb:g} GB upload "
                f"cap (psx.upload_cap_gb); {DEPOSIT_TOOL} refuses to upload it without {ALLOW_LARGE_PSX_FLAG}."), True
    return (f"VOYAGER 2 test run: the saved psx in {folder} is {size / GB:,.1f} GB, within the {cap_gb:g} GB upload "
            f"cap."), False


def deposit_line(copy: Path) -> str:
    """The line naming where the test deposit puts this copy's output on the Shelf.

    The name is the shared test name (naming3d.test_output_folder_name, the
    copy's own test_<stamp>), never the real <SITE>_<T#>_3doutput a real turn
    uses (registry decision record 0011).
    """
    site, transect = locations.site_transect(copy)
    name = registry_client.naming().test_output_folder_name(site, transect, copy.parent.name)
    return (f"VOYAGER 2 test run: {DEPOSIT_TOOL} --test-run deposits this output as {name} beside {copy.name} "
            "on the Shelf.")


def refuse_if_open(psx: Path) -> None:
    """Refuse while a running Metashape may hold the psx; a lock left by an ended session is no obstacle.

    A left-behind lock on the source is never removed here: the source may
    be the Edit bench, which Voyager 2 never writes.
    """
    lock = locations.metashape_lock(psx)
    if os.path.lexists(lock):
        holder = metashape_procs.lock_holder(lock)
        if holder is not None:
            raise ToolRefusal(f"{psx} is open in Metashape (process {holder}); copy it once it is saved and closed")


def make_copy(source: Path, stage: Path, floor: int, estimate: int) -> Path:
    """Copy the psx bundle and small files, hard-link frames/, into <stage>/test_<stamp>/<name>."""
    locations.site_transect(source)
    psx = locations.the_psx(source)
    refuse_if_open(psx)
    need = bytes_to_copy(source, psx)
    space_check.require_free(stage, need + estimate, floor, f"the test copy of {source.name}")
    target = stage / f"test_{datetime.now(AST).strftime(STAMP)}" / source.name
    target.mkdir(parents=True)
    for entry in _copy_entries(source, psx):
        subprocess.run(["cp", "-a", "--", str(entry), str(target / entry.name)], check=True,
                       stdin=subprocess.DEVNULL)
    if (source / FRAMES).is_dir():
        subprocess.run(["cp", "-al", "--", str(source / FRAMES), str(target / FRAMES)], check=True,
                       stdin=subprocess.DEVNULL)
    lock = locations.metashape_lock(target / psx.name)
    if os.path.lexists(lock):
        lock.unlink()
    return target


def adopt(folder: Path, stage: Path) -> Path:
    """Move a copy sitting directly in the stage root into a fresh test_<stamp> folder (a rename, same disk)."""
    folder = Path(os.path.normpath(os.path.abspath(folder)))
    if folder.parent != stage or folder.is_symlink() or not folder.is_dir():
        raise ToolRefusal(f"--adopt takes a folder directly inside {stage}, got {folder}")
    locations.site_transect(folder)
    refuse_if_open(locations.the_psx(folder))
    target = stage / f"test_{datetime.now(AST).strftime(STAMP)}" / folder.name
    target.parent.mkdir()
    folder.rename(target)
    return target


def refuse_if_real_turn(ids: list) -> None:
    """Refuse while a real Voyager 2 turn reserves any of `ids` or reads step 2 running on it."""
    holding = registry_client.real_turn_holding(ids)
    if holding:
        raise ToolRefusal(f"{holding}; a test run waits until that real turn has finished or been released")


def transect_ids(site: str, transect: str, include_left_out: bool = False) -> list:
    """Readable ids of every row of a transect that is switched on for processing.

    A timepoint an admin set aside (or whose lifted mark no Mark done has
    checked) is left out unless `include_left_out` is true; the real-turn
    check wants every row, because a reservation does not care about a mark.
    """
    ids = [r["readable_id"] for r in registry_client.rows_for(site=site, transect=transect)
           if r.get("process") == "true"]
    return ids if include_left_out else usable_ids(ids)


def usable_ids(ids: list) -> list:
    """`ids` without the left-out timepoints, order kept; the left-out ones are named on the console.

    Raises:
        ToolRefusal: when ids were given and every one of them is left out.
    """
    left = registry_client.left_out_ids(ids) if ids else {}
    for rid, state in left.items():
        print(f"{rid} is {registry_client.left_out_phrase(state)}; the test run leaves it out", flush=True)
    kept = [rid for rid in ids if rid not in left]
    if ids and not kept:
        raise ToolRefusal(f"every timepoint named is left out ({', '.join(left)}), so there is nothing to test")
    return kept


def run_id(ids: list, initials: str) -> str:
    """TCRMP_V2TEST_{d}{mon}{yy}_{initials}_{site}{transect number}_{first}-{last}, for example ..._MRS1_23ann-25pbl."""
    naming = registry_client.naming()
    ordered = sorted(ids, key=naming.sort_key)
    first, last = naming.id_parts(ordered[0]), naming.id_parts(ordered[-1])
    now = datetime.now(AST)

    def short(parts: dict) -> str:
        """Two-digit year and season token, for example 23ann or 25pbl."""
        return f"{str(parts['year'])[2:]}{parts['token'].lstrip('_')}"

    return (f"TCRMP_V2TEST_{now.day}{now.strftime('%b').lower()}{now.strftime('%y')}_{initials}_"
            f"{first['site']}{first['transect'][1:]}_{short(first)}-{short(last)}")


def mint_run_dir(rid: str, processing: Path) -> Path:
    """<run root>/run_<stamp>_<run id>_test/ with a project.json stub."""
    folder = locations.run_root() / f"run_{datetime.now(AST).strftime(STAMP)}_{rid}_test"
    folder.mkdir(parents=True)
    stub = run_state.stub(str(folder), f"{processing.name} Voyager 2 test run", str(processing))
    (folder / "project.json").write_text(json.dumps(stub, indent=2) + "\n", encoding="utf-8")
    return folder


def prepare(args) -> tuple:
    """Read the limits, then resolve the copy, the ids, the run id and the run folder.

    The settings and parameters are read before anything is copied, moved
    or minted, so a refusal on them leaves no side effect.

    Returns:
        (copy, test_source, ids, run id, run folder, limit flags, psx upload cap in GB).
    """
    settings = Path(args.settings_file) if args.settings_file else locations.vicarius_root().joinpath(*SETTINGS_REL)
    limits = recorded_limits(settings)
    stage = locations.stage_root()
    values, _version = params_mod.load(args.params_file or None)
    floor = int(values["min_free_disk_gb"] * GB)
    registry_client.configure(test_run=True)
    if args.copy_from:
        test_source = Path(args.copy_from).resolve()
        rows_site_transect = locations.site_transect(test_source)
        ids = usable_ids([i for i in args.ids.split(",") if i]) or transect_ids(*rows_site_transect)
        refuse_if_real_turn(transect_ids(*rows_site_transect, include_left_out=True) + ids)
        copy = make_copy(test_source, stage, floor, params_mod.run_estimate_bytes(values, len(ids)))
    else:
        site, transect = locations.site_transect(Path(args.adopt or args.source_folder))
        ids = usable_ids([i for i in args.ids.split(",") if i]) or transect_ids(site, transect)
        refuse_if_real_turn(transect_ids(site, transect, include_left_out=True) + ids)
        copy = adopt(Path(args.adopt), stage) if args.adopt else locations.validate_test_source(args.source_folder, stage)
        record = copy.parent / COPY_RECORD
        test_source = Path(json.loads(record.read_text())["source"]) if record.exists() else copy
    if not ids:
        raise ToolRefusal(f"the registry has no rows for {copy.name}")
    rid = run_id(ids, args.initials)
    record = copy.parent / COPY_RECORD
    if not record.exists():
        record.write_text(json.dumps({"source": str(test_source), "made_at": run_state.ast_stamp(),
                                      "copy": str(copy)}, indent=2) + "\n", encoding="utf-8")
    return copy, test_source, ids, rid, mint_run_dir(rid, copy), limits, values["psx"]["upload_cap_gb"]


def main(argv=None) -> int:
    """Prepare, record the frames, run run_phase2.py, compare the frames and say the psx size afterwards."""
    args = build_parser().parse_args(argv)
    try:
        copy, test_source, ids, rid, run_dir, limits, cap_gb = prepare(args)
    except (ToolRefusal, locations.LocationError, params_mod.ParamsError, space_check.SpaceShort,
            registry_client.RegistryUnavailable, KeyError, OSError, subprocess.CalledProcessError) as exc:
        print(f"VOYAGER 2 test run refused: {exc}", file=sys.stderr)
        return EXIT_REFUSED
    frames = copy / FRAMES
    before = inode_record(frames) if frames.is_dir() else []
    (copy.parent / INODE_RECORD).write_text("\n".join(before) + "\n", encoding="utf-8")
    cmd = [sys.executable, str(SRC / "run_phase2.py"), "--test-run", "--source-folder", str(copy),
           "--test-source", str(test_source), "--run-dir", str(run_dir), "--ids", ",".join(ids),
           "--run-id", rid, "--initials", args.initials, "--purpose", f"Voyager 2 test run {rid}", "--yes", *limits]
    cmd += ["--params-file", args.params_file] if args.params_file else []
    cmd += ["--force"] if args.force else []
    cmd += [] if args.gpu else ["--cpu-only"]
    print("Running: " + " ".join(cmd), flush=True)
    code = subprocess.run(cmd, check=False, stdin=subprocess.DEVNULL).returncode
    after = inode_record(frames) if frames.is_dir() else []
    changed, relinked = frame_changes(before, after)
    line, over = psx_report(locations.output_folder(copy), cap_gb)
    print(line, file=sys.stderr if over else sys.stdout, flush=True)
    print(deposit_line(copy), flush=True)
    if relinked:
        print(f"VOYAGER 2 test run: {len(relinked)} frames gained or lost a hard link during the run (another "
              f"copy made or removed); their bytes are unchanged, first {relinked[:3]}", file=sys.stderr)
    if changed:
        print(f"VOYAGER 2 test run: {len(changed)} frame records changed, first {changed[:5]}; "
              f"the hard-linked frames are shared with {test_source}", file=sys.stderr)
        return EXIT_FRAMES_CHANGED
    print(f"Frames unchanged ({len(before)} files). Run folder {run_dir}; exit {code}")
    return code


if __name__ == "__main__":
    sys.exit(main())
