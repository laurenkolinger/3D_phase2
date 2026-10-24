# 3D_phase2 (VOYAGER 2): glossary

Last updated: 2026-09-27 (LO)

The vocabulary of Voyager 2. Terms every module shares are in `/mnt/rip/vicarius_drive/CONTEXT.md`; the TCRMP 3D registry's own terms (readable id, processing folder, row facts, processing lock) are in `/mnt/rip/vicarius_drive/vicarius/_METADATA/3d/CONTEXT.md`. Format rules: `/mnt/rip/vicarius_drive/docs/agents/domain.md`.

## Language

**Output folder**:
The folder `{SITE}_{T#}_3doutput` beside a transect's processing folder that holds every delivered product of every timepoint; named for the transect, created once, never renamed.
_Avoid_: output dir, _3doutput folder, deliverables folder

**Working copy**:
The local copy of a processing folder Voyager 2 opens writable and saves while it works (the driver's pull-back or a test copy); disposable, never deposited, and never the Edit bench original.
_Avoid_: disposable copy, scratch psx

**Test copy**:
A working copy at `<Voyager 2 stage>/test_<YYYYMMDD-HHMMSS>/{SITE}_{T#}_3D`, made with its frames hard-linked; a run on it writes only row facts.
_Avoid_: spike copy

**Shared frame**:
The rectangle in the chunk world frame, seen from above, that is the union of every timepoint's DEM footprint; every orthomosaic and DEM of the transect is exported over it, snapped outward to its own pixel size.
_Avoid_: shared grid (there is one frame but one pixel grid per timepoint unless a fixed resolution is set), union extent

**Native resolution**:
The orthomosaic pixel size Metashape chooses for a chunk when asked for resolution 0, set by the cameras' ground resolution; Voyager 2 exports at exactly that size unless `orthomosaic.resolution_mm` fixes one.
_Avoid_: full res (in prose), max resolution

**Markers CSV**:
`markers/<id>_markers.csv`: every Metashape marker of a timepoint with its chunk and world coordinates and its pixel in that timepoint's orthomosaic, for VIGIL.

**Alignment spread**:
The mean distance, in mm, between a timepoint's alignment markers and the markers of the same label on the reference timepoint (the last one chronologically), from world coordinates; recorded, never judged.
_Avoid_: alignment error, RMSE

**VIGIL manifest**:
`vigil_manifest.json` at the top of the output folder, schema 1.2.0: the file VIGIL's project creation reads to build a study from the orthomosaics. Every timepoint names the run that built it, and a manifest never mixes run kinds.

**Run kind**:
`driver` for a real run the driver launched on a pulled-back copy, `test` for a run on a test copy; a test run never writes a registry column, writes its facts to the `voyager2_test` section, and goes to the Shelf as `{SITE}_{T#}_3doutput_test_{YYYYMMDD-HHMMSS}`.

**Chunk result**:
`logs/step2_results/<id>.json`: every number and file a timepoint's products produced, which the tally reads and a resumed run checks before reusing a product.
