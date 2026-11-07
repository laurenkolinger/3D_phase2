# 3D_phase2 (VOYAGER 2): glossary

Last updated: 2026-11-05 (LO)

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

**Own extent**:
The area one timepoint's DEM or orthomosaic covers in the chunk world frame, seen from above: exactly the grid Metashape built for that timepoint, as the world file of its export records it (left, top, right, bottom, and the pixel size). Voyager 2 never pads, crops or resamples a raster to another timepoint's area; where timepoints overlap is decided in VIGIL.
_Avoid_: shared frame (the union rectangle earlier Voyager 2 runs padded every raster to), union extent

**Native resolution**:
The orthomosaic pixel size Metashape chooses for a chunk when asked for resolution 0, set by the cameras' ground resolution; Voyager 2 exports at exactly that size unless `orthomosaic.resolution_mm` fixes one.
_Avoid_: full res (in prose), max resolution

**Preview**:
`previews/<id>_preview.jpg`: an 8-bit picture of a timepoint's orthomosaic at a coarser pixel size, cut to the bounding box of the pixels the model covers, with the `.jgw` world file of the cut.
_Avoid_: thumbnail, quicklook

**Flyover**:
`flyover/<id>_flyover.mp4`: a looping 1920 by 1080, about 80 second video of a timepoint's delivered textured model, rendered through a Blender subprocess (Cycles, CPU only, the model's own texture shown unlit). Seven beats: start top-down on the whole model, orbit down to reef eye level (a descending spiral, the reef always in view), traverse the model's full length at reef eye level looking along and down onto it (always from the model's own lower long-axis coordinate toward the higher one, the one rule every survey follows the same way), fly back up, a second top-down pass along the length, one full orbit around the whole model at an oblique angle, and an eased zoom back to the exact start pose so the file loops; the model's underside and back are never seen. A label bar on every frame (site, transect, survey date, the TCRMP period in words), a scale bar only while the camera is top-down. When the delivered model cannot be read, a heightfield built from the DEM and draped with the orthomosaic stands in instead, with the same camera path (`docs/adr/0009`). Switched off by default (`flyover.enabled`) until Lauren approves the trial look; a failure is a note, never a failed timepoint. `docs/adr/0005` records the 2D pan and zoom this replaced.
_Avoid_: preview video, render, animation

**Sketchfab copy**:
`sketchfab/<id>/<id>_sketchfab.zip`: a decimated, re-textured copy of a timepoint's delivered, colour-corrected model, built with Metashape's own Python API (never Blender, `docs/adr/0007`) in a temporary chunk: model A is the delivered OBJ, model B is a decimated copy of A whose new UV page is textured by baking A's own corrected pixels, never the photos (a build from the photos would undo the colour correction). The colour check renders A and B from matching views (straight down, plus two obliques along the survey's own length) and compares the rendered pixels (`docs/adr/0008`); a failed check, like every other failure of this step, is a note, never a failed timepoint. The automatic per-survey step is switched off by default (`sketchfab.enabled`); the Sketchfab API token is in the keyring (entry `sketchfab_token`). Publishing (`Chunk.publishData`, inside Metashape) and finding the uploaded model's page link are two separate steps, because Metashape's own Python has no `ssl` module and cannot make the `https://` call the lookup needs: the lookup runs afterward in ordinary Python (`src/sketchfab_lookup.py`), called by whichever caller just published once Metashape has exited, or later by `tools/sketchfab_publish.py --resolve-links` for a survey whose link has not caught up yet. `tools/sketchfab_publish.py`, the retroactive tool for a survey Voyager 2 already finished, publishes survey by survey for now.
_Avoid_: web model, low-poly export, Sketchfab upload (the file and the upload are the same step)

**Voyager 2 settings**:
`voyager2_settings.yaml` at the top of the output folder: the run, the parameter version it used (a voyagerparams `voyager2` version such as v1.0.0, or `module-defaults`), the file the parameters came from, the limits, the compute, and the whole `voyager2:` parameter set, which loads back as a version file. Voyager 1's `analysis_params.yaml` sits beside it unchanged.
_Avoid_: params copy, analysis params (that is Voyager 1's file)

**Markers CSV**:
`markers/<id>_markers.csv`: every Metashape marker of a timepoint with its chunk and world coordinates and its pixel in that timepoint's orthomosaic, for VIGIL.

**Alignment spread**:
The mean distance, in mm, between a timepoint's alignment markers and the markers of the same label on the reference timepoint (the last one chronologically), from world coordinates; recorded, never judged.
_Avoid_: alignment error, RMSE

**VIGIL manifest**:
`vigil_manifest.json` at the top of the output folder, schema 2.0.0: the file VIGIL's project creation reads to build a study from the orthomosaics. Every timepoint carries its own extent and pixel size and names the run that built it, and a manifest never mixes run kinds or merges with a schema 1 manifest of the shared frame.

**Run kind**:
`driver` for a real run the driver launched on a pulled-back copy, `test` for a run on a test copy; a test run never writes a registry column, writes its facts to the `voyager2_test` section, and goes to the Shelf as `{SITE}_{T#}_3doutput_test_{YYYYMMDD-HHMMSS}`.

**Chunk result**:
`logs/step2_results/<id>.json`: every number and file a timepoint's products produced, which the tally reads and a resumed run checks before reusing a product.

**Progress file**:
`~/.local/state/vicarius/voyager2/<run id>__<SITE>_<T#>.progress.json`, off the synced drive: the latest stage and percent per chunk during one live turn, written at most every 30 seconds by a throttled callback on the DEM rebuild, the orthomosaic build and the model export, plus a guaranteed tick at 100 percent. Named for the run id and the transect together, since a driver batch gives every turn the same run id; `project.json` in the run folder never carries the percent and changes only on a stage or chunk change.
_Avoid_: progress bar, live status (the file, not a widget)
