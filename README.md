# 3D phase 2 (`3D_phase2`)

Scales and exports the draft reconstructions from Phase 1: it auto-scales each 3D model against its coded targets, then exports hi-poly and lo-poly meshes, orthomosaics, reports, and a final project, for a reef survey operator finishing the photogrammetry pipeline.

- Tags: 3D | Version: 0.2.0 | Status: active | Owner: Lauren K Olinger
- Repo: `vicarius/modules/3D_phase2/github_repo` (upstream project https://github.com/laurenkolinger/3D_vicarius) | Related studies: S2_3D_structure

## What it does and why it exists

3D_phase2 is the second half of the VICARIUS reef photogrammetry pipeline. It takes the Phase 1 project workspace after a person has straightened and cropped every model by hand in the Metashape GUI, and it drives a headless Metashape to finish two jobs. Step 2 scales each reconstruction to true metric size by detecting the coded targets in the scene, adding scale bars of known length, applying the transform, and checking the residual scale error. Step 3 exports each scaled model as a high-polygon OBJ and a decimated low-polygon OBJ, builds an orthomosaic, writes Metashape PDF reports, saves a per-model project, and moves the source frames into the output tree.

The module exists because Phase 1 stops at unscaled draft reconstructions. A draft model has correct geometry but arbitrary size, so no distance measured on it is meaningful until step 2 scales it. Downstream segmentation also needs standardized exports, and a working Metashape chunk does not serve it. Step 2 supplies the scale and step 3 supplies the exports, so the workspace leaves this module ready for measurement and for the reef point segmentation stage.

An operator runs 3D_phase2 once per field collection, after Phase 1 has completed cleanly and after the mandatory manual straighten-and-crop pass in the desktop GUI. The run is long. A single run takes an estimated 1 to 12 hours depending on the number and size of the models, so the module launches only as a terminal run and never as an in-browser stream tied to a tab. The run also tolerates interruption: step 2 skips models already scaled and step 3 skips models already exported, so re-running the same workspace resumes the earlier work and does not repeat it.

Two design choices reflect real incidents. Version 0.2.0 rebuilt step 2 to iterate from the tracking CSV instead of the directory listing, take the shared project lock, and finish with a completeness sweep, after the 2026-05 FLC T6 incident in which two runs raced on one project and left a row in an unrecoverable state. The failure-recovery path stays deliberately manual: the operator fixes a model that fails automatic scaling by hand in the Metashape GUI, marks it back to PASS in the tracking CSV, and the next run picks it up.

## Where it sits in the pipeline

The VICARIUS survey chain runs bag_metashape_export -> 3D_phase1 -> 3D_phase2 -> reef_point_seg. This module is the second Metashape stage in that chain.

Upstream, 3D_phase2 consumes the project workspace that 3D_phase1 produces: the draft Metashape projects under `processing/psxraw/`, the shared `analysis_params.yaml`, the `status_{PROJECT_NAME}.csv` tracking file, and the Python 3.9 virtual environment that Phase 1 built at `.venv/`. Between the two phases sits a manual gate. A person opens each project in the Metashape GUI and straightens and crops every model. This module starts only on a workspace that went through Phase 1, and it can only scale models the operator has finished.

Downstream, the direct consumer is the reef point segmentation work in the survey chain, which reads the scaled orthomosaics and models this module exports. The handoff between Phase 1 and Phase 2 is the workspace plus the shared tracking CSV. Phase 1 writes the Step 0 and Step 1 columns; Phase 2 reads the Step 1 columns and writes the `Scale`, `Scale Error (m)`, `Step 2 complete`, `Step 3 complete`, `Step 3 processing time`, and `Cameras Removed` columns.

## Inputs

The module takes one input: the Phase 1 project workspace directory. The runner validates it at startup and stops the run when a required piece is missing.

| Input | Type | Formats | Required | What it is |
|-------|------|---------|----------|------------|
| project_directory | directory | `.psx`, `.yaml`, `.csv` | yes | The Phase 1 project workspace. It holds the draft Metashape projects, the shared `analysis_params.yaml`, and the tracking CSV. This directory is both the input and the output: step 3 writes results into `output/` inside it. |

The startup check in `validate_project_dir` requires four things to be present: the `processing/psxraw/` directory, at least one `.psx` file inside it, an `analysis_params.yaml` file in the workspace root, and exactly one `status_*.csv` tracking file in the workspace root. Beyond those checked items, the step scripts run under Metashape with `PYTHONPATH` pointed at `<project>/.venv/lib/python3.9/site-packages`, so the Python 3.9 virtual environment that Phase 1 built must also be present for PyYAML and pandas to import.

Required workspace contents:

    ${project_dir}/
      analysis_params.yaml                 # shared params file, seeded by Phase 1
      status_{PROJECT_NAME}.csv            # tracking CSV; exactly one status_*.csv
      .venv/                               # Python 3.9 venv built by Phase 1
      processing/
        psxraw/                            # draft Metashape projects from Phase 1
          *.psx
        frames/{MODEL_ID}/                 # extracted frames, one directory per model

`PROJECT_NAME` is the workspace directory name. `MODEL_ID` is the per-model identifier, which equals the Metashape chunk label.

## Parameters

These five parameters are the whole parameter surface the UI shows, because `module.yaml` sets `ui.params_writethrough: true`. On launch the runner overlays each value into the project `analysis_params.yaml` at the dotted key given by its `analysis_path`, and leaves the parameters of every other phase untouched. The "What it controls" column is the tooltip text shown in the UI.

| Parameter | Type | Default | What it controls |
|-----------|------|---------|------------------|
| scale_error_threshold | float | 0.05 | Maximum acceptable scale error in meters. A model scales to PASS when the average scale-bar error is below this value and to FAIL otherwise. 0.05 (50 mm) is generous for initial testing; about 0.009 (9 mm) is typical production. |
| decimation_factor | integer | 10 | Low-poly decimation factor. Step 3 decimates the low-poly mesh to `hipoly_faces // decimation_factor` faces, so 10 keeps about 10 percent of the hi-poly face count. |
| enable_texture_gpu | boolean | false | Whether step 3 uses the GPU to rebuild the low-poly texture. GPU texturing is faster but can exhaust VRAM on low-memory cards, so the default builds the texture on the CPU. |
| enable_orthomosaic_gpu | boolean | true | Whether step 3 uses the GPU to build the orthomosaic. This is usually safe and much faster than the CPU path. |
| ortho_tile_size | float | 1.0 | Edge length in meters of each square block in the tiled orthomosaic. Step 3 converts it to a pixel block size using the native orthomosaic resolution at export time. |

Deeper knobs live in `analysis_params.yaml` under `processing.model_processing`, and the most important of these is the scale-bar definition. Step 2 reads `scale_bars` to know which detected markers form each bar and how far apart they are:

```yaml
processing:
  model_processing:
    scale_bars:
      - start_marker: "target 1000"
        end_marker: "target 1010"
        distance: 0.75            # meters
      - start_marker: "target 1020"
        end_marker: "target 1030"
        distance: 0.75
    remove_unlisted_markers: true
    orthomosaic:
      resolution: 0               # 0 = native orthomosaic resolution
      export_resolution: 0        # 0 = native orthomosaic resolution
      blending_mode: "MosaicBlending"
      compression: "LZW"          # None, LZW, JPEG, or Packbits
```

Step 2 detects Metashape 20-bit circular coded targets and matches them by label. When the targets in a survey do not use these canonical numeric IDs, edit `start_marker` and `end_marker` to the labels Metashape prints during detection.

## Outputs and data-dictionary entries

Every output lands under `output/` inside the project workspace (`${project_dir}`). The data dictionary catalogs five datasets. `MODEL_ID` is the model identifier, equal to the Metashape chunk label.

| Output dataset | Path template | Descriptor | What it is |
|----------------|---------------|------------|------------|
| 3D_phase2_hipoly_models | `${project_dir}/output/models/{MODEL_ID}/{MODEL_ID}_hipoly.obj` | [3D_phase2_hipoly_models](../../../_METADATA/dictionary/datasets/3D_phase2_hipoly_models.yaml) | The full-resolution mesh from Phase 1, scaled to true meters, written as an ASCII Wavefront OBJ. It carries UV coordinates, per-vertex normals, and vertex colors, and ships with a companion `.mtl` material file and a TIFF diffuse texture in the same directory. Coordinates use a local Cartesian system in meters. The mesh carries no georeference. |
| 3D_phase2_lopoly_models | `${project_dir}/output/models/{MODEL_ID}/{MODEL_ID}_lopoly.obj` | [3D_phase2_lopoly_models](../../../_METADATA/dictionary/datasets/3D_phase2_lopoly_models.yaml) | The decimated mesh, an ASCII Wavefront OBJ built by copying the scaled hi-poly chunk, decimating to `hipoly_faces // decimation_factor` faces, reducing camera overlap, and rebuilding the UV mapping and texture. It ships with a companion `.mtl` file and a rebuilt TIFF texture. Same local metric coordinates as the hi-poly. |
| 3D_phase2_orthomosaics | `${project_dir}/output/orthomosaics/{MODEL_ID}/{MODEL_ID}_full.tif` | [3D_phase2_orthomosaics](../../../_METADATA/dictionary/datasets/3D_phase2_orthomosaics.yaml) | Two top-down orthomosaic rasters built from the low-poly chunk: a single full-extent file `{MODEL_ID}_full.tif` and a tiled file `{MODEL_ID}.tif` with blocks that Metashape auto-suffixes. Both are BigTIFF, internally tiled, with overviews, LZW-compressed by default, RGB plus an alpha band, with a companion `.tfw` world file. Ground resolution follows the native orthomosaic sampling by default. |
| 3D_phase2_reports | `${project_dir}/output/reports/{MODEL_ID}_{hipoly\|lopoly}.pdf` | [3D_phase2_reports](../../../_METADATA/dictionary/datasets/3D_phase2_reports.yaml) | Two Metashape processing reports per model, written flat to `output/reports/`: `{MODEL_ID}_hipoly.pdf` titled "{MODEL_ID} - High Poly" and `{MODEL_ID}_lopoly.pdf` titled "{MODEL_ID} - Low Poly". Each is the standard multi-page Metashape survey report with page numbers and system info. |
| 3D_phase2_output_psx | `${project_dir}/output/psx/{MODEL_ID}.psx` | [3D_phase2_output_psx](../../../_METADATA/dictionary/datasets/3D_phase2_output_psx.yaml) | The final Metashape project for the model, filtered to exactly two chunks: the scaled hi-poly chunk and its `{MODEL_ID}_lopoly` counterpart. The `.psx` is an XML pointer next to a `{MODEL_ID}.files/` bundle. After export, step 3 relinks each camera photo path to the moved frames under `output/frames/{MODEL_ID}/`. |

Two more directories under `output/` are side effects with no catalogued descriptor. The moved frames land in `output/frames/{MODEL_ID}/`, shifted from `processing/frames/{label}/` after export. The per-step logs land in `output/logs/`, written as `step2_autoscale_{PROJECT_NAME}_{TIMESTAMP}.log` and `step3_dual_export_{PROJECT_NAME}_{TIMESTAMP}.log`, where `TIMESTAMP` is the step start time in `YYYYMMDD_HHMMSS`.

Full output layout:

    ${project_dir}/output/
      models/{MODEL_ID}/
        {MODEL_ID}_hipoly.obj   (+ .mtl + TIFF texture)
        {MODEL_ID}_lopoly.obj   (+ .mtl + TIFF texture)
      orthomosaics/{MODEL_ID}/
        {MODEL_ID}_full.tif      # single full-extent orthomosaic
        {MODEL_ID}.tif           # tiled; Metashape auto-suffixes the tile files
      reports/
        {MODEL_ID}_hipoly.pdf
        {MODEL_ID}_lopoly.pdf
      psx/
        {MODEL_ID}.psx           # bundles the hi-poly + lo-poly chunks for this model
      frames/{MODEL_ID}/         # moved from processing/frames/, camera paths relinked
      logs/                      # per-step log files

### Tracking CSV state machine

Progress lives in the `Scale` column of the tracking CSV. Step 2 writes it, and step 3 advances it to DONE.

| Value | Set by | Meaning | Recovery |
|-------|--------|---------|----------|
| `PASS` | step 2 | Scaled inside the error threshold. | Step 3 exports it next, then sets it to DONE. |
| `FAIL` | step 2 | Scaled over the threshold, or step 2 raised while processing it. | Fix the model by hand in the GUI, then set the row to PASS (see below). |
| `MISSING_CHUNK` | step 2 | The recorded PSX exists but holds no chunk with this label. | Re-run Phase 1 for this model into a fresh project. |
| `MISSING_PSX` | step 2 | The recorded PSX path is not on disk. | Re-create the PSX in Phase 1, or fix the recorded path in the row. |
| `DONE` | step 3 | Already exported. | Finished. |
| (empty) | none | Step 2 never touched the row. | The step 2 completeness sweep logs this at ERROR; check the step 2 log. |

Manual fix loop for a FAIL model:

1. Open the model PSX in the Metashape GUI.
2. Check the coded-target detection, reposition markers if needed, add or adjust scale bars with known distances, and apply the scale transform.
3. Save the PSX and close Metashape.
4. Edit the tracking CSV: change the `Scale` value for that model from `FAIL` to `PASS`.
5. Re-run 3D_phase2 on the same workspace. Step 2 skips PASS and DONE models, and step 3 exports the newly-PASS model.

## How to run it

Launch this module through VICARIUS. Do not call `step2.py`, `step3.py`, or `run_phase2.py` directly in normal operation.

### From the UI

1. Bring up the VICARIUS UI on port 5090 (see Resume from cold for the pointer to platform bootstrap), then open the 3D_phase2 module page from the launcher.
2. The module page offers only "Run in terminal" because `module.yaml` sets `ui.run_mode: terminal`. `module.yaml` hides the in-page streaming run on purpose, because a multi-hour Metashape run must not depend on a live browser tab.
3. Fill the fields. Because `ui.hide_input: true`, there is no separate input field. The UI relabels the single directory field "Project directory (from Phase 1)" and maps it to the script `--project` flag. Set it to the Phase 1 workspace. Fill the run purpose and the five parameters above.
4. Click "Run in terminal". The form runs the script non-interactively: the runner maps the field values to CLI flags via `cli.flag_map` so the spawned terminal never prompts. The project directory goes to `--project`, the purpose to `--purpose`, and the runner adds `--yes` to skip the remaining confirmations.
5. Use Pause and Resume when needed, since `module.yaml` sets `ui.supports_pause: true`. Pause finishes the current model, saves, releases the GPU and the step 2 project lock, and stops cleanly. Resume relaunches the module and the idempotent steps continue.
6. For a model that failed automatic scaling, use the "Scaling review" button, which `module.yaml` exposes through `ui.scaling_review: true`. It opens a popup that walks the manual-scaling steps and writes the `Scale` column from FAIL to PASS in this project tracking CSV so the next run exports the model.

The module also appears in the VICARIUS batch queue at `/queue`, so an operator can chain several projects, with per-job Pause, Resume, and Scaling review.

### From the CLI

Prefer the VICARIUS launcher over calling the script by hand:

    vicarius run 3D_phase2 \
      --output /mnt/nas/tcrmp/20241014_FLC/phase1 \
      --purpose "FLC Oct 2024 phase 2 export run"

The launcher forwards the workspace and purpose to the module. It maps the generic `--output` field to the module `--project` flag through `cli.flag_map` (`output_flag: --project`), and adds `--yes`. There is no `--input` flag, because `ui.hide_input` removes it: the project directory is both input and output. Use `vicarius restart 3D_phase2` to relaunch, for example to resume after a pause.

A bare-shell invocation exists for development and recovery. Normal operation uses the VICARIUS launcher, and this bare-shell command is what the launcher runs underneath:

    python src/run_phase2.py \
      --project /mnt/nas/tcrmp/20241014_FLC/phase1 \
      --purpose "FLC Oct 2024 phase 2 export run" \
      --study S2_3D_structure \
      --yes

The real flags are `--project`/`-p`, `--purpose`, `--study`, and `--yes`. With no `--project`, the orchestrator prompts for the workspace. `--purpose` and `--study` suppress the interactive purpose and study prompts, and `--yes` skips the remaining confirmations so the run is hands-free. When `$METASHAPE_PATH` is unset and the built-in search path misses, the orchestrator prompts for the Metashape executable. The bare-shell runner accepts no per-parameter flag: to change the five curated parameters outside the UI, edit them in the project `analysis_params.yaml` before launching.

## How it works inside

`src/run_phase2.py` is the orchestrator. In order, it resolves the project directory, validates the workspace, detects the Metashape executable, reads the tracking CSV and prints a status summary, decides whether step 2 is needed, creates a best-effort VICARIUS provenance run, runs step 2 when models still need scaling, runs step 3 when PASS models exist, and prints a completion summary. It translates a step exit code of 42 into a clean pause and records the run as paused. The runner keeps a paused run distinct from a failed run.

The orchestrator runs each step by shelling out to Metashape, as `metashape -r <step_script> <project_dir>`, with the working directory set to the `github_repo/` root and `PYTHONPATH` set to `<project>/.venv/lib/python3.9/site-packages`. Both step scripts import `src/config.py`, which reads `analysis_params.yaml`, derives the workspace directory names, and creates the `output/` subdirectories on import.

Step 2 (`src/step2.py`) scales the models and is CPU-only. It takes an exclusive `fcntl.flock` on `<project>/.processing.lock`, the same lock Phase 1 step 1 uses, so a running Phase 1 or Phase 2 process for the project blocks the launch and prints the current holder. The tracking CSV drives the loop; the directory listing does not. It reads every row with `Step 1 complete=True` and `Scale` not already PASS or DONE, groups those rows by their recorded PSX path, and opens each PSX once. For each expected chunk it removes small disconnected mesh components, detects Metashape 20-bit circular coded targets, drops markers not named in `scale_bars` when `remove_unlisted_markers` is set, adds the configured scale bars, applies the transform, and measures the average scale error. It writes `Scale=PASS` when the error is below the threshold and `Scale=FAIL` otherwise, and saves the PSX after every model so the saved project matches the row just written. A recorded PSX absent from disk marks the row `MISSING_PSX`; a PSX with no chunk of that label marks it `MISSING_CHUNK`. After the loop processes all PSXs, a completeness sweep re-reads the CSV and logs an ERROR for any `Step 1 complete` row still left with an empty `Scale`.

Step 3 (`src/step3.py`) exports the scaled models. It runs only on chunks at `Scale=PASS` and holds no project lock. It walks every `.psx` under `processing/psxraw/` and, for each PASS chunk, exports the hi-poly OBJ with its texture and a hi-poly PDF report; copies the chunk, decimates the copy to `hipoly_faces // decimation_factor` faces, reduces camera overlap to the `target_overlap` cameras per point (default 3), rebuilds the UV mapping and texture, and exports the lo-poly OBJ and report; builds the orthomosaic from the lo-poly chunk and exports it once as `{MODEL_ID}_full.tif` (single block) and once as the tiled `{MODEL_ID}.tif`; saves a per-model PSX holding just the hi-poly and lo-poly chunks; moves the frames from `processing/frames/{label}/` to `output/frames/{MODEL_ID}/` and relinks every camera photo path to the moved location; and marks the row `Scale=DONE`, `Step 3 complete=True`, and records cameras removed and processing time. Step 3 uses the GPU for the orthomosaic when `enable_orthomosaic_gpu` is set (default true) and builds the low-poly texture on the CPU by default (`enable_texture_gpu` false).

Both steps support a cooperative pause. When a `.pause_requested` sentinel file appears in the workspace root, the step stops at the next safe boundary (after the step updates the tracking CSV and saves the PSX), then exits with code 42, which the orchestrator and the VICARIUS runner record as paused. Re-running resumes, since step 2 skips PASS and DONE models and step 3 skips DONE models.

External software and hardware: Agisoft Metashape Pro 2.1.1 or newer (the box carries 2.2.2 at the default search path), and the project Python 3.9 virtual environment for PyYAML and pandas. `module.yaml` sets `runtime.gpu_required: true`, and the team ran the module on Ubuntu 22.04 and 24.04. Step 2 needs no GPU; step 3 uses the GPU for orthomosaics. Expect 1 to 12 hours per run.

## Gotchas and troubleshooting

- Manual gate before Phase 2. Run this module only after Phase 1 completed cleanly and the operator finished the manual straighten-and-crop pass in the Metashape GUI. A workspace that skipped the manual step produces unusable exports.
- Do not rename the Phase 1 workspace directory. `src/config.py` derives the tracking-file name from the directory name, as `status_{directory-name}.csv`. Renaming the workspace decouples it from the CSV name the steps expect, and step 2 then finds an empty tracking set and does nothing.
- Metashape version and path. The module needs Agisoft Metashape Pro 2.1.1 or newer, since older versions use an incompatible Python API. The built-in search path is `/home/bizon/applications/metashape-pro_2_2_2_amd64/metashape-pro/metashape`. Override it with the `METASHAPE_PATH` environment variable, or let the bare-shell runner prompt for it.
- Project lock. Step 2 holds `<project>/.processing.lock` for its whole run. A launch that reports another 3D step is already running means a live run holds the lock. Only delete the lock file when you are certain no run is active.
- Step 3 concurrency. Step 3 runs without the project lock and walks the PSX directory listing, so nothing prevents a second process touching the project during its multi-hour export window. Treat a project as single-writer while step 3 runs.
- GPU memory during texturing. GPU texturing is faster but can exhaust VRAM on low-memory cards. The default builds the low-poly texture on the CPU (`enable_texture_gpu: false`). Turn it on only on a card with headroom.
- Coded targets only. Step 2 assumes Metashape-native 20-bit circular coded targets. ArUco or AprilTag layouts would require step 2 changes.
- Marker labels. When automatic scaling fails on every model, confirm the `scale_bars` `start_marker` and `end_marker` labels match what Metashape prints during detection. Mismatched labels add no scale bars, which forces FAIL.
- Manual FAIL fix is GUI-only. There is no in-UI way to run or validate the scaling fix itself; the Scaling review button walks the steps and flips the CSV, but the actual re-scaling happens in the Metashape GUI.
- Leftover draft PSX files. Both `output/psx/{MODEL_ID}.psx` and the Phase 1 `processing/psxraw/*.psx` stay on disk after export. Deleting `processing/psxraw/` is only safe once every model is DONE.
- Unreachable DONE branch in step 3. The per-chunk `Scale=DONE` skip branch in step 3 is dead code, because the `Scale != PASS` gate above it returns first. DONE chunks are already filtered out by that gate, so the behavior is correct; the branch just never runs.

## Resume from cold

A person with no prior context can set up, run, and verify this module from the steps below, given two prerequisites already in place: the VICARIUS platform is running, and Metashape Pro is installed and license-activated. This module launches only through the platform, by the UI on port 5090 or by the `vicarius` command-line launcher, and it never launches its step scripts directly. Bringing up the UI on port 5090 and installing the `vicarius` command on `PATH` are platform bootstrap steps. See `vicarius/_DOCS/START_HERE.md` for both. Installing Metashape Pro and activating the license is external commercial setup that Agisoft handles, and this module never performs it. The Environment section below states what the module requires of the Metashape executable and how to point the module at it, and the intended box already meets the Metashape prerequisite with an activated Metashape Pro 2.2.2 at the default search path.

### Environment

The module drives an external Metashape, and each step runs under the Python interpreter bundled with Metashape, with `PYTHONPATH` set to the project virtual environment.

- Metashape Pro. Step 2 and step 3 run as `metashape -r <script> <project>`. Metashape Pro is commercial software sold by Agisoft (agisoft.com), and the module launches it as an external program. The module never downloads, installs, or activates Metashape. On a fresh machine, obtain a Metashape Pro license, version 2.1.1 or newer, from Agisoft, install the program, and activate the license through Agisoft tooling by following the instructions Agisoft supplies with the license. This activation is external commercial setup, the same way the platform bootstrap lives in `vicarius/_DOCS/START_HERE.md`. The intended box already meets this prerequisite: it carries an activated Metashape Pro 2.2.2 at the default search path, so a fresh license step is unnecessary there. `detect_metashape()` checks only that an executable file exists and is runnable; it does not verify the license. It searches in this order: the `METASHAPE_PATH` environment variable, then the built-in default path `/home/bizon/applications/metashape-pro_2_2_2_amd64/metashape-pro/metashape`, then `metashape` on `PATH`, then an interactive prompt. When it finds no executable it raises `Metashape Pro not found`, and the run never starts. An executable that exists but is not activated passes `detect_metashape()` and then fails once Metashape runs a step, because Metashape enforces the license at launch. After install, leave the executable at the default path, point `METASHAPE_PATH` at it, or put it on `PATH`. Confirm the prerequisite by launching the detected executable once: an activated Metashape starts without asking to activate a license. Step 3 requires a working GPU.
- Project virtual environment. Each step runs under the Python interpreter bundled with Metashape, with `PYTHONPATH` set to `<project>/.venv/lib/python3.9/site-packages`, so step 2 and step 3 import PyYAML and pandas from that directory. `run_phase2.py` fixes the `python3.9` segment of that path, so the virtual environment must be a Python 3.9 venv built at `<project>/.venv`. This module does not build the environment; Phase 1 built it, and an inherited workspace that came from a clean Phase 1 run already has it. `validate_project_dir` checks the four required workspace pieces (the `processing/psxraw/` directory, at least one `.psx`, `analysis_params.yaml`, and one `status_*.csv`), and it does not check the venv. A missing, broken, or wrong-Python `.venv` therefore passes startup validation and then fails once Metashape runs a step and the `import yaml` or `import pandas` line raises a `ModuleNotFoundError`.
  - Rebuild the venv when it is absent or wrong. Phase 1 builds it in the `create_venv()` function of `src/run_phase1.py`, and this module ships a `requirements.txt` identical to the one Phase 1 installs, so the same commands reproduce the environment. When a `.venv` is already present but broken or built on the wrong Python, delete it first, because `create_venv()` skips any `<project>/.venv` that already exists and would leave the broken copy in place:

        # <project> is the Phase 1 workspace directory
        rm -rf <project>/.venv                                              # only if a broken venv is present
        python3.9 -m venv <project>/.venv
        <project>/.venv/bin/pip install -r vicarius/modules/3D_phase2/github_repo/requirements.txt

    When `python3.9` is not on `PATH`, `create_venv()` raises `python3.9 not found on PATH`. Install the interpreter first with `sudo apt install python3.9 python3.9-venv python3.9-dev`, then run the venv commands above. Re-running 3D_phase1 on the same workspace rebuilds an absent `.venv` the same way, since `create_venv()` runs during Phase 1 setup, though a `.venv` that already exists is skipped and must be deleted first. Confirm the result with `<project>/.venv/bin/python -c "import yaml, pandas"`, which prints nothing and exits 0 when the environment is good, and confirm that `<project>/.venv/lib/python3.9/site-packages` exists, because that exact path is what the steps put on `PYTHONPATH`.

### Inputs and outputs

The input is the Phase 1 project workspace directory. Everything the module writes lands under `output/` inside that same workspace: `models/{MODEL_ID}/` (hi-poly and lo-poly OBJ plus textures), `orthomosaics/{MODEL_ID}/` (`_full.tif` and tiled `.tif`), `reports/` (hi-poly and lo-poly PDFs), `psx/{MODEL_ID}.psx`, `frames/{MODEL_ID}/` (moved from `processing/frames/`), and `logs/` (per-step logs). The runner writes the provenance run folder separately under the module, at `vicarius/modules/3D_phase2/inprocess/run_{YYYYMMDD_HHMMSS}/`, and symlinks `outputs/project` back to the workspace. Provenance creation is best-effort: when it fails, the run prints a warning and continues.

### Run

Use the VICARIUS launcher, either the UI "Run in terminal" button or the CLI:

    vicarius run 3D_phase2 \
      --output /path/to/phase1/workspace \
      --purpose "why you are running this"

The operator sets the five curated parameters from the UI form, or by editing `analysis_params.yaml` in the workspace before a bare-shell run. To relaunch after a pause, use `vicarius restart 3D_phase2` on the same workspace. The bare-shell equivalent is:

    python src/run_phase2.py \
      --project /path/to/phase1/workspace \
      --purpose "why you are running this" \
      --yes

### Verify success

The run succeeded when all of these hold:

1. The terminal prints the `PHASE 2 COMPLETE` banner and exits with code 0.
2. In `status_{PROJECT_NAME}.csv`, every model that was PASS now shows `Scale=DONE`, `Step 3 complete=True`, and a `Step 3 processing time`. No model that should have exported is left at PASS, and no model shows `MISSING_PSX`, `MISSING_CHUNK`, or an empty `Scale`.
3. Under `output/`, each exported model has `models/{MODEL_ID}/{MODEL_ID}_hipoly.obj` and `_lopoly.obj` with their textures, `orthomosaics/{MODEL_ID}/{MODEL_ID}_full.tif` and the tiled `{MODEL_ID}.tif`, `reports/{MODEL_ID}_hipoly.pdf` and `_lopoly.pdf`, and `psx/{MODEL_ID}.psx`.

When the run was paused, it exits with code 42 and records the run as paused. Relaunch the same module on the same workspace to resume: step 2 skips models already at PASS or DONE, and step 3 skips models already at DONE, so both steps are idempotent at the model level. A model left at FAIL needs the manual fix loop in the Tracking CSV state machine section before it can export.

## Provenance and links

- Repo: `vicarius/modules/3D_phase2/github_repo`. Upstream project: https://github.com/laurenkolinger/3D_vicarius.
- Related studies: S2_3D_structure.
- Related modules: `3D_phase1` (Phase 1 setup and reconstruction, produces this workspace), and the downstream reef point segmentation work in the survey chain.
- Related docs: the 2026-05 FLC T6 incident write-up at `vicarius/_DOCS/archive/incidents/INCIDENT_2026-05_parallel_step1_flc_t6.md`, the module system overview at `vicarius/_DOCS/reference/MODULE_REGISTRY_GUIDE.md`, the top-level catalog at `vicarius/modules/MODULE_REGISTRY.md`, and the platform bootstrap at `vicarius/_DOCS/START_HERE.md`.
- Data-dictionary descriptors:
  - [3D_phase2_hipoly_models](../../../_METADATA/dictionary/datasets/3D_phase2_hipoly_models.yaml)
  - [3D_phase2_lopoly_models](../../../_METADATA/dictionary/datasets/3D_phase2_lopoly_models.yaml)
  - [3D_phase2_orthomosaics](../../../_METADATA/dictionary/datasets/3D_phase2_orthomosaics.yaml)
  - [3D_phase2_reports](../../../_METADATA/dictionary/datasets/3D_phase2_reports.yaml)
  - [3D_phase2_output_psx](../../../_METADATA/dictionary/datasets/3D_phase2_output_psx.yaml)

## Changelog

- v0.1.0 (2026-02-13): Initial VICARIUS integration, split from the upstream `3D_vicarius` project.
- v0.2.0 (2026-05-15): Step 2 now iterates by the tracking CSV instead of the directory listing, takes the shared project lock, adds the `MISSING_CHUNK` and `MISSING_PSX` sentinels, and finishes with a completeness sweep. Driven by the 2026-05 FLC T6 incident.
