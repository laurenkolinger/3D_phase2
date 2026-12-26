# VOYAGER 2 (`3D_phase2`)

VOYAGER 2 exports the delivered products of one manually edited TCRMP transect: digital elevation model (DEM), full resolution orthomosaic, textured OBJ, markers for VIGIL (module `tagfab`), reports and the Voyager 2 project.

- Tags: 3D, TCRMP | Status: active, real runs behind the Atlas control panel's run switch | Owner: Lauren K Olinger
- Repo: `vicarius/modules/3D_phase2/github_repo` (`laurenkolinger/3D_phase2`) | Related studies: `S2_3D_structure`
- Spec: `/mnt/rip/vicarius_drive/docs/superpowers/specs/2026-09-26-chain-d-voyager2-and-space-guard-design.md` (Amendment 1 governs). The design brief kept in the Voyager 1 module from before Voyager 2 existed, `/mnt/rip/vicarius_drive/vicarius/modules/3D_phase_1/STEP2_HANDOFF.md`, is superseded and stays for history.

## What it does and why it exists

Voyager 2 turns one manually edited TCRMP transect into its delivered products. The manual edit leaves one Metashape project (psx) per transect, one chunk per timepoint, straightened, cropped, scaled and placed in one coordinate frame (the chunk world frame). Voyager 2 opens that project, re-measures every chunk, rebuilds each chunk's DEM from its edited mesh, and exports per timepoint, each on its own extent at its own resolution:

- the orthomosaic at full native resolution, as one BigTIFF GeoTIFF (never split into blocks), on exactly the grid Metashape built for that timepoint: never padded to another timepoint's area, cropped or resampled, and placed by its own world file in the chunk world frame;
- the DEM, float metres, on its own grid at the resolution it was built;
- the textured OBJ model;
- the markers CSV VIGIL uses to place the Metashape alignment markers on each orthomosaic;
- the Metashape report, plus a copy of the manual edit build report;
- an 8-bit JPEG preview cropped to the model;
- a looping 3D flyover video of the delivered textured model, off by default until Lauren approves the trial look ([decision record 0009](docs/adr/0009-flyover-is-a-blender-3d-render-after-all.md));
- a Sketchfab-ready copy of the model, decimated and re-textured from the delivered, corrected pages with Metashape's own Python API, never Blender ([decision record 0007](docs/adr/0007-sketchfab-copy-uses-metashape-not-blender.md)); the automatic per-survey step is off by default, and `tools/sketchfab_publish.py` (the retroactive tool) publishes a finished survey's copy survey by survey for now.

Per transect it also writes the Voyager 2 psx and `vigil_manifest.json`, the file VIGIL builds a study from. The orthomosaics are the product the last VIGIL step pulls down in bulk. Where the timepoints of a transect overlap is decided in VIGIL, which places each one from its own world file ([decision record 0004](docs/adr/0004-each-survey-on-its-own-extent.md)).

## Where it sits in the pipeline

Voyager 1 (`3D_phase_1`) builds the psx. The manual edit module straightens it and uploads it to the Shelf. The driver (module `driver`, desktop name VOX) pulls it back into the Voyager 2 stage, launches Voyager 2, and deposits the output folder beside the processing folder on the Shelf. VIGIL (`tagfab`) reads the manifest. Voyager 2 writes no `manual_edit_*` registry cell and uploads nothing itself.

## On the new places: sealed, approved, and closed into the finished store

On the new places a transect's build lives as one working copy on the working store (the shared folder `TCRMP_3D_working`). Voyager 2 runs on a copy of it, and the driver then seals, approves and closes each season into the finished store (`TCRMP_3D_Processing`), where every season becomes its own project with its frames compressed without loss.

**The switch, off today.** A Voyager 2 batch is made on the new places only when three things hold: the places settings make new batches on the new places (`layout_version_for_new_batches` at 2 in `/mnt/rip/vicarius_drive/vicarius/_METADATA/3d/places3d.json`), every transect's current build is a working copy in the copies index, and the driver's setting `voyager2_new_places` (in the driver's `config/nas.yaml`) is true. That setting ships false, so today every Voyager 2 batch runs on the old places exactly as the rest of this manual describes. The driver also lists the lane as able only when Voyager 2's seal step, the season files of the 3D library, the frame codec's interpreter and the Metashape program are on this machine. While the switch is off, RUN on a transect whose build is a working copy is refused with one sentence and makes no run folder.

With the switch on, a transect goes through these steps:

1. **The copy.** The driver pulls the working copy whole into the Voyager 2 stage on tear, `/mnt/tear/3d/processing/voyager2/<batch folder>/<SITE>_<T#>/`, and checks it against its source. The working copy on the server is only read.
2. **The build.** Voyager 2 runs on that local copy as described in this manual.
3. **The seal.** Each season's products are sealed into one product folder on this machine, `/mnt/tear/3d/processing/product/<short id>/` (see Sealed product folders, below), checked against its manifest and recorded in the copies index. The lane starts no other transect meanwhile.
4. **Approve.** A person in admin mode approves the sealed seasons in ATLAS. The driver copies each one to the products store, proves every file there, and renames the sealed folder into the analysis folder on this machine.
5. **The closing.** Once every season of the transect is approved, Resume for Voyager 2 in the ATLAS monitors starts the closing, which then runs without another press:
   - **frames compressed without loss**: each season's frames are compressed by the shared frame codec, and every compressed frame's pixels are checked against the frame it was made from; a failure names the first frame that failed and leaves the working copy untouched;
   - **the project split by season**: each season of the transect, never a reference chunk, is saved as a Metashape project of its own, by Metashape with no graphics card; the split waits while a Voyager 1 batch runs or a Voyager 1 build stopped part way, and starts only while no other Metashape runs;
   - **the season folder**: the season's reports, Voyager 2's records, the batch, turn and code records, `README.txt` and `MANIFEST.sha256` are written beside the project and its frames;
   - **sent and proven**: the season folder is sent to one place of the finished store under a temporary name, every file is hashed on the server against the manifest, and only then is it renamed to `<season>/<short id>/` (for example `2023ann/SCP_T2_2023ann/`);
   - **recorded**: the copies index gains a finished season line (frames compressed, proven), and the rows' processing location and psx point at the season folder;
   - **fetched back**: each season is fetched back without its frames; every file must match the manifest and every photo of the project must find its frame on the server.
6. **What stays.** The closing removes nothing. The local copy, Voyager 2's output folder and the season folders on tear are listed in the closing record, the working copy stays on the working store, and the turn waits at its cleaning step with its transect still reserved.

When no place of the finished store has room, the closing waits with a sentence that starts "Closing waits", the transect staying whole and checked on its working copy. The driver reads the places again every 10 minutes and carries the closing on by itself once a place has room, which is what adding a drive by the drive procedure (`/mnt/rip/vicarius_drive/vicarius/_DOCS/SOPs/SERVER_DRIVE_INSTALL_SOP.md`) does.

## Inputs

- One processing folder `{SITE}_{T#}_3D` holding exactly one top-level psx. A real run takes it from the rows' `processing_location`, which must be a driver copy in one of two shapes: `<Voyager 2 stage>/<batch folder>/{SITE}_{T#}/{SITE}_{T#}_3D` on the new places, or `<Voyager 2 stage>/batch_v2_<YYYYMMDD-HHMMSS>/turn<NNN>/{SITE}_{T#}_3D` for a batch made on the old places. Voyager 2 refuses a Shelf string such as `<server>:/volume6/...`, any folder outside such a driver copy, a path through a symbolic link, and anything on the Edit bench (the manual edit setting `edit_bench_default`, else `<defaults.workbench_root>/editbench`). A real run also needs `--shelf-source`, a Shelf string such as `<server>:/volume6/.../{SITE}_{T#}_3D` whose last path segment must match the processing folder's own directory name. Its value is the transect's `processing_location` cell as read, through `/mnt/rip/vicarius_drive/vicarius/modules/3D_phase2/github_repo/src/registry_client.py` or the atlas, before the driver's pull overwrites that cell with the local copy path. A test run takes `--source-folder <Voyager 2 stage>/test_<YYYYMMDD-HHMMSS>/{SITE}_{T#}_3D` and nothing else.
- The registry rows of the transect (`--ids`, or `--site` with `--transect`), read through `/mnt/rip/vicarius_drive/vicarius/_METADATA/3d/registry.py`.
- The manual edit limits in force (`--limit-scale-mm`, `--limit-scale-pct`, `--limit-spread-mm`, with `--settings-saved-at` and `--settings-saved-by`). Voyager 2 records them and classifies against them; it never refuses on scale.
- Parameters: `config/voyager2_defaults.yaml` in this clone, overlaid by the `voyager2:` block of a voyagerparams version file given with `--params-file`. Every run writes the parameters it used into its output folder as `voyager2_settings.yaml`.

On the new places (the 3D places settings read by the 3D library `/mnt/rip/vicarius_drive/vicarius/_METADATA/3d/layout3d.py`, file named by `VICARIUS_3D_PLACES_FILE`), the driver copy sits instead at `<tear processing>/voyager2/<batch folder>/{SITE}_{T#}/{SITE}_{T#}_3D`, the folder `layout3d.local_stage_folder(settings, "voyager2", <batch folder>, "{SITE}_{T#}")` names, and Voyager 2 takes it too. The batch folder must be a batch folder name of the new places that names this transect; Voyager 2 refuses a path with `..`, a link anywhere below the processing root, a transect folder of another name, and the new Edit bench. On the new places `--shelf-source` is the working copy's server path (`<host>:<working place>/{SITE}_{T#}/{SITE}_{T#}_3D`) or an old Shelf string, and a `psx_file` cell in either server form (the working copy's, or a finished season folder's `<short id>/<short id>.psx`) gives the psx name. A run on the old turn shape behaves exactly as before.

The Voyager 2 stage root comes from `VOYAGER2_STAGE_ROOT`, else nas.yaml `defaults.voyager2_stage_root` in `/mnt/rip/vicarius_drive/vicarius/modules/driver/github_repo/config/nas.yaml`, else `<defaults.workbench_root>/voyager2_stage` (currently `/mnt/rip/driver_staging/voyager2_stage`).

## Parameters

All live in `config/voyager2_defaults.yaml`; a version file may set any subset, and an unknown key is refused. The voyagerparams Voyager 2 version v1.0.0 carries exactly these defaults in its `voyager2:` block. `voyager2_settings.yaml` in each output folder records the version the run used (or `module-defaults`), the file it was read from, and the whole parameter set, which Voyager 2 reads back as a version file when it is given with `--params-file`.

| Key | Default | Meaning |
|---|---|---|
| `min_free_disk_gb` | 200 | Free space kept on the output disk after each heavy write; 0 disables. |
| `output_estimate_gb_per_timepoint` | 20 | Space per timepoint for its products and its share of the Voyager 2 psx (measured on MRS_T1, see Size below, times 1.25). |
| `working_estimate_gb_per_timepoint` | 300 | Space per timepoint for the orthomosaic asset its build adds to the working copy on the stage (233 GB on average on MRS_T1, times 1.25). The run needs both estimates free for every timepoint before it starts, and this one before each orthomosaic build. |
| `compute.gpu_mask` | 3 | `Metashape.app.gpu_mask`, a bit mask of cards (3 is both), narrowed to the cards VICARIUS grants the run; 0 is CPU only. `--cpu-only` forces 0. A non-zero mask asks the GPU right of way first. |
| `compute.min_available_gb` | 40 | System memory a CPU run needs at start. While a manual edit window holds a GPU claim, the run needs the larger of this and the voyager tier's `beside_editor_min_available_gb` in `/mnt/rip/vicarius_drive/vicarius/_METADATA/gpu_ladder.yaml`. |
| `dem.source` | model | `model` rebuilds the DEM from the edited mesh; `step1_elevation` exports Voyager 1's older elevation. |
| `dem.resolution_mm` | 0 | 0 rebuilds the DEM at its native resolution; a positive value rebuilds it at that pixel size. It applies only to `dem.source: model`: a `step1_elevation` DEM is exported exactly as Voyager 1 built it, and a version file giving it a pixel size is refused. |
| `orthomosaic.resolution_mm` | 0 | 0 builds each timepoint at its own native resolution; a positive value builds every timepoint at that one pixel size, each still on its own extent. |
| `orthomosaic.surface` | model | `model` drapes on the mesh (full resolution, proven on the spike); `elevation` drapes on the DEM, which caps the pixel at the DEM's (3.2 mm instead of 0.35 mm on MRS_T1_2024_pbl). |
| `orthomosaic.*` blending and filters | MosaicBlending, fill holes | Passed to `buildOrthomosaic`. |
| `model_export.*` | TIFF texture, UVs, normals | Passed to `exportModel`. |
| `report.enabled` | true | The Metashape report per timepoint. |
| `preview.max_side_px` | 2048 | Longest side of the coarse export the preview is cut from; the preview is the part of it the model covers, so it can be smaller. |
| `flyover.enabled` | false | True renders `flyover/{id}_flyover.mp4` after the preview step; false (the default, until Lauren approves the trial look, see Outputs below) skips it and leaves a note, never a failed timepoint. |
| `flyover.interpreter` | the vicarius-tagfab conda environment | Has rasterio, numpy and Pillow, which Metashape's own Python does not carry; `src/flyover.py` runs as a subprocess under this interpreter, the same pattern `colour_correction.interpreter` uses. A run logs a note and skips the video if this is not installed. |
| `flyover.blender` | `/snap/bin/blender` | Renders the 3D frames on the processors (Cycles, device CPU, never a GPU); `src/flyover.py` launches it as its own subprocess. A run logs a note and skips the video if this is not installed. |
| `flyover.timeout_s` | 10800 | Longest Blender and ffmpeg together may run for one survey before the survey's flyover is skipped with a note (3 hours, with margin above a real measured render: about 2 hours for a full 1920-frame, 1920 by 1080 render on this box, docs/adr/0009). |
| `sketchfab.enabled` | false | Stays false. A run publishes a Sketchfab copy only when it is told `--sketchfab on` (`src/run_phase2.py`), which sets this for that one run; true written here or in a version file is ignored and named on the console, so a run that was sent nothing publishes nothing. `tools/sketchfab_publish.py` (the retroactive tool) always builds and, unless `--dry-run`, publishes regardless of this setting. See "Sketchfab: on for one run, and the key" under How to run it. |
| `sketchfab.max_faces` | 1,000,000 | The low-poly copy's face target; `decimateModel` is a no-op above the delivered model's own face count. |
| `sketchfab.texture_size_px` | 8192 | One UV page baked at this pixel size from the delivered, corrected texture pages. |
| `sketchfab.max_upload_mb` | 200 | The Sketchfab Pro upload limit; a zip over this is rebuilt at a smaller face count, up to 3 tries, before the survey is refused with a reason. |
| `sketchfab.is_private` | false | False (the default, Lauren's ruling) makes the upload public on Sketchfab; true keeps it visible only to the account that owns the token. Every publish is also PATCHed `private: false`, `isPublished: true` and no licence (so it is never downloadable), right after its link is confirmed; `--update-metadata` applies the same PATCH to an already-published model. |
| `sketchfab.is_draft` | false | True marks the upload a draft on Sketchfab, visible only to the account, before anyone there chooses to publish it. |
| `sketchfab.keyring_entry` | `sketchfab_token` | The VICARIUS keyring entry (Admin, Open the keyring) this step reads the Sketchfab API token from by name; the token itself never reaches a command line, a log line or a saved file. |
| `sketchfab.reencode_interpreter` | the vicarius-tagfab conda environment | Has Pillow, which Metashape's own Python and the interpreter running `run_phase2.py` do not carry. When Sketchfab's own processing fails on a published model ("localStorage is not defined", traced to Metashape's own JPEG encoder; seen on BPT_T5_2025_pbl), `src/sketchfab_lookup.py`'s `recover_failed_processing` re-encodes the exported texture under this interpreter (`src/sketchfab_reencode.py`, baseline JPEG, quality 92, no chroma subsampling) and re-uploads by PUT, up to twice, each attempt logged; a missing or Pillow-less interpreter here is a note, never a failed survey. |
| `sketchfab.description_template` | see below | The Sketchfab description, one paragraph: `{variable}` is replaced by a value named in `src/sketchfab_metadata.py`'s own `KNOWN_DESCRIPTION_VARIABLES`; `[...]` marks an optional part, dropped whole when a variable it names directly has no value (nestable). `run_phase2.py`'s `--sketchfab-description-template <file>` overrides it for one run; `build_description` refuses an unknown variable or an unmatched bracket or brace. |
| `sketchfab.tags` | TCRMP, coral reef, 3D model | Sketchfab tags attached to every upload, joined with a space. |
| `psx.save` | true | Save the Voyager 2 psx into `psx/` of the output folder. |
| `psx.keep_ortho_and_dem` | false | False removes every orthomosaic and DEM asset from each chunk before the save, so the psx carries the edited model and markers (about 6.5 GB for MRS_T1); true keeps them (939 GB for MRS_T1). The rasters are delivered as the exported GeoTIFFs either way. The free space is read before the removal for the bundle without those assets, and again after it for the whole bundle when the removal failed. |
| `psx.upload_cap_gb` | 50 | The test-run tool prints the saved psx size against this cap, and the driver's test deposit refuses a psx over it without `--allow-large-psx`. A real turn has its own fixed cap, `REAL_TURN_PSX_CAP_GB` (50 GB) in `src/run_phase2.py`, which no version file can raise: with `psx.keep_ortho_and_dem` false, a saved psx over it fails every timepoint of the run, so the driver's turn stops at its module stage and uploads nothing. |

The BigTIFF pattern (BigTIFF, tiled, overviews, LZW, `split_in_blocks=False`) is fixed in code and has no parameter.

## Outputs and data-dictionary entries

Voyager 2 writes everything into `{SITE}_{T#}_3doutput` beside the processing folder:

```
MRS_T1_3doutput/
  PROCESSING_FOLDER.txt          the processing folder on the Shelf (a test run: the folder copied), then one readable id per line
  voyager2_settings.yaml         the Voyager 2 settings this run used: voyager2_run (run, parameter version, limits, compute) and the voyager2 parameter set
  analysis_params.yaml           Voyager 1's parameters, copied unchanged from the processing folder
  status.csv                     the processing folder's file with the step 2 columns filled
  vigil_manifest.json            3D_phase2_vigil_manifest (schema 2.0.0)
  ortho/<id>/<id>_ortho.tif      3D_phase2_orthomosaics, with <id>_ortho.tfw
  dems/<id>/<id>_dem.tif         3D_phase2_dem_rasters, with <id>_dem.tfw
  models/<id>/<id>.obj           3D_phase2_hipoly_models, with <id>.mtl and <id>.tif, <id>1.tif, ...
  markers/<id>_markers.csv       3D_phase2_markers
  reports/<id>_step2.pdf         3D_phase2_reports
  reports/<id>_manual_edit.pdf   copied when the processing folder has one
  previews/<id>_preview.jpg      3D_phase2_previews, with <id>_preview.jgw
  flyover/<id>_flyover.mp4       3D_phase2_flyover (draft, see below), only when flyover.enabled is true
  sketchfab/<id>/<id>_sketchfab.{obj,mtl,jpg}  the Sketchfab-ready copy; zipped together as <id>_sketchfab.zip
  sketchfab/<id>/<id>_colour_check.json        the comparison the zip's texture was built from
  psx/<stem>_voyager2.psx        3D_phase2_output_psx, with its .files bundle
  logs/step2_<stamp>.log         the console log
  logs/step2_results/<id>.json   the numbers each chunk produced, and _run_state.json for resume
  logs/flyover_results/<id>.json src/flyover.py's own outcome for the chunk, read back by step_flyover; not a delivered dataset
```

### Sealed product folders (new places)

After a run on the new places, the seal step (`src/seal_product.py`, called by the driver season by season) cuts each season's products out of the output folder into one flat folder, `<tear processing>/product/<short id>/`, where it waits for Approve:

```
MRS_T1_2024_pbl/
  MRS_T1_2024_pbl_orthomosaic.tif   with _orthomosaic.tfw
  MRS_T1_2024_pbl_elevation.tif     with _elevation.tfw
  MRS_T1_2024_pbl_preview.jpg       with _preview.jgw
  MRS_T1_2024_pbl_model_high.obj    with _model_high.mtl and _model_high_page1.tif, _page2.tif, ...
  MRS_T1_2024_pbl_model_low.obj     with _model_low.mtl and _model_low.jpg (the Sketchfab-ready copy)
  MRS_T1_2024_pbl_markers.csv
  MRS_T1_2024_pbl_voyager2.pdf      with _voyager1.pdf and _manual-edit.pdf when the processing folder has them
  README.txt                        what the folder holds
  product.json                      each product's source and bytes, and the code block of every step
  MANIFEST.sha256                   one checksum line per file; written last
```

The shared seal plan of the 3D library (`/mnt/rip/vicarius_drive/vicarius/_METADATA/3d/seal_plan.py`) decides from a listing alone which file becomes which product; the move tool uses the same plan for folders already on the server. Every unchanged file is renamed on one disk (a seal across two disks is refused, never copied); each model is written with its one `mtllib` line naming its new material file, the material files name the renamed pages, and the export's own model stays in the output folder. Before anything moves, every planned file is checked against the size the plan gives; a difference refuses with every product left in the output folder (products a stopped seal had already moved are renamed back first). The folder is built as `<short id>.partial-<stamp>`, checked file by file, sealed, then renamed; a stopped seal goes on from that folder when called again with the plan of the listing taken before the first seal, a second seal at once is refused, and a sealed folder is never written into again. Nothing is deleted: every other file (the other seasons, logs, the psx) stays in the output folder. `transect_vigil_manifest` writes a VIGIL manifest (`vigil_manifest.json`, schema 2.1.0) over a transect's sealed folders, in a folder above them all: each timepoint is the run's own entry from the output folder's `vigil_manifest.json`, its orthomosaic proven the same file by checksum and bytes, with every path pointed at the sealed file and two keys added (`product_folder`, `manifest_sha256`). Each folder is checked against its manifest first; VIGIL reads the result like a run's own manifest. The draft descriptor `3D_phase2_product_folder` (schema 1.0.0) goes into the live dictionary with this build.

On the new places a run builds and checks the low model of every season except the two the hardcoded Sketchfab ruling excludes (2023ann and 2024_pbl, whose product folders list `model_low` among the missing words), and never publishes it, whatever `--sketchfab` says, and never reads the key: publishing reads the approved product folder. The save check after each season skips the chunks a seasons project marks as reference (the other seasons it was aligned to); every chunk of the run's own seasons is still checked.

`module.yaml` binds nine outputs, each to a data-dictionary descriptor with `eml: true`:

| Output dataset | Path template | Descriptor | What it is |
|---|---|---|---|
| `3D_phase2_orthomosaics` | `${output_folder}/ortho/{readable_id}/{readable_id}_ortho.tif` | [3D_phase2_orthomosaics](../../../_METADATA/dictionary/datasets/3D_phase2_orthomosaics.yaml) | One timepoint's orthomosaic (native resolution by default), one BigTIFF GeoTIFF on its own extent, with its `.tfw` world file. |
| `3D_phase2_dem_rasters` | `${output_folder}/dems/{readable_id}/{readable_id}_dem.tif` | [3D_phase2_dem_rasters](../../../_METADATA/dictionary/datasets/3D_phase2_dem_rasters.yaml) | One timepoint's DEM in float metres on its own extent, with its `.tfw`. |
| `3D_phase2_hipoly_models` | `${output_folder}/models/{readable_id}/{readable_id}.obj` | [3D_phase2_hipoly_models](../../../_METADATA/dictionary/datasets/3D_phase2_hipoly_models.yaml) | The textured OBJ model with its `.mtl` and texture pages. |
| `3D_phase2_markers` | `${output_folder}/markers/{readable_id}_markers.csv` | [3D_phase2_markers](../../../_METADATA/dictionary/datasets/3D_phase2_markers.yaml) | Every Metashape marker of the timepoint with its chunk and world coordinates and its pixel in the orthomosaic, for VIGIL. |
| `3D_phase2_reports` | `${output_folder}/reports/{readable_id}_step2.pdf` | [3D_phase2_reports](../../../_METADATA/dictionary/datasets/3D_phase2_reports.yaml) | The Metashape report of the timepoint. |
| `3D_phase2_previews` | `${output_folder}/previews/{readable_id}_preview.jpg` | [3D_phase2_previews](../../../_METADATA/dictionary/datasets/3D_phase2_previews.yaml) | An 8-bit JPEG preview cropped to the model, with its `.jgw`. |
| `3D_phase2_output_psx` | `${output_folder}/psx/{psx_stem}_voyager2.psx` | [3D_phase2_output_psx](../../../_METADATA/dictionary/datasets/3D_phase2_output_psx.yaml) | The Voyager 2 psx of the transect with its `.files` bundle. |
| `3D_phase2_vigil_manifest` | `${output_folder}/vigil_manifest.json` | [3D_phase2_vigil_manifest](../../../_METADATA/dictionary/datasets/3D_phase2_vigil_manifest.yaml) | The manifest VIGIL builds a study from (schema 2.0.0): every timepoint with its own extent and pixel size. |
| `3D_phase2_product_folder` | `${product_root}/{readable_id}/` | [3D_phase2_product_folder](../../../_METADATA/dictionary/datasets/3D_phase2_product_folder.yaml) | One season's sealed products after a run on the new places, closed by `MANIFEST.sha256`; made by `src/seal_product.py`, so the runner writes no sidecar for it. |

`3D_phase2_lopoly_models` ([descriptor](../../../_METADATA/dictionary/datasets/3D_phase2_lopoly_models.yaml)) is deprecated: Voyager 2 no longer writes it, and its descriptor stays in the dictionary.

`3D_phase2_flyover` is not one of the eight yet: its draft descriptor (schema 2.0.0) sits at `deploy/descriptors/3D_phase2_flyover.yaml` in this clone, and `module.yaml`'s own comment there says why the live `outputs:` entry waits (`tests/test_module_yaml_argv.py` refuses an output whose dataset has no live descriptor), the same pattern `3D_phase2_texture_tone` already follows. The step itself is built and tested (`flyover.enabled`, default false): a Blender render of the delivered textured model (docs/adr/0009), falling back to the DEM draped with the orthomosaic when the model cannot be read. A trial on real MRS T1 surveys was rendered for Lauren's approval. Once she approves the look, the same change that flips `flyover.enabled` on in a voyagerparams version also copies the descriptor into the live dictionary and adds the `module.yaml` entry.

`3D_phase2_sketchfab` follows the same draft pattern: `deploy/descriptors/3D_phase2_sketchfab.yaml`, not yet in `module.yaml`'s `outputs:`. The step itself is built and tested and runs only in a run told `--sketchfab on`: the Sketchfab key is read from the keyring (entry `sketchfab_token`), and `tools/sketchfab_publish.py`, the retroactive tool for a survey Voyager 2 already finished, is also used survey by survey under the same key check. Copying the descriptor into the live dictionary and adding the `module.yaml` entry is still owed. `python3 tools/sketchfab_publish.py --readable-id <id> --dry-run` builds the copy and runs its colour check without reading the keyring or uploading anything; drop `--dry-run` to publish for real. Without `--readable-id` it works every survey the registry marks `step2_status` complete; `--force` publishes again even if the registry already records a `sketchfab_url` for a survey, or if its season is one `flyover.SKETCHFAB_EXCLUDED_SEASONS` excludes (hardcoded, never a setting; without `--force` that survey is refused with a plain reason, never silently skipped). A verified publish (the link recorded) also removes that survey's own `_fetched_model/` folder under the tool's output root, the copy fetched from the Shelf to build from, since nothing reads it again; the small result and log files, the zip, and anything still on the Voyager 2 stage are never touched. The upload itself and the page link it resolves to are two different steps: Metashape's own embedded Python has no `ssl` module, so it cannot make the `https://` call the link lookup needs, and `src/sketchfab_lookup.py` (loaded only by this tool and by `src/run_phase2.py`, never by Metashape) does it instead, right after Metashape exits having published. A lookup that has not caught up yet leaves `sketchfab_uploaded_at` recorded but `sketchfab_url` empty; `--resolve-links` looks up and records the link for every survey in that state (or the ones named by `--readable-id`), with no Metashape run at all.

A timepoint of the new places (one Approve in ATLAS has touched, or whose output is on the local processing place or in a store tree) takes another path in both `tools/sketchfab_publish.py` and `tools/flyover_batch.py`: nothing of it leaves this machine until a person approved it in ATLAS and the copies index holds a proven products copy of it. The Sketchfab tool then zips the sealed low model (OBJ, MTL and its one JPEG page) of the approved product folder under the 3D analysis folder, uploads it with no Metashape run, writes the four publish facts (the faces, texture size and colour check of the low model build stay as Voyager 2 recorded them) and one Sketchfab line of the copies index; the flyover tool renders the sealed high model. Both refuse a product folder that no longer matches its manifest and never write into a sealed folder. A timepoint of the test site TEST is only ever built with `--dry-run`: a real run of it, with or without `--force`, on the new places or the old, is refused before any key is read or any plan is made. A timepoint of the old places, its output on the Shelf or still on the old Workbench, keeps the Metashape path above.

`analysis_params.yaml` is the file Voyager 1 wrote into the processing folder: the settings the model, its decimation and its texture were built with, before the manual edit. Voyager 2 reads nothing from it and changes nothing in it; it travels with the products so a reader of the output folder can see how the geometry and texture were made. The settings Voyager 2 itself used are `voyager2_settings.yaml` beside it. A real run's step 2 snapshot (`snapshots/<id>/step2/` in the registry) keeps a copy of both.

Size, measured on the MRS_T1 test run of 2026-09-27 (four timepoints, CPU only, native resolution, every raster then padded to the transect's union; on its own extent a raster is the same size or smaller): orthomosaics 4.77, 0.93, 8.49 and 11.72 GB (2023ann, 2024_pbl, 2024ann, 2025_pbl); models 8.9 GB (8.3 GiB) with their texture pages; DEMs 0.1 GB; reports 6 MB; 34.9 GB of products in all. The Voyager 2 psx that run saved kept every orthomosaic asset and came to 939 GB (875 GiB): the four orthomosaic assets held 932.6 GB (87.5, 74.6, 376.5 and 394.0 GB), the models 4.4 GB, the point clouds 1.4 GB, the thumbnails 0.6 GB and the DEM assets 0.1 GB. With the default `psx.keep_ortho_and_dem: false` the psx is about 6.5 GB (what that bundle held besides the raster assets), so a transect's output folder is about 41 GB. The working copy on the stage still grows by the orthomosaic assets while the run builds them (932.6 GB for MRS_T1), which is what `working_estimate_gb_per_timepoint` reserves.

Registry writes, all signed `3D_phase2`: a test run writes only its own `voyager2_test` row facts (with `run_kind` `test` and `test_source`), never the real `voyager2` section, a registry column or a snapshot (registry decision record 0011, `/mnt/rip/vicarius_drive/vicarius/_METADATA/3d/docs/adr/0011-a-voyager2-test-run-is-kept-apart-from-the-real-record.md`). A real run writes `step`, `stage` (scanning, dem_build, dem_export, ortho, model_export, markers, report, preview, tallying, then done or failed), `console_log`, `step2_status`, `step2_started`, `step2_finished`, `step2_seconds`, `output_folder`, `output_location` (never over an operator's value), `output_size_gb`, `sizes_verified`, appended `notes`, the `voyager2` facts (blanking any `test_source` and `output_shelf` a test run wrote there before decision record 0011), and `snapshots/<id>/step2/`. The `voyager2` facts include `coverage_length_m` and `coverage_width_m` (the larger and smaller horizontal span of the chunk's own scan extent, in metres), `coverage_area_m2` and `vigil_default_mm_per_pixel` (the ortho resolution VIGIL takes from the manifest by default): every one of the four is derived from a number this run already measured, no new measurement, and `vigil_default_mm_per_pixel` stays blank for a timepoint with no scale bars. Every manifest timepoint names the run that built it (`run_id`, `run_kind`, `params_version`, `source_psx_mtime`), and a run refuses, before Metashape starts, an output folder whose manifest already holds timepoints of the other run kind (or of no recorded kind), so test products never travel into a real manifest, and an output folder whose manifest is schema 1, whose timepoints were padded to one shared frame. `step2_status` reads `complete` when this run finished a timepoint; the atlas counts it as done only once the driver's deposit verified the Shelf copy and pointed `output_location` at it. That deposit and verification are two of the driver's own turn stages (`depositing` and `verifying_deposit` in `/mnt/rip/vicarius_drive/vicarius/modules/driver/github_repo/driver/phase2.py`, functions `deposit_phase2` and `verify_deposit_phase2`), run only inside an orchestrated Voyager 2 turn; a CLI-only operator outside that flow has no standalone way to invoke or check them for a real run. A test run is the one exception: the driver's own `/mnt/rip/vicarius_drive/vicarius/modules/driver/github_repo/scripts/deposit_voyager2_output.py --test-run` runs the same deposit and strict verify by hand, in module `driver` (desktop name VOX), which owns that script's documentation. A timepoint reads `complete` only when Metashape finished it in this run; a crash, a kill or a disk stop fails every unfinished timepoint with the reason in `notes`, and only complete timepoints get the size cells, a snapshot and artifact rows. Every product also gets a row in `<VICARIUS_ROOT>/modules/3D_phase2/manifest.csv`.

## How to run it

### From the UI

Open the VOYAGER 2 tile on the desktop (port 5090), or `/voyager2`. The setup window (`/mnt/rip/vicarius_drive/vicarius_ui_os/voyager2_views.py`) lists only the transects whose every ticked row is ready: manual edit uploaded and verified (`done`), processing folder on the Shelf, step 1 complete, step 2 not complete or running, and no Voyager 2 reservation. A summary line counts every timepoint once, attention first, with the ready ones followed by how many transects they make. A timepoint that is ready on its own but sits in a held transect counts as held by a sibling row. Each held transect has its own line, for example "Meri Shoal MRS T2 held: MRS_T2_2025_pbl is awaiting manual edit." The Shelf line under Output destination gives the Shelf's free space with its reading time and the average `output_size_gb` of the Voyager 2 output folders already on the Shelf, per transect.

1. Choose transects on the matrix (a rectangle chooses every transect it touches) or type how many; every timepoint of a chosen transect is exported.
2. Pick the parameters: Module defaults (`config/voyager2_defaults.yaml`) or a voyagerparams `voyager2` version that carries a `voyager2:` block, such as v1.0.0, which holds the module defaults. The legacy v0.1.0 draft has none and is listed but cannot be chosen; the window says "1 saved parameter version predates Voyager 2 and cannot be chosen".
3. Check the thresholds line: the manual edit limits saved in the Atlas control panel (the Control panel tab of the Atlas page, `/atlas` on the desktop, port 5090; VICARIUS asks for the admin PIN first when admin mode is off). RUN is refused until they are saved there.
4. Advanced settings: Delete from the stage (default from `config/voyager.json`), CPU only (no card, no GPU claim), and the Shelf output folder rule, which follows the Atlas control panel's Shelf copy setting (`archive_shelf_copy` in the manual edit settings).
5. RUN checks each transect is still ready, creates one turn per transect in the driver's `voyager2` lane, writes the run facts and the reservation (`voyager2.reserved_by`) on every row, then starts the lane. While `voyager2.run_enabled` is false in `/mnt/rip/vicarius_drive/vicarius_ui_os/config/voyager.json` (the Atlas control panel's run switch, false by default), it writes the batch plan to `/mnt/rip/vicarius_drive/vicarius_ui_os/config/voyager_batches/<run_id>.json` instead and touches no row, and the result line names the file and offers Copy path. The plan keeps the purpose; the driver does not yet record the purpose on the batch. After a started batch, the result line offers Copy manifest path for each transect, and the window clears the purpose box so a second RUN needs a fresh purpose. The setup window gives no live indicator of the switch before RUN is pressed. To know which behavior RUN will have, read `voyager2.run_enabled` in that config file, or call `GET /voyager2/api/setup` (the request the window itself makes on load) and read its `run_enabled` field.

The second tab, Orthos to VIGIL, lists the transects whose step 2 is complete with a Shelf output folder, and Pull orthomosaics starts one `ortho_pull` turn per ticked transect in the driver's `vigil` lane. The result line names each local folder, `<vigil_stage_root>/<batch_id>/<SITE>_<T#>_3doutput/`, and Copy manifest path gives the `vigil_manifest.json` VIGIL's create form takes. The module card form has no visible fields, because the driver fills every parameter.

### From the CLI

A test run on a copy is the safe way to try Voyager 2, since it writes only row facts. Close the edit bench copy of MRS_T1 in Metashape, then run:

```
cd /mnt/rip/vicarius_drive/vicarius/modules/3D_phase2/github_repo
python3 tools/voyager2_test_run.py --copy-from /mnt/rip/driver_staging/editbench/MRS_T1_3D
```

The tool copies the psx bundle (about 29 GB) into `<stage>/test_<stamp>/MRS_T1_3D`, hard-links the frames (no new bytes), reads the limits from `/mnt/rip/vicarius_drive/vicarius/_METADATA/3d/manual_edit/settings.json`, mints the run folder, and runs `src/run_phase2.py --test-run ... --cpu-only`. Afterwards it checks that every hard-linked frame's inode, size and time are unchanged (exit 5 if not). It prints the saved psx size against `psx.upload_cap_gb`, on standard error when over it, since the test deposit then refuses the folder without `--allow-large-psx`. It also prints the Shelf name the test deposit gives the output, `MRS_T1_3doutput_test_<stamp>`. A test output never takes the real name `MRS_T1_3doutput`, which a real turn pulls as its starting folder. `--adopt <stage>/MRS_T1_3D` moves a copy already at the top of the stage into a `test_<stamp>` folder instead of copying; `--source-folder` reuses an existing test copy. The tool refuses before copying, moving or minting anything while a real Voyager 2 turn reserves the transect or reads step 2 running on any of its rows, so a test never interleaves with the real record. Point `VICARIUS_3D_REGISTRY_ROOT` at a scratch copy of the registry folder to keep the row facts off the live registry.

Run the GPU right-of-way check first (`nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader` and `pgrep -af "metashape|run_phase1"`). A CPU run touches no card, but it is still a Metashape start.

A direct call needs three things the setup window otherwise supplies. It relaunches a real run only on rows a driver pull already pointed at a turn copy, because a real run refuses any `processing_location` that is neither `<stage>/<batch folder>/{SITE}_{T#}/{SITE}_{T#}_3D` (the new places) nor `<stage>/batch_v2_<YYYYMMDD-HHMMSS>/turn<NNN>/{SITE}_{T#}_3D` (a batch made on the old places). Each id in `--ids` is a readable id, `{SITE}_{T#}_{year}{season token}` (for example `MRS_T1_2024_pbl`), the timepoint's primary key, defined in the 3D registry glossary `/mnt/rip/vicarius_drive/vicarius/_METADATA/3d/CONTEXT.md`. Look up a transect's ids and confirm its rows' `processing_location` through `/mnt/rip/vicarius_drive/vicarius/modules/3D_phase2/github_repo/src/registry_client.py` in this clone or the atlas:

```
cd /mnt/rip/vicarius_drive/vicarius/modules/3D_phase2/github_repo
PYTHONPATH=src python3 - <<'PY'
import registry_client
registry_client.configure(test_run=False)
for r in registry_client.rows_for(site="MRS", transect="T1"):
    print(r["readable_id"], r["processing_location"])
PY
```

The snippet prints one line per timepoint: its readable id (an `--ids` value, for example `MRS_T1_2024_pbl`) and its `processing_location`, the turn copy path a driver pull wrote. The `--shelf-source` value differs from this cell: it is the Shelf string that turn pulled from, kept at `pullbacks[0].shelf` in the driver's batch file (`/mnt/rip/vicarius_drive/vicarius/modules/driver/github_repo/driver/invoke.py`, `_phase2_shelf_source`).

The folder in `--run-dir` must already exist. `src/locations.py` (`validate_run_dir`) refuses any path that is not a `run_*` folder directly under this module's `inprocess/` holding a `project.json`, and `run_phase2.py` never creates that folder itself. The driver mints it for a real run (`mint_run_folder` in `/mnt/rip/vicarius_drive/vicarius/modules/driver/github_repo/driver/phase2.py`, folder name `run_<stamp>_<z_sub>_t<NNN>`), and `tools/voyager2_test_run.py` (`mint_run_dir`) mints one the same way for a test run. To relaunch outside the driver, on a transect a driver pull already pointed at a turn copy, mint the folder by hand with the module's own stub:

```
cd /mnt/rip/vicarius_drive/vicarius/modules/3D_phase2/github_repo
PYTHONPATH=src python3 - <<'PY'
import json
import locations
import run_state

folder = locations.run_root() / "run_<stamp>_<label>"
folder.mkdir(parents=True)
stub = run_state.stub(str(folder), "<SITE>_<T#> Voyager 2", "<processing folder>")
(folder / "project.json").write_text(json.dumps(stub, indent=2) + "\n", encoding="utf-8")
print(folder)
PY
```

Pass the printed path as `--run-dir`. A `--params-file` is a `voyager2` version file from the public repository `laurenkolinger/voyagerparams`, checked out at `/mnt/rip/vicarius_drive/vicarius/modules/voyagerparams/github_repo/voyager2/versions/`: `v1.0.0.yaml` holds the module defaults, and the legacy draft `v0.1.0.yaml` carries no `voyager2:` block and cannot be chosen. Left out, Voyager 2 takes its module defaults in `config/voyager2_defaults.yaml` and records `module-defaults`.

Direct call, the shape the driver uses: `python3 src/run_phase2.py --ids <ids> --run-dir <minted run folder> --shelf-source <host:/.../{SITE}_{T#}_3D> --limit-scale-mm 4.94 --limit-scale-pct 0.66 --limit-spread-mm 8.65 [--run-id <run id>] [--params-version <version>] [--params-file <version file>] [--settings-saved-at <when>] [--settings-saved-by <XX>] [--cpu-only] [--force] --purpose "<why>" [--initials <XX>] --yes`. `--purpose` and `--initials` (default `LO`) sign the access log in the run folder's `project.json`; the driver sends the purpose `Driver <batch_id> turn<NNN>` and no `--initials`, so a driver run is signed LO. This command finishes every step 2 product and registry cell up through `step2_status`. The Shelf deposit and its verification run only inside an orchestrated driver turn (see Where it sits in the pipeline, above), so a cold real run reaches a confirmed, fully completed state only when launched through the driver, from the UI's RUN button or a driver turn made by hand, never from this command alone.

Exit codes: 0 done, 1 failed (one or more timepoints failed; the others are kept), 3 refused before any work, 6 told to publish to Sketchfab while no usable key is saved (nothing started, nothing uploaded), 42 paused.

### Sketchfab: on for one run, and the key

A run publishes to Sketchfab only when that run is told `--sketchfab on` (the `sketchfab` parameter in `module.yaml`). Left out or `off`, it publishes nothing, whatever `config/voyager2_defaults.yaml` or a voyagerparams version file says. A test run never uploads.

A driver run told on reads the keyring entry `sketchfab_token` through the platform's keyring reader (`/mnt/rip/vicarius_drive/vicarius/_METADATA/vicarius_keyring.py`) before it takes the lock or starts Metashape. It never asks on the terminal. It stops with exit code 6 and one sentence, on the console and in `stopped_reason` of the run folder's `project.json`:

- "No Sketchfab key is saved. Open the Keyring window, import the key, then start again." when the entry is missing or empty.
- "The saved Sketchfab key is readable in this repository's public history. Make a new key on Sketchfab, import it in the Keyring window, then start again." when the saved key equals a value that `git log -p` of this clone's YAML parameter files shows. An old parameter file held a key in plain text and this repository is public, so that key must be replaced on Sketchfab. `src/sketchfab_key.py` compares in memory and stores nothing.
- "VOYAGER 2 could not read this repository's history to make sure the saved Sketchfab key is not public, so nothing was published. Run VOYAGER 2 from its folder in VICARIUS Drive, which holds the full history, then start again." when that history cannot be read in full: git is missing, the folder is a copy with no history or a shallow one, or git fails or runs past its limit. A key is never taken on trust.

No request goes to Sketchfab from a run that was not itself sent `--sketchfab on`: not the upload, not the link lookup, not setting a model public. A result record an earlier run left in the output folder changes nothing for a later run that was not told on. Every such request needs the key, and a run reads the key in one place only, `Run.sketchfab_token` in `src/run_phase2.py`; `tests/test_sketchfab_gate.py` fails for any call that goes around it.

### Which code a run used

Every run start writes a `code` block into the run folder's `project.json`, into `voyager2_plan.json` beside it, and into the `voyager2_run` block of `voyager2_settings.yaml` in the output folder: `repository`, `branch`, `commit` (the full id), `dirty` (true when the module folder had unsaved changes), `module_version`, `read_at`, and `desktop_commit` when the desktop passed one (the environment variable `VICARIUS_DESKTOP_COMMIT`, or the `platform` block the launcher wrote into `project.json`). `src/code_record.py` reads them through `/mnt/rip/vicarius_drive/vicarius_ui_os/code_state.py` when that file exists and through git otherwise. A failure to read git is recorded as `error` in the block and never stops a run. The `code` block of `project.json` is shared with the desktop's launcher, which writes it first: VOYAGER 2 adds the keys that are missing and never removes or overwrites one it did not write. When its own reading of the branch, the commit or the unsaved state differs from what the block holds (the folder moved between the two readings, or the run was relaunched on other code), the block's values stay and the reading is added under `module_readings_that_differ` with both reading times. The plan and the settings file always name the code that is running.

### No terminal

Voyager 2 never prompts, and every child process it starts (Metashape, colour correction, Blender, ffmpeg, git) is started with standard input closed, so a turn the driver starts never waits on a terminal.

### Project open check and photo relink

Two tools check and repair where a Metashape project's photos are stored, for a project whose frames sit in its own folder (`frames/<season>/` beside the `.psx`) and that was fetched back or moved between places. Neither starts Metashape: both read the project's own files (the `.psx`, then `project.zip`, each `chunk.zip` and each `frame.zip` in its `.files` bundle).

`tools/project_open_check.py` answers one question: does every stored photo path name a photo inside the project folder (the folder holding the `.psx`), and does every season chunk have its model? Whether Metashape accepts the pixels is not checked. It reads every camera of every chunk, not a sample. A photo counts as found only when its stored path stays inside the project folder and names a regular file of more than 0 bytes, reached through no link; names are compared after Unicode normalisation (NFC), so an accented name written in either form matches. A path that leaves the folder, by `..` or as an absolute path elsewhere, is reported as outside, because a copy of the folder would lose it. A photo that is a link, or that sits in a linked folder, counts as not found: a link may point out of the folder, and a copy would then lose the photo. A camera with no photo path, or one the chunk names but its frame file leaves out, also fails its chunk. A model counts only when it is a regular file of plausible size that reads as an archive. A project zip that cannot be read (damaged, cut short, of an unknown zip version, holding an encrypted member, or a member larger than a project document may be) is refused with exit 2 and named; a member is refused by its size before it is read.

A chunk's role comes from the shared season helper `chunk_role` (`/mnt/rip/vicarius_drive/vicarius/_METADATA/3d/seasons/psx_seasons.py`). A reference chunk (an earlier season appended for alignment, whose photos stay on the finished store) is counted but does not decide the answer, as in Voyager 2's save check; every own season chunk must find all its photos and have its model. Without `--own`, the project says which chunks are references: a chunk is one only when it carries both marks the season helper `mark_reference` writes, the `reference` role and a label ending in ` reference`. A chunk with one mark and not the other gives exit 1, not proven, naming it. A project with no own season chunk fails: no season chunk decides the answer. `--own <label>`, given once per season, names the project's own seasons as the caller expects them; a named chunk is then judged even when it is marked as a reference, and the check fails when the project's roles differ from that list. Exit 0 when every judged chunk passes, 1 when one does not or the roles differ, 2 when the project or the listing cannot be read.

```
python3 tools/project_open_check.py --psx <project>.psx --json
python3 tools/project_open_check.py --psx <project>.psx --json --own <season> --own <season>
python3 tools/project_open_check.py --psx <project>.psx --json --listing <listing.txt>
```

With `--listing`, the photos are checked against a text file of the project folder's files instead of the disk, so the driver can ask about a folder on the storage server without mounting it. The listing is exactly what this command prints when run on the project folder:

```
find <project folder> -type f -printf '%s\t%P\0' > listing.txt
```

one record per regular file: its size in bytes, a tab, its path relative to the folder, and a NUL (the one character no file name can hold, so a name holding a newline cannot forge a record). `find` lists no folder and no link this way, and the sizes show empty files. A listing whose records do not end with a NUL (an empty file, or the older one-line-per-file shape), a record in any other shape, or a path outside the folder, is refused with exit 2. The project's own files and models are read from the disk in both ways. On the disk the check walks the folder the same way, without following links, and both ways apply one rule, so they give the same answer for the same folder. Without `--json` the report is a few plain lines.

`tools/relink_photos.py` points a project's photo paths at its frames folder (the folder named `frames` inside the project folder, holding one folder per season). Each chunk is relinked to `frames/<chunk label>/<the photo's own file name>` by the shared season helper `relink_chunk` in the same file; a reference chunk is left as it is. Only a frame of the same file name counts: when one photo has none, nothing is written.

```
python3 tools/relink_photos.py --psx <project>.psx --frames <project folder>/frames
python3 tools/relink_photos.py --psx <project>.psx --frames <project folder>/frames --apply
```

The first form is a dry run: it prints what would change and writes nothing. `--apply` writes only inside the local analysis place (`tear_analysis` in the 3D places settings), never to a server copy: every path it will write must lie there with links followed and be reached through no link, and nothing is written until every path has passed. It refuses while Metashape's lock file is in the bundle. Before it writes, it keeps the untouched files beside the project: `<name>.pre-relink.psx` and, under `<name>.pre-relink.files/`, every `frame.zip` it rewrites. Each new `frame.zip` is written first as `frame.zip.relink-tmp<process number>` beside the old one and checked, then moved over it. A failure removes this run's temporary files; when it stops part way through the moves, it names the frame files rewritten and not rewritten. A later `--apply` removes a temporary file of that name whose process has ended, after the project has read whole, and says so; a dry run lists it.

To undo a relink:

1. Close the project in Metashape: no file named `lock` may be in `<name>.files/`.
2. Copy every file under `<name>.pre-relink.files/` to the same relative path under `<name>.files/` (for example `<name>.pre-relink.files/1/0/frame.zip` over `<name>.files/1/0/frame.zip`).
3. Copy `<name>.pre-relink.psx` over `<name>.psx`. The relink does not change the `.psx`, so this restores the same bytes.
4. After a relink that stopped part way, remove any `frame.zip.relink-tmp<process number>` left in `<name>.files/`.
5. Run the open check again and compare it with the report from before the relink.
6. The kept names stay until someone removes them; a new `--apply` is refused while either exists.

## How it works inside

`src/run_phase2.py` validates everything, takes the exclusive lock `<processing folder>/.processing.lock` for the whole run (the lock Voyager 1 takes, so the atlas can tell a live run from an interrupted one), checks Metashape's own `<stem>.files/lock` (refused while a running Metashape may hold it; removed, with the row note "removed a lock left by an ended Metashape session", when none can, which is what a killed run leaves), checks free space for every timepoint and memory (or the GPU right of way), writes a plan into the run folder, and launches `metashape -r src/step2_export.py -platform offscreen <plan>`. `src/step2_export.py` runs inside Metashape's Python 3.9 and never writes the registry: it prints one `VOYAGER2_EVENT {json}` line per stage, progress tick, failure and note, which the parent copies into the console log and turns into run state and registry writes. Order: scan every chunk, then per chunk: the DEM rebuilt from the edited mesh (checkpointed by saving the working copy) and exported, the orthomosaic built (checkpointed the same way) and exported, the model export, the one colour correction every survey gets (`colour_correction.enabled`), the Sketchfab copy (`sketchfab.enabled`, built from the now-corrected delivered OBJ; `src/sketchfab_copy.py`), then what is derived from those colour products: markers, report, manual edit report copy, preview, flyover, save. Every DEM and orthomosaic export passes no region and no resolution, so Metashape writes the grid it built; `src/raster_extent.py` reads the extent and pixel size from the world file each export wrote and refuses one that is rotated, not square or not at the built resolution. The preview is a second, coarser export of the orthomosaic on its own extent, cut to the bounding box of the pixels its alpha marks valid and converted to 8 bits by keeping each 16-bit sample's high byte (`src/preview.py`). After the last chunk it saves the Voyager 2 psx and reopens it read only to check it. The parent then tallies: the alignment spread of each timepoint's alignment markers against the last readable-id chunk of the psx (as the manual edit's alignment does, also on a subset run), the manifest (with a SHA-256 of each orthomosaic, reused from `logs/step2_results/_sha256_cache.json` while its size and time are unchanged, and each timepoint's own extent and pixel size), the text files and the facts.

Every raster passes `src/tiff_check.py` before it is recorded: exactly one `.tif` in its folder and no block sibling, BigTIFF, the expected size within a pixel, tiled, four samples for the orthomosaic and one float sample for the DEM.

The DEM rebuild, the orthomosaic build and the model export each carry a throttled progress callback (`src/step2_export.py`, `progress_callback`, ported from Voyager 1's `_progress_logger` in `3D_phase_1/github_repo/src/step1.py`): at most one tick every 30 seconds, plus a guaranteed final one at 100 percent. Each tick is a `progress` event naming the chunk, its 1-based position among the run's planned ids and how many there are, a plain-word stage (`elevation model`, `orthomosaic` or `model export`) and the percent, and a console line such as `MRS_T1_2024ann (3 of 4): orthomosaic 62 percent`. `run_phase2.py`'s `on_event` turns every tick into a write to the local progress file, never into `project.json`: `project.json` lives on the synced drive and is written only when a stage or a chunk changes, matching the platform's "nothing frequent on the synced drive" rule.

`src/progress_state.py` keeps one file per turn at `~/.local/state/vicarius/voyager2/<run id>__<SITE>_<T#>.progress.json` (`VOYAGER2_PROGRESS_STATE_DIR` moves the folder; the module's tests use this). The run id alone does not name one turn: a driver batch gives every turn the same `--run-id` (its `z_sub` run label), so the file name also carries the transect the turn is working on, upper-cased, which is what tells two turns of one batch apart. To find the file for a turn you are watching: take the batch's run id (the driver's own record, or `vigil_manifest.json`'s `run_id` field once a turn finishes) and the transect that turn is processing (its processing folder's own name, `{SITE}_{T#}_3D`); the file is `<run id>__<SITE>_<T#>.progress.json`. The file is atomically written at most once every 30 seconds (plus the guaranteed 100 percent tick), holding:

```json
{"run_id": "<run id>", "transect": "<SITE>_<T#>", "updated_at": "<AST timestamp>",
 "chunks": {"<readable id>": {"index": 3, "count": 4, "stage": "orthomosaic", "pct": 62}}}
```

one entry per chunk the turn has touched so far, kept across a resumed read of the same file. A write failure there (an unwritable folder, a full disk) is printed once to stderr and never fails the run: this file is a convenience for a future live monitor, never a record a run's correctness depends on.

## Gotchas and troubleshooting

- The working copy is disposable: Voyager 2 saves it while it works. A real run refuses the Edit bench; the test-run tool copies from it (psx bundle, `reports/`, `status.csv`, `analysis_params.yaml`; frames hard-linked) and never writes it, not even a lock a crashed session left there.
- Native orthomosaics on the CPU are slow: the four MRS_T1 orthomosaic builds took 11,167 s (about 3.1 hours; 1,035 to 4,582 s each), and the whole run 14,435 s (about 4 hours). Saving a psx that keeps the orthomosaic assets took another 2,231 s.
- A resumed run reuses products whose files still match their recorded sizes, and reuses built assets only when the psx is the one Voyager 2 last saved. A new edit (a different psx modification time) rebuilds everything, and so does a resume record written before each survey had its own extent.
- A driver turn pulls the Shelf output folder back with its resume record, and the pulled psx keeps its modification time, so a turn without `--force` reuses every verified product. A spot redo from the Atlas control panel puts the transect back in the Voyager 2 setup window, which sends that turn with `--force` so every product is rebuilt. The plan carries the run folder (`--run-dir`), and the resume record names the run folder that wrote it and whether that run finished with every chunk complete. `--force` keeps only an unfinished record from the same run folder: when the driver relaunches the turn after a crash, or Resume restarts it after a pause, with `--force` still set, Voyager 2 keeps the chunks that turn already rebuilt and carries on from the next one. A record from another run folder, or from a run that finished, is discarded and every product is rebuilt (`tests/test_spot_redo_rebuild.py`).
- A timepoint an admin set aside (or whose mark was lifted and stays out until Mark done has checked it) is left out of a run, and the registry's readiness rule treats it like an unticked box, so it does not hold its transect in the Voyager 2 setup window or the driver. Voyager 2 prints one line for it, plans, exports and tallies only the other timepoints, never uses it as the alignment reference, and writes no entry for it in `vigil_manifest.json`, removing one an earlier run exported. The chunk stays in the psx and nothing already delivered is deleted. A run whose timepoints are all left out refuses before Metashape starts. The Sketchfab, flyover and test-run tools skip or refuse it the same way, and `tools/texture_tone_trial.py` skips it unless it is named with `--surveys`. The registry library answers the question (`left_out_ids`); a library without it stops the run with one sentence (`tests/test_set_aside.py`).
- A chunk with missing photos keeps its DEM, model, markers and report but gets no orthomosaic, and its row fails.
- `.pause_requested` in the processing folder stops the run at the next chunk boundary (exit 42); relaunch to resume.
- The orthomosaic and texture are 16-bit (the frames are 16-bit; Metashape 2.2.2 cannot write 8-bit). Use the preview JPEG for a quick look.
- A live turn's percent-by-chunk progress is `~/.local/state/vicarius/voyager2/<run id>__<SITE>_<T#>.progress.json`, not `project.json`: `project.json`'s `current_step` only ever reads 1, 2 or 3, since it changes on a stage or chunk change, never a percent tick. A driver batch gives every turn the same `--run-id`, so the file name also needs the turn's own transect (its processing folder's own name, `{SITE}_{T#}_3D`, upper-cased); the run id alone finds a batch, never one turn of it.

## Resume from cold

### Environment

Everything outside Metashape runs under Python 3.10 or newer (`module.yaml` `runtime.python_version`). Install its two dependencies, PyYAML 6.0 or newer and pytest 7.0 or newer, with `pip install -r requirements.txt` against that interpreter. This clone's test suite runs under `/mnt/rip/vicarius_drive/vicarius_ui_os/.venv/bin/python`, which carries both and is the safe explicit choice for a manual run on this box. The colour correction, the flyover and the Sketchfab texture re-encode run under a second interpreter, named by `colour_correction.interpreter`, `flyover.interpreter` and `sketchfab.reencode_interpreter` in `config/voyager2_defaults.yaml`: install `pip install -r requirements-helper.txt` into it (`module.yaml` `runtime.helper_env`).

Metashape Pro is commercial software sold by Agisoft (agisoft.com); Voyager 2 never downloads, installs or activates it. `detect_metashape()` in `src/run_phase2.py` only locates a copy already installed and license-activated, in this order: the `METASHAPE_PATH` environment variable, then `/home/bizon/applications/metashape-pro_2_2_2_amd64/metashape-pro/metashape`, then `metashape` on `PATH`. With none of the three found, it raises "Metashape Pro was not found; set METASHAPE_PATH to its executable" before any Metashape work starts. Set Metashape up once: obtain a Professional license from Agisoft, install version 2.2.2 or newer (`src/step2_export.py` runs inside Metashape's own bundled Python 3.9), and activate the license so the program launches without a prompt. Then either leave the executable at the default path above, point `METASHAPE_PATH` at it, or put it on `PATH`.

### Reading order and tests

Read `/mnt/rip/vicarius_drive/docs/superpowers/specs/2026-09-26-chain-d-voyager2-and-space-guard-design.md` sections 4.6 to 4.17 and Amendment 1, then this file, then `src/run_phase2.py`. Tests: `bash tests/run_checks.sh quick` (the unit tests, under two minutes) and `bash tests/run_checks.sh full` (the whole suite; `bash tests/run_all_tests.sh` runs the same pytest). The fake Metashape in `tests/fake_metashape/` stands in for the real one, so no test starts Metashape or touches a card. `module.yaml` carries the version (the only place it is written) and the contract: what the module needs beyond this clone (`needs`), every outside folder with its environment variable and today's path as the default (`locations`), and the two check commands. Experiments and throwaway copies go in the module's scratch folder, `/mnt/rip/vicarius_scratch/3D_phase2/<YYYYMMDD>-<slug>/` with a `CARD.md`; `tools/probe_own_extent.py` works only there.

## Provenance and links

- Glossary: [CONTEXT.md](CONTEXT.md) in this clone. Decisions: [docs/adr/](docs/adr/README.md), indexed in its README.
- Every Metashape call was proven on MRS_T1_2024_pbl (CPU only, Metashape 2.2.2) before this build, and the export over a given region on two MRS_T1 chunks at 5 mm, except the export with no region (each survey's own grid), the preview's `Image.tostring` and `Image.fromstring`, and the raster removal before the psx save (`drop_rasters` in `src/step2_export.py`). Before the next real run, prove them on a copy of a working copy that holds built orthomosaics: open it, remove every chunk's orthomosaic and elevation assets, save to a new path, reopen both, and confirm the new psx holds no raster assets while the old `.files` bundle still holds its orthomosaic and elevation folders and opens with them. Until then a failed removal is a note, the second free-space reading counts the whole bundle, and a real turn's psx over `REAL_TURN_PSX_CAP_GB` fails the run before the driver uploads it; if the old bundle loses its assets, a resumed run rebuilds every orthomosaic.
- Developer rules: `/mnt/rip/vicarius_drive/CLAUDE.md` and [`CLAUDE.md`](CLAUDE.md) in this clone.

Lauren Olinger
