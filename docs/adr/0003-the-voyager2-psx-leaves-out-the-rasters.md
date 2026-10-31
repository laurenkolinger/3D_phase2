# The Voyager 2 psx leaves out the orthomosaic and DEM assets by default

Date: 2026-09-27 (LO)

The spec (Amendment 1, A1.2) saves the Voyager 2 psx with every chunk's rebuilt DEM and orthomosaic (`psx.keep_orthomosaic: true`) and estimated it at 50 to 90 GB. The MRS_T1 test run of 2026-09-27 saved 939 GB (875 GiB): the four orthomosaic assets inside the bundle held 932.6 GB, against 25.9 GB for the same four orthomosaics exported as LZW BigTIFFs. The key is now `psx.keep_ortho_and_dem`, default false: before the save, every orthomosaic and DEM asset is removed from each chunk, so the psx carries the edited model, the markers and the cameras (about 6.5 GB for MRS_T1), and the rasters are delivered only as the exported GeoTIFFs. The removal is not saved into the working copy, so a resumed run still finds the built assets there. The MRS_T1 test run confirmed both the removal and the untouched working copy: `chunk.remove` on the orthomosaic and elevation assets works on Metashape 2.2.2, the saved psx came to the predicted 6.5 GB rather than 939 GB, and the measured sizes are recorded in the README's Outputs and data-dictionary entries section.

Status: accepted

## Considered options

- Keep the rasters in the psx (the spec's default): a 939 GB psx per transect on the Shelf, beside a 34.9 GB set of products that already carries every raster; a Shelf upload of that size takes most of a day and doubles again after an archive-mode rerun.
- Save no psx at all (`psx.save: false`): loses the one Metashape project that holds the edited model with its cameras in the output folder, which a later spot redo or a reprocessing needs.
- Remove only the orthomosaic (the old `keep_orthomosaic: false`): the DEM assets are small (0.1 GB for MRS_T1), but a psx that keeps them next to the exported DEM holds a second copy that can drift from the delivered one.

## Consequences

- Opening the Voyager 2 psx in Metashape shows no orthomosaic or DEM; building one again means rerunning Voyager 2 or building it in the window.
- The working copy on the Voyager 2 stage still grows by the orthomosaic assets during the run (932.6 GB for MRS_T1), so the run's space check reserves `working_estimate_gb_per_timepoint` (300 GB) per timepoint besides `output_estimate_gb_per_timepoint` (20 GB).
- A saved psx over `psx.upload_cap_gb` (50 GB) is reported by the test-run tool and refused by the driver's test deposit unless `--allow-large-psx` is given.
- Amended 2026-10-31: a real turn is held to a fixed cap of its own, `REAL_TURN_PSX_CAP_GB` (50 GB) in `src/run_phase2.py`, rather than to the parameter, so no version file can raise it. With `psx.keep_ortho_and_dem` false, a saved psx over it means the removal kept assets it should have shed, and every timepoint of the run fails, so the driver's turn stops at its module stage before the upload. The free space is read again after the removal, for the whole bundle when the removal raised or left an asset behind; a stop there fails every timepoint, since the transect's output lacks its psx.
- The descriptor `3D_phase2_output_psx` went to 3.0.0.

Source: /mnt/rip/vicarius_drive/docs/superpowers/specs/2026-09-26-chain-d-voyager2-and-space-guard-design.md (Amendment 1, A1.2 and A1.4), measured on the MRS_T1 test run TCRMP_V2TEST_27sep26_LO_MRS1_23ann-25pbl
Cost if wrong: one parameter (`psx.keep_ortho_and_dem: true` in `config/voyager2_defaults.yaml` or a voyagerparams version) and room on the Shelf for a psx of about 940 GB per transect.
