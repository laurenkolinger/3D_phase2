# Each survey is exported on its own extent at its own resolution

Date: 2026-10-31 (LO)

Voyager 2 used to rebuild every DEM of a transect, take the union of their footprints as one shared frame, and export every DEM, orthomosaic, preview and markers pixel over that frame, each raster snapped outward to a multiple of its own pixel size. That padded every raster to the area of the largest survey (the MRS T1 preview of September 2026 sits in the top third of a mostly black picture) and could shift a raster by a fraction of a pixel against the grid Metashape built. Each survey is now exported on the grid Metashape built for it: the DEM and orthomosaic exports pass no region and no resolution, `src/raster_extent.py` reads each raster's extent and pixel size from the world file its export wrote, and an export whose world file is rotated, not square or not at the built resolution fails its row. Where the surveys of a transect overlap is decided in VIGIL, which already places each time point from its own world file. This reverses decision 16's "one shared grid" in `/mnt/rip/vicarius_drive/docs/superpowers/specs/2026-09-26-manual-edit-chain-decisions.md` and C5 in `/mnt/rip/vicarius_drive/docs/superpowers/specs/2026-09-26-chain-d-voyager2-and-space-guard-design.md`.

Status: accepted

## Considered options

- Keep the shared frame: every raster padded to the union, the frame moving whenever a new year joins a transect so every earlier year is exported again, and a snap that may resample by a fraction of a pixel.
- Keep the shared frame but anchor it on Metashape's own grid: still pads every raster to the union and still moves with a new year.

## Consequences

- The manifest goes to schema 2.0.0: the header's `grid` and each time point's `frame` are gone; each time point carries `ortho_extent`, `ortho_pixel_size`, `dem_extent`, `dem_pixel_size`, `dem_width_px` and `dem_height_px`, and `dem_meters_per_pixel` is null when the survey is unscaled, as `meters_per_pixel` already was. A run refuses an output folder holding a schema 1 manifest before Metashape starts, and a resume record from the shared-frame layout is never reused, so no padded product is carried forward.
- Every coordinate stays in the one chunk world frame the manual edit placed every chunk in, so the world files of a transect still overlay in metres; only the rasters' areas differ.
- The markers CSV pixels are computed against each survey's own orthomosaic, as they always were, and the preview is cut to the bounding box of the pixels the model covers.
- The DEM is rebuilt and checkpointed per survey, before that survey's exports, instead of every DEM before the first export; `dem.resolution_mm` applies only to a rebuilt DEM, since a `step1_elevation` DEM is exported as Voyager 1 built it.
- The readers of the old frame (VIGIL's manifest check, the driver's orthomosaic pull, which reads major 1 only, and the tooltips that say "one shared frame") change with this decision.

Source: /mnt/rip/vicarius_drive/docs/superpowers/plans/2026-10-31-voyager2-own-extent-and-settings.md (task W1, item 1, and the ruling of 2026-10-31 16:10 AST)
Cost if wrong: restoring a frame means adding the union and the region export back, re-exporting every transect, and another manifest MAJOR bump that VIGIL and the driver follow.
