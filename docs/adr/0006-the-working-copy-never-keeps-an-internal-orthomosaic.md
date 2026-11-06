# 0006. The working copy never keeps an internal orthomosaic

Date: 2026-11-06. Status: accepted. Source: Lauren, 2026-11-06 ("this needs to be really flagged as massive mistake and something you must avoid and never build into a workflow"), after the first real Voyager 2 batch.

## Context

Voyager 2 builds each survey's orthomosaic inside the local working copy of the edited folder, then exports the delivered GeoTIFF. Metashape's internal orthomosaic keeps every source photo flattened at full resolution with all its zoom levels, so a person could re-edit the seams between photos; Voyager 2 never edits seams. Measured on MRS T1 (2026-11-03): the edited folder was 558 GB; after Voyager 2 the working copy was 1,490 GB, of which 956 GB were internal orthomosaics (394 GB for one survey against an exported GeoTIFF of about 12 GB; 95 percent of one store was the flattened photos). Across the 99 TCRMP transects that would have been about 90 TB.

## Decision

As soon as everything that reads a survey's internal orthomosaic is done (the GeoTIFF export and its check, the colour correction of the exported file, markers, reports, preview, flyover), Voyager 2 removes every orthomosaic asset of that survey from the working copy and saves it (`drop_orthomosaic` in `src/step2_export.py`). The working copy after Voyager 2 is the post-edit folder plus the rebuilt DEM (about 0.1 GB per survey). `psx.keep_ortho_and_dem: true` keeps them, for a deliberate exception only.

## Consequences

- A transect needs about 650 GB of room while it builds instead of about 1.6 TB, and the 3D folder never grows by terabytes.
- A run stopped after a survey's removal reuses that survey's recorded products; only a survey stopped before its removal rebuilds its orthomosaic.
- Test `tests/test_psx_content_and_space.py::test_the_saved_psx_carries_the_edited_model_and_markers_only` pins that no working-copy chunk keeps an orthomosaic.
