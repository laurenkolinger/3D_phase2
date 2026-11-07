# The Sketchfab colour check compares rendered views, not a texel-weighted texture histogram

Date: 2026-11-07 (LO)

The first build's colour check (`docs/adr/0007`) compared the delivered model's texture pages
against the Sketchfab copy's one exported page as a pooled, per-channel histogram of every
non-empty texel, weighted by how many texels each page held. The first real run of the merged
feature refused a real survey (MRS T1 2024 Annual) on that histogram: red mean 94.9 against 99.1,
red 95th percentile 150 against 157, green 95th percentile 147 against 152. An orthographic
straight-down render of the delivered model and of the refused copy, the same camera and the same
render path, agreed to within 0.24 levels in mean and 1 level in every percentile, with a per-pixel
mean absolute difference of 2.9. The histogram was wrong: a decimated, re-baked copy packs the same
visible surface into a different-shaped UV layout than the delivered model's own, so a texel in one
can cover far more or less of the real surface than the corresponding texel in the other, and a
histogram that merely counts texels inherits that bias as if it were a colour difference. The gate
is now a comparison of the two models rendered from the same three camera views inside Metashape
(`Model.renderImage`, verified by introspection against the installed 2.2.2 Python API before this
module was written, the same discipline `docs/adr/0007` already holds every Metashape call in this
module to): straight down over the whole model, plus two obliques looking along its own length, one
from each end. The texel-weighted histogram is kept in the same record, computed and written every
time, but as information only: it no longer decides whether a survey publishes.

Status: accepted

## Considered options

- Keep the texel histogram as the gate and tune its tolerances looser: rejected outright. The
  bias is structural (it tracks UV layout, not colour), so no tolerance number is correct for
  every survey; loosening it enough to pass MRS T1 2024 Annual would also pass surveys with a
  real colour fault of a similar size.
- Compare the two models' raw vertex colours or per-face colours instead of a render: rejected.
  The delivered model carries no per-vertex colour (its colour lives entirely in its texture),
  and a face-level comparison would face the identical layout-correspondence problem the texel
  histogram already has, just one level removed.
- Render both models and compare the rendered pixels (the choice made): a render is what a
  Sketchfab viewer actually sees, so comparing renders answers the real question directly,
  with no layout correspondence to get wrong. Three views, not one, so a defect visible only
  from an angle the straight-down view foreshortens away (a baked-in seam along a vertical
  face, say) is not invisible to the check the way a single top-down pass would leave it.

## Consequences

- `src/sketchfab_copy.py` gained `_model_bounds` (a stride-sampled bounding box, not a full
  vertex scan: BOUNDS_SAMPLE_TARGET bounds the cost on a multi-million-vertex survey model),
  `_render_views` (the three views, picking the delivered model's own smallest bounding-box
  extent as "up" and the largest of the other two as "length", verified against the real
  MRS_T1_2023ann survey: 5.71 by 2.88 by 1.04 m, length by width by relief in that order),
  `_render_view_image`, `paired_render_histograms` (validity is alpha in both renders, not the
  texel histogram's own brightness threshold, since a render's background is genuinely
  transparent) and `compare_rendered_views`. The written `colour_check.json` now carries
  `render_check` (the gate) and `texel_histogram` (the old comparison, kept as information
  only) under the same top-level `passed`/`reasons` the registry fact and every caller already
  read; the data dictionary descriptor (`3D_phase2_sketchfab`) is bumped to schema_version 2.0.0
  for the shape change.
- A new named tolerance, `MAD_TOLERANCE_LEVELS` (6.0), gates the mean absolute pixel difference
  alongside the existing per-channel mean (2 levels) and percentile (4 levels) tolerances: a
  render comparison has registration and anti-aliasing noise between two different meshes of
  the same surface that a pooled histogram never did (the refused survey's own correct copy
  read 2.9), so a single combined number that tolerates that noise, without passing a multi-
  level colour fault, needed its own named limit rather than reusing the histogram's two.
- The fake Metashape (`tests/fake_metashape/Metashape.py`) gained `Model.renderImage`,
  `Calibration`, vertex coordinates parsed from a test fixture's own OBJ, and a general
  `Matrix` (list-of-rows, `Translation`, `Rotation`, matrix-matrix multiplication) in place of
  the uniform-scale placeholder it held before; every test that reaches the colour check sets
  `RENDER_IMAGE_PX` down from its own production default (768) to keep the suite fast, since
  this fake, like the texel one before it, builds its images in pure Python.
- The keyring entry for the Sketchfab API token changed from `sketchfab_api_key` to
  `sketchfab_token` in the same batch (an unrelated fix the same review carried), reflecting
  where Lauren's real token already lives.

Source: the coordinator's relayed finding from the first real run of the merged P23 feature,
2026-11-07 (this conversation; reproduction files were `/mnt/rip/driver_staging/sketchfab/
MRS_T1_2024ann/sketchfab_result.json` for the refused histogram and a scratch `A.png`/`B.png`
render pair for the matching render comparison, neither kept past the session that made them).
Cost if wrong: the render check would need a fourth view, a different tolerance, or a different
render call; none of that changes the written record's own top-level `passed`/`reasons` contract,
only what decides them, so no other caller or descriptor field would need to change again.
