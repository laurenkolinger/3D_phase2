# The Sketchfab copy is built with Metashape's own Python API, not Blender

Date: 2026-11-06 (LO)

Lauren ruled that the Sketchfab-ready copy of a delivered survey (decimated, re-textured, exported
as OBJ/MTL/JPEG and uploaded) is built entirely with Metashape's own Python API: importModel,
Model.copy, decimateModel, buildUV, buildTexture and publishData inside a temporary chunk of the
same document step2_export.py already has open, never a separate Blender headless render. The
colour correction already applied to the delivered OBJ's texture pages must survive this copy
exactly, which only holds if the low-poly copy's new texture is baked from those corrected pixels
(buildTexture's `source_data=ModelData`, `transfer_texture=True`) rather than rebuilt from the
photos, the one path that would undo the correction; `src/sketchfab_copy.py`'s colour check
confirms this on every survey before anything is zipped or published.

Status: accepted

## Considered options

- Blender headless, importing the delivered OBJ and its corrected texture, decimating and
  re-baking there: a second renderer with its own subprocess contract (the same shape ADR 0005
  rejected for the flyover video), needing its own import of a multi-gigabyte texture set and its
  own colour-management path to keep the correction intact; never attempted, because Metashape
  already holds the model open and already has the exact operations needed (decimateModel,
  buildUV, buildTexture) in one process, with no second copy of the texture ever written to reach
  them.
- Metashape's own API, in the same running document (the choice made): no second process, no
  second colour-management path to get wrong, and the temporary chunk is removed before the
  caller saves the project, so nothing about it touches the delivered psx.

## Consequences

- The retroactive tool (`tools/sketchfab_publish.py`, for a survey Voyager 2 already finished)
  still needs its own headless Metashape process, since it has no running document to join; it
  launches `src/sketchfab_copy.py`'s own CLI the same way `run_phase2.py` launches
  `step2_export.py`.
- `decimateModel`, `buildUV` and `buildTexture` are Chunk methods with no per-model override
  for the two latter, not Model methods, so every call in `sketchfab_copy.py` makes B the
  chunk's current model first (`chunk.model = model_b`); this was verified against the installed
  Metashape 2.2.2 Python API by introspection before the module was written (no project data
  needed, `Metashape.app.gpu_mask = 0` first), because the brief's own wording (`source_model`,
  `Document.publishData`) did not match the real API (`source_asset`, `Chunk.publishData`).
- A later switch to a different tool for this step (Blender, or anything else) would be a new
  `src/` module and a new subprocess contract for the retroactive tool, not a parameter; the
  descriptor and the delivered path (`sketchfab/<readable_id>/<readable_id>_sketchfab.zip`) do
  not need to change for that switch alone.

Source: Lauren Olinger's direct build brief for the Sketchfab copy feature, 2026-11-06 (this
conversation; no TODO uid or `docs/superpowers/` spec exists for this ad hoc build, unlike ADR
0005's flyover, which had both).
Cost if wrong: building a Blender (or other) renderer as a new `src/` module and switching this
step's call to it; the settings block, the descriptor and the delivered path do not need to
change for that switch alone.
