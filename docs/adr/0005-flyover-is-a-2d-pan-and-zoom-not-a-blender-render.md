# The flyover video is a 2D pan and zoom over the orthomosaic, not a Blender render of the mesh

Date: 2026-11-05 (LO)

Task W4 in `/mnt/rip/vicarius_drive/docs/superpowers/plans/2026-10-31-voyager2-own-extent-and-settings.md` designed the flyover as a Blender-headless render of the edited mesh and its texture, with a four-beat camera path (top-down, swivel to an oblique view along the long axis, a zoom to colony scale and back, return to start). That render was never built (survey `s4_voyager2.md`, T20261104-171356: "where is our preview video for V2? I wanted that made. this is not made"). The build this ADR documents instead reads the delivered orthomosaic GeoTIFF directly with rasterio, decimated, and composites frames with Pillow: the camera path is a three-beat glide (whole survey, closer zoom along the transect's long axis, back to the whole view), entirely top-down, with no 3D perspective shot. This is cheaper (CPU only, a real render in 10 to 20 seconds per survey against the module's own "about 10 minutes" budget), needs no mesh or texture assets, and could be built and trialled in one sitting, matching the build's own instruction to build the trial first, cheap and CPU only, and make it the real step only after it works.

Status: superseded by ADR-0006

## Considered options

- Blender headless on the edited mesh (Task W4's own design): shows the 3D shape and an oblique "look up the long edge" view the 2D version cannot; costs more to build (loading a textured OBJ, lighting, a camera rig) and more to render per survey, and was never attempted.
- A video of the DEM instead of the orthomosaic: the DEM is far smaller, but a colour, photographic flyover is what Lauren asked for ("a smooth flyover of each model"), and the orthomosaic is the colour product.

## Consequences

- No "swivel to oblique" shot and no literal "colony scale" close-up (a 2D crop cannot show the mesh's relief); the close zoom instead shows a smaller length of the transect at a higher magnification, still top-down.
- The scale bar is valid and shown on every frame, not only "the top-down parts" as Task W4's design put it, because every frame here is top-down.
- Switching to a Blender render later is a new renderer, not a parameter: it would mean a new `src/` module, a new subprocess contract, and very likely a new descriptor major version if the product's shape changes (for example if Blender's output resolution or encoding differs from this one).
- The settings key, the descriptor and the delivered path (`flyover/<readable_id>_flyover.mp4`) are shaped to be renderer-agnostic, so a later switch would not need to rename anything downstream.

Source: T20261104-171356 (survey `/mnt/rip/vicarius_drive/.superpowers/sdd/2026-11-05-nov-todos/surveys/s4_voyager2.md`); build brief package P10 (voyager2-flyover), `/mnt/rip/vicarius_drive/.superpowers/sdd/2026-11-05-nov-todos/briefs/COMMON.md`; Task W4, `/mnt/rip/vicarius_drive/docs/superpowers/plans/2026-10-31-voyager2-own-extent-and-settings.md`.
Cost if wrong: building the Blender renderer separately and switching `flyover.enabled`'s step to call it instead; the settings key and the descriptor do not need to change for that switch alone.
