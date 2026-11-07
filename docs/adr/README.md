# Decision records for 3D_phase2

Last updated: 2026-11-07 (LO)

This folder holds the architecture decision records (ADRs) for the `3D_phase2` module: short notes that record that a decision was made and why, so a future reader does not undo it by accident. Format rules for every level are in `/mnt/rip/vicarius_drive/docs/agents/domain.md`; the rule that triggers a record is in the `Every change batch` section of `/mnt/rip/vicarius_drive/CLAUDE.md` under "Decision records".

## Index

| Number | Decision | Status |
|---|---|---|
| [0001](0001-voyager2-exports-from-a-disposable-copy.md) | Voyager 2 exports from a working copy, drapes the orthomosaic on the mesh, and keeps the registry in one process | accepted |
| [0002](0002-cpu-by-default-and-16-bit-orthomosaics.md) | Voyager 2 runs on the CPU by default and writes 16-bit orthomosaics | accepted |
| [0003](0003-the-voyager2-psx-leaves-out-the-rasters.md) | The Voyager 2 psx leaves out the orthomosaic and DEM assets by default | accepted |
| [0004](0004-each-survey-on-its-own-extent.md) | Each survey is exported on its own extent at its own resolution, with no shared frame | accepted |
| [0005](0005-flyover-is-a-2d-pan-and-zoom-not-a-blender-render.md) | The flyover video is a 2D pan and zoom over the orthomosaic, not a Blender render of the mesh | superseded by ADR-0009 |
| [0006](0006-the-working-copy-never-keeps-an-internal-orthomosaic.md) | The working copy never keeps an internal orthomosaic | accepted |
| [0007](0007-sketchfab-copy-uses-metashape-not-blender.md) | The Sketchfab copy is built with Metashape's own Python API, not Blender | accepted |
| [0008](0008-sketchfab-colour-check-compares-renders-not-texel-histograms.md) | The Sketchfab colour check compares rendered views, not a texel-weighted texture histogram | accepted |
| [0009](0009-flyover-is-a-blender-3d-render-after-all.md) | The flyover video is a Blender 3D render of the textured model after all | accepted |

## Numbering

- Files are `NNNN-slug.md`, four digits, sequential: `0001-first-decision.md`, then `0002-...`. Scan this folder for the highest number and add one.
- `0000-template.md` is the blank form. Copy it to start a record; never renumber it, delete it, or count it as a decision.
- A superseded record stays in place with `Status: superseded by ADR-NNNN`; the newer record names the one it replaces.

## The bar

Write a record only when all three hold:

1. Hard to reverse: changing the decision later costs real work or breaks something downstream.
2. Surprising without context: a future reader will look at the code and wonder why it was done this way.
3. A real trade-off: there were genuine alternatives and one was chosen for specific reasons.

An easy-to-reverse choice gets reversed, not recorded. An obvious choice surprises nobody. A choice with no alternative has nothing to record beyond "we did the obvious thing". What qualifies: architectural shape; integration patterns with other modules or with the platform; technology choices that carry lock-in; boundary and scope decisions, including an explicit "this module does not own X"; deliberate deviations from the obvious path; constraints not visible in the code; and rejected alternatives when the rejection is non-obvious.

## Required lines

- `Source:` citing the TODO uid (the `T20260902-214210` form) from `/mnt/rip/vicarius_drive/vicarius/_METADATA/logs/todo.md`, or the path of the spec or plan under `/mnt/rip/vicarius_drive/docs/superpowers/`, that the decision came from. A record without a source is incomplete.
- `Cost if wrong:` one sentence on what undoing the decision takes.

## Which folder

- Decisions about this module's own code, data shapes, UI or boundaries: here.
- Decisions that bind the platform or more than one module (the launcher, the lock registry, the data dictionary, the hooks, the rules file): `/mnt/rip/vicarius_drive/docs/adr/` in the harness, never here.
- Decisions about the TCRMP 3D registry: `/mnt/rip/vicarius_drive/vicarius/_METADATA/3d/docs/adr/`.

## When

A record is written in the same change as the decision, alongside the changelog line in `/mnt/rip/vicarius_drive/vicarius/_METADATA/logs/changelog.md`, and committed with the code it explains.
