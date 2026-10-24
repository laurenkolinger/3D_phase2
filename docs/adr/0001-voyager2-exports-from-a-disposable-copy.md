# ADR-0001: Voyager 2 exports from a working copy, drapes the orthomosaic on the mesh, and keeps the registry in one process

Status: accepted
Date: 2026-09-27 02:30 AST (LO)
Source: /mnt/rip/vicarius_drive/docs/superpowers/specs/2026-09-26-chain-d-voyager2-and-space-guard-design.md (C4, C6 and C7 as amended by Amendment 1)

## Context

Voyager 2 must build a DEM and an orthomosaic inside the edited project, which needs a writable open, while the edited project on the Shelf and on the Edit bench must never change. The spike of 2026-09-27 on MRS_T1_2024_pbl showed `buildOrthomosaic` on the DEM takes the DEM's pixel size (3.23 mm), while on the mesh it reaches the native 0.351 mm. The Metashape script runs in Metashape's own Python 3.9, where the registry library has failed to import before (2026-09-06).

## Decision

1. Voyager 2 opens a working copy writable (the driver's pull-back or a test copy with hard-linked frames), saves it after each chunk so a resumed run keeps its built assets, saves it once more as the Voyager 2 psx in the output folder, and never deposits it.
2. The DEM is rebuilt from the edited mesh; the orthomosaic is draped on the mesh by default (`orthomosaic.surface: model`), which departs from decision 16's "built from the DEM" because only the mesh gives the native resolution Lauren asked for. `surface: elevation` remains a parameter.
3. The Metashape side prints events and writes per-chunk result files; `run_phase2.py` is the only registry writer, in the system Python.

## Consequences

- A test run can use the whole real pipeline on a copy and write only row facts.
- The orthomosaic follows the mesh surface, not the DEM's; both come from the same edited mesh, so they agree up to the DEM's interpolation.
- Resume keys on the psx modification time: the copy Voyager 2 last saved reuses its assets; a fresh copy of the same edit reuses only verified exports; a new edit rebuilds everything.

Cost if wrong: switching the surface is one parameter; moving registry writes into Metashape would mean making the registry library Python 3.9 safe and re-plumbing every write.
