# Voyager 2 runs on the CPU by default and writes 16-bit orthomosaics

Date: 2026-09-27 (LO)

The spec's parameters (4.15 and Amendment 1) have every Voyager 2 run use the cards, with `cpu_only` as a per-batch exception. The module ships `compute.gpu_mask: 0` in `config/voyager2_defaults.yaml` instead, so a run touches no card unless a voyagerparams version sets a mask, because VEGA holds both cards for training and a GPU start would take its memory. The orthomosaic and the texture pages are written 16-bit RGBA, not the 8-bit the spec names, because the frames are 16-bit and Metashape 2.2.2 cannot write 8-bit from them; that roughly doubles each orthomosaic (about 11 GB for MRS_T1_2025_pbl at 0.351 mm).

Status: accepted

## Considered options

- GPU by default, `--cpu-only` from `options.cpu_only`: the spec's shape; lost for now because VOYAGER outranks VEGA on the GPU ladder, so a default GPU run would end a training run rather than wait.
- 8-bit export: not available from 16-bit frames in Metashape 2.2.2 without a conversion step outside Metashape.

## Consequences

- A four-timepoint transect takes hours on the CPU at native resolution: the MRS_T1 test run of 2026-09-27 took 14,435 s (about 4 hours), of which the four orthomosaic builds took 11,167 s (about 3.1 hours).
- `cpu_only` stays useful only when a version file sets a mask.
- VIGIL must read 16-bit orthomosaics. Its viewer scales uint16 by the type's range (`tagfab/gui/viewer.py`, `_to_display_uint8`), but its SAM3 helper casts to uint8 without scaling (`tagfab/inference/sam3.py`, `_to_pil`), which wraps 16-bit values; VIGIL's reader work (D1g) has to scale there.
- Switching to GPU by default is one line in `config/voyager2_defaults.yaml` (a mask such as 3 for both cards) once Lauren decides.

Source: /mnt/rip/vicarius_drive/docs/superpowers/specs/2026-09-26-chain-d-voyager2-and-space-guard-design.md (4.15, as amended by Amendment 1 A1.4)
Cost if wrong: one parameter for the GPU default; for 8-bit, a conversion step after the export and a new size estimate.
