# 3D Phase 2

Phase 2 of the 3D photogrammetry pipeline: automatic scaling, dual model export, and orthomosaic generation.

This module wraps the second half of the [3D_vicarius](https://github.com/laurenkolinger/3D_vicarius) pipeline into the VICARIUS module system.

## Purpose

Automates:
- **Step 2**: Automatic scaling with coded target detection — detects circular 20-bit coded targets, adds scale bars, validates accuracy (PASS/FAIL)
- **Step 3**: Dual model export (hi-poly + lo-poly), orthomosaic generation, frame movement to output/

## Prerequisites

Before running Phase 2:
1. **Phase 1** (`3D_phase1`) must be complete (step 0 + step 1)
2. **Manual straightening step** must be done (open PSX files in Metashape GUI, straighten and crop each model)

## Quick Start

```bash
# Run interactively (recommended)
python src/run_phase2.py

# Or with arguments
python src/run_phase2.py --project /path/to/project_dir

# Through VICARIUS CLI
python $VICARIUS_ROOT/start_vicarius.py
# Select [4] Run a Module -> 3D_phase2
```

## Input

| Input | Type | Description |
|-------|------|-------------|
| PROJECT_DIR | directory | The project directory from Phase 1, containing PSX files, analysis_params.yaml, and tracking CSV |

## Outputs

| Output | Format | Location | Description |
|--------|--------|----------|-------------|
| Hi-poly models | .obj + .tif | `output/models/{MODEL_ID}/` | Full-resolution 3D models |
| Lo-poly models | .obj + .tif | `output/models/{MODEL_ID}/` | Decimated models (10x reduction) |
| Full orthomosaics | .tif | `output/orthomosaics/{MODEL_ID}/` | Single-file orthomosaic |
| Tiled orthomosaics | .tif | `output/orthomosaics/{MODEL_ID}/` | Tiled orthomosaic (1m tiles) |
| Hi-poly reports | .pdf | `output/reports/` | Processing reports |
| Lo-poly reports | .pdf | `output/reports/` | Processing reports |
| Output PSX | .psx | `output/psx/` | Final PSX with hi-poly + lo-poly chunks |
| Frames | .tiff | `output/frames/{MODEL_ID}/` | Moved from processing/frames/ |

## Workflow: PASS / FAIL / Re-run

After Step 2 runs automatic scaling:

- **PASS models**: Proceed directly to Step 3 for export
- **FAIL models**: Require manual intervention

### Handling FAIL Models

1. Open the PSX file in `$PROJECT_DIR/processing/psxraw/` with Metashape GUI
2. For the failed chunk:
   - Check that coded targets are detected correctly
   - Manually position markers if needed
   - Add/adjust scale bars with known distances
   - Apply the scale transformation
3. Save the PSX and close Metashape
4. Edit the tracking CSV (`status_*.csv`): change the `Scale` column from `FAIL` to `PASS`
5. Re-run this module on the same PROJECT_DIR

The module is **idempotent** — it safely skips already-processed models:
- Step 2 skips models with Scale="PASS" or "DONE"
- Step 3 skips models with Scale="DONE"

## Parameters

Configured in `analysis_params.yaml`:

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| scale_error_threshold | float | 0.05 | Max acceptable scale error in meters |
| scale_bars | list | - | Scale bar definitions (start/end markers, distance) |
| decimation_factor | int | 10 | Lo-poly face reduction factor |
| enable_texture_gpu | bool | false | GPU for texture generation |
| enable_orthomosaic_gpu | bool | true | GPU for orthomosaic generation |
| ortho_tile_size | float | 1.0 | Tile size in meters |
| camera_overlap_reduction.target_overlap | int | 3 | Target cameras per surface point |

### Scale Bar Configuration

```yaml
model_processing:
  scale_bars:
    - start_marker: "target 1000"
      end_marker: "target 1010"
      distance: 0.75  # meters
    - start_marker: "target 1020"
      end_marker: "target 1030"
      distance: 0.75
  scale_error_threshold: 0.05  # 50mm (generous)
                                # 0.009 (9mm, typical)
                                # 0.005 (5mm, conservative)
```

## Runtime Requirements

- **Python 3.9** (bundled with Metashape)
- **Agisoft Metashape Pro** >= 2.1.1
- **GPU** recommended for orthomosaic generation

## Full 3D Pipeline

```
Phase 1 (3D_phase1)
  └─ Step 0: Frame extraction (FFmpeg)
  └─ Step 1: Initial 3D processing (Metashape)

Manual Step: Straighten and crop models in Metashape GUI

Phase 2 (3D_phase2)    ← YOU ARE HERE
  └─ Step 2: Automatic scaling (coded targets)
  └─ [Manual: Fix FAIL models if needed]
  └─ Step 3: Dual export + orthomosaics
```

## Logging Integration

This module integrates with VICARIUS logging:
```python
from vicarius_log import get_log
log = get_log()
log.process_start("3D_phase2", purpose="...", study="S2_3D_structure")
```

## Changelog

- v0.1.0 (2026-02-13): Initial version — split from 3D_vicarius
