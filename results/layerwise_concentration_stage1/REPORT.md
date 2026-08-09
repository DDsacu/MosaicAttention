# Concentration-driven layer-wise sparsity: stage 1

## Scope

This stage adds the infrastructure needed to consume a fixed 24-layer sparsity
schedule.  Concentration profile collection is intentionally left for stage 2.
The concentration schedule used below is a preliminary schedule derived from
the existing room, kitchen, and LLFF-fern attention-map analyses.

The original scalar `sparse_ratio` / CDF mask path remains a separate legacy
path.  Exact integer budgeting is enabled only when `layer_sparse_ratios` is
provided.

## Implementation

- `sparse_vggt/schedule.py`
  - bounded mean projection;
  - rank-based concentration-to-ratio mapping;
  - largest-remainder integer block allocation with forced blocks included.
- `SparseAttentionConfig.layer_sparse_ratios`
  - explicit per-global-layer schedule;
  - model-depth validation when the 24 VGGT global blocks are bound.
- Exact mask path
  - mixed patch/special tail block and appended special blocks are always kept;
  - the removal budget is applied only to selectable patch blocks;
  - the sum of removed blocks across all 24 layers matches the requested global
    budget up to the unavoidable one-global-block rounding quantum.
- Runtime/evaluation reporting
  - requested and actual layer sparsity;
  - removed, selected, total, and forced block counts;
  - block-weighted `actual_global_sparsity`.

## Preliminary 30% schedule

Layer sparsity percentages:

```text
L00 18.7  L01 13.5  L02 20.4  L03 25.7  L04 31.7  L05 34.3
L06 31.7  L07 29.1  L08 15.2  L09 27.4  L10 37.0  L11 43.0
L12 44.8  L13 46.5  L14 50.0  L15 48.3  L16 41.3  L17 23.9
L18 22.2  L19 39.6  L20 11.7  L21 37.0  L22 10.0  L23 17.0
```

The real-valued schedule mean is 30%.  Per-input integer allocation produces a
maximum observed absolute global-sparsity error of 0.0143 percentage points.

## Tests

`python -m unittest discover -s tests -v` passes 13/13 tests, including:

- all three backends passing the 100% mask numerical gate;
- legacy scalar/CDF mask tests;
- bounded schedule mean and bounds;
- exact integer budget with forced special blocks;
- final block-weighted 30% global sparsity.

## CO3Dv2 sample experiment

Protocol: 48 available sample categories, one deterministic sequence per
category, 10 frames, seed 0, FP16 model inference, default crop.  This is a
development comparison and is not the official CO3Dv2 result.

| Configuration | AUC@3 | AUC@5 | AUC@15 | AUC@30 | Mean E2E ms | Mean peak GiB | Mean actual sparsity |
|---|---:|---:|---:|---:|---:|---:|---:|
| Exact uniform 30%, FP16 sparse | 19.49 | 26.19 | 34.52 | 37.83 | 462.71 | 6.838 | 30.0036% |
| Concentration 30%, FP16 sparse | 20.05 | 26.56 | 34.78 | 37.94 | 462.59 | 6.838 | 30.0036% |
| Concentration 30%, INT8-QK/FP16-PV | 20.08 | 26.55 | 34.79 | 37.94 | 406.24 | 6.839 | 30.0036% |

All configurations use exactly the same sequence keys and frame indices.
Relative to exact-uniform FP16, concentration FP16 changes mean category AUC by:

- AUC@3: +0.56 percentage points;
- AUC@5: +0.37 percentage points;
- AUC@15: +0.26 percentage points;
- AUC@30: +0.11 percentage points.

The accuracy gain is small and this schedule was calibrated from only three
non-CO3D scenes.  The result establishes that the exact layer-wise mechanism
works and that the initial concentration direction is not obviously harmful;
it is not sufficient to claim a final profile advantage.

## Outputs

- `evaluation/outputs/co3d_sample_exact_uniform30_fp16_sparse.json`
- `evaluation/outputs/co3d_sample_concentration30_fp16_sparse.json`
- `evaluation/outputs/co3d_sample_concentration30_int8_fp16_sparse.json`

## Next stage

Collect Top-k mass, normalized entropy, and Gini directly from the selector's
pooled Q/K block probabilities on a disjoint calibration set.  Freeze the
resulting profile before running the official evaluation split.
