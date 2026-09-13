# Sparse-VGGT / FastVGGT / current-best comparison

## Protocol and fairness boundary

- All methods use the same local VGGT-1B `model.pt`, the same ordered image files, and one RTX 4090 process at a time.
- Latency is synchronized model-forward E2E only; image loading and task metrics are excluded. Warm-up=2, measured runs=5.
- Dense, Sparse-VGGT, and ours run FP16 autocast. The released FastVGGT code forces BF16 and retains its internal per-block synchronization/cache-empty operations.
- Sparse-VGGT uses upstream commit `7e8824f`, requested sparsity 0.5 plus CDF 0.7; report its measured sparsity because this rule may retain more than 50% blocks.
- FastVGGT uses release commit `6526e27`, merge from global layer 0 and merge ratio 0.9.
- Ours uses camera-calibrated sensitivity schedule + dual pooling + `all_heads_global_safe`, exact mean sparsity 0.5, INT8-QK/FP16-PV.
- Camera is CO3Dv2 seen (41 categories, 2080 sequences, 10 frames, seed 0, no BA). Geometry jointly evaluates depth and world-point reconstruction with one forward per scene.

Input/signature gates: latency=INCOMPLETE; camera=INCOMPLETE; geometry=seven_scenes:INCOMPLETE, nrgbd:INCOMPLETE, dtu:INCOMPLETE.

## Real-frame E2E latency

Pending: no GPU result has passed the completion and identical-input gates.

## Camera pose: CO3Dv2

| Method | AUC@3 | AUC@5 | AUC@15 | AUC@30 | Actual sparsity | Output |
|---|---:|---:|---:|---:|---:|---|

## Depth + point reconstruction: seven_scenes

| Method | AbsRel ↓ | delta1 ↑ | Edge F1 ↑ | Chamfer ↓ | Completion@5cm ↑ | Scenes | Output |
|---|---:|---:|---:|---:|---:|---:|---|

## Depth + point reconstruction: nrgbd

| Method | AbsRel ↓ | delta1 ↑ | Edge F1 ↑ | Chamfer ↓ | Completion@5cm ↑ | Scenes | Output |
|---|---:|---:|---:|---:|---:|---:|---|

## Depth + point reconstruction: dtu

| Method | AbsRel ↓ | delta1 ↑ | Edge F1 ↑ | Chamfer ↓ | Completion@5cm ↑ | Scenes | Output |
|---|---:|---:|---:|---:|---:|---:|---|

## Interpretation rule

Do not attribute a difference solely to the attention operator: Sparse-VGGT couples Top-K with a CDF floor, FastVGGT uses BF16 token merging, and ours uses an exact sparse block budget. The paired datasets/checkpoint make task quality comparable, while measured actual sparsity and native precision must remain visible when interpreting efficiency.

Machine-readable tables: [comparison.json](comparison.json).
