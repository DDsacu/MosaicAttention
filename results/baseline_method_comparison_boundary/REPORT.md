# Sparse-VGGT / FastVGGT / current-best comparison

## Protocol and fairness boundary

- All methods use the same local VGGT-1B `model.pt` and the same ordered inputs. Formal latency runs require an exclusive RTX 4090; task-quality jobs may run on shared GPUs, and their embedded timing is not used as performance evidence.
- Latency is synchronized model-forward E2E only; image loading and task metrics are excluded. Warm-up=2, measured runs=5.
- Dense, Sparse-VGGT, and ours run FP16 autocast. The released FastVGGT code forces BF16 and retains its internal per-block synchronization/cache-empty operations.
- Sparse-VGGT uses upstream commit `7e8824f`, requested sparsity 0.5 plus CDF 0.7; report its measured sparsity because this rule may retain more than 50% blocks.
- FastVGGT uses release commit `6526e27`, merge from global layer 0 and merge ratio 0.9.
- Ours uses camera-calibrated sensitivity schedule + dual pooling + `all_heads_global_safe`, exact mean sparsity 0.5, INT8-QK/FP16-PV.
- Camera is CO3Dv2 seen (41 categories, 2080 sequences, 10 frames, seed 0, no BA). Geometry jointly evaluates depth and world-point reconstruction with one forward per scene.

Input/signature gates: latency=PASS; camera=INCOMPLETE; geometry=seven_scenes:INCOMPLETE, nrgbd:INCOMPLETE, dtu:INCOMPLETE.

## Real-frame E2E latency

| Method | 96 frames | 128 frames | 160 frames | 192 frames |
|---|---:|---:|---:|---:|
| Dense VGGT | 15990.39 | 26746.14 | -- | -- |
| Sparse-VGGT | 9398.04 | 14803.41 | -- | -- |
| FastVGGT | 9945.18 | 14551.73 | 21250.91 | 27853.60 |
| Ours (best-50%) | 11541.35 | -- | -- | -- |

Values are mean milliseconds. See [latency plot](latency_sweep.png).

### RTX 4090 frame boundary

| Method | Last successful point | First OOM point | Peak memory at last success | Mean E2E at last success |
|---|---:|---:|---:|---:|
| Dense VGGT | 128 | 160 | 17.589 GiB | 26,746.14 ms |
| Sparse-VGGT | 128 | 160 | 17.167 GiB | 14,803.41 ms |
| FastVGGT | 192 | 200 | 18.099 GiB | 27,853.60 ms |
| Ours (best-50%) | 96 | 128 | 17.560 GiB | 11,541.35 ms |

The sweep uses the first 96/128/160/192/200 real images from one CO3Dv2
sequence. Preprocessing produces an input tensor of `[frames, 3, 518, 518]`.
All methods have identical ordered-image and tensor SHA-256 hashes at every
shared successful frame count. Each successful point uses two warm-ups and
five synchronized model-forward measurements; image loading is excluded.

This is a **shared-GPU boundary run**, not the exclusive-GPU formal latency
run. Other jobs occupied approximately 0.85--3.59 GiB on GPU 0 while the new
high-frame points were collected. The per-process peak-memory values above are
PyTorch peaks for the evaluated method, but whether an allocation OOMs depends
on total free device memory. Consequently:

- the successful points are valid evidence that the configuration runs at
  that frame count under the observed load;
- the first-OOM points are conservative lower bounds on an exclusive 4090;
- the latency means are provisional because co-running work can introduce
  contention;
- FastVGGT may exceed 192 frames on an exclusive card, while the current sweep
  cannot establish that claim because 200 frames OOMed with about 3.59 GiB
  occupied externally.

At 96 frames, Sparse-VGGT is fastest in this shared run (9.40 s), followed by
FastVGGT (9.95 s), ours (11.54 s), and Dense (15.99 s). Ours uses noticeably
more memory than Sparse-VGGT at the same point (17.56 versus 14.47 GiB), so the
current dual-pooling/all-head selector and mask pipeline has a material memory
overhead at long sequences. The current-best camera-accuracy configuration is
therefore not yet the best long-sequence memory implementation.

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

Machine-readable tables: [comparison.json](comparison.json), [comparison.csv](comparison.csv).
