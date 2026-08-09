# VGGT latency breakdown

- Input shape: `[8, 3, 518, 518]`
- Runs: `2`, warmup: `1`
- Global layers: `24`, mean sparsity: `49.64%`

| Mode | Full | Patch | Frame attn | Global attn | Heads | Other | Global % | Kernel | Backend total | Prep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 490.720 | 72.653 | 65.931 | 128.931 | 5.279 | 62.740 | 62.970 | 130.989 | 92.216 | 26.3% | - | - | - |
| `fp16_sparse` | 490.704 | 72.723 | 66.482 | 128.214 | 5.290 | 62.734 | 62.957 | 130.981 | 92.304 | 26.1% | 50.71361601352692 | 50.766080021858215 | 0.05246400833129883 |
| `int8_fp16_sparse` | 462.903 | 72.701 | 66.398 | 100.506 | 5.288 | 62.731 | 62.972 | 130.991 | 92.308 | 21.7% | 20.432255893945694 | 23.240544021129608 | 2.808288127183914 |
| `int8_fp8_sparse` | 459.614 | 72.710 | 66.435 | 97.139 | 5.298 | 62.738 | 62.956 | 130.992 | 92.337 | 21.1% | 15.59276795387268 | 19.788800090551376 | 4.196032136678696 |

## Measurement notes

Global attention is the sum of all 24 global `attn` modules. Kernel/backend/prep are CUDA-event measurements from the sparse runtime. Replay uses `run_selector_on_replay=False`, so selector recomputation is excluded.
