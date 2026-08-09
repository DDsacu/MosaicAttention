# VGGT latency breakdown

- Input shape: `[64, 3, 518, 518]`
- Runs: `1`, warmup: `1`
- Global layers: `24`, mean sparsity: `49.85%`

| Mode | Full | Patch | Frame attn | Global attn | Heads | Other | Global % | Kernel | Backend total | Prep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 9679.925 | 697.026 | 768.241 | 6075.712 | 6.737 | 605.527 | 607.424 | 1219.688 | 919.259 | 62.8% | - | - | - |
| `fp16_sparse` | 7681.416 | 670.592 | 727.909 | 4395.915 | 6.166 | 504.129 | 506.052 | 1016.346 | 870.654 | 57.2% | 3547.891876220703 | 3547.94091796875 | 0.049041748046875 |
| `int8_fp16_sparse` | 5060.729 | 578.056 | 640.921 | 2044.289 | 6.300 | 504.821 | 505.911 | 1017.032 | 780.431 | 40.4% | 1261.22265625 | 1307.5299758911133 | 46.30731964111328 |
| `int8_fp8_sparse` | 5008.134 | 578.750 | 664.451 | 1849.787 | 6.160 | 544.490 | 540.449 | 1091.099 | 824.048 | 36.9% | 979.8076133728027 | 1054.2466850280762 | 74.43907165527344 |

## Measurement notes

Global attention is the sum of all 24 global `attn` modules. Kernel/backend/prep are CUDA-event measurements from the sparse runtime. Replay uses `run_selector_on_replay=False`, so selector recomputation is excluded.
