# VGGT latency breakdown

- Input shape: `[16, 3, 518, 518]`
- Runs: `2`, warmup: `1`
- Global layers: `24`, mean sparsity: `49.82%`

| Mode | Full | Patch | Frame attn | Global attn | Heads | Other | Global % | Kernel | Backend total | Prep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 1173.777 | 149.036 | 152.233 | 421.120 | 5.405 | 125.575 | 126.067 | 257.046 | 194.342 | 35.9% | - | - | - |
| `fp16_sparse` | 1128.131 | 149.026 | 152.325 | 375.420 | 5.388 | 125.566 | 126.102 | 257.056 | 194.304 | 33.3% | 198.38876962661743 | 198.4419355392456 | 0.05316591262817383 |
| `int8_fp16_sparse` | 1017.709 | 149.033 | 152.396 | 264.951 | 5.391 | 125.578 | 126.090 | 257.058 | 194.270 | 26.0% | 79.98102402687073 | 87.86310374736786 | 7.882079720497131 |
| `int8_fp8_sparse` | 1001.754 | 149.038 | 152.350 | 248.916 | 5.387 | 125.574 | 126.189 | 257.151 | 194.298 | 24.8% | 60.516191601753235 | 71.39872002601624 | 10.882528424263 |

## Measurement notes

Global attention is the sum of all 24 global `attn` modules. Kernel/backend/prep are CUDA-event measurements from the sparse runtime. Replay uses `run_selector_on_replay=False`, so selector recomputation is excluded.
