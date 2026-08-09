# VGGT latency breakdown

- Input shape: `[32, 3, 518, 518]`
- Runs: `1`, warmup: `1`
- Global layers: `24`, mean sparsity: `25.02%`

| Mode | Full | Patch | Frame attn | Global attn | Heads | Other | Global % | Kernel | Backend total | Prep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 4102.027 | 304.740 | 504.604 | 2103.184 | 5.939 | 252.048 | 363.653 | 621.641 | 567.858 | 51.3% | - | - | - |
| `fp16_sparse` | 4164.692 | 329.718 | 463.580 | 2069.150 | 5.935 | 257.971 | 484.935 | 748.841 | 553.403 | 49.7% | 1543.5480842590332 | 1543.6030616760254 | 0.0549774169921875 |
| `int8_fp16_sparse` | 3696.173 | 340.386 | 528.073 | 1405.404 | 5.940 | 345.938 | 461.958 | 813.836 | 608.474 | 38.0% | 723.6621437072754 | 742.7504997253418 | 19.088356018066406 |
| `int8_fp8_sparse` | 3205.019 | 335.855 | 480.247 | 1188.963 | 5.936 | 252.244 | 385.814 | 643.994 | 555.960 | 37.1% | 539.5806436538696 | 567.3504018783569 | 27.769758224487305 |

## Measurement notes

Global attention is the sum of all 24 global `attn` modules. Kernel/backend/prep are CUDA-event measurements from the sparse runtime. Replay uses `run_selector_on_replay=False`, so selector recomputation is excluded.
