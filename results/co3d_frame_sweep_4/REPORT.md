# VGGT latency breakdown

- Input shape: `[4, 3, 518, 518]`
- Runs: `2`, warmup: `1`
- Global layers: `24`, mean sparsity: `49.23%`

| Mode | Full | Patch | Frame attn | Global attn | Heads | Other | Global % | Kernel | Backend total | Prep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 227.334 | 35.948 | 30.337 | 44.932 | 5.283 | 33.677 | 33.746 | 72.706 | 43.412 | 19.8% | - | - | - |
| `fp16_sparse` | 232.916 | 36.088 | 30.773 | 49.665 | 5.281 | 33.728 | 33.791 | 72.800 | 43.590 | 21.3% | 15.033311992883682 | 15.08875197172165 | 0.05543997883796692 |
| `int8_fp16_sparse` | 227.442 | 35.987 | 30.851 | 44.132 | 5.285 | 33.773 | 33.824 | 72.882 | 43.590 | 19.4% | 5.92486397176981 | 9.509711995720863 | 3.5848480239510536 |
| `int8_fp8_sparse` | 226.267 | 36.047 | 30.798 | 43.081 | 5.280 | 33.723 | 33.792 | 72.794 | 43.547 | 19.0% | 4.414207957684994 | 8.585135996341705 | 4.170928038656712 |

## Measurement notes

Global attention is the sum of all 24 global `attn` modules. Kernel/backend/prep are CUDA-event measurements from the sparse runtime. Replay uses `run_selector_on_replay=False`, so selector recomputation is excluded.
