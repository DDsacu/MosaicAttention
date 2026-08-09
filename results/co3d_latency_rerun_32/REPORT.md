# VGGT latency breakdown

- Input shape: `[32, 3, 518, 518]`
- Runs: `1`, warmup: `1`
- Global layers: `24`, mean sparsity: `49.88%`

| Mode | Full | Patch | Frame attn | Global attn | Heads | Other | Global % | Kernel | Backend total | Prep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 3531.289 | 351.382 | 394.712 | 1725.919 | 6.406 | 299.603 | 302.983 | 608.992 | 450.283 | 48.9% | - | - | - |
| `fp16_sparse` | 3205.015 | 351.815 | 393.888 | 1378.995 | 6.482 | 299.757 | 302.690 | 608.929 | 471.389 | 43.0% | 902.8435821533203 | 902.9014739990234 | 0.057891845703125 |
| `int8_fp16_sparse` | 2681.694 | 351.776 | 398.741 | 846.314 | 6.502 | 304.787 | 301.508 | 612.797 | 472.066 | 31.6% | 375.8649272918701 | 394.48681831359863 | 18.621891021728516 |
| `int8_fp8_sparse` | 2588.672 | 348.664 | 391.190 | 775.597 | 6.484 | 300.960 | 305.426 | 612.869 | 460.351 | 30.0% | 285.2446403503418 | 312.4871654510498 | 27.242525100708008 |

## Measurement notes

Global attention is the sum of all 24 global `attn` modules. Kernel/backend/prep are CUDA-event measurements from the sparse runtime. Replay uses `run_selector_on_replay=False`, so selector recomputation is excluded.
