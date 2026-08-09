# VGGT latency breakdown

- Input shape: `[16, 3, 518, 518]`
- Runs: `1`, warmup: `1`
- Global layers: `24`, mean sparsity: `49.82%`

| Mode | Full | Patch | Frame attn | Global attn | Heads | Other | Global % | Kernel | Backend total | Prep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 1266.628 | 161.477 | 167.890 | 448.954 | 6.328 | 136.446 | 136.777 | 279.551 | 208.756 | 35.4% | - | - | - |
| `fp16_sparse` | 1219.079 | 162.876 | 161.681 | 411.490 | 5.877 | 134.773 | 134.011 | 274.660 | 208.371 | 33.8% | 210.6811227798462 | 210.73487758636475 | 0.05375480651855469 |
| `int8_fp16_sparse` | 1101.484 | 161.371 | 164.582 | 292.759 | 5.368 | 136.225 | 133.882 | 275.475 | 207.296 | 26.6% | 82.50982403755188 | 90.38547253608704 | 7.875648498535156 |
| `int8_fp8_sparse` | 1085.346 | 160.131 | 162.513 | 278.109 | 5.380 | 137.194 | 135.754 | 278.328 | 206.266 | 25.6% | 62.63091206550598 | 73.5143358707428 | 10.883423805236816 |

## Measurement notes

Global attention is the sum of all 24 global `attn` modules. Kernel/backend/prep are CUDA-event measurements from the sparse runtime. Replay uses `run_selector_on_replay=False`, so selector recomputation is excluded.
