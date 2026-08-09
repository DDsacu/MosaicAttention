# VGGT latency breakdown

- Input shape: `[32, 3, 518, 518]`
- Runs: `2`, warmup: `1`
- Global layers: `24`, mean sparsity: `49.88%`

| Mode | Full | Patch | Frame attn | Global attn | Heads | Other | Global % | Kernel | Backend total | Prep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 2897.679 | 290.766 | 312.208 | 1401.768 | 5.943 | 251.607 | 252.446 | 509.997 | 382.941 | 48.4% | - | - | - |
| `fp16_sparse` | 2628.255 | 290.842 | 312.381 | 1132.088 | 5.930 | 251.500 | 252.457 | 509.887 | 383.058 | 43.1% | 770.8508853912354 | 770.9155025482178 | 0.06461715698242188 |
| `int8_fp16_sparse` | 2188.382 | 290.936 | 312.653 | 690.972 | 5.935 | 251.687 | 252.464 | 510.086 | 383.735 | 31.6% | 310.69753408432007 | 329.3253927230835 | 18.627858638763428 |
| `int8_fp8_sparse` | 2120.475 | 290.880 | 312.400 | 623.805 | 5.935 | 251.685 | 252.477 | 510.096 | 383.293 | 29.4% | 234.99371194839478 | 262.2403359413147 | 27.246623992919922 |

## Measurement notes

Global attention is the sum of all 24 global `attn` modules. Kernel/backend/prep are CUDA-event measurements from the sparse runtime. Replay uses `run_selector_on_replay=False`, so selector recomputation is excluded.
