# VGGT latency breakdown

- Input shape: `[8, 3, 518, 518]`
- Runs: `1`, warmup: `1`
- Global layers: `24`, mean sparsity: `49.64%`

| Mode | Full | Patch | Frame attn | Global attn | Heads | Other | Global % | Kernel | Backend total | Prep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 491.455 | 72.797 | 65.975 | 128.990 | 5.298 | 62.818 | 63.058 | 131.174 | 92.518 | 26.2% | - | - | - |
| `fp16_sparse` | 491.405 | 72.856 | 66.245 | 128.397 | 5.292 | 62.826 | 63.079 | 131.198 | 92.710 | 26.1% | 50.84271955490112 | 50.89910292625427 | 0.056383371353149414 |
| `int8_fp16_sparse` | 463.921 | 73.056 | 66.292 | 100.624 | 5.304 | 62.833 | 63.048 | 131.185 | 92.763 | 21.7% | 20.502944111824036 | 23.313984096050262 | 2.811039984226227 |
| `int8_fp8_sparse` | 460.543 | 72.935 | 66.259 | 97.401 | 5.298 | 62.821 | 63.045 | 131.164 | 92.783 | 21.1% | 15.647808015346527 | 19.898303985595703 | 4.250495970249176 |

## Measurement notes

Global attention is the sum of all 24 global `attn` modules. Kernel/backend/prep are CUDA-event measurements from the sparse runtime. Replay uses `run_selector_on_replay=False`, so selector recomputation is excluded.
