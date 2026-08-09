# VGGT latency breakdown

- Input shape: `[2, 3, 518, 518]`
- Runs: `1`, warmup: `1`
- Global layers: `24`, mean sparsity: `49.54%`

| Mode | Full | Patch | Frame attn | Global attn | Heads | Other | Global % | Kernel | Backend total | Prep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 121.874 | 20.137 | 16.518 | 19.023 | 5.289 | 18.344 | 18.233 | 41.866 | 24.331 | 15.6% | - | - | - |
| `fp16_sparse` | 126.792 | 20.026 | 16.559 | 24.257 | 5.256 | 18.177 | 18.203 | 41.636 | 24.314 | 19.1% | 6.11680006980896 | 6.2060800194740295 | 0.08927994966506958 |
| `int8_fp16_sparse` | 127.422 | 20.195 | 16.662 | 24.652 | 5.246 | 18.176 | 18.203 | 41.625 | 24.289 | 19.3% | 1.7500160336494446 | 6.565343946218491 | 4.815327912569046 |
| `int8_fp8_sparse` | 128.064 | 20.139 | 16.721 | 25.161 | 5.259 | 18.188 | 18.205 | 41.652 | 24.391 | 19.6% | 1.3758400082588196 | 6.992704063653946 | 5.616864055395126 |

## Measurement notes

Global attention is the sum of all 24 global `attn` modules. Kernel/backend/prep are CUDA-event measurements from the sparse runtime. Replay uses `run_selector_on_replay=False`, so selector recomputation is excluded.
