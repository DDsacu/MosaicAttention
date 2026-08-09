# VGGT latency breakdown

- Input shape: `[1, 3, 518, 518]`
- Runs: `1`, warmup: `1`
- Global layers: `24`, mean sparsity: `47.16%`

| Mode | Full | Patch | Frame attn | Global attn | Heads | Other | Global % | Kernel | Backend total | Prep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 77.865 | 12.349 | 11.954 | 11.976 | 4.555 | 11.204 | 11.228 | 26.986 | 14.599 | 15.4% | - | - | - |
| `fp16_sparse` | 83.775 | 12.283 | 12.405 | 18.174 | 4.552 | 10.874 | 10.722 | 26.148 | 14.765 | 21.7% | 3.699840009212494 | 3.8819199949502945 | 0.1820799857378006 |
| `int8_fp16_sparse` | 83.851 | 11.862 | 11.914 | 19.888 | 4.493 | 10.709 | 10.720 | 25.923 | 14.265 | 23.7% | 0.7566719949245453 | 5.7485760152339935 | 4.991904020309448 |
| `int8_fp8_sparse` | 85.010 | 11.809 | 12.170 | 20.790 | 4.494 | 10.706 | 10.722 | 25.922 | 14.319 | 24.5% | 0.6046080067753792 | 6.161056026816368 | 5.556448020040989 |

## Measurement notes

Global attention is the sum of all 24 global `attn` modules. Kernel/backend/prep are CUDA-event measurements from the sparse runtime. Replay uses `run_selector_on_replay=False`, so selector recomputation is excluded.
