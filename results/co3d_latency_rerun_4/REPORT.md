# VGGT latency breakdown

- Input shape: `[4, 3, 518, 518]`
- Runs: `1`, warmup: `1`
- Global layers: `24`, mean sparsity: `49.23%`

| Mode | Full | Patch | Frame attn | Global attn | Heads | Other | Global % | Kernel | Backend total | Prep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 227.914 | 35.997 | 30.464 | 45.021 | 5.255 | 33.761 | 33.838 | 72.855 | 43.578 | 19.8% | - | - | - |
| `fp16_sparse` | 232.784 | 36.047 | 30.745 | 49.537 | 5.245 | 33.759 | 33.827 | 72.831 | 43.624 | 21.3% | 14.939776062965393 | 14.99971204996109 | 0.05993598699569702 |
| `int8_fp16_sparse` | 227.585 | 36.220 | 30.829 | 44.036 | 5.247 | 33.764 | 33.836 | 72.847 | 43.653 | 19.3% | 5.936799958348274 | 9.45628798007965 | 3.5194880217313766 |
| `int8_fp8_sparse` | 226.444 | 36.185 | 30.812 | 42.922 | 5.262 | 33.770 | 33.828 | 72.860 | 43.666 | 19.0% | 4.426143988966942 | 8.558687955141068 | 4.132543966174126 |

## Measurement notes

Global attention is the sum of all 24 global `attn` modules. Kernel/backend/prep are CUDA-event measurements from the sparse runtime. Replay uses `run_selector_on_replay=False`, so selector recomputation is excluded.
