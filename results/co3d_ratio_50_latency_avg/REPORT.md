# VGGT latency breakdown

- Input shape: `[32, 3, 518, 518]`
- Runs: `5`, warmup: `2`
- Global layers: `24`, mean sparsity: `49.88%`

| Mode | Full | Patch | Frame attn | Global attn | Heads | Other | Global % | Kernel | Backend total | Prep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 4169.158 | 437.625 | 464.940 | 2011.124 | 7.483 | 353.426 | 371.854 | 732.763 | 522.705 | 48.2% | - | - | - |
| `fp16_sparse` | 3753.108 | 470.263 | 451.116 | 1616.158 | 8.323 | 317.586 | 365.217 | 691.126 | 524.446 | 43.1% | 1061.9494598388671 | 1062.0032684326172 | 0.05380859375 |
| `int8_fp16_sparse` | 3340.572 | 425.763 | 507.448 | 1096.646 | 8.168 | 345.605 | 394.874 | 748.647 | 562.068 | 32.8% | 470.02053089141845 | 488.6964984893799 | 18.675967597961424 |
| `int8_fp8_sparse` | 3114.846 | 441.756 | 461.624 | 921.327 | 7.813 | 340.503 | 402.917 | 751.234 | 538.905 | 29.6% | 327.00687980651855 | 354.340013885498 | 27.33313407897949 |

## Measurement notes

Global attention is the sum of all 24 global `attn` modules. Kernel/backend/prep are CUDA-event measurements from the sparse runtime. Replay uses `run_selector_on_replay=False`, so selector recomputation is excluded.
