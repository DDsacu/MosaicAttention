# VGGT latency breakdown

- Input shape: `[32, 3, 518, 518]`
- Runs: `1`, warmup: `1`
- Global layers: `24`, mean sparsity: `74.71%`

| Mode | Full | Patch | Frame attn | Global attn | Heads | Other | Global % | Kernel | Backend total | Prep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 4540.275 | 531.017 | 487.513 | 2035.150 | 6.253 | 456.712 | 457.913 | 920.878 | 565.717 | 44.8% | - | - | - |
| `fp16_sparse` | 3508.380 | 292.491 | 516.381 | 1415.237 | 5.916 | 253.128 | 403.794 | 662.838 | 621.433 | 40.3% | 706.1493511199951 | 706.2026767730713 | 0.053325653076171875 |
| `int8_fp16_sparse` | 3108.610 | 481.784 | 455.051 | 762.040 | 11.183 | 454.061 | 419.848 | 885.092 | 524.643 | 24.5% | 205.63376140594482 | 223.90668869018555 | 18.272927284240723 |
| `int8_fp8_sparse` | 3135.570 | 549.245 | 497.243 | 854.299 | 5.927 | 252.266 | 385.181 | 643.374 | 591.408 | 27.2% | 195.53833675384521 | 222.43593835830688 | 26.89760160446167 |

## Measurement notes

Global attention is the sum of all 24 global `attn` modules. Kernel/backend/prep are CUDA-event measurements from the sparse runtime. Replay uses `run_selector_on_replay=False`, so selector recomputation is excluded.
