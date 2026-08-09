# VGGT latency breakdown

- Input shape: `[1, 3, 518, 518]`
- Runs: `2`, warmup: `1`
- Global layers: `24`, mean sparsity: `47.16%`

| Mode | Full | Patch | Frame attn | Global attn | Heads | Other | Global % | Kernel | Backend total | Prep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 78.556 | 12.464 | 12.096 | 12.027 | 4.561 | 11.298 | 11.321 | 27.181 | 14.787 | 15.3% | - | - | - |
| `fp16_sparse` | 80.991 | 11.629 | 11.844 | 17.566 | 4.506 | 10.681 | 10.700 | 25.887 | 14.065 | 21.7% | 3.6265600323677063 | 3.810607999563217 | 0.18404796719551086 |
| `int8_fp16_sparse` | 83.433 | 11.639 | 11.903 | 19.810 | 4.489 | 10.683 | 10.706 | 25.878 | 14.204 | 23.7% | 0.7472000000998378 | 5.712031990289688 | 4.96483199018985 |
| `int8_fp8_sparse` | 84.358 | 11.654 | 11.939 | 20.677 | 4.495 | 10.687 | 10.700 | 25.882 | 14.206 | 24.5% | 0.5952640101313591 | 6.177264034748077 | 5.582000024616718 |

## Measurement notes

Global attention is the sum of all 24 global `attn` modules. Kernel/backend/prep are CUDA-event measurements from the sparse runtime. Replay uses `run_selector_on_replay=False`, so selector recomputation is excluded.
