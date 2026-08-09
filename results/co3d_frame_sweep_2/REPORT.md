# VGGT latency breakdown

- Input shape: `[2, 3, 518, 518]`
- Runs: `2`, warmup: `1`
- Global layers: `24`, mean sparsity: `49.54%`

| Mode | Full | Patch | Frame attn | Global attn | Heads | Other | Global % | Kernel | Backend total | Prep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 120.859 | 19.937 | 16.372 | 18.861 | 5.251 | 18.118 | 18.152 | 41.520 | 24.168 | 15.6% | - | - | - |
| `fp16_sparse` | 126.908 | 19.937 | 16.698 | 24.483 | 5.250 | 18.126 | 18.159 | 41.535 | 24.255 | 19.3% | 6.1206880286335945 | 6.2237440049648285 | 0.10305597633123398 |
| `int8_fp16_sparse` | 127.725 | 19.950 | 16.819 | 25.117 | 5.256 | 18.131 | 18.158 | 41.546 | 24.293 | 19.7% | 1.7682720459997654 | 6.766383975744247 | 4.998111929744482 |
| `int8_fp8_sparse` | 127.806 | 19.946 | 16.796 | 25.236 | 5.257 | 18.128 | 18.153 | 41.537 | 24.291 | 19.7% | 1.3675200045108795 | 6.918783992528915 | 5.551263988018036 |

## Measurement notes

Global attention is the sum of all 24 global `attn` modules. Kernel/backend/prep are CUDA-event measurements from the sparse runtime. Replay uses `run_selector_on_replay=False`, so selector recomputation is excluded.
