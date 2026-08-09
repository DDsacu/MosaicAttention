# VGGT latency breakdown

- Input shape: `[32, 3, 518, 518]`
- Runs: `1`, warmup: `1`
- Global layers: `24`, mean sparsity: `49.88%`

| Mode | Full | Patch | Frame attn | Global attn | Heads | Other | Global % | Kernel | Backend total | Prep |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `dense` | 4484.902 | 456.984 | 512.417 | 2289.349 | 10.204 | 347.492 | 253.559 | 611.256 | 614.897 | 51.0% | - | - | - |
| `fp16_sparse` | 4199.471 | 494.489 | 514.200 | 1785.809 | 12.349 | 454.094 | 393.722 | 860.165 | 544.808 | 42.5% | 1159.3406105041504 | 1159.3951301574707 | 0.0545196533203125 |
| `int8_fp16_sparse` | 3345.033 | 399.072 | 483.711 | 1078.666 | 10.133 | 454.078 | 366.833 | 831.044 | 552.540 | 32.2% | 466.57177734375 | 485.2666244506836 | 18.694847106933594 |
| `int8_fp8_sparse` | 3418.631 | 532.569 | 459.807 | 939.628 | 13.041 | 470.090 | 455.895 | 939.025 | 547.601 | 27.5% | 334.520546913147 | 361.8677158355713 | 27.347168922424316 |

## Measurement notes

Global attention is the sum of all 24 global `attn` modules. Kernel/backend/prep are CUDA-event measurements from the sparse runtime. Replay uses `run_selector_on_replay=False`, so selector recomputation is excluded.
