# CO3Dv2 latency component breakdown (rerun)

## Setup

- Fixed sequence: `CO3Dv2_sample/wineglass/589_88409_176220`
- Source resolution: **1056 × 1878**; model tensor resolution: **518 × 518**
- Sparse configuration: `sparse_ratio=0.50`, 24 global layers, fixed replay mask
- Timing: 1 measured run, 1 warmup per point; CUDA event timing
- Completed latency points: **1/2/4/8/16/32/64 frames**
- 96 frames OOM in `depth_head` (attempted 1.03 GiB allocation); 128 frames was explicitly attempted and OOM in sparse global-attention mask capture (attempted 688 MiB allocation)

## Component breakdown

| Frames | Mode | Full | Patch | Frame attn | Global attn | Heads | Other | Global % |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `dense` | 77.86 | 12.35 | 11.95 | 11.98 | 26.99 | 14.60 | 15.4% |
| 1 | `fp16_sparse` | 83.78 | 12.28 | 12.41 | 18.17 | 26.15 | 14.76 | 21.7% |
| 1 | `int8_fp16_sparse` | 83.85 | 11.86 | 11.91 | 19.89 | 25.92 | 14.26 | 23.7% |
| 1 | `int8_fp8_sparse` | 85.01 | 11.81 | 12.17 | 20.79 | 25.92 | 14.32 | 24.5% |
| 2 | `dense` | 121.87 | 20.14 | 16.52 | 19.02 | 41.87 | 24.33 | 15.6% |
| 2 | `fp16_sparse` | 126.79 | 20.03 | 16.56 | 24.26 | 41.64 | 24.31 | 19.1% |
| 2 | `int8_fp16_sparse` | 127.42 | 20.20 | 16.66 | 24.65 | 41.62 | 24.29 | 19.3% |
| 2 | `int8_fp8_sparse` | 128.06 | 20.14 | 16.72 | 25.16 | 41.65 | 24.39 | 19.6% |
| 4 | `dense` | 227.91 | 36.00 | 30.46 | 45.02 | 72.85 | 43.58 | 19.8% |
| 4 | `fp16_sparse` | 232.78 | 36.05 | 30.74 | 49.54 | 72.83 | 43.62 | 21.3% |
| 4 | `int8_fp16_sparse` | 227.58 | 36.22 | 30.83 | 44.04 | 72.85 | 43.65 | 19.3% |
| 4 | `int8_fp8_sparse` | 226.44 | 36.18 | 30.81 | 42.92 | 72.86 | 43.67 | 19.0% |
| 8 | `dense` | 491.46 | 72.80 | 65.98 | 128.99 | 131.17 | 92.52 | 26.2% |
| 8 | `fp16_sparse` | 491.41 | 72.86 | 66.24 | 128.40 | 131.20 | 92.71 | 26.1% |
| 8 | `int8_fp16_sparse` | 463.92 | 73.06 | 66.29 | 100.62 | 131.18 | 92.76 | 21.7% |
| 8 | `int8_fp8_sparse` | 460.54 | 72.94 | 66.26 | 97.40 | 131.16 | 92.78 | 21.1% |
| 16 | `dense` | 1266.63 | 161.48 | 167.89 | 448.95 | 279.55 | 208.76 | 35.4% |
| 16 | `fp16_sparse` | 1219.08 | 162.88 | 161.68 | 411.49 | 274.66 | 208.37 | 33.8% |
| 16 | `int8_fp16_sparse` | 1101.48 | 161.37 | 164.58 | 292.76 | 275.47 | 207.30 | 26.6% |
| 16 | `int8_fp8_sparse` | 1085.35 | 160.13 | 162.51 | 278.11 | 278.33 | 206.27 | 25.6% |
| 32 | `dense` | 3531.29 | 351.38 | 394.71 | 1725.92 | 608.99 | 450.28 | 48.9% |
| 32 | `fp16_sparse` | 3205.01 | 351.81 | 393.89 | 1378.99 | 608.93 | 471.39 | 43.0% |
| 32 | `int8_fp16_sparse` | 2681.69 | 351.78 | 398.74 | 846.31 | 612.80 | 472.07 | 31.6% |
| 32 | `int8_fp8_sparse` | 2588.67 | 348.66 | 391.19 | 775.60 | 612.87 | 460.35 | 30.0% |
| 64 | `dense` | 9679.92 | 697.03 | 768.24 | 6075.71 | 1219.69 | 919.26 | 62.8% |
| 64 | `fp16_sparse` | 7681.42 | 670.59 | 727.91 | 4395.91 | 1016.35 | 870.65 | 57.2% |
| 64 | `int8_fp16_sparse` | 5060.73 | 578.06 | 640.92 | 2044.29 | 1017.03 | 780.43 | 40.4% |
| 64 | `int8_fp8_sparse` | 5008.13 | 578.75 | 664.45 | 1849.79 | 1091.10 | 824.05 | 36.9% |

## OOM boundary

| Input | Result |
|---:|---|
| 64 | All four modes completed |
| 96 | OOM during latency measurement at `depth_head`, 1.03 GiB allocation failed |
| 128 | Explicitly attempted; OOM during sparse global-attention mask capture, 688 MiB allocation failed |

## Plots

- [Four-mode component breakdown](component_breakdown.png)
- [Global-attention latency rerun](global_attention_latency_rerun.png)
- [Peak-memory plot](../co3d_frame_latency_sweep/peak_memory.png)
