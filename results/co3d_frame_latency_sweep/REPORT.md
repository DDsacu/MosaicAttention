# CO3Dv2 frame-count latency breakdown

## Experimental setup

- Dataset: `CO3Dv2_sample`
- Fixed sequence: `wineglass/589_88409_176220`
- Source image resolution: **1056 × 1878 (W × H)** for every frame
- Model input tensor resolution: **518 × 518** after VGGT preprocessing (reported as `[N, 3, 518, 518]`)
- Frame counts: **1, 2, 4, 8, 16, 32**; frames are the sorted first N RGB files from the same sequence
- 24 global-attention layers; fixed 50% replay block mask; `run_selector_on_replay=False`
- 2 measured runs and 1 warmup per point; CUDA event timing

## Summary: E2E and global-attention scaling

| Frames | Input tensor | Mode | E2E (ms) | Global (ms) | Global share | Kernel (ms) | Backend (ms) | Prep (ms) |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | `[ 1, 3, 518, 518 ]` | `dense` | 78.56 | 12.03 | 15.3% | - | - | - |
| 1 | `[ 1, 3, 518, 518 ]` | `fp16_sparse` | 80.99 | 17.57 | 21.7% | 3.6265600323677063 | 3.810607999563217 | 0.18404796719551086 |
| 1 | `[ 1, 3, 518, 518 ]` | `int8_fp16_sparse` | 83.43 | 19.81 | 23.7% | 0.7472000000998378 | 5.712031990289688 | 4.96483199018985 |
| 1 | `[ 1, 3, 518, 518 ]` | `int8_fp8_sparse` | 84.36 | 20.68 | 24.5% | 0.5952640101313591 | 6.177264034748077 | 5.582000024616718 |
| 2 | `[ 2, 3, 518, 518 ]` | `dense` | 120.86 | 18.86 | 15.6% | - | - | - |
| 2 | `[ 2, 3, 518, 518 ]` | `fp16_sparse` | 126.91 | 24.48 | 19.3% | 6.1206880286335945 | 6.2237440049648285 | 0.10305597633123398 |
| 2 | `[ 2, 3, 518, 518 ]` | `int8_fp16_sparse` | 127.72 | 25.12 | 19.7% | 1.7682720459997654 | 6.766383975744247 | 4.998111929744482 |
| 2 | `[ 2, 3, 518, 518 ]` | `int8_fp8_sparse` | 127.81 | 25.24 | 19.7% | 1.3675200045108795 | 6.918783992528915 | 5.551263988018036 |
| 4 | `[ 4, 3, 518, 518 ]` | `dense` | 227.33 | 44.93 | 19.8% | - | - | - |
| 4 | `[ 4, 3, 518, 518 ]` | `fp16_sparse` | 232.92 | 49.66 | 21.3% | 15.033311992883682 | 15.08875197172165 | 0.05543997883796692 |
| 4 | `[ 4, 3, 518, 518 ]` | `int8_fp16_sparse` | 227.44 | 44.13 | 19.4% | 5.92486397176981 | 9.509711995720863 | 3.5848480239510536 |
| 4 | `[ 4, 3, 518, 518 ]` | `int8_fp8_sparse` | 226.27 | 43.08 | 19.0% | 4.414207957684994 | 8.585135996341705 | 4.170928038656712 |
| 8 | `[ 8, 3, 518, 518 ]` | `dense` | 490.72 | 128.93 | 26.3% | - | - | - |
| 8 | `[ 8, 3, 518, 518 ]` | `fp16_sparse` | 490.70 | 128.21 | 26.1% | 50.71361601352692 | 50.766080021858215 | 0.05246400833129883 |
| 8 | `[ 8, 3, 518, 518 ]` | `int8_fp16_sparse` | 462.90 | 100.51 | 21.7% | 20.432255893945694 | 23.240544021129608 | 2.808288127183914 |
| 8 | `[ 8, 3, 518, 518 ]` | `int8_fp8_sparse` | 459.61 | 97.14 | 21.1% | 15.59276795387268 | 19.788800090551376 | 4.196032136678696 |
| 16 | `[ 16, 3, 518, 518 ]` | `dense` | 1173.78 | 421.12 | 35.9% | - | - | - |
| 16 | `[ 16, 3, 518, 518 ]` | `fp16_sparse` | 1128.13 | 375.42 | 33.3% | 198.38876962661743 | 198.4419355392456 | 0.05316591262817383 |
| 16 | `[ 16, 3, 518, 518 ]` | `int8_fp16_sparse` | 1017.71 | 264.95 | 26.0% | 79.98102402687073 | 87.86310374736786 | 7.882079720497131 |
| 16 | `[ 16, 3, 518, 518 ]` | `int8_fp8_sparse` | 1001.75 | 248.92 | 24.8% | 60.516191601753235 | 71.39872002601624 | 10.882528424263 |
| 32 | `[ 32, 3, 518, 518 ]` | `dense` | 2897.68 | 1401.77 | 48.4% | - | - | - |
| 32 | `[ 32, 3, 518, 518 ]` | `fp16_sparse` | 2628.26 | 1132.09 | 43.1% | 770.8508853912354 | 770.9155025482178 | 0.06461715698242188 |
| 32 | `[ 32, 3, 518, 518 ]` | `int8_fp16_sparse` | 2188.38 | 690.97 | 31.6% | 310.69753408432007 | 329.3253927230835 | 18.627858638763428 |
| 32 | `[ 32, 3, 518, 518 ]` | `int8_fp8_sparse` | 2120.48 | 623.81 | 29.4% | 234.99371194839478 | 262.2403359413147 | 27.246623992919922 |

## Detailed component breakdown

| Frames | Mode | Patch embed | Frame attn | Global attn | Camera | Depth | Point | Heads total | Other |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `dense` | 12.46 | 12.10 | 12.03 | 4.56 | 11.30 | 11.32 | 27.18 | 14.79 |
| 1 | `fp16_sparse` | 11.63 | 11.84 | 17.57 | 4.51 | 10.68 | 10.70 | 25.89 | 14.06 |
| 1 | `int8_fp16_sparse` | 11.64 | 11.90 | 19.81 | 4.49 | 10.68 | 10.71 | 25.88 | 14.20 |
| 1 | `int8_fp8_sparse` | 11.65 | 11.94 | 20.68 | 4.49 | 10.69 | 10.70 | 25.88 | 14.21 |
| 2 | `dense` | 19.94 | 16.37 | 18.86 | 5.25 | 18.12 | 18.15 | 41.52 | 24.17 |
| 2 | `fp16_sparse` | 19.94 | 16.70 | 24.48 | 5.25 | 18.13 | 18.16 | 41.54 | 24.26 |
| 2 | `int8_fp16_sparse` | 19.95 | 16.82 | 25.12 | 5.26 | 18.13 | 18.16 | 41.55 | 24.29 |
| 2 | `int8_fp8_sparse` | 19.95 | 16.80 | 25.24 | 5.26 | 18.13 | 18.15 | 41.54 | 24.29 |
| 4 | `dense` | 35.95 | 30.34 | 44.93 | 5.28 | 33.68 | 33.75 | 72.71 | 43.41 |
| 4 | `fp16_sparse` | 36.09 | 30.77 | 49.66 | 5.28 | 33.73 | 33.79 | 72.80 | 43.59 |
| 4 | `int8_fp16_sparse` | 35.99 | 30.85 | 44.13 | 5.28 | 33.77 | 33.82 | 72.88 | 43.59 |
| 4 | `int8_fp8_sparse` | 36.05 | 30.80 | 43.08 | 5.28 | 33.72 | 33.79 | 72.79 | 43.55 |
| 8 | `dense` | 72.65 | 65.93 | 128.93 | 5.28 | 62.74 | 62.97 | 130.99 | 92.22 |
| 8 | `fp16_sparse` | 72.72 | 66.48 | 128.21 | 5.29 | 62.73 | 62.96 | 130.98 | 92.30 |
| 8 | `int8_fp16_sparse` | 72.70 | 66.40 | 100.51 | 5.29 | 62.73 | 62.97 | 130.99 | 92.31 |
| 8 | `int8_fp8_sparse` | 72.71 | 66.44 | 97.14 | 5.30 | 62.74 | 62.96 | 130.99 | 92.34 |
| 16 | `dense` | 149.04 | 152.23 | 421.12 | 5.40 | 125.58 | 126.07 | 257.05 | 194.34 |
| 16 | `fp16_sparse` | 149.03 | 152.33 | 375.42 | 5.39 | 125.57 | 126.10 | 257.06 | 194.30 |
| 16 | `int8_fp16_sparse` | 149.03 | 152.40 | 264.95 | 5.39 | 125.58 | 126.09 | 257.06 | 194.27 |
| 16 | `int8_fp8_sparse` | 149.04 | 152.35 | 248.92 | 5.39 | 125.57 | 126.19 | 257.15 | 194.30 |
| 32 | `dense` | 290.77 | 312.21 | 1401.77 | 5.94 | 251.61 | 252.45 | 510.00 | 382.94 |
| 32 | `fp16_sparse` | 290.84 | 312.38 | 1132.09 | 5.93 | 251.50 | 252.46 | 509.89 | 383.06 |
| 32 | `int8_fp16_sparse` | 290.94 | 312.65 | 690.97 | 5.93 | 251.69 | 252.46 | 510.09 | 383.73 |
| 32 | `int8_fp8_sparse` | 290.88 | 312.40 | 623.81 | 5.93 | 251.68 | 252.48 | 510.10 | 383.29 |

## Interpretation

- Global attention becomes the dominant component as N grows: dense global share is 15.3% (1 frame), 19.8% (4), 26.3% (8), 35.9% (16), and 48.4% (32).
- At 1–2 frames, sparse quantization/preparation overhead is not amortized; INT8/FP8 is slower than dense.
- At 8 frames, INT8-FP8 reduces E2E from 490.72 ms to 459.61 ms (6.3%).
- At 32 frames, INT8-FP8 reduces E2E from 2897.68 ms to 2120.48 ms (26.8%); global attention falls from 1401.77 ms to 623.81 ms.
- The non-global components scale substantially with N as well, especially heads and frame attention, so global attention is not the only E2E bottleneck.
- `Kernel` is sparse attention kernel time; `Backend` includes kernel plus sparse backend work; `Prep = Backend - Kernel`. Dense has no sparse backend fields.

## Visualizations

- [E2E latency vs frame count](e2e_latency.png)
- [Peak memory vs frame count](peak_memory.png)
- [Global attention share vs frame count](global_share.png)
- [Global attention latency vs frame count](global_attention_latency.png)
- [Component stacked breakdown](component_breakdown.png)

## Reproduction

Example for 16 frames:

```bash
CUDA_HOME=/usr/local/cuda-12.8 LD_LIBRARY_PATH=/usr/local/cuda-12.8/extras/CUPTI/lib64:/usr/local/cuda-12.8/lib64:$LD_LIBRARY_PATH \
  /home/pzz/miniforge3/envs/sparsevggt/bin/python benchmarks/latency_breakdown.py \
  --config /tmp/vggt_frame_sweep/16.yaml \
  --output results/co3d_frame_sweep_16 --runs 2 --warmup 1
```


## Peak memory sweep

Peak memory is measured with `torch.cuda.reset_peak_memory_stats()` and reports process-level `max_memory_allocated()`; memory held by unrelated processes is not included. The fixed sequence has source resolution 1056 × 1878 and model tensor resolution 518 × 518.

| Frames | Dense (GiB) | FP16 sparse (GiB) | INT8-FP16 sparse (GiB) | INT8-FP8 sparse (GiB) | Status |
|---:|---:|---:|---:|---:|---|
| 1 | 7.02 | 7.02 | 7.02 | 7.02 | completed |
| 2 | 7.20 | 7.20 | 7.20 | 7.20 | completed |
| 4 | 7.75 | 7.75 | 7.75 | 7.75 | completed |
| 8 | 9.09 | 9.09 | 9.09 | 9.09 | completed |
| 16 | 9.49 | 9.52 | 9.52 | 9.52 | completed |
| 32 | 10.30 | 10.39 | 10.39 | 10.39 | completed |
| 64 | 11.98 | 13.98 | 13.98 | 14.12 | completed |
| 96 | 14.78 | 18.03 | 18.03 | 18.28 | completed |
| 128 | - | - | - | - | OOM during sparse mask capture; attempted allocation 688 MiB |

The largest completed input is 96 frames. The 128-frame point is included as an OOM boundary rather than a latency/memory datapoint.
