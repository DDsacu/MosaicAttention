# DualCalib-2D + INT8/FP8：输入帧数 E2E latency sweep

## 结论

在单张 NVIDIA GeForce RTX 4090 上，论文当前主方法成功跑通 4–128 帧。输入为真实且互不重复的 NRGBD kitchen 图像，模型输入分辨率固定为 `392x518`。10 次 clean E2E 的中位数从 4 帧的 **418.64 ms** 增长到 128 帧的 **8.451 s**；128 帧 peak memory 为 **18.05 GiB**。

随着帧数增加，global attention 重新成为主要增长项：其 profiled latency 从 4 帧的 287.59 ms 增长到 128 帧的 3.901 s，在 profiled E2E 中的占比从 57.4% 经中间区间下降后回升至 **46.1%**。其中 native sparse kernel 在 128 帧占 2.173 s；selector 和 mask 分别占 292.0 ms 和 301.9 ms。

## 方法配置

- 模型/checkpoint：`facebook/VGGT-1B`
- 方法：selective DualCalib-2D（L12–L15）
- token layout：L12–L15 使用 `anemoi_ragged_2d_calibrated`；其余 20 层保留稳定 1D layout
- selector：所有层使用 Dual Avg/Max 和 `all_heads_global_safe`；L12–L15 额外使用离线 calibrated rank
- layer allocation：24 层 sensitivity-driven schedule，名义平均 sparsity 50%
- sparse backend：Anemoi/EVG `evg_d64_int8_fp8_sparse`
- 精度：INT8-QK + FP8-PV，Q128/K64/D64
- 性能优化：fused pooling、threshold-safe global top-k、workspace reuse、route replay cache、optimized attention glue
- 输入：`/home/pzz/data/neural_rgbd/kitchen/images` 中排序后的前 N 张真实图像，不循环复制
- 每个点：2 次 warm-up、10 次 clean E2E、2 次 component profiling
- clean E2E 包含完整 VGGT forward（aggregator + camera/depth/point prediction heads），不包含磁盘读取和图像预处理
- GPU：RTX 4090 24 GiB；4–32 帧运行于 GPU 0，64–128 帧因 GPU 0 被其他任务抢占而在空闲 GPU 2 重新独立测量

## E2E latency 与显存

| Frames | Model input | Mean E2E | Median E2E | P95 E2E | Std | Peak memory | Actual sparsity |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 392x518 | 405.88 ms | 418.64 ms | 432.21 ms | 42.00 ms | 7.43 GiB | 51.66% |
| 8 | 392x518 | 708.99 ms | 696.15 ms | 772.21 ms | 33.44 ms | 8.67 GiB | 51.82% |
| 16 | 392x518 | 1.314 s | 1.278 s | 1.477 s | 105.48 ms | 9.01 GiB | 51.85% |
| 32 | 392x518 | 2.351 s | 2.342 s | 2.387 s | 21.16 ms | 9.71 GiB | 51.89% |
| 64 | 392x518 | 3.513 s | 3.494 s | 3.607 s | 61.32 ms | 11.59 GiB | 51.89% |
| 96 | 392x518 | 6.114 s | 5.774 s | 7.539 s | 729.95 ms | 14.62 GiB | 51.89% |
| 128 | 392x518 | 8.454 s | 8.451 s | 8.469 s | 8.92 ms | 18.05 GiB | 51.89% |

96 帧 clean timing 中有两个明显慢样本（6.915 s、8.051 s），而其余 8 次为 5.764–5.777 s；因此该点应优先引用 median，后续做论文图时建议在独占机器上复测以消除系统干扰。

实际稀疏率约 51.9% 而非恰好 50%，因为 sensitivity schedule 的 50% 是逻辑 block 目标；L12–L15 ragged layout 的 valid token 数和强制安全块共同决定最终有效 token-pair sparsity。本表报告 runtime 实测值。

## Profiled latency 拆分

以下分项来自 2 次带 instrumentation 的完整 forward 均值，不能与 clean E2E 相加混用。

| Frames | Profiled E2E | Global attention | Selector | Mask | Native sparse kernel | Backend total |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 502.16 ms | 287.59 ms | 20.42 ms | 154.70 ms | 3.55 ms | 11.32 ms |
| 8 | 694.06 ms | 334.33 ms | 38.43 ms | 171.83 ms | 12.32 ms | 24.05 ms |
| 16 | 1.283 s | 530.53 ms | 55.82 ms | 212.23 ms | 43.92 ms | 62.14 ms |
| 32 | 2.345 s | 826.32 ms | 63.32 ms | 222.93 ms | 175.45 ms | 187.31 ms |
| 64 | 3.549 s | 1.261 s | 83.11 ms | 69.15 ms | 533.68 ms | 560.76 ms |
| 96 | 5.775 s | 2.362 s | 166.91 ms | 157.61 ms | 1.208 s | 1.250 s |
| 128 | 8.470 s | 3.901 s | 291.99 ms | 301.90 ms | 2.173 s | 2.230 s |

4–32 帧与 64–128 帧来自两次独立进程，短序列的 mask instrumentation 存在明显固定开销，因此本轮最可靠的论文数字是 clean E2E；分项用于定位随帧数增长的瓶颈，不应据此比较几十毫秒级差异。

## 完整产物

- 4–32 帧有效结果（64 帧点受到 GPU 竞争影响，不采用）：[`dualcalib2d_int8fp8_4_128_gpu0.json`](./dualcalib2d_int8fp8_4_128_gpu0.json)
- 64–128 帧独占 GPU 重跑：[`dualcalib2d_int8fp8_64_128_gpu2.json`](./dualcalib2d_int8fp8_64_128_gpu2.json)
- 初始任务日志（记录 GPU 竞争 OOM）：[`dualcalib2d_int8fp8_4_128_gpu0.log`](./dualcalib2d_int8fp8_4_128_gpu0.log)
- 续跑日志：[`dualcalib2d_int8fp8_64_128_gpu2.log`](./dualcalib2d_int8fp8_64_128_gpu2.log)
- benchmark 入口：[`../../benchmarks/profile_method_e2e.py`](../../benchmarks/profile_method_e2e.py)

## 本轮必要修复

真实 smoke 暴露并修复了 ragged Anemoi 路径中的两个接口问题：配置字段应读取 `config.backend`；native indexed pack 只接受 FP16/BF16，因此物理 Q/K/V 在 pack 入口转换为 FP16，而 calibrator 使用的 logical draft Q/K 仍保留原始精度。旧方法默认配置未改变，主方法通过新的 `ours_dualcalib2d` benchmark 选项显式启用。

## 配置边界

冻结 profile 的 `layers` 经核验为 `[12, 13, 14, 15]`。因此本报告是论文当前精度最优的 **selective L12–L15** 主方法，不是 All-24 calibrator。All-24 已有独立负消融：它在完整 CO3Dv2 上精度更低且 median E2E 更慢，因此不作为论文主配置，见 [`../all24_dualcalib2d_int8_fp8/REPORT.md`](../all24_dualcalib2d_int8_fp8/REPORT.md)。
