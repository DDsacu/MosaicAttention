# FastVGGT：等有效 sparsity 复评与 latency sweep

## 结论

旧实验把 `merge_ratio` 直接换算为 sparsity，但 FastVGGT 的首帧保留和 10% token protection 会改变实际 merged length，因此不是公平的等预算比较。本轮改为逐输入 shape 观测 24 层 global attention 的 `N -> Nm`，并以

`effective pair sparsity = 1 - sum(Nm^2) / sum(N^2)`

校准到目标 50%/75%。10 帧 CO3D smoke 分别命中 49.999% 和 75.000%。

## 实现与回退边界

- 仅在 external FastVGGT adapter 显式传入 `--fast-target-pair-sparsity` 时启用；旧 `--fast-merge-ratio` 路径不变。
- 每个新 `(frames, patch_height, patch_width)` 先做一次不计时 probe，观测 protection/topology 后的真实 `Nm`，修正并缓存 merge ratio。
- 正式 inference 记录 24 层 token length、实际 pair sparsity、E2E latency 和 peak allocated memory。
- FastVGGT 保持其公开实现的 BF16 推理、token merging 与 dense SDPA，没有改写其方法。

## Latency 协议

- GPU：NVIDIA RTX 4090，每张卡仅一个 benchmark process。
- 输入：7Scenes `chess/seq-03` 的 128 张不同 RGB 帧；预处理后显式 resize 到表中模型输入分辨率。
- 帧数：4/8/16/32/64/128。
- 每点：2 次 warm-up + 10 次 measured。
- 边界：同步 model forward；不含图像读取、resize 和 calibration probe。
- 表中为 `median ms`；mean/p95、逐次样本、peak memory 和实际 sparsity 见原始 JSON。

![FastVGGT latency over frames and frame sizes](latency_vs_frames.png)

### 50% effective token-pair sparsity

| Frames | 280x518 | 392x518 | 518x518 |
|---:|---:|---:|---:|
| 4 | 250.64 | 367.90 | 462.51 |
| 8 | 488.41 | 611.89 | 745.89 |
| 16 | 788.03 | 1193.29 | 1476.34 |
| 32 | 1526.29 | 2297.89 | 3018.72 |
| 64 | 3314.02 | 5166.67 | 7201.96 |
| 128 | 7802.74 | 13077.54 | 19709.66 |

### 75% target effective token-pair sparsity

| Frames | 280x518 | 392x518 | 518x518 |
|---:|---:|---:|---:|
| 4 | 236.98¹ | 378.79¹ | 470.66¹ |
| 8 | 495.75 | 618.08 | 739.05 |
| 16 | 794.13 | 1076.09 | 1359.84 |
| 32 | 1460.58 | 2063.30 | 2776.68 |
| 64 | 3025.70 | 4384.20 | 6094.55 |
| 128 | 6658.77 | 10114.18 | 15302.28 |

¹ 4 帧时 FastVGGT 原生 topology 无法达到 75%：首帧全部保留且 protection 开启，三种分辨率实际只能达到 71.24%/71.37%/71.97%。从 8 帧开始均命中 75%。

## Latency observation

1. 计算量随帧数和单帧 token 数强烈增长；128 帧从 280x518 增到 518x518 时，50% median 从 7.80 s 增到 19.71 s。
2. 75% 在短序列上不一定更快：token matching、merge/unmerge、prediction heads 等非 attention 二次项占主导。到 64/128 帧后，减少 attention pairs 才带来稳定收益。
3. 128 帧、518x518 下，75% 相对 50% 的 E2E median 为 15.30 s vs 19.71 s，即约 1.29x；这远低于单看 attention pair 数得到的理想加速。
4. 50% 与 75% peak memory 很接近，说明 FastVGGT 的峰值不只由 merged SDPA 决定；完整数值保存在原始 JSON。

## Camera-pose accuracy

| Dataset | Budget | AUC@3 | AUC@5 | AUC@15 | AUC@30 | Actual sparsity | E2E mean / median / p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CO3Dv2 | 50% | 53.10 | 64.85 | 82.59 | 89.20 | 49.995% | 690.43 / 794.07 / 836.40 ms |
| CO3Dv2 | 75% | 46.52 | 59.79 | 80.29 | 87.87 | 75.000% | 669.75 / 767.29 / 804.39 ms |
| Re10K | 50% | 18.00 | 29.08 | 58.78 | 73.71 | 49.992% | 471.35 / 463.48 / 514.76 ms |
| Re10K | 75% | 16.34 | 27.36 | 56.89 | 72.21 | 75.000% | 475.55 / 470.01 / 503.81 ms |

完整性：CO3Dv2 为 41 categories / 2080 sequences / 每序列10帧 / seed 0 / no BA / 0 skipped / 0 invalid；Re10K 官方列表1832项，本机数据实际完成1074项，`skipped` 明细758项，0 model failure。Re10K summary 内的 `num_skipped_scenes=102` 与逐项字典不一致，报告采用可核验的 `1832-1074=758`。

旧的名义换算在常见 10帧、280x518 输入上，所谓50%/75%实际约为45.18%/71.56%。校正后 CO3D AUC@30 相对旧结果分别下降 0.08/0.32 个百分点，说明旧表确有轻微预算优势，但 FastVGGT 的精度排序没有被颠覆。

## Depth 与 reconstruction

| Dataset | Budget | AbsRel ↓ | delta1 ↑ | Accuracy ↓ | Completeness ↓ | Chamfer ↓ | Median E2E | Actual sparsity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 7Scenes | 50% | 0.03719 | 0.95453 | 0.00914 | 0.01178 | 0.01046 | 3701.27 ms | 50.000% |
| 7Scenes | 75% | 0.03737 | 0.95535 | 0.00921 | 0.01171 | 0.01046 | 3247.19 ms | 75.000% |
| NRGBD | 50% | 0.01381 | 0.99227 | 0.01653 | 0.01473 | 0.01563 | 2123.19 ms | 50.000% |
| NRGBD | 75% | 0.01550 | 0.99207 | 0.02086 | 0.01681 | 0.01884 | 1962.74 ms | 75.000% |

7Scenes 使用 stride 20、5个可用scene；NRGBD使用stride 40、9/9 scene；均为 full-point metrics、`metric_workers=1`、0 failure。当前 evaluator 的 normal metrics 为 `None`，因此不能填 N.C.。DTU 未运行：远端 config 指向的数据根目录不存在；ETH3D 尚未接入该 geometry evaluator。

## Artifacts

- [50%, 280x518](latency_formal/fast_s50_280x518.json)
- [50%, 392x518](latency_formal/fast_s50_392x518.json)
- [50%, 518x518](latency_formal/fast_s50_518x518.json)
- [75%, 280x518](latency_formal/fast_s75_280x518.json)
- [75%, 392x518](latency_formal/fast_s75_392x518.json)
- [75%, 518x518](latency_formal/fast_s75_518x518.json)
- [CO3Dv2, 50%](co3d/co3d41x2080_fastvggt_actual_s50.json)
- [CO3Dv2, 75%](co3d/co3d41x2080_fastvggt_actual_s75.json)
- [Re10K, 50%](re10k/re10k_available_fastvggt_actual_s50.json)
- [Re10K, 75%](re10k/re10k_available_fastvggt_actual_s75.json)
- [7Scenes, 50%](geometry/seven_scenes_fastvggt_actual_s50.json)
- [7Scenes, 75%](geometry/seven_scenes_fastvggt_actual_s75.json)
- [NRGBD, 50%](geometry/nrgbd_fastvggt_actual_s50.json)
- [NRGBD, 75%](geometry/nrgbd_fastvggt_actual_s75.json)
