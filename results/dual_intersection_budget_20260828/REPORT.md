# Dual Pooling Intersection Budget 统计报告

## 结论

- 50% sparsity：intersection 单独满足 K 的 row 比例为 **0.19%**；平均覆盖 budget **72.91%**，因此平均仍需从 disagreement 补 **27.09%**。
- 80% sparsity：intersection 单独满足 K 的 row 比例为 **0.16%**；平均覆盖 budget **47.53%**，因此平均仍需从 disagreement 补 **52.47%**。
- 90% sparsity：intersection 单独满足 K 的 row 比例为 **0.45%**；平均覆盖 budget **36.02%**，因此平均仍需从 disagreement 补 **63.98%**。

> 严格地说，Avg 与 Max 各自都选 K 个 block，因此 intersection 能满足 K 当且仅当两者 Top-K 集合完全相同。`exact_sufficient_rate` 就是这种 row 的比例。

## 总体结果（所有 sample / layer / head / query row 加权）

| Requested sparsity | Rows | Intersection足额率 | 平均budget覆盖 | 中位数覆盖 | P10-P90 | 需补块比例 | Jaccard |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 50% | 307,200 | 0.19% | 72.91% | 75.14% | 53.06%–89.50% | 27.09% | 0.5925 |
| 80% | 307,200 | 0.16% | 47.53% | 50.00% | 16.67%–73.81% | 52.47% | 0.3379 |
| 90% | 307,200 | 0.45% | 36.02% | 34.38% | 0.00%–68.00% | 63.98% | 0.2485 |

## 分 sample 结果

| Sample | Frames | Sparsity | 足额率 | 平均覆盖 | 中位数覆盖 | 需补块比例 |
|---|---:|---:|---:|---:|---:|---:|
| co3d_apple_4f | 4 | 50% | 0.08% | 73.16% | 76.74% | 26.84% |
| co3d_apple_4f | 4 | 80% | 0.50% | 51.82% | 52.94% | 48.18% |
| co3d_apple_4f | 4 | 90% | 0.90% | 37.45% | 37.50% | 62.55% |
| co3d_backpack_10f | 10 | 50% | 0.00% | 74.04% | 76.64% | 25.96% |
| co3d_backpack_10f | 10 | 80% | 0.00% | 47.21% | 50.00% | 52.79% |
| co3d_backpack_10f | 10 | 90% | 0.80% | 36.15% | 33.33% | 63.85% |
| co3d_bicycle_8f | 8 | 50% | 0.01% | 70.46% | 71.43% | 29.54% |
| co3d_bicycle_8f | 8 | 80% | 0.01% | 44.81% | 47.37% | 55.19% |
| co3d_bicycle_8f | 8 | 90% | 0.60% | 32.46% | 33.33% | 67.54% |
| co3d_hydrant_2f | 2 | 50% | 4.63% | 70.29% | 75.00% | 29.71% |
| co3d_hydrant_2f | 2 | 80% | 2.72% | 34.38% | 25.00% | 65.62% |
| co3d_hydrant_2f | 2 | 90% | 6.75% | 22.47% | 0.00% | 77.53% |
| fern_fine_detail_16f | 16 | 50% | 0.01% | 72.41% | 74.42% | 27.59% |
| fern_fine_detail_16f | 16 | 80% | 0.00% | 46.34% | 49.02% | 53.66% |
| fern_fine_detail_16f | 16 | 90% | 0.00% | 34.18% | 32.00% | 65.82% |
| flower_saliency_20f | 20 | 50% | 0.00% | 73.48% | 75.93% | 26.52% |
| flower_saliency_20f | 20 | 80% | 0.00% | 48.88% | 51.56% | 51.12% |
| flower_saliency_20f | 20 | 90% | 0.00% | 39.29% | 40.62% | 60.71% |
| heads_detail_4f | 4 | 50% | 0.04% | 72.29% | 75.00% | 27.71% |
| heads_detail_4f | 4 | 80% | 0.55% | 45.64% | 50.00% | 54.36% |
| heads_detail_4f | 4 | 90% | 0.28% | 31.43% | 33.33% | 68.57% |
| kitchen_lego_25f | 25 | 50% | 0.00% | 72.52% | 75.14% | 27.48% |
| kitchen_lego_25f | 25 | 80% | 0.00% | 47.25% | 50.00% | 52.75% |
| kitchen_lego_25f | 25 | 90% | 0.00% | 35.12% | 36.11% | 64.88% |
| room_no_overlap_2f | 2 | 50% | 4.84% | 75.53% | 81.25% | 24.47% |
| room_no_overlap_2f | 2 | 80% | 2.85% | 47.79% | 50.00% | 52.21% |
| room_no_overlap_2f | 2 | 90% | 4.79% | 33.52% | 33.33% | 66.48% |
| stairs_repetition_8f | 8 | 50% | 0.01% | 73.50% | 75.38% | 26.50% |
| stairs_repetition_8f | 8 | 80% | 0.05% | 50.59% | 52.00% | 49.41% |
| stairs_repetition_8f | 8 | 90% | 0.39% | 41.34% | 41.67% | 58.66% |

## 统计口径与实现含义

- 每次运行当前 `dual_budget` 推理，在每个 global-attention layer 的 observer 中读取该层实际 Q/K。
- 对 patch Q/K 分别生成 Avg 与 Max draft map，并按当前 row-local 规则各取 Top-K。
- `intersection coverage = |AvgTopK ∩ MaxTopK| / K`；`required fill = 1 - coverage`。
- 当前实现不是固定 `R_avg/R_max` 配额：intersection 优先，剩余 disagreement block 按 Avg/Max 融合 rank 决胜。
- 结果按 row 加权；长序列产生更多 query row，因此同时保留了逐 sample 明细，避免只看总体均值。

## Forced special-block 说明

这里回答的是 Dual selector 的 patch draft budget。特殊 token 对应的物理 block 会在 Top-K 后强制保留，不计入 `|I|/K`；因此该统计衡量的是 intersection 对**可学习选择预算**的贡献，不是最终 kernel mask 的物理 sparsity。

## 完整性

- 计划运行：30 个 sample-ratio 组合
- 成功：30；失败：0
- 完整：是
- 配置：FP16，row-local，frame_major_1d，Q block 128 / K block 64，24 个 global layers。

原始逐层数据见 `raw.json`，可复算表格见 `summary.csv`。
