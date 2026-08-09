# Hierarchical pooling sparse attention 实验报告

## 结论

在平均稀疏率严格为 50% 的配置中，AUC@15 最好的是 **Dual Avg+Max**（78.15）。
相对 Avg baseline 的 AUC@15 变化为 **+0.55** 个百分点。

当前实验回答的是一维 frame-major token 序列上的层级 pooling 是否改善 block selector；它没有做 2D spatial tiling，因此不能替代后续真正的二维实验。

## 实验设置

- 阶段：`fast`；CO3Dv2 类别数：41。
- backend：`int8_fp16_sparse`；推理 dtype：`float16`。
- concentration-driven 24-layer schedule；目标平均 sparsity：50%。
- 最终 attention block 不变：Q=128 tokens、K=64 tokens。
- 二级 pooling 把每个最终 block 分成8个微块：Q微块=16 tokens、K微块=8 tokens。
- 所有配置的 sequence/frame 输入完全一致：**True**。
- latency 是单次 evaluation 中 CUDA profiling 的探索性均值，包含首个样本的编译/warm-up影响。

## 策略定义

| 简称 | `--pool-mode` | 含义 |
|---|---|---|
| Avg | `avg` | 一次 average pooling |
| Max | `max` | 一次 max pooling |
| Max→Avg | `max_avg` | 先在8个微块内 max，再跨微块 average |
| Avg→Max | `avg_max` | 先在8个微块内 average，再跨微块 max |
| Dual Avg+Max | `dual_budget` | Avg与Max双路三分组融合，保持精确预算 |
| Dual Avg+(Max→Avg) | `dual_avg_max_avg` | Avg与Max→Avg双路三分组融合，保持精确预算 |
| Dual Avg+(Avg→Max) | `dual_avg_avg_max` | Avg与Avg→Max双路三分组融合，保持精确预算 |

`Max→Avg` 和 `Avg→Max` 都保持最终 score map 形状 `[B,H,ceil(Nq/128),ceil(Nk/64)]`。Dual 策略以普通 Avg 为主路，另一策略为辅路，通过共识/分歧分组和融合 rank 回填到精确预算。

## 精度、稀疏率与端到端开销

| 策略 | sparsity | AUC@3 | AUC@5 | AUC@15 | AUC@30 | E2E mean ms | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| Avg | 50.00% | 32.30 | 50.39 | 77.59 | 86.73 | 388.32 | 6.846 |
| Max | 50.00% | 31.16 | 48.91 | 76.35 | 85.98 | 379.78 | 6.846 |
| Max→Avg | 50.00% | 30.33 | 47.71 | 75.97 | 85.83 | 389.11 | 6.846 |
| Avg→Max | 50.00% | 33.58 | 50.88 | 77.64 | 86.73 | 388.60 | 6.846 |
| Dual Avg+Max | 50.00% | 33.87 | 51.66 | 78.15 | 87.03 | 399.07 | 6.848 |
| Dual Avg+(Max→Avg) | 50.00% | 33.36 | 51.22 | 77.96 | 86.94 | 396.79 | 6.848 |
| Dual Avg+(Avg→Max) | 50.00% | 33.53 | 51.36 | 78.05 | 86.99 | 396.22 | 6.848 |

### 相对 Avg baseline 的精度变化（百分点）

| 策略 | ΔAUC@3 | ΔAUC@5 | ΔAUC@15 | ΔAUC@30 |
|---|---:|---:|---:|---:|
| Avg | +0.00 | +0.00 | +0.00 | +0.00 |
| Max | -1.13 | -1.48 | -1.24 | -0.74 |
| Max→Avg | -1.97 | -2.68 | -1.62 | -0.90 |
| Avg→Max | +1.28 | +0.50 | +0.04 | +0.00 |
| Dual Avg+Max | +1.57 | +1.27 | +0.55 | +0.30 |
| Dual Avg+(Max→Avg) | +1.06 | +0.84 | +0.37 | +0.21 |
| Dual Avg+(Avg→Max) | +1.23 | +0.97 | +0.45 | +0.26 |

### AUC@15 简单可视化

每个 `█` 约为0.25个百分点，横条从 75 开始：

```text
Avg                      77.59  ██████████
Max                      76.35  █████
Max→Avg                  75.97  ████
Avg→Max                  77.64  ███████████
Dual Avg+Max             78.15  █████████████
Dual Avg+(Max→Avg)       77.96  ████████████
Dual Avg+(Avg→Max)       78.05  ████████████
```

## 24层 global attention latency 拆分

每个数值是单次 VGGT inference 内24个 global-attention layer 的累计值，再对全部序列取均值。`backend total` 已包含 kernel 与量化等工作，不能和 `kernel` 再相加。

| 策略 | selector ms | mask ms | attention kernel ms | backend total ms |
|---|---:|---:|---:|---:|
| Avg | 3.65 | 2.10 | 24.75 | 31.53 |
| Max | 6.98 | 2.06 | 24.75 | 31.65 |
| Max→Avg | 4.35 | 2.19 | 25.76 | 32.49 |
| Avg→Max | 4.06 | 2.17 | 25.75 | 32.54 |
| Dual Avg+Max | 9.39 | 7.32 | 25.73 | 32.63 |
| Dual Avg+(Max→Avg) | 6.93 | 7.38 | 25.73 | 32.48 |
| Dual Avg+(Avg→Max) | 6.56 | 7.35 | 25.73 | 32.51 |

## 现象与结论

1. **两级 pooling 的顺序非常重要。** Avg→Max 的 AUC@15 为 77.64，比 Max→Avg 的 75.97 高 1.67 个百分点；一种合理解释是先做 max 会放大 token/channel 离群峰值，后续 average 无法恢复被峰值淹没的区域统计。
2. **Avg→Max 单路主要改善严格阈值。** 相对 Avg，它的 AUC@3 提升 +1.28，但 AUC@15/AUC@30 仅 +0.04/+0.00；这说明它更可能修正少量高精度姿态，而没有普遍改变较宽松阈值下的排序质量。
3. **普通 Dual Avg+Max 仍然是精度最优方案。** 它相对 Avg 的 AUC@3/@5/@15/@30 分别提升 +1.57/+1.27/+0.55/+0.30。两种 hierarchical dual 都有正收益，但没有超过直接 Avg+Max，说明二级聚合没有提供更强的 mask 判别信号。
4. **Dual Avg+(Avg→Max) 是更好的开销折中。** 相对精度最优的 Dual Avg+Max，它只损失 0.10 AUC@15，selector 累计时间降低 30.1%（9.39→6.56 ms），本轮 E2E 均值减少 2.86 ms。若目标优先精度选 Dual Avg+Max；若同时考虑 selector 开销，优先复验 Dual Avg+(Avg→Max)。
5. **sparse kernel 与显存基本不变。** 所有配置的真实稀疏率和 block 数量相同，因此差异集中在 selector/mask 构造；peak memory 仅在 single/dual 之间变化约0.002 GiB。
6. **E2E 小差异不能直接作为最终性能结论。** 例如 Max-only 的 E2E 比 Avg 低，但 selector 更慢，与分项趋势不一致，反映单次顺序运行中的频率、warm-up和系统噪声。正式 latency 结论应固定同一输入，随机化配置顺序，充分 warm-up 后重复多轮。

综合判断：**不建议继续把 Max→Avg 作为独立 selector；保留 Dual Avg+Max 作为精度上界，把 Dual Avg+(Avg→Max) 作为低 selector 开销候选。下一项更有价值的结构实验是 frame-aware 2D tiling + 2D pooling，而不是继续增加一维 pooling 级数。**

## 自动检查

- 相同 sequence keys 与逐序列 frame indices：**True**。
- Avg：399 sequences；最大 global sparsity error `0.000000`。
- Max：399 sequences；最大 global sparsity error `0.000000`。
- Max→Avg：399 sequences；最大 global sparsity error `0.000000`。
- Avg→Max：399 sequences；最大 global sparsity error `0.000000`。
- Dual Avg+Max：399 sequences；最大 global sparsity error `0.000000`。
- Dual Avg+(Max→Avg)：399 sequences；最大 global sparsity error `0.000000`。
- Dual Avg+(Avg→Max)：399 sequences；最大 global sparsity error `0.000000`。

## 结果解释边界

1. 两级 pooling 只是改变 selector 的低分辨率 Q/K 表征，最终 sparse kernel、block mask shape 和逐层预算不变。
2. Max→Avg 强调每个局部微块的峰值后再做平滑；Avg→Max 强调8个局部均值中最显著的一个。
3. 如果 single hierarchical 策略下降但 dual 策略提升，说明层级图更适合作为召回/共识辅助信号，而非独立排序器。
4. 若收益很小而 selector latency 上升，下一步不应直接写融合 kernel，应先转向2D tiling/pooling验证空间先验。

## 产物与复现

- 汇总 JSON：`/home/pzz/sparsevggt/results/hierarchical_pooling_stage1/fast/summary.json`
- 本报告：`/home/pzz/sparsevggt/results/hierarchical_pooling_stage1/fast/REPORT.md`
- 各配置原始 JSON 位于同一目录。

一键复现：

```bash
cd /home/pzz/sparsevggt
/home/pzz/miniforge3/envs/sparsevggt/bin/python -m evaluation.run_hierarchical_pooling_experiment --stage fast
```

实际执行命令：

### Avg

```bash
/home/pzz/miniforge3/envs/sparsevggt/bin/python -m evaluation.evaluate_co3d --attention sparse --sparse-backend int8_fp16_sparse --sparse-ratio 0.5 --layer-sparsity-profile /home/pzz/sparsevggt/results/layerwise_concentration_stage2/co3d_sample_pooled_qk_profile.json --layer-sparsity-min 0.3 --layer-sparsity-max 0.7 --layer-sparsity-amplitude 0.2 --pool-mode avg --task-policy none --dtype float16 --seed 0 --output /home/pzz/sparsevggt/results/hierarchical_pooling_stage1/fast/direct_avg.json --profile --fast-eval
```

### Max

```bash
/home/pzz/miniforge3/envs/sparsevggt/bin/python -m evaluation.evaluate_co3d --attention sparse --sparse-backend int8_fp16_sparse --sparse-ratio 0.5 --layer-sparsity-profile /home/pzz/sparsevggt/results/layerwise_concentration_stage2/co3d_sample_pooled_qk_profile.json --layer-sparsity-min 0.3 --layer-sparsity-max 0.7 --layer-sparsity-amplitude 0.2 --pool-mode max --task-policy none --dtype float16 --seed 0 --output /home/pzz/sparsevggt/results/hierarchical_pooling_stage1/fast/direct_max.json --profile --fast-eval
```

### Max→Avg

```bash
/home/pzz/miniforge3/envs/sparsevggt/bin/python -m evaluation.evaluate_co3d --attention sparse --sparse-backend int8_fp16_sparse --sparse-ratio 0.5 --layer-sparsity-profile /home/pzz/sparsevggt/results/layerwise_concentration_stage2/co3d_sample_pooled_qk_profile.json --layer-sparsity-min 0.3 --layer-sparsity-max 0.7 --layer-sparsity-amplitude 0.2 --pool-mode max_avg --task-policy none --dtype float16 --seed 0 --output /home/pzz/sparsevggt/results/hierarchical_pooling_stage1/fast/max_avg.json --profile --fast-eval
```

### Avg→Max

```bash
/home/pzz/miniforge3/envs/sparsevggt/bin/python -m evaluation.evaluate_co3d --attention sparse --sparse-backend int8_fp16_sparse --sparse-ratio 0.5 --layer-sparsity-profile /home/pzz/sparsevggt/results/layerwise_concentration_stage2/co3d_sample_pooled_qk_profile.json --layer-sparsity-min 0.3 --layer-sparsity-max 0.7 --layer-sparsity-amplitude 0.2 --pool-mode avg_max --task-policy none --dtype float16 --seed 0 --output /home/pzz/sparsevggt/results/hierarchical_pooling_stage1/fast/avg_max.json --profile --fast-eval
```

### Dual Avg+Max

```bash
/home/pzz/miniforge3/envs/sparsevggt/bin/python -m evaluation.evaluate_co3d --attention sparse --sparse-backend int8_fp16_sparse --sparse-ratio 0.5 --layer-sparsity-profile /home/pzz/sparsevggt/results/layerwise_concentration_stage2/co3d_sample_pooled_qk_profile.json --layer-sparsity-min 0.3 --layer-sparsity-max 0.7 --layer-sparsity-amplitude 0.2 --pool-mode dual_budget --task-policy none --dtype float16 --seed 0 --output /home/pzz/sparsevggt/results/hierarchical_pooling_stage1/fast/dual_avg_max.json --profile --fast-eval
```

### Dual Avg+(Max→Avg)

```bash
/home/pzz/miniforge3/envs/sparsevggt/bin/python -m evaluation.evaluate_co3d --attention sparse --sparse-backend int8_fp16_sparse --sparse-ratio 0.5 --layer-sparsity-profile /home/pzz/sparsevggt/results/layerwise_concentration_stage2/co3d_sample_pooled_qk_profile.json --layer-sparsity-min 0.3 --layer-sparsity-max 0.7 --layer-sparsity-amplitude 0.2 --pool-mode dual_avg_max_avg --task-policy none --dtype float16 --seed 0 --output /home/pzz/sparsevggt/results/hierarchical_pooling_stage1/fast/dual_avg_max_avg.json --profile --fast-eval
```

### Dual Avg+(Avg→Max)

```bash
/home/pzz/miniforge3/envs/sparsevggt/bin/python -m evaluation.evaluate_co3d --attention sparse --sparse-backend int8_fp16_sparse --sparse-ratio 0.5 --layer-sparsity-profile /home/pzz/sparsevggt/results/layerwise_concentration_stage2/co3d_sample_pooled_qk_profile.json --layer-sparsity-min 0.3 --layer-sparsity-max 0.7 --layer-sparsity-amplitude 0.2 --pool-mode dual_avg_avg_max --task-policy none --dtype float16 --seed 0 --output /home/pzz/sparsevggt/results/hierarchical_pooling_stage1/fast/dual_avg_avg_max.json --profile --fast-eval
```
