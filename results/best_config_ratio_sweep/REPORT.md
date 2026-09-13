# Best-config sparsity sweep：25% / 50% / 75% 与 layer-range 消融

## 结论

在当前已稳定验证的 SparseVGGT 配置下，完整 CO3Dv2 evaluation 显示：

- **25% sparsity 是三者中精度最好的配置**。相对 50%，AUC@3/@5/@15/@30 分别提高 **13.02 / 9.71 / 4.07 / 2.24 个百分点**。
- **50% sparsity 是更合理的精度—稀疏度折中点**：比 25% 仅降低约 3.1% 的平均 E2E latency，但显著减少了 attention block 计算量。
- 原来的 **75% wide schedule（55%–95%）失败**，但失败原因不是全局 75% 本身，而是个别层达到 95% 的极端稀疏率。将范围缩至 **65%–85%** 后，AUC@30 从 **49.45 恢复到 81.66**，接近 uniform 75% 的 82.50。
- 窄范围 75% 相对宽范围在 AUC@3/@5/@15/@30 上分别恢复 **15.28 / 28.42 / 39.81 / 32.20 个百分点**，并在全部 41 个类别、全部四个指标上均获胜。
- 各组 peak memory 完全相同，说明当前显存主要由模型权重、激活和 dense/intermediate buffers 决定；改变 binary block mask 的稀疏率没有减少这些分配。
- 精度既取决于全局 sparsity，也高度取决于 layer-wise 上界。当前 concentration ranking 可以用于 75%，但必须限制关键层的最大稀疏率；不能把 50% 的 ±20% schedule 直接平移到 75%。

## 公平对比配置

除 sparsity budget 及对应逐层上下界外，各 concentration 配置使用相同设置：

| 项目 | 设置 |
|---|---|
| 模型 | `facebook/VGGT-1B` |
| 数据 | CO3Dv2 seen，41 类、2080 序列、每序列 10 帧 |
| Attention backend | `int8_fp16_sparse`（INT8 QK / FP16 PV） |
| Selector | `dual_budget`（avg/max dual pooling + exact budget） |
| Layer schedule | concentration-driven；wide 振幅 0.20，narrow 振幅 0.10 |
| Selection scope | `row` |
| Token layout | `frame_major_1d` |
| Task policy | `none` |
| 推理 dtype | FP16 |
| BA | 否 |
| Seed | 0 |
| Profiling | 关闭，使用常规 E2E 计时 |
| GPU | NVIDIA GeForce RTX 4090 |

逐层范围采用平移后的同一 concentration ranking：

| 目标全局 sparsity | 逐层范围 | 实际全局 sparsity（min / mean / max） |
|---:|---:|---:|
| 25% | 5%–45% | 25.00% / 25.00% / 25.00% |
| 50% | 30%–70% | 50.00% / 50.00% / 50.00% |
| 75% | 55%–95% | 75.00% / 75.00% / 75.00% |
| 75% narrow | 65%–85% | 75.00% / 75.00% / 75.00% |

这里的 sparsity ratio 表示**删除的 block 比例**。例如 75% sparsity 约等于只保留 25% 可选 attention blocks；special-token block 仍按安全策略处理，并由 exact-budget 路径补偿总预算。

## 完整 CO3Dv2 精度

| Sparsity | AUC@3 ↑ | AUC@5 ↑ | AUC@15 ↑ | AUC@30 ↑ |
|---:|---:|---:|---:|---:|
| **25%** | **47.42** | **61.52** | **81.69** | **88.81** |
| 50% | 34.40 | 51.81 | 77.62 | 86.56 |
| 75% | 2.44 | 6.64 | 29.42 | 49.45 |
| **75% narrow** | **17.72** | **35.07** | **69.23** | **81.66** |

相对 50% 的绝对变化（百分点）：

| Sparsity | ΔAUC@3 | ΔAUC@5 | ΔAUC@15 | ΔAUC@30 |
|---:|---:|---:|---:|---:|
| 25% | +13.02 | +9.71 | +4.07 | +2.24 |
| 75% | -31.96 | -45.17 | -48.20 | -37.11 |
| 75% narrow | -16.68 | -16.75 | -8.39 | -4.91 |

简单趋势图（数值为百分制 AUC）：

```text
              sparsity 25%       50%       75%
AUC@3             47.42 ────── 34.40 ──────  2.44
AUC@5             61.52 ────── 51.81 ──────  6.64
AUC@15            81.69 ────── 77.62 ────── 29.42
AUC@30            88.81 ────── 86.56 ────── 49.45
```

上图中的 75% 是 55%–95% wide schedule；65%–85% narrow 的四项 AUC 为 17.72 / 35.07 / 69.23 / 81.66。

逐类别对比也完全一致：25% 相对 50% 在四个 AUC 指标上均为 **41 win / 0 tie / 0 loss**；75% 相对 50% 均为 **0 win / 0 tie / 41 loss**。因此结论不是由少数类别异常值造成的。

## 75% layer-range 消融

三组均采用全局 75% sparsity 和完全相同的 41 类、2080 序列及 frame indices：

| 75% 配置 | Selector / schedule | AUC@3 ↑ | AUC@5 ↑ | AUC@15 ↑ | AUC@30 ↑ |
|---|---|---:|---:|---:|---:|
| Uniform 75% | avg，所有层固定 75% | **17.86** | **35.81** | **70.46** | **82.50** |
| Concentration wide | dual-budget，55%–95% | 2.44 | 6.64 | 29.42 | 49.45 |
| Concentration narrow | dual-budget，65%–85% | 17.72 | 35.07 | 69.23 | 81.66 |

窄范围相对 uniform 75% 只低 0.14 / 0.74 / 1.23 / 0.84 个百分点，而宽范围出现全面崩溃。这组消融支持以下判断：

1. **全局平均 75% 并非失败原因**；同一预算在 uniform 和窄范围 schedule 下都能达到 AUC@30 约 82%。
2. **95% 的极端 layer ratio 是主要失败因素**。某些 global-attention layer 只保留约 5% block，造成不可逆的信息瓶颈，后续层无法补偿。
3. concentration score 的排序仍可保留，但在高全局 sparsity 下需要更强的 layer cap。当前 65%–85% 已恢复稳定性，不过尚未超过 uniform 75%，因此它不是新的最优精度配置。
4. 下一轮可固定 mean=75%，进一步测试 70%–80% 和 67.5%–82.5%，判断最优振幅是否趋近 uniform；也可只对已证实不敏感的层开放超过 85% 的预算。

## E2E latency 与 peak memory

| Sparsity | Mean latency ↓ | Median latency ↓ | Mean peak memory ↓ | Max peak memory ↓ |
|---:|---:|---:|---:|---:|
| 25% | 410.20 ms | 495.35 ms | 6.849 GiB | 7.027 GiB |
| 50% | 397.46 ms | 478.69 ms | 6.849 GiB | 7.027 GiB |
| 75% | **385.28 ms** | **462.88 ms** | 6.849 GiB | 7.027 GiB |
| 75% narrow* | 569.93 ms | 584.60 ms | 6.849 GiB | 7.027 GiB |

\* 窄范围评测在不同运行时段完成，整轮吞吐明显慢于前一轮；代码工作树期间还有独立 INT4 实验改动。因此该行只记录本次观察值，**不能据此判断窄范围 schedule 固有地更慢**。严格性能比较应在同一进程、同一环境内交替运行并 warm-up。

相对 50%：

- 25%：mean latency `+3.20%`，即多保留 25% blocks 只增加约 12.74 ms。
- 75%：mean latency `-3.06%`，即再删除 25% blocks 只减少约 12.17 ms。
- 25% 到 75%：稀疏率提高 50 个百分点，但 mean latency 只下降约 `6.07%`。

这些数据说明当前 E2E 时间并不与 block sparsity 成比例。原因包括 selector/mask/量化的固定开销、VGGT 中非 global-attention 模块的计算，以及 sparse kernel/上层调度没有随保留块数量等比例缩短。由于本轮 `profile=False`，它适合做真实 E2E 对比，但不能单独分解各 kernel；kernel 级归因应使用固定 shape、warm-up 和 CUDA event 的专用 benchmark。

## 完整性检查

| 检查项 | 25% | 50% | 75% wide | 75% narrow |
|---|---:|---:|---:|---:|
| 类别数 | 41 | 41 | 41 | 41 |
| 序列数 | 2080 | 2080 | 2080 | 2080 |
| 跳过序列 | 0 | 0 | 0 | 0 |
| 与 50% 的 category / sequence / frame indices 一致 | 是 | 基准 | 是 | 是 |
| 稀疏率为有限数值 | 是 | 是 | 是 | 是 |
| E2E latency 为有限数值 | 是 | 是 | 是 | 是 |

## 复现命令

在 `/home/pzz/sparsevggt` 下先设置：

```bash
export CUDA_HOME=/usr/local/cuda-12.8
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/extras/CUPTI/lib64:/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}
```

25%：

```bash
/home/pzz/miniforge3/envs/sparsevggt/bin/python -m evaluation.evaluate_co3d \
  --attention sparse \
  --sparse-backend int8_fp16_sparse \
  --sparse-ratio 0.25 \
  --layer-sparsity-profile results/layerwise_concentration_stage2/co3d_sample_pooled_qk_profile.json \
  --layer-sparsity-min 0.05 \
  --layer-sparsity-max 0.45 \
  --layer-sparsity-amplitude 0.2 \
  --pool-mode dual_budget \
  --task-policy none \
  --selection-scope row \
  --token-layout frame_major_1d \
  --dtype float16 \
  --seed 0 \
  --output evaluation/outputs/co3d_seen_best_concentration_dual_s025_int8_fp16_full.json
```

75%：

```bash
/home/pzz/miniforge3/envs/sparsevggt/bin/python -m evaluation.evaluate_co3d \
  --attention sparse \
  --sparse-backend int8_fp16_sparse \
  --sparse-ratio 0.75 \
  --layer-sparsity-profile results/layerwise_concentration_stage2/co3d_sample_pooled_qk_profile.json \
  --layer-sparsity-min 0.55 \
  --layer-sparsity-max 0.95 \
  --layer-sparsity-amplitude 0.2 \
  --pool-mode dual_budget \
  --task-policy none \
  --selection-scope row \
  --token-layout frame_major_1d \
  --dtype float16 \
  --seed 0 \
  --output evaluation/outputs/co3d_seen_best_concentration_dual_s075_int8_fp16_full.json
```

75% narrow：

```bash
/home/pzz/miniforge3/envs/sparsevggt/bin/python -m evaluation.evaluate_co3d \
  --attention sparse \
  --sparse-backend int8_fp16_sparse \
  --sparse-ratio 0.75 \
  --layer-sparsity-profile results/layerwise_concentration_stage2/co3d_sample_pooled_qk_profile.json \
  --layer-sparsity-min 0.65 \
  --layer-sparsity-max 0.85 \
  --layer-sparsity-amplitude 0.1 \
  --pool-mode dual_budget \
  --task-policy none \
  --selection-scope row \
  --token-layout frame_major_1d \
  --dtype float16 \
  --seed 0 \
  --output evaluation/outputs/co3d_seen_best_concentration_dual_s075_narrow065_085_int8_fp16_full.json
```

## 产物

- 25% 完整结果：`evaluation/outputs/co3d_seen_best_concentration_dual_s025_int8_fp16_full.json`
- 50% 完整结果：`evaluation/outputs/co3d_seen_concentration50_dual_budget_int8_fp16_sparse_full.json`
- 75% 完整结果：`evaluation/outputs/co3d_seen_best_concentration_dual_s075_int8_fp16_full.json`
- 75% 窄范围完整结果：`evaluation/outputs/co3d_seen_best_concentration_dual_s075_narrow065_085_int8_fp16_full.json`
- 25% / 75% smoke：`results/best_config_ratio_sweep/smoke/`

## 下一步建议

1. 将 25% 作为高精度候选、50% 作为主折中点；需要 75% 激进稀疏时使用窄范围 schedule。
2. 若目标是使用 75% 全局稀疏度，应至少把 layer ratio 限制在当前验证过的 65%–85%；不要再使用 55%–95% 的直接平移 schedule。
3. 性能优化优先转向 kernel 和 E2E 固定开销；当前仅改变 mask sparsity，额外删除大量 blocks 带来的延迟收益过小。
