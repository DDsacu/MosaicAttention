# Dual-pooling block sparsity：Stage 1 fast report

## 设置

- CO3Dv2 official-style fast evaluation：41 类、399 个有效序列、每序列 10 帧。
- 所有有效配置使用完全相同的 sequence key 和 frame indices。
- `facebook/VGGT-1B`，FP16 inference，INT8-QK/FP16-PV sparse backend。
- 使用已冻结的 concentration-driven 24-layer schedule，目标平均 sparsity 50%。
- 当前仍是 frame-major 1D blocks；没有实现 2D tiling。Task policy 按 block midpoint 判断 same/cross frame。
- 每个结果只运行一次；latency 是带 profiling 的探索性结果。

## 策略名称与缩写

先定义两张二值 block mask：

- `M_avg`：对 Q、K 分别做 average pooling（平均池化）后生成的 top-k mask。
- `M_max`：对 Q、K 分别做 max pooling（最大池化）后生成的 top-k mask。
- `∩` / intersection：交集，即两张 mask 都选择的 block。
- `∪` / union：并集，即至少一张 mask 选择的 block。
- `XOR`：异或，即只有一张 mask 选择、两路意见不一致的 block。
- `budget`：固定计算预算；这里表示最终严格保留与目标50%稀疏率对应的 block 数量。

| 实验简称 | CLI配置 | 完整含义 |
|---|---|---|
| Baseline / avg | `--pool-mode avg` | Average-pooling baseline。只使用 `M_avg` 排序并选择block。 |
| A / max | `--pool-mode max` | Max-pooling selector。只使用 `M_max` 排序并选择block。 |
| B / intersection | `--pool-mode dual_intersection` | Dual-pooling intersection。分别生成 `M_avg`、`M_max`，最终只保留 `M_avg ∩ M_max`。不回填预算，因此实际稀疏率高于50%。 |
| C / union | `--pool-mode dual_union` | Dual-pooling union。保留 `M_avg ∪ M_max`。不裁剪到固定预算，因此实际稀疏率低于50%。 |
| D / dual budget | `--pool-mode dual_budget --task-policy none` | Dual-pooling budgeted fusion。按“交集共识块 → XOR分歧块 → 两路都拒绝的块”排序，再用融合rank打破同组并列，最终严格保持50%稀疏率。 |
| E / camera | `--pool-mode dual_budget --task-policy camera` | Camera-aware dual budget。在D的基础上，只在XOR分歧组中优先cross-frame block；共识组和总预算不变。 |
| F / point | `--pool-mode dual_budget --task-policy point` | Point-aware dual budget。在D的基础上，只在XOR分歧组中优先same-frame block；共识组和总预算不变。 |

这里的 `camera` 和 `point` 是推理时的 mask 优先级策略，不是重新训练的task-conditioned attention。当前 same/cross-frame 根据一维block中点所属帧近似判断，因此E/F只是第一版消融。

## 结果

| 策略 | 实际 sparsity | AUC@3 | AUC@5 | AUC@15 | AUC@30 | E2E ms |
|---|---:|---:|---:|---:|---:|---:|
| avg baseline | 50.00% | 32.30 | 50.39 | 77.59 | 86.73 | **388.21** |
| max | 50.00% | 31.16 | 48.91 | 76.35 | 85.98 | 391.73 |
| dual union | 37.38% | **38.68** | **55.87** | **80.24** | **88.26** | 401.68 |
| dual budget | 50.00% | 33.87 | 51.66 | **78.15** | **87.03** | 399.00 |
| dual budget + camera | 50.00% | 32.54 | 50.37 | 77.34 | 86.54 | 400.11 |
| dual budget + point | 50.00% | 33.71 | 51.48 | 78.13 | 87.00 | 400.03 |
| dual intersection | 约62.50% | **失败** | **失败** | **失败** | **失败** | — |

相对 avg baseline，固定50%的 `dual budget` 提升：AUC@3 `+1.57`、AUC@5 `+1.27`、AUC@15 `+0.55`、AUC@30 `+0.30` 个百分点。这是当前最重要的正向结果。

`dual union` 的精度最高，但实际只稀疏37.38%，保留了更多计算，不能与50%配置作同预算比较。`dual intersection` 过度激进：运行到25/41类后，在 orange 类产生 NaN pose，严格 JSON 写入失败；已有部分结果不能作为完整指标。

简单 task prior 没有带来额外收益。camera policy 对 XOR block 统一优先 cross-frame，反而低于无task dual；point policy 与无task dual非常接近。因此下一步不应继续使用硬编码 same/cross 优先级。

## 完整 evaluation：concentration-driven + dual pooling

Fast gate 通过后，进一步对表现最好的 `dual_budget + task_policy=none` 跑完41类、2080序列。对照是相同 concentration-driven 24层schedule下的avg selector；两组的sequence key和逐序列frame indices完全一致。

| 配置 | 实际 sparsity | AUC@3 | AUC@5 | AUC@15 | AUC@30 |
|---|---:|---:|---:|---:|---:|
| Concentration + avg | 50.00% | 32.80 | 50.44 | 76.99 | 86.18 |
| Concentration + dual budget | 50.00% | **34.40** | **51.81** | **77.62** | **86.56** |
| 绝对变化（百分点） | 0 | **+1.60** | **+1.37** | **+0.63** | **+0.38** |

逐类别win/tie/loss（dual budget对avg）：

| 指标 | Win | Tie | Loss |
|---|---:|---:|---:|
| AUC@3 | 32 | 1 | 8 |
| AUC@5 | 34 | 0 | 7 |
| AUC@15 | 35 | 0 | 6 |
| AUC@30 | 34 | 0 | 7 |

| 完整集运行统计 | Concentration + avg | Concentration + dual budget | 变化 |
|---|---:|---:|---:|
| mean E2E latency | 386.59 ms | 397.46 ms | +10.86 ms / +2.81% |
| median E2E latency | 465.77 ms | 478.69 ms | +12.92 ms / +2.77% |
| mean peak memory | 6.848 GiB | 6.849 GiB | +0.001 GiB |
| max peak memory | 7.026 GiB | 7.027 GiB | +0.001 GiB |

两组所有2080个样本的实际global sparsity均为0.5000，因此这是固定稀疏率下的公平selector消融。完整结果确认fast阶段的趋势：dual avg/max共识主要提升严格阈值AUC@3/AUC@5，同时对AUC@15/AUC@30也有稳定正收益；代价来自selector和mask生成，而不是50% sparse attention kernel计算量增加。

## Latency 拆分

以下均为24个 global-attention layer 的累计 CUDA event 均值；`backend total` 包含量化和 attention kernel，不能与 kernel 重复相加。

| 策略 | selector ms | mask ms | kernel ms | backend total ms |
|---|---:|---:|---:|---:|
| avg baseline | 3.67 | 2.19 | 25.72 | 32.60 |
| max | 7.14 | 2.13 | 25.76 | 32.71 |
| dual union | 9.38 | 3.35 | 32.17 | 39.21 |
| dual budget | 9.39 | 7.32 | 25.70 | 32.63 |
| dual budget + camera | 9.38 | 8.26 | 25.72 | 32.67 |
| dual budget + point | 9.40 | 8.20 | 25.73 | 32.66 |

固定50%时，dual pooling 没有改变 sparse kernel 时间，但 selector 从3.67增至9.39 ms、mask从2.19增至7.32 ms，导致E2E约增加10.8 ms（2.78%）。当前 Python/PyTorch 双路 selector 和排序逻辑尚未融合优化。

## 结论

1. Avg/max 共识可以改善固定预算下的 block 排序质量；`dual_budget` 已在完整2080序列evaluation中验证四项AUC均提升。
2. 只保留 intersection 会损失过多 attention connectivity，当前版本已经出现 NaN，不应继续。
3. Union 的高精度主要伴随更低的实际稀疏率，适合作为 recall 上界，不是公平 baseline。
4. Max-only 明显弱于 avg-only；max map 更适合作为辅助信号，而不是独立 selector。
5. midpoint-based camera/point hard prior 没有收益。在实现真正2D tiling前，建议保留 `task_policy=none`。
6. 下一步应把 avg/max pooling、rank fusion 和 top-k 合并为一个 selector kernel，优先降低约10.8 ms 的额外mask-generation开销；随后在reconstruction数据集验证无task dual budget的泛化性。

## 产物

- 完整 fast JSON：`results/dual_pooling_stage1/fast/`
- 完整2080序列dual budget结果：`evaluation/outputs/co3d_seen_concentration50_dual_budget_int8_fp16_sparse_full.json`
- 完整2080序列avg对照：`evaluation/outputs/co3d_seen_concentration50_int8_fp16_sparse_full.json`
- Intersection 部分结果：`results/dual_pooling_stage1/fast/intersection_partial_25cats.json`（不可作为完整指标）
- 单序列 smoke：`results/dual_pooling_stage1/smoke/`
- selector：`sparse_vggt/selector.py`
- mask fusion/frame relation：`sparse_vggt/mask.py`
- attention 接入：`sparse_vggt/integration/attention.py`
- CLI：`evaluation/model_runner.py`

验证：18项单元/CUDA测试通过；avg旧路径保持兼容；budget/camera/point 在全部399个样本上的实际 global sparsity 均严格为0.5000。

## 完整评测复现命令

```bash
export CUDA_HOME=/usr/local/cuda-12.8
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/extras/CUPTI/lib64:/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}

/home/pzz/miniforge3/envs/sparsevggt/bin/python -m evaluation.evaluate_co3d \
  --attention sparse \
  --sparse-backend int8_fp16_sparse \
  --sparse-ratio 0.5 \
  --layer-sparsity-profile results/layerwise_concentration_stage2/co3d_sample_pooled_qk_profile.json \
  --layer-sparsity-min 0.3 \
  --layer-sparsity-max 0.7 \
  --layer-sparsity-amplitude 0.2 \
  --pool-mode dual_budget \
  --task-policy none \
  --dtype float16 \
  --seed 0 \
  --output evaluation/outputs/co3d_seen_concentration50_dual_budget_int8_fp16_sparse_full.json
```
