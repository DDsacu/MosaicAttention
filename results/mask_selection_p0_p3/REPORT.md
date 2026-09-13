# VGGT mask selection：P0–P3 实验报告

## 结论

在固定 **50% 全局 block sparsity**、同一 `INT8-QK/FP16-PV` kernel、同一 CO3Dv2 输入协议下，P0–P3 的主要结论是：

1. **逐层预算比 selector 的局部打分更关键。** P1 用单层稀疏造成的相机 pose 扰动来分配 24 层预算，完整评测相对旧 concentration schedule 的 AUC@3/5/15/30 分别变化 **+6.13/+5.10/+2.39/+1.37 个百分点**。
2. **V 信息有用，但当前无条件 V-norm 只提供很小增益。** P2 相对 P1 的完整评测变化为 **+0.42/+0.31/+0.11/+0.06 个百分点**；说明“V 大”不等同于“对当前 query/task 重要”。
3. **camera register 的精确 attention 是目前最优 mask cue。** P3 相对旧 baseline 的完整评测变化为 **+7.38/+6.00/+2.74/+1.55 个百分点**，且所有样本仍严格为 50% 稀疏。
4. **尚未达到 dense 无损。** P3 相对协议一致的 dense 在 AUC@3/5/15/30 上仍差 **-15.03/-9.92/-3.69/-1.91 个百分点**。P0 也显示 `oracle_pv` 虽优于 attention mass oracle，但真正的无损目标仍需建模 **query-conditioned PV、跨层传播及块间抵消/互补**。

## P0：oracle 上界与失败模式

P0 使用与 41 类 seen evaluation 类别不重叠的 10 个 CO3Dv2 sample 类别，每类 1 个序列、每序列 10 帧。绝对 AUC 不作为 benchmark 数字，只做同输入配对诊断。

| 配置 | AUC@3 ↑ | AUC@5 ↑ | AUC@15 ↑ | AUC@30 ↑ |
|---|---:|---:|---:|---:|
| Dense FP16 | 29.19 | 35.24 | 42.96 | 46.65 |
| Uniform dual-pooling | 15.04 | 24.44 | 39.11 | 44.20 |
| Oracle attention mass | 13.93 | 23.60 | 39.26 | 44.45 |
| Oracle block PV norm | 20.44 | 29.51 | 41.11 | 45.70 |

- `oracle_mass`：用 exact dense softmax 后每个 block 的注意力质量排序。
- `oracle_pv`：用每个 block 的 `||P_block V_block||` 排序。
- `oracle_pv` 的 AUC@3 比 legacy dual 高 5.41 点，证明 V 应进入 selector；但它仍比 dense 低 8.74 点，说明独立 block 范数不是最终任务损失的严格 oracle。

完整 JSON：[dense](./p0_oracle/dense.json) · [legacy dual](./p0_oracle/legacy_dual.json) · [oracle mass](./p0_oracle/oracle_mass.json) · [oracle PV](./p0_oracle/oracle_pv.json)

## P1：因果 layer sensitivity

Calibration 在 10 个类别隔离 sample 上逐次只稀疏一个 global-attention layer，其余 23 层保持原始 dense forward，以最终 `pose_enc` 相对 L2 作为 causal sensitivity。敏感度最高的 5 层是 L21=0.01790, L1=0.01242, L14=0.01235, L18=0.01224, L9=0.00808；最低的 5 层是 L23=0.00000, L19=0.00223, L7=0.00238, L3=0.00253, L6=0.00255。

敏感度与旧 concentration score 的 Spearman 排名相关系数仅为 **0.245**（旧 schedule 的稀疏率随 concentration score 单调增加，故两者排名等价），说明“attention 集中”与“该层对 pose 任务关键”并非同一概念。

![逐层敏感度与稀疏率 schedule](./layer_sensitivity_schedule.png)

完整产物：[causal sensitivity profile](./p1_causal_sensitivity_profile.json) · [50% causal schedule](./p1_causal_schedule_50.json)

## 41 类快速实验矩阵

Fast evaluation 每类固定 10 个序列，共 399 个有效序列；它用于选择 P3 special token 策略。

| 配置 | AUC@3 ↑ | AUC@5 ↑ | AUC@15 ↑ | AUC@30 ↑ |
|---|---:|---:|---:|---:|
| Concentration + dual | 33.87 | 51.66 | 78.15 | 87.03 |
| P1 causal + dual | 39.96 | 56.76 | 80.59 | 88.45 |
| P2 causal + value | 40.17 | 56.86 | 80.57 | 88.44 |
| P3 + all registers | 40.99 | 57.50 | 80.86 | 88.58 |
| P3 + camera register | 41.11 | 57.58 | 80.87 | 88.60 |

![Fast evaluation AUC](./fast_auc_comparison.png)

| 配置 | Mean latency (ms) | Median latency (ms) | Mean peak memory (GiB) | Actual sparsity |
|---|---:|---:|---:|---:|
| Concentration + dual | 398.84 | 479.22 | 6.848 | 0.500000 |
| P1 causal + dual | 399.08 | 479.46 | 6.848 | 0.500000 |
| P2 causal + value | 403.32 | 484.74 | 6.848 | 0.500000 |
| P3 + all registers | 411.81 | 495.18 | 6.847 | 0.500000 |
| P3 + camera register | 409.29 | 491.88 | 6.848 | 0.500000 |

P3 camera 在 AUC@15、再以 AUC@5 tie-break 的预设规则下胜出，因此完整评测只运行 camera 版本，避免看完整测试集再选择超参数。Fast 五组实际 sparsity 范围为 `0.500000–0.500000`。

完整 JSON：[baseline](./fast/baseline_concentration_dual.json) · [P1](./fast/p1_causal_dual.json) · [P2](./fast/p2_causal_value.json) · [P3 all](./fast/p3_causal_value_special_all.json) · [P3 camera](./fast/p3_causal_value_special_camera.json)

## 41 类完整 CO3Dv2 evaluation

协议：41 类、2080 序列、每序列 10 帧、seed 0、无 BA；`paired frame selection = true`。

| 配置 | AUC@3 ↑ | AUC@5 ↑ | AUC@15 ↑ | AUC@30 ↑ |
|---|---:|---:|---:|---:|
| Dense FP16 | 56.81 | 67.73 | 84.04 | 90.03 |
| Concentration + dual | 34.40 | 51.81 | 77.62 | 86.56 |
| P1 causal + dual | 40.53 | 56.91 | 80.01 | 87.93 |
| P2 causal + value | 40.95 | 57.22 | 80.12 | 87.99 |
| P3 + camera register | 41.78 | 57.82 | 80.36 | 88.11 |

![Full evaluation AUC](./full_auc_comparison.png)

| 配置 | 序列 | Mean latency (ms) | Median latency (ms) | Mean / max peak memory (GiB) | Sparsity min / mean / max |
|---|---:|---:|---:|---:|---:|
| Concentration + dual | 2080 | 397.46 | 478.69 | 6.849 / 7.027 | 0.500000 / 0.500000 / 0.500000 |
| P1 causal + dual | 2080 | 416.99 | 479.61 | 6.849 / 7.027 | 0.500000 / 0.500000 / 0.500000 |
| P2 causal + value | 2080 | 606.64 | 642.61 | 6.849 / 7.027 | 0.500000 / 0.500000 / 0.500000 |
| P3 + camera register | 2080 | 609.50 | 644.59 | 6.849 / 7.027 | 0.500000 / 0.500000 / 0.500000 |

P3 camera 相对旧 baseline 的逐类别 win/tie/loss：

| 指标 | Win | Tie | Loss |
|---|---:|---:|---:|
| AUC@3 | 40 | 1 | 0 |
| AUC@5 | 41 | 0 | 0 |
| AUC@15 | 41 | 0 | 0 |
| AUC@30 | 41 | 0 | 0 |

完整结果地址：

- [Dense FP16 完整结果](../../evaluation/outputs/co3d_seen_dense.json)
- [旧 concentration + dual 完整 baseline](../../evaluation/outputs/co3d_seen_concentration50_dual_budget_int8_fp16_sparse_full.json)
- [P1 causal schedule + dual 完整结果](./full/p1_causal_dual.json)
- [P2 causal schedule + V score 完整结果](./full/p2_causal_value.json)
- [P3 causal schedule + V + camera-register score 完整结果](./full/p3_causal_value_special_camera.json)
- [全部实验 manifest](./manifest.json)

## 如何理解 P0–P3

| 阶段 | 改动 | 回答的问题 |
|---|---|---|
| P0 | exact dense mass / block PV oracle | 只看 QK 是否足够、V 是否提供增量信息 |
| P1 | causal pose sensitivity 分配逐层预算 | 哪些 global layer 真正影响 camera task |
| P2 | dual-pooling vote 内用 V RMS 作 tie-break | 低成本 value saliency 是否改善 block 排序 |
| P3 | 再加入 special-query exact attention | camera register 是否能提供 task-aware routing signal |

这组实验没有证明 50% 稀疏已经“无损”。它证明了更有希望的方向是：先固定任务感知的 layer budget，再将 mask score 从 `QK proxy` 升级为 `query-conditioned contribution / downstream loss proxy`。下一阶段应优先尝试 teacher distillation 或轻量 learned selector，并在深度/点云任务上单独标定，避免将 camera-only schedule 直接泛化到所有 head。

## 隔离、兼容与无损回退

- 所有新策略均为 opt-in；`mask_score_mode=legacy`、不传 `sparse_layer_ids` 时保持旧行为。
- 新实验全部写入 `results/mask_selection_p0_p3/`，没有覆盖历史 evaluation/results 文件。
- 重新运行 legacy fast baseline 得到与历史结果一致的 AUC（33.87/51.66/78.15/87.03），验证默认路径未漂移。
- 全部 38 项测试通过，包括 CUDA full-mask、精确预算、oracle brute-force 对照、value/special score 和默认 legacy 回归。
- 完整评测支持 `--resume`，只复用协议、root、seed、帧数一致的已完成类别；默认关闭，不改变旧 CLI 行为。
- 运行时调用 `disable_sparse_global_attention(model)` 会恢复各层原始 forward；代码级回退只需不传新增参数或移除下列独立模块/opt-in 分支，不需要修改 checkpoint 或数据。

实现与复现入口：[mask selection](../../sparse_vggt/mask_selection.py) · [mask fusion](../../sparse_vggt/mask.py) · [attention integration](../../sparse_vggt/integration/attention.py) · [sensitivity calibration](../../evaluation/calibrate_mask_sensitivity.py) · [P0–P3 resumable runner](../../evaluation/run_mask_selection_p0_p3.py) · [report generator](../../evaluation/summarize_mask_selection_p0_p3.py) · [tests](../../tests/test_mask_selection_p0_p3.py)

复现：

```bash
cd /home/pzz/sparsevggt
export CUDA_HOME=/usr/local/cuda-12.8
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/extras/CUPTI/lib64:/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}

/home/pzz/miniforge3/envs/sparsevggt/bin/python \
  -m evaluation.run_mask_selection_p0_p3 \
  --output-dir results/mask_selection_p0_p3

/home/pzz/miniforge3/envs/sparsevggt/bin/python \
  -m evaluation.summarize_mask_selection_p0_p3 \
  --result-dir results/mask_selection_p0_p3
```
