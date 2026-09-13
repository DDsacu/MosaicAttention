# SparseVGGT 论文进展与实验决策报告

> 更新时间：2026-09-10  
> 研究目标：降低 VGGT 在多图像输入下 24 个 global-attention layer 的计算开销，并在固定计算预算下尽可能保持 camera pose、depth 和 point/reconstruction 精度。

## 0. 当前结论

项目已经形成一条清晰的论文主线：**DualCalib**，即用任务敏感度决定每层删多少，用 Dual Avg/Max draft attention 决定删哪些 block，用跨 head 共享预算把计算留给更重要的 head，再用 selective calibrator 修正关键层排序，最后用 mixed precision 执行保留下来的 sparse attention。

当前应区分两个版本：

| 版本 | 方法组成 | 状态 |
|---|---|---|
| DualCalib-1D 稳定基线/回退路径 | `frame_major_1d` + sensitivity-driven layer sparsity + Dual Avg/Max + `all_heads_global_safe` + INT8-QK/FP16-PV | 四个组件已有完整 CO3Dv2 消融；作为主方法的可解释消融和零差异回退 |
| DualCalib-1D calibrator 消融 | 稳定基线 + 仅在 L12–L15 使用 frozen Conditional-Dual calibrator | 完整 CO3Dv2 AUC@30 **88.44**；calibration 类别与 seen split 未完全隔离 |
| **DualCalib-2D 论文主方法** | sensitivity + Dual + all-head safe；L12–L15使用2D Conditional-Dual与ragged-2D，其余层保持1D；Anemoi INT8-QK/FP8-PV executor | test-sequence-disjoint 重拟合后完整 CO3Dv2 AUC@30 **88.69**；Re10K为72.94；50%为当前主配置 |

当前最重要的完整 CO3Dv2 结果如下；所有 sparse 结果使用相同正式协议，FP16 2D 与 INT8/FP8 2D 还额外通过了 2080 个 sequence/frame selection 的逐项配对检查。Dense 是同协议参考值：

| 配置 | AUC@3 ↑ | AUC@5 ↑ | AUC@15 ↑ | AUC@30 ↑ | Median E2E |
|---|---:|---:|---:|---:|---:|
| Dense FP16 | 56.81 | 67.73 | 84.04 | 90.03 | 不与本轮 calibrator 计时横比 |
| 稳定主方法，本轮 fresh baseline | 44.26 | 59.20 | 80.68 | 88.23 | 493.24 ms |
| **稳定主方法 + L12–L15 calibrator** | **44.69** | **59.69** | **80.99** | **88.44** | 502.88 ms |
| **2D clean-calibrated + ragged-2D，FP16** | **45.72** | **60.42** | **81.30** | **88.62** | 556.91 ms |
| **DualCalib-2D clean + INT8-QK/FP8-PV** | **46.65** | **60.94** | **81.45** | **88.69** | **516.85 ms** |

最后两行使用新的 sequence-level test-disjoint calibration；E2E 是独占 RTX4090、相同
10帧518x518输入、每 backend 20次 ABBA 的 median，不与上面的旧 evaluator median 横比。
完整 CO3D/Re10K 50%/75% 表见
[clean recalibration报告](clean_dual_calibration_v1/REPORT.md)。

核心 observation 与 conclusion：

1. **稀疏化造成的主要精度损失来自 mask selection，不是 INT8/FP8。** 相同 uniform 50% mask 下，FP16、INT8-QK/FP16-PV、INT8-QK/FP8-PV 的 AUC@30 为 86.12、86.12、86.06。
2. **任务敏感度是目前最大的单项精度增益来源。** sensitivity schedule 相对 concentration schedule 在完整 CO3Dv2 上提升 AUC@30 1.37 个百分点、AUC@3 6.13 个百分点。
3. **Dual pooling 和 all-head shared budget 是互补的。** Dual 相对 Avg-only 提升 AUC@30 0.38；在 Dual score 下跨 head 共享预算相对 per-head 等预算再提升 0.41。
4. **calibrator 不能铺满所有层。** L12–L15 带来小幅稳定提升；All-24 反而把 AUC@30 从 88.23 降到 85.29，同时 median E2E 增加 11.8%。
5. **mixed precision 在 CO3D 50% 上 near-lossless，但不能宣称跨数据集普遍无损。** clean INT8/FP8 相对同输入 FP16 的 CO3D AUC@30 为 +0.07 pp，Re10K 为 -0.25 pp；相对 dense 的 CO3D AUC@3/5/15/30 仍低10.16/6.79/2.59/1.34 pp。实际block sparsity均值为51.08%，尚不是effective token-pair严格同预算。
6. **长序列性能已经接近或略优于现有 baseline，但没有达到 1.2×。** 当前 P2+EVG FP8 路径在 32/64/96 帧比最快 baseline 快 4.05%/6.40%/0.29%，128 帧比 FastVGGT 慢 1.43%。
7. **多任务只完成了开发闭环，未形成论文正式表。** 7Scenes 7-scene 结果显示 calibrator 对部分 depth/reconstruction 指标有效；NRGBD、DTU 各一个 scene 的结果不稳定，不能宣称普适无损。

## 1. 证据口径与通用实验协议

后文严格区分三类证据：

| 证据等级 | 定义 | 能支持的结论 |
|---|---|---|
| 正式任务结果 | 完整数据协议、配对输入、有效输出与完整性检查 | camera pose 或指定任务的精度结论 |
| 开发门禁 | sample、少量 scene、captured QKV 或单次 task run | 判断方向是否值得继续，不能作为最终 benchmark |
| 性能结果 | 固定输入、同步计时、warm-up 与重复测量 | 对应 timing boundary 内的速度结论；kernel-only 不能外推为 E2E |

本文反复使用的配置如下。每节仍会注明具体差异。

### CAM-FULL

- 模型：`facebook/VGGT-1B`；FP16 model inference。
- 数据：CO3Dv2 official-style seen split，41 类、2080 序列，每序列 10 帧，seed 0，无 BA。
- 输入：balanced preprocessing，目标长边 512，模型张量边长对齐到 patch embedding 要求。
- sparse block：Q128/K64。1D baseline 使用 `frame_major_1d`；论文主方法在 L12–L15 使用 `anemoi_ragged_2d_calibrated`，其余层保持 1D。
- 完整对照必须具有相同 category、sequence key 和 `frame_indices`，并报告 invalid prediction 与实际 sparsity。

### LAT-4090

- GPU：独占 RTX 4090 24 GiB；相同 VGGT-1B checkpoint 和相同有序真实图像。
- 输入：CO3Dv2 `wineglass/589_88409_176220` 前 N 帧，模型输入 `[N,3,518,518]`。
- timing boundary：同步的 model forward，不含图像读取、预处理和指标计算。
- warm-up 2 次，正式测量 5 次，报告 mean ± std；各方法验证输入 tensor 和 image-path hash。

### PROXY-RAGGED

- CO3Dv2 sample captured dense Q/K/V；不运行下游任务 head。
- 比较相同物理或相同有效 token-pair budget 下的 output relative-L2、retained mass 和 oracle overlap。
- 只能判断 selector/layout 的局部上界，不能替代 CO3Dv2 AUC 或 E2E。

## 2. 关键方法设计

### 2.1 总体数据流

```text
VGGT global attention
  -> QKV projection -> Q/K norm -> RoPE
  -> 从 patch Q/K 构造低分辨率 Dual DraftMap
  -> sensitivity schedule 给出当前 layer 的 block budget
  -> all-head shared safe selector 生成 binary block mask
  -> 可选：L12-L15 frozen calibrator 修正 block score
  -> 对保留块执行 FP16 或 INT8-QK/{FP16,FP8}-PV sparse attention
  -> special-query dense attention + patch output 合并
  -> 原始 VGGT projection、MLP、frame attention 和任务 heads
```

实现只替换 aggregator 中 24 个 global-attention forward；frame attention、MLP、camera/depth/point heads 和 checkpoint 结构不变。selector 与 execution backend 解耦，三种 sparse backend 使用相同的 `[B,H,Q_blocks,K_blocks]` binary mask。

### 2.2 Dual Avg/Max draft attention

在 norm 和 RoPE 后取 patch token：`Q,K ∈ R^[B,H,N,D]`。稳定版本沿 frame-major 一维 token sequence 划分 Q128/K64 block。显式启用的 `anemoi_ragged_2d_calibrated` 论文路径仅在 calibrator 生效层执行匹配离线表示的 ragged-2D pooling/pack/sparse attention；它现已同时支持 FP16 reference backend 和 Anemoi `evg_d64_int8_fp8_sparse` backend。Sparge INT8 backend 仍不支持 per-block ragged valid counts，不能用于该 layout。

对第 `i` 个 Q block 和第 `j` 个 K block分别构造：

```text
q_avg[i] = mean_token(Q[I_i])       k_avg[j] = mean_token(K[J_j])
q_max[i] = max_token(Q[I_i])        k_max[j] = max_token(K[J_j])

P_avg = softmax(q_avg k_avg^T / sqrt(D))
P_max = softmax(q_max k_max^T / sqrt(D))
```

两张 DraftMap 的 shape 都是 `[B,H,Q_blocks,K_blocks]`。Avg 捕获区域整体相关性；Max 补充局部显著激活，但 Max-only 实验弱于 Avg-only，因此 Max 只作为辅助分支。

每个分支先在固定预算下产生 `M_avg` 和 `M_max`，再把候选 block 编码为：

```text
vote = M_avg + M_max
vote=2: consensus
vote=1: disagreement/XOR
vote=0: both reject
```

同一 vote 组内，用 Avg/Max 在各 query row 内的 percentile rank 均值打破并列。最终顺序是 consensus → disagreement → both-reject，并用 exact top-k 填满预算。`intersection` 和 `union` 只用于消融：它们不会保持相同计算预算。

### 2.3 Sensitivity-driven non-uniform layer sparsity

逐层 sensitivity 的离线标定方法是：一次只把一个 global layer 稀疏到 50%，其余 23 层保持 dense，以最终 `pose_enc` 相对 L2 衡量该层对 camera pose 的因果敏感度。

```text
高 sensitivity layer -> 更低 sparsity -> 保留更多 block
低 sensitivity layer -> 更高 sparsity -> 删除更多 block
```

24 层 ratio 被限制在 `[0.30,0.70]`，然后投影到平均 0.50，并通过整数 removal budget 保证每个样本的整网实际 global sparsity 精确为 0.50。该 schedule 是 **camera-specific**；迁移到 depth/point 之前必须重新标定或构建 multi-task Pareto schedule。

### 2.4 All-head shared budget + row safeguard

DraftMap 始终保持 `[B,H,Qb,Kb]`；“all-head”不拼接 Q/K feature，也不改变 sparse kernel mask layout，只在排序时把所有 head 的候选 block 逻辑展平。

选择分两步：

1. 每个 `(head, query block)` 至少保留一个最高分 patch-key block，避免空 softmax row；special-key block 始终强制保留。
2. 剩余候选在 `H × Qb × Kb` 上共享一个总预算，再 reshape 回原 mask shape。

这个设计允许重要 head 获得更多 block，同时保持总 block 数不变。未经 safeguard 的纯 global top-k 已产生空 row 和 NaN，因此 safeguard 是数值正确性条件，不是可选 heuristic。

当前 score calibration 边界必须明确：row rank 消除了同一 row 内的绝对尺度，但 Avg/Max 分支预选仍会跨 head 比较 raw softmax probability。不同 head 的 entropy 和 peakiness 不同，因此“all-head 有效”是 camera task 上的配对观察，不能解释为 raw score 天然可比。

### 2.5 Selective Conditional-Dual calibrator

calibrator 使用 dense teacher 离线拟合，不在正式推理中访问 dense attention、V、GT 或 oracle mask。

每个 block 的基础特征包括：Avg/Max row rank、Avg/Max head ECDF、分支 agreement、rank product 和 valid area；输入 context 包括帧数、grid/aspect ratio、Q/K fill、DraftMap entropy、rank disagreement 和 top-mass。Conditional ridge 还加入 block/context interaction 与 head identity，目标是 dense PV-oracle utility 的 **all-head global rank**。

推理时：

```text
当前输入的 Dual DraftMap + layout/context
  -> frozen lightweight calibrator
  -> calibrated global block score
  -> 原 all_heads_global_safe exact-budget mask
  -> 原 sparse backend
```

最新结果支持只在连续中层 L12–L15 使用，而不支持 scattered Top-4 或 All-24。该模块目前是精度最佳候选，不是已完成数据隔离的最终论文结果。

### 2.6 Mixed-precision sparse execution

| Backend | QK | PV | 定位 |
|---|---|---|---|
| `fp16_sparse` | FP16 | FP16 | Triton/reference 路径 |
| `int8_fp16_sparse` | INT8 + scale | FP16 | 当前稳定精度后端 |
| `int8_fp8_sparse` / EVG FP8 | INT8 + scale | E4M3 FP8 + scale | 长序列性能方向 |

Q/K pooling 和 mask selection 发生在 sparse backend 量化之前；正常 selector 读取 norm/RoPE 后的 Q/K。量化只作用于实际执行的 sparse QK/PV。项目支持 mask capture/replay，因此可用完全相同的 mask 比较不同数值 backend。

## 3. Camera pose：正式结果与方法演进

### 3.1 最新 calibrator layer-scope 对照

**配置：** CAM-FULL；sensitivity schedule `[0.30,0.70]`、exact mean 0.50；Dual Avg/Max；`all_heads_global_safe`；INT8-QK/FP16-PV；四组在同一 RTX 4090 单进程串行重跑。每组 2080/2080 有效，实际 sparsity min/mean/max 均为 0.5。

| 配置 | Calibrated layers | AUC@3 ↑ | AUC@5 ↑ | AUC@15 ↑ | AUC@30 ↑ | Median E2E |
|---|---|---:|---:|---:|---:|---:|
| Current Dual | 无 | 44.257 | 59.199 | 80.681 | 88.229 | 493.24 ms |
| **Contiguous window** | **L12–L15** | **44.686** | **59.687** | **80.986** | **88.443** | 502.88 ms |
| Scattered utility Top-4 | L1/L5/L8/L14 | 44.169 | 59.096 | 80.541 | 88.136 | 503.19 ms |
| All-24 | L0–L23 | 31.878 | 48.283 | 75.495 | 85.289 | 551.46 ms |

**Observation：** L12–L15 相对配对 baseline 提升 AUC@3/5/15/30 = `+0.429/+0.488/+0.305/+0.214 pp`，AUC@30 类别 W/T/L 为 35/0/6；median E2E 增加 1.95%。All-24 同时显著损伤精度和速度。

**Conclusion：** calibration 的价值来自**选择正确的作用层**，不是模型容量越大越好。连续中层可能处于跨帧几何形成与后续任务 token 读取之间的关键阶段；但这仍是实验证据，不是结构定理。

**边界：** 本节是旧 `lofo_f10` 开发证据：L12–L15 profile 使用 F4/F8/F16 拟合、F10 推理；Top-4/All-24 使用 F10 all-layer calibration，尚不是纯 layer-scope 单变量消融。旧 fit/meta 与 official seen 有精确 sequence 重叠；该问题已由第0节链接的 clean split 重拟合和正式复验取代，本节数字不再作为最终主表。

详细报告与原始结果： [Dynamic Dual完整报告](dynamic_dual_selector_p0/REPORT.md#1015-正式-co3dv2-seen41类2080序列)、[Dense reference JSON](../evaluation/outputs/co3d_seen_dense.json)、[Current Dual JSON](dynamic_dual_selector_p0/full_co3d_41x2080/dual_no_calibrator.json)、[L12–L15 JSON](dynamic_dual_selector_p0/full_co3d_41x2080/calibrator_l12_l15.json)、[Top-4 JSON](dynamic_dual_selector_p0/full_co3d_41x2080/calibrator_top4_l1_l5_l8_l14.json)、[All-24 JSON](dynamic_dual_selector_p0/full_co3d_41x2080/calibrator_all24.json)。

### 3.2 Mixed precision 消融

**配置：** CAM-FULL；legacy uniform 50% selector/mask；只切换 execution backend。

| Backend | AUC@3 ↑ | AUC@5 ↑ | AUC@15 ↑ | AUC@30 ↑ |
|---|---:|---:|---:|---:|
| FP16-QK/FP16-PV | 29.30 | 47.85 | 76.55 | 86.12 |
| INT8-QK/FP16-PV | 29.32 | 47.86 | 76.55 | 86.12 |
| INT8-QK/FP8-PV | 29.27 | 47.79 | 76.49 | 86.06 |

**Observation：** INT8 QK 的差异低于评测波动；PV 进一步降到 FP8 仅损失约 0.06 AUC@15/30。

**Conclusion：** 低比特 execution 不是当前主要精度瓶颈；论文优化重点应放在 block mask，而不是继续为 QK/PV 微小量化误差牺牲 selector 设计空间。

详细记录与原始结果： [Layer-wise Stage 2报告](layerwise_concentration_stage2/REPORT.md)、[FP16 JSON](../evaluation/outputs/co3d_seen_sparse50.json)、[INT8/FP16 JSON](../evaluation/outputs/co3d_seen_int8_fp16_sparse.json)、[INT8/FP8 JSON](../evaluation/outputs/co3d_seen_int8_fp8_sparse.json)。

### 3.3 Layer budget：concentration 与 sensitivity

**配置：** CAM-FULL；exact 50% global sparsity；Dual Avg/Max；row-wise exact budget；INT8-QK/FP16-PV。只改变 24 层 ratio schedule。

| Schedule | AUC@3 ↑ | AUC@5 ↑ | AUC@15 ↑ | AUC@30 ↑ |
|---|---:|---:|---:|---:|
| Concentration-driven | 34.40 | 51.81 | 77.62 | 86.56 |
| Sensitivity-driven | **40.53** | **56.91** | **80.01** | **87.93** |
| 增益 | +6.13 | +5.10 | +2.39 | +1.37 |

**Observation：** sensitivity 和旧 concentration 排名的 Spearman 相关系数只有 0.245；attention 集中并不等价于对 camera pose 重要。

**Conclusion：** “每层删多少”应由目标任务损失的因果扰动决定，attention-map concentration 更适合作为便宜 proxy 或自动搜索初值，而不是最终 layer importance。

详细报告： [P0–P3 mask-selection报告](mask_selection_p0_p3/REPORT.md)、[旧 concentration Stage 2](layerwise_concentration_stage2/REPORT.md)。

### 3.4 Block selector：Avg-only 与 Dual pooling

**配置：** CAM-FULL；concentration-driven 24-layer exact-50% schedule；row budget；INT8-QK/FP16-PV。只改变 DraftMap selector。

| Selector | AUC@3 ↑ | AUC@5 ↑ | AUC@15 ↑ | AUC@30 ↑ | Mean E2E |
|---|---:|---:|---:|---:|---:|
| Avg-only | 32.80 | 50.44 | 76.99 | 86.18 | 386.59 ms |
| Dual Avg/Max | **34.40** | **51.81** | **77.62** | **86.56** | 397.46 ms |

**Observation：** 固定完全相同的 block 数时，Dual 四个 AUC 均提升；代价主要是 selector `3.67→9.39 ms` 和 mask `2.19→7.32 ms`，sparse kernel 仍约 25.7 ms。Max-only 更弱；union 的高精度伴随实际 sparsity 降到 37.38%，不是公平 50% 对照；intersection 出现 NaN。

**Conclusion：** Avg/Max 的共识与分歧提供了真实互补信息，但当前 Python/PyTorch 多算子融合有约 10.8 ms E2E 成本；方法保留 Dual，工程上应融合 pooling、rank 和 mask construction。

详细报告： [Dual pooling Stage 1](dual_pooling_stage1/REPORT.md)。

### 3.5 Head budget：per-head 与 all-head shared safe

**配置：** CAM-FULL；sensitivity-driven schedule；Dual Avg/Max；exact 50%；INT8-QK/FP16-PV。只改变剩余 block budget 能否跨 head 重分配。

| Budget | AUC@3 ↑ | AUC@5 ↑ | AUC@15 ↑ | AUC@30 ↑ |
|---|---:|---:|---:|---:|
| Per-head equal safe | 39.91 | 56.47 | 79.87 | 87.85 |
| **All-head shared safe** | **44.26** | **59.24** | **80.72** | **88.26** |
| 增益 | +4.35 | +2.76 | +0.85 | +0.41 |

**Observation：** AUC@15 在 41/41 类提升；总 selected block 数、kernel latency 和 peak memory 基本不变，mask 构造约增加 1.35 ms。Avg-only 搭配 all-head 对 AUC@15/30 略有负面影响，表明 shared budget 依赖 score 质量。

**Conclusion：** 跨 head 自适应预算是重要精度组件，但当前 raw-probability vote 仍未完全校准；最稳妥的论文表述是“Dual score 下经验有效的 shared-budget heuristic”，而不是“head score 已天然可比”。

详细报告与结果： [Cross-head budget报告](head_budget_ablation/REPORT.md)、[per-head JSON](head_budget_ablation/full_safe/dual_budget_head_global.json)、[all-head JSON](head_budget_ablation/full_safe/dual_budget_all_heads_global_safe.json)。

### 3.6 Sparsity ratio 与 layer-range

**配置：** CAM-FULL；concentration-driven Dual；row budget；INT8-QK/FP16-PV。25/50/75% 使用相同 ranking；75% 比较不同 layer ratio 范围。

| 全局 sparsity | Layer range | AUC@3 ↑ | AUC@5 ↑ | AUC@15 ↑ | AUC@30 ↑ |
|---:|---:|---:|---:|---:|---:|
| 25% | 5–45% | **47.42** | **61.52** | **81.69** | **88.81** |
| 50% | 30–70% | 34.40 | 51.81 | 77.62 | 86.56 |
| 75% wide | 55–95% | 2.44 | 6.64 | 29.42 | 49.45 |
| 75% narrow | 65–85% | 17.72 | 35.07 | 69.23 | 81.66 |
| Uniform 75% | 固定 75% | 17.86 | 35.81 | 70.46 | 82.50 |

**Observation：** 75% wide 的失败来自个别层达到 95%，不是全局 75% 本身；把范围缩到 65–85% 后 AUC@30 恢复 32.20 pp。25% 是当前高精度点，50% 是方法主折中点。

**Conclusion：** layer-wise allocation 必须联合优化 mean、upper bound 和 amplitude；关键层只保留 5% block 会形成后续层无法恢复的信息瓶颈。

详细报告： [Best-config ratio sweep](best_config_ratio_sweep/REPORT.md)、[0–90%完整曲线](sparse_comparison_0_90/REPORT.md)。

## 4. Selector calibration：从 proxy 到正式推理

### 4.1 Training-free score calibration

**配置：** PROXY-RAGGED；CO3Dv2 sample 48 类、每类 1 序列、F10、L12–L15、16 heads、50% budget。比较 current consensus、row-rank fusion、head ECDF 和 valid-area calibration。

| 1D score | Output relative-L2 ↓ | 相对 current |
|---|---:|---:|
| Current raw-probability consensus | 0.11653 | — |
| Row-rank fusion | **0.10306** | **-11.56%** |
| Head ECDF consensus | 0.10352 | -11.17% |

**Observation：** 统一 rank calibration 能明显缩小 proxy error，但不同层方向不一致；不存在一个对 L12–L15 全部最优的 training-free 公式。

**Conclusion：** score scale/entropy 确实是误差来源之一；不过跨 head calibration 必须 layer-specific，并以任务结果而非 relative-L2 单独定稿。

详细报告： [Ragged 2D报告第10节](anemoi_ragged_2d_p2/REPORT.md#10-dual-selector-score-optimizations0s12026-08-31)。

### 4.2 Dense-teacher conditional calibration

**配置：** 17 类 fit、8 类 meta-validation、23 类 held-out；F10；L12–L15；all-head global-rank PV utility target；每个样本匹配相同有效 token-pair budget。

| Selector | Held-out relative-L2 ↓ | 相对 current |
|---|---:|---:|
| Current Dual | 0.10093 | — |
| Conditional ridge | 0.09386 | -7.00% |
| PV oracle | 0.04484 | 上界 |

**Observation：** calibrator 在未参与拟合的类别上有效，但只关闭约 12.6% 的 current-to-oracle gap；L13 仍可能恶化。推理时的动态性来自当前输入的 block feature/context，而模型权重本身是离线冻结的。

**Conclusion：** teacher calibration 是可行方向，但 oracle gap 仍大；真正的故事线应是“用便宜 Dual feature 预测 dense utility rank”，而不是声称已逼近 oracle。

详细报告： [Dynamic Dual selector报告](dynamic_dual_selector_p0/REPORT.md)、[Ragged calibration诊断](anemoi_ragged_2d_p2/REPORT.md#105-s1dense-teacher-rank-calibration)。

## 5. E2E 性能、显存与 kernel 进展

### 5.1 当前 matched E2E

**配置：** LAT-4090。Ours 使用 sensitivity + Dual + `all_heads_global_safe`、exact 50%。原始方法为 Sparge INT8-QK/FP16-PV；性能最佳 P2 使用相同 selector/mask，但 execution 改为 EVG INT8-QK/FP8-PV，并优化 operand lifetime/output assembly。Sparse-VGGT 为 commit `7e8824f`、ratio 0.5 + CDF 0.7；FastVGGT 为 commit `6526e27`、BF16、merge ratio 0.9。不同方法不是同算子/同精度单变量对照。

| 方法 | 32 帧 | 64 帧 | 96 帧 | 128 帧 |
|---|---:|---:|---:|---:|
| 原始主方法，Sparge INT8/FP16 | 2275.54 | 5391.29 | 9498.35 | OOM |
| **P2 glue + EVG INT8/FP8** | **2152.14** | **4867.48** | **8362.45** | **12396.16** |
| Sparse-VGGT | 2242.95 | 5229.52 | 9095.56 | 13743.25 |
| FastVGGT | 2443.34 | 5200.42 | 8387.14 | **12221.01** |

单位为 ms，均为 5 次 mean。P2+EVG 相对最快 baseline 的优势为 4.05%/6.40%/0.29%/-1.43%。

**Observation：** P0/P1/P2 将原始方法在 32/64/96 帧的 E2E 降低 5.42%/9.72%/11.96%，并首次跑通 128 帧；但没有任何点达到相对最快 baseline 的 1.2×。

**Conclusion：** 当前性能方向正确，但论文不能把 mixed-precision 方法级结果解释为同精度 kernel 胜出；1.2× 目标需要继续优化 native operator、compact route 和非-global模块。

详细报告与图： [E2E 1.2× profiling报告](e2e_1p2x_profiling/REPORT.md)、[matched latency图](e2e_1p2x_profiling/e2e_latency_comparison_local4090.png)。

### 5.2 Peak memory

**配置：** 与 5.1 完全相同。

| 方法 | 64 帧 | 96 帧 | 128 帧 |
|---|---:|---:|---:|
| 原始 Sparge | 13.770 GiB | 17.560 GiB | OOM |
| P2 + EVG FP8 | 13.443 GiB | 17.364 GiB | 21.237 GiB |
| Sparse-VGGT | 11.933 GiB | 14.466 GiB | 17.166 GiB |
| FastVGGT | **7.529 GiB** | **10.175 GiB** | **12.820 GiB** |

**Observation：** P2 通过提前释放 FP32 RoPE/QKV/selector 临时量、避免 FP32 output restore 和二次完整输出拷贝解决了 128 帧 OOM；但当前方法仍显著高于 Sparse-VGGT/FastVGGT。

**Conclusion：** block-sparse execution 只减少选中块的计算，没有自动压缩模型 activation、full-output heads 或所有 route/workspace，因此“稀疏”不等于“省峰值显存”。

详细报告： [E2E报告的 memory 章节](e2e_1p2x_profiling/REPORT.md#32-peak-memory)。

### 5.3 128 帧瓶颈拆分

**配置：** LAT-4090；P2 + EVG INT8-QK/FP8-PV；CUDA-event component profiling。

| 分项 | Latency | E2E 占比 |
|---|---:|---:|
| Global attention | 6293.33 ms | 50.77% |
| └ EVG native sparse kernel | 3970.25 ms | 32.03% |
| └ Mask construction | 651.15 ms | 5.25% |
| Prediction heads | 2079.88 ms | 16.78% |
| Frame blocks | 2022.48 ms | 16.32% |
| Patch embedding | 1206.89 ms | 9.74% |

**Observation：** native sparse kernel 仍是最大的单一项，但非-global 部分合计同样很大；只优化 selector glue 无法获得 1.2×。

**Conclusion：** 下一步性能优先级应是 native Q128×K64×D64 kernel → selector 直接输出 compact route → frame blocks/任务 heads，而不是继续微调 Python object 生命周期。

详细报告： [P2瓶颈分析](e2e_1p2x_profiling/REPORT.md#p2之后的真实瓶颈)。

### 5.4 Anemoi/EVG kernel 进展

#### Draft selector kernel

**配置：** RTX 4090；`B=1,H=16,D=64`；每帧 1369 patches；Q128/K64；warm-up 10、30 iterations、5 repeats；timing 只覆盖 `pooling + draft QK + softmax`。

| 帧数 | PyTorch Dual | Anemoi fused | Speedup |
|---:|---:|---:|---:|
| 32 | 1.1705 ms | 0.5736 ms | 2.04× |
| 64 | 2.7928 ms | 1.2033 ms | 2.32× |
| 96 | 4.7606 ms | 1.9007 ms | 2.50× |
| 128 | 7.0559 ms | 2.9738 ms | 2.37× |

**Observation：** fused Avg/Max pooling 避免重复读取 Q/K 和多次 kernel launch，selector 子流程稳定提速；它不包含 rank/mask、sparse attention 或 E2E。

**Conclusion：** 该 kernel 可以直接作为稳定 1D Dual selector 的工程后端，但必须继续验证最终 binary mask/任务精度；不能把 2.5× microbenchmark 写成 VGGT 2.5×。

详细报告： [Anemoi selector P0/P1](anemoi_selector_p0/REPORT.md)。

#### Sparse attention backend

**配置：** 相同 Q/K/V、相同 binary mask、INT8-QK/FP8-PV；warm-up 20、repeat 100；区分 native kernel 与 adapter/backend-total。

**Observation：** EVG P1 通过 fused ragged padding、量化和 bounded buffer 生命周期，把真实 24-layer mask replay 的 backend median 从 0.8599 ms 降到 0.7640 ms；该阶段的 native Q128 kernel 约 0.6242 ms，仍未获得充分的 occupancy/performance-counter 证据。完整 EVG FP16 CO3D AUC@30 为 88.2544%，原 Sparge INT8/FP16 为 88.2611%，但二者数值精度不同，不能作为纯 kernel 精度消融。

**Conclusion：** adapter overhead 已明显下降，后续主要问题转向 native D64 kernel 本体和完整模型数据流；Nsight 曾因 `ERR_NVGPUCTRPERM` 未拿到寄存器/occupancy证据，相关机制解释仍应标为待验证。

详细报告： [EVG D64 integration](evg_d64_integration/REPORT.md)、[EVG vs Sparge kernel comparison](evg_kernel_comparison/REPORT.md)。

## 6. 多任务结果与当前边界

### 6.1 7Scenes：7-scene development evaluation

**配置：** 7Scenes 全部 7 个 scene；每 scene 10 帧、518×392；`max_metric_points=10000`；不计算 normal；Dense、Dual sparse 50% 和 frozen Conditional-Dual 50% 使用相同输入。这里的 calibrator 是开发期 frozen profile，不是第 3.1 节 category-disjoint 最终 profile。

| 配置 | AbsRel ↓ | RMSE ↓ | δ1 ↑ | Accuracy ↓ | Completion ↓ | Chamfer ↓ | Comp@5cm ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense FP16 | **0.03967** | 0.15773 | 0.96310 | **0.03280** | **0.03725** | **0.03503** | **0.8095** |
| Dual 50% | 0.04385 | **0.15290** | **0.96593** | 0.03570 | 0.03847 | 0.03709 | 0.7924 |
| Conditional-Dual 50% | 0.03986 | 0.15361 | 0.96489 | 0.03385 | 0.03809 | 0.03597 | 0.7946 |

**Observation：** Conditional-Dual 相对 Dual 明显改善 AbsRel、Accuracy、Completion 和 Chamfer，但不是所有 depth 指标最优，且仍略差于 dense reconstruction。

**Conclusion：** calibrated selector 的收益能够传递到部分 geometry 指标，但证据尚不足以宣称多任务无损；应在每个任务上重新建立 sensitivity/calibration，或联合学习 Pareto schedule。

详细报告与结果： [Dynamic Dual多任务章节](dynamic_dual_selector_p0/REPORT.md#1012-7scenes-全部-7-scene-配对结果)、[Dense JSON](dynamic_dual_selector_p0/production_gate/seven_scenes_f10_geometry_dense_7scenes.json)、[Dual JSON](dynamic_dual_selector_p0/production_gate/seven_scenes_f10_geometry_dual_7scenes.json)、[Conditional JSON](dynamic_dual_selector_p0/production_gate/seven_scenes_f10_geometry_dynamic_7scenes.json)。

### 6.2 NRGBD 与 DTU：单-scene smoke

**配置：** 每个数据集首个有效 scene；10 帧；`max_metric_points=10000`；与 6.1 相同的三组方法。该规模只用于跨数据集接入门禁。

| 数据集/配置 | AbsRel ↓ | δ1 ↑ | Chamfer ↓ | Comp@5cm ↑ |
|---|---:|---:|---:|---:|
| NRGBD Dense | **0.02018** | **0.99521** | **0.04378** | **0.7731** |
| NRGBD Dual | 0.02625 | 0.99403 | 0.04975 | 0.7288 |
| NRGBD Conditional | 0.02566 | **0.99521** | 0.04971 | 0.7110 |
| DTU Dense | **0.00441** | 0.99966 | **0.00210** | 0.9998 |
| DTU Dual | 0.00547 | 0.99966 | 0.00237 | 0.9998 |
| DTU Conditional | 0.00560 | 0.99966 | 0.00241 | 0.9998 |

**Observation：** NRGBD 只有部分指标改善；DTU 上 Conditional 没有超过 Dual。

**Conclusion：** CO3D/7Scenes 的 selector profile 不能直接外推到所有 RGB-D 分布。当前结果是负面的泛化信号，下一轮必须增加 scene 数并做 multi-task 或 dataset-aware calibration。

详细报告与原始结果： [NRGBD/DTU章节](dynamic_dual_selector_p0/REPORT.md#1013-nrgbddtu-跨数据集-geometry-smoke)、[NRGBD outputs](dynamic_dual_selector_p0/production_gate/)、[DTU outputs](dynamic_dual_selector_p0/production_gate/)。

### 6.3 外部方法的多任务对照状态

Sparse-VGGT、FastVGGT 与当前方法的 paired quality 表尚未完成；现有 baseline report 的 camera/geometry 表为空，不能在论文中引用为效果对照。已经完成的是 LAT-4090 的 E2E/显存比较，不是多任务质量比较。

详细状态： [Baseline comparison](baseline_method_comparison/REPORT.md)、[早期 shared-GPU boundary](baseline_method_comparison_boundary/REPORT.md)。

## 7. 已证伪或暂缓的方向

### 7.1 Ragged 2D pooling

**配置：** PROXY-RAGGED；Anemoi exact-cover region；Q128 logical region lowering 到两个 K64 block；all-head-safe 50% budget。

| 对照 | 4-frame relative-L2 ↓ | 10-frame relative-L2 ↓ |
|---|---:|---:|
| Stable 1D Dual | **0.23123** | **0.21968** |
| Ragged 2D Dual | 0.26360 | 0.24772 |
| 相对变化 | +14.00% | +12.76% |

扩展到 48 类、只看预注册 L12–L15 后，actual-dual 仍恶化 7.96%，只在 19/48 类获胜；但 ragged PV oracle 改善 4.16%。

**Observation：** 100% mask 和整数预算均通过，退化不是简单 permutation bug；lane utilization、shape-dependent partition 和 Dual score 与 oracle 的差距共同造成问题。

**Conclusion（历史开发结果）：** 旧的未校准 ragged 2D 不进入论文配置；旧 profile 加入同-layout Conditional-Dual 后曾在完整 CO3D 上达到 FP16/INT8-FP8 AUC@30 `88.62/88.66`。该 profile 存在 formal-test sequence overlap，因此已被 clean 重拟合结果 `88.62/88.69` 取代；性能结论也由独占同进程 ABBA 的 `1.078x`（50%）取代旧的跨进程 evaluator latency 对比。实际 physical sparsity 仍为51.08%，尚未逐样本匹配完全相同的 effective token-pair budget。

详细报告与完整产物： [DualCalib-2D INT8/FP8实现、测试与正式结果](dualcalib2d_int8_fp8/REPORT.md)、[INT8/FP8完整JSON](dualcalib2d_int8_fp8/full_co3d/co3d_seen_dualcalib2d_int8_fp8.json)、[方法和FP16正式结果](PAPER_PIPELINE_METHODOLOGY_DISCUSSION.md#93-最新完整-co3dv2-结果)、[1D JSON](co3d_optimal_1d_vs_2d/co3d_seen_optimal_dual_fp16_1d.json)、[2D FP16 JSON](co3d_optimal_1d_vs_2d/co3d_seen_optimal_2d_calibrated_ragged2d.json)、[Anemoi ragged 2D P2](anemoi_ragged_2d_p2/REPORT.md)。

### 7.2 Frame-aware 3D tiling / temporal ragged

**配置：** captured QKV、相同物理 Q128×K64 pair budget；比较 stable 1D 与 per-frame padded/ragged spatiotemporal layout。

**Observation：** 518×518 输入为 37×37 patches，补到 40×40 会产生 14.44% synthetic padding；早期 3D layout 在 4/10 帧 PV-oracle relative-L2 均弱于 1D。后续 temporal-ragged 也暴露 selector/packing overhead 和 Q128/K64 execution contract 不匹配。

**Conclusion：** “空间邻近 block”不会自动比 frame-major 1D 更接近 dense output；在有效 token-pair 和 kernel lowering 未严格匹配前，不应投入 production kernel。

详细报告： [Spatiotemporal Stage 0](spatiotemporal_3d/REPORT.md)、[Temporal ragged Stage 0](temporal_ragged_3d_stage0/REPORT.md)、[Temporal ragged Stage 2](temporal_ragged_3d_stage2/REPORT.md)。

### 7.3 简单 task prior 与 hierarchical pooling

**配置：** CO3Dv2 fast 41 类、399 序列、exact 50%；concentration schedule；INT8-QK/FP16-PV。

**Observation：** XOR 组中硬编码 camera 优先 cross-frame、point 优先 same-frame 均未超过无 prior 的 Dual。Max→Avg 明显弱于 Dual；Avg→Max 接近但未超过 Dual，低开销 `Dual Avg+(Avg→Max)` 可作为工程候选。

**Conclusion：** task semantics 不应被简化成固定 same/cross-frame 优先级；更合理的方向是任务 loss 驱动的 sensitivity/calibrator。

详细报告： [Dual pooling Stage 1](dual_pooling_stage1/REPORT.md)、[Hierarchical/dual intersection budget](dual_intersection_budget_20260828/REPORT.md)。

### 7.4 INT4 状态

历史 uniform 50% 的 fake-INT4 表明相对 INT8 约损失 AUC@30 0.40、AUC@15 0.59 个百分点，但 fake quant 会反量化回浮点执行，不代表真实 packed INT4 latency/显存。P3 60–90% sweep 的报告仍标记为未完成，不能引用其 partial JSON。

**Conclusion：** INT4 目前只有数值可行性信号，没有 kernel 或正式 P3 完整曲线证据。拿到 RTX 5090 后应实现/适配真实 packed 4-bit kernel，再做同 mask、同任务、同 timing boundary 的验证。

详细状态： [Fake INT4 P3报告](fake_int4_p3_60_90/REPORT.md)。

## 8. 可用于论文的“故事线”

### 8.1 问题

VGGT 将多帧 patch token 合并后重复执行 24 次 global attention，序列增长使 global attention 近二次扩张。Dense VGGT motivation profile 显示，在 518×518 输入、128 帧 cyclic CO3D 图像序列上，global attention 已占 E2E **76.8%**，是首要加速目标。

注意这里要和第 5.3 节区分：第 5.3 节的 **50.77%** 是 Ours P2+EVG FP8 sparse 路径在 128 帧下的剩余 global-attention 占比，不是 dense VGGT 的原始瓶颈占比。

Figure 产物： [PDF](co3d_latency_rerun_component/paper_motivation_latency.pdf)、[SVG](co3d_latency_rerun_component/paper_motivation_latency.svg)、[绘图脚本](co3d_latency_rerun_component/plot_paper_motivation.py)。

### 8.2 核心洞察

固定 uniform sparsity 没有利用 VGGT 在 layer、head 和 block 三个尺度上的异质性：

- layer 对最终 3D task 的敏感度不同；
- head 对不同输入承担的注意力作用不同；
- block 的重要性不能只由单一路径的平均相关性刻画。

### 8.3 方法叙事

1. **Layer：task sensitivity allocation。** 用离线单层扰动把总稀疏预算分配到 24 层，保护任务敏感层。
2. **Block：Dual DraftMap。** 用 Avg 表达区域整体相关性，用 Max 补充显著响应，以 consensus/disagreement 构造稳健优先级。
3. **Head：safe shared budget。** 在保持每个 query row 连通的前提下，让所有 head 竞争剩余预算。
4. **Calibration：selective input-conditioned ranking。** 只在收益稳定的 L12–L15，用当前输入的 DraftMap/context 预测 dense utility global rank。
5. **Execution：mixed precision sparse kernel。** mask 与数值精度解耦，以 INT8 QK 和 FP16/FP8 PV 执行保留块。

### 8.4 当前能够严谨声称的贡献

- 在 exact 50% global block sparsity 下，sensitivity、Dual pooling 和 all-head safe allocation 均有完整 CO3Dv2 配对消融。
- 最新 selective calibrator 在 41 类/2080 序列上进一步提升四个 pose AUC，同时证明 All-24 calibration 会失败。
- 同一 binary mask 可在 FP16、INT8-QK/FP16-PV 和 INT8-QK/FP8-PV backend 间切换，量化损失远小于 mask-selection 损失。
- 建立了 operator、selector、mask、backend-total、global attention 和 full E2E 的分层测量边界，并明确展示 kernel 加速为何不能完全转化为 E2E。
- 对 2D/3D tiling、纯 global top-k、过宽 layer ratio、简单 task prior 等失败方向给出了可复现实验证据。

### 8.5 当前不能声称的内容

- 尚未达到 dense 无损；尤其 AUC@3/AUC@5 仍有明显差距。
- L12–L15 calibrator 已通过 formal-test sequence-level 零交集复验，但公开 CO3D test 历史上已被开发过程观察过，尚缺真正未触碰的 external blind validation。
- current shared-budget score 尚未完成严格的跨-head calibration 证明。
- 尚无 Sparse-VGGT/FastVGGT/ours 的完整多任务质量对照表。
- selector microbenchmark、EVG native kernel 和 proxy relative-L2 都不能替代完整 E2E 或下游任务结果。
- 真实 packed INT4、Pi3/DA3 的 D64 mixed-precision 效率结果和 VGGT-Ω 正式结果尚未完成；Pi3/DA3 的 camera FP16 sparse 精度 reference 已完成。

### 8.6 Pi3 / DA3 跨backbone camera结果（2026-09-10）

Pi3和DA3分别重新采集18层/8层camera sensitivity，并按normalized depth预注册 selective calibrator窗口为Pi3 L9–L11、DA3 L4–L5；50% schedule范围30–70%，75%范围65–85%。两档均使用Dual Avg/Max、`all_heads_global_safe`和校准层ragged-2D。完整配置与raw链接见[跨backbone报告](paper_main_tables/cross_backbone_219/REPORT.md)。

- CO3D 41类/2080序列：DA3主selector相对uniform在50%/75%的AUC@30提升`+0.75/+3.20 pp`；Pi3下降`-0.90/-0.22 pp`。
- Re10K available-1074：DA3提升`+0.44/+0.99 pp`；Pi3下降`-1.08/-1.32 pp`，四组scene key完全一致。
- 因此方法在DA3上跨数据集、跨稀疏率稳定正迁移；Pi3上dense-PV proxy虽改善，camera task却稳定负迁移。proxy improvement不是task improvement的充分条件，下一步必须做Pi3 task-paired calibrated-window诊断。
- 当前Pi3/DA3结果使用D64 `fp16_sparse`，不是最终mixed-precision效率结果；并发dataset latency也不是独占GPU ABBA数字。

## 9. 下一步计划

按论文风险与收益排序：

1. **继续封闭论文有效性。** clean split 与 CO3D formal test 已做到 sequence-level 零交集并完成 CO3D/Re10K 复验；下一步用从未参与方法选择的外部数据做 blind validation，并在7Scenes、NRGBD、DTU完整协议上建立 camera/depth/point multi-task sensitivity 或 Pareto schedule。
2. **优化 selector 与 route。** 把 Anemoi fused Avg/Max、calibrated score、rank/top-k 和 compact route 逐步融合；每一步都保持 exact budget、row safeguard 和 binary-mask replay 门禁。
3. **继续 E2E 1.2×目标。** 优先优化 Q128×K64×D64 native kernel，取得 Nsight occupancy/register/Tensor Core 证据；随后处理 frame blocks 和 full-output heads。所有性能对照继续使用 LAT-4090 或等价独占卡协议。
4. **RTX 5090 上适配真实 4-bit kernel。** 先做 100% mask 数值门，再做同 mask INT8/INT4 task 对照和 kernel/E2E sweep；fake INT4 不进入最终性能表。
5. **自动化 layer precision + sparsity allocation。** 将任务 sensitivity、精度候选、sparsity cap、kernel latency/memory cost 和 Pareto 约束包装成自动搜索/agent 流程，输出可冻结、可审计的逐层配置，而不是手工调 schedule。
6. **完成跨backbone闭环。** DA3 camera精度门已通过；先定位Pi3负迁移，再为Pi3/DA3建立reconstruction-specific sensitivity，最后补D64 mixed precision与VGGT-Ω全部任务。

## 10. 关键产物索引

| 主题 | 详细报告 | 主要用途 |
|---|---|---|
| Test-disjoint recalibration | [Clean DualCalib v1](clean_dual_calibration_v1/REPORT.md) | clean split、50/75%重拟合、CO3D/Re10K正式表与独占ABBA |
| 最新 selective calibrator 与多任务开发结果 | [Dynamic Dual selector](dynamic_dual_selector_p0/REPORT.md) | 最新 41×2080、7Scenes、NRGBD、DTU、calibration 方法 |
| P0–P3 task-aware mask | [Mask selection P0–P3](mask_selection_p0_p3/REPORT.md) | causal sensitivity、V/special signal、正式 AUC |
| Dual pooling | [Dual pooling Stage 1](dual_pooling_stage1/REPORT.md) | Avg/Max/intersection/union/budget 消融 |
| Cross-head budget | [Head budget ablation](head_budget_ablation/REPORT.md) | per-head vs all-head safe、空 row 失败 |
| Layer-wise concentration | [Concentration Stage 2](layerwise_concentration_stage2/REPORT.md) | concentration schedule 与 uniform 对照 |
| Sparsity ratio | [Best-config ratio sweep](best_config_ratio_sweep/REPORT.md) | 25/50/75% 与 layer-range |
| Pi3 / DA3跨backbone | [Cross-backbone report](paper_main_tables/cross_backbone_219/REPORT.md) | CO3D与Re10K主selector 50/75%、完整性和D64限制 |
| 完整 sparsity 曲线 | [0–90% sweep](sparse_comparison_0_90/REPORT.md) | 精度—稀疏率曲线与 invalid 边界 |
| E2E 与显存 | [E2E 1.2× profiling](e2e_1p2x_profiling/REPORT.md) | matched baseline、P0/P1/P2、128帧 breakdown |
| Anemoi selector kernel | [Anemoi selector P0/P1](anemoi_selector_p0/REPORT.md) | fused Avg/Max microbenchmark |
| EVG sparse backend | [EVG D64 integration](evg_d64_integration/REPORT.md) | native/adapter 分离与精度门禁 |
| Paper motivation latency figure | [Latency component report](co3d_latency_rerun_component/REPORT.md)、[PDF](co3d_latency_rerun_component/paper_motivation_latency.pdf)、[SVG](co3d_latency_rerun_component/paper_motivation_latency.svg) | dense VGGT 输入帧数扩展时 global attention 占比 |
| Ragged 2D 与 calibrator proxy | [Anemoi ragged 2D P2](anemoi_ragged_2d_p2/REPORT.md) | 2D gate、training-free与teacher calibration |
| Frame-aware 3D | [Spatiotemporal Stage 0](spatiotemporal_3d/REPORT.md) | padded 3D oracle gate |
| Temporal ragged | [Temporal Stage 2](temporal_ragged_3d_stage2/REPORT.md) | temporal layout/execution 失败诊断 |
| 外部 baseline 状态 | [Baseline comparison](baseline_method_comparison/REPORT.md) | 已完成 latency 与未完成 quality 的边界 |
| INT4 | [Fake INT4 P3](fake_int4_p3_60_90/REPORT.md) | partial 状态，禁止作为正式结果 |

## 11. 一页汇报摘要

**问题：** VGGT 的 24 次 global attention 随总图像 token 数近二次增长，Dense VGGT 在 128 帧时 global attention 占 E2E 76.8%。  
**方法：** DualCalib = sensitivity-driven non-uniform layer sparsity + Dual Avg/Max block selector + all-head shared safe budget + selective L12–L15 calibration + mixed-precision sparse execution。  
**精度：** CO3Dv2 dense AUC@15/30 为84.04/90.03；test-disjoint clean DualCalib-2D 50% 的 FP16 为81.30/88.62，INT8-QK/FP8-PV为 **81.45/88.69**；Re10K对应量化结果为57.51/72.94。  
**速度：** P2+EVG FP8 在 32/64/96/128 帧为 2.15/4.87/8.36/12.40 s；前三个点略快于当前最快 baseline，128 帧略慢于 FastVGGT，尚未达到 1.2×。  
**关键发现：** task sensitivity 是最大精度增益；Dual 和 shared budget 互补；calibration 必须选择性放置；2D/3D tiling、All-24 calibrator 和极端 layer sparsity 均已出现明确失败。  
**论文前硬门禁：** 从未参与方法选择的 external blind validation、完整多任务/外部 baseline 对照、1.2x E2E性能目标、真实 INT4 kernel，以及 Pi3/VGGT-Ω 迁移。
