# GeoRoute：会议论文结构草案

> 状态：v0.1，基于截至 2026-08-17 的完整实验。  
> 推荐定位：CVPR / ICCV / ECCV 风格的方法论文，而不是纯 kernel/system 论文。

## 1. 论文定位

暂定标题：

**GeoRoute: Task-Causal Block Routing for Efficient Multi-View Geometry Transformers**

核心论点：

> 现有训练时无关的 block-sparse attention 主要优化 pooled-QK 或 attention mass，
> 但这些 proxy 并不等价于下游几何任务的重要性。我们通过任务因果的逐层预算、
> value-aware block contribution 和 camera-token routing，在精确固定的计算预算下
> 构造更可靠的稀疏注意力。

问题定义：给定预训练多视图几何模型和目标全局稀疏率，如何在不训练主模型的
情况下，将有限 attention block 预算分配到正确的层和正确的交互上，使最终几何
任务误差最小？

## 2. Abstract 草案

Feed-forward multi-view geometry transformers achieve strong camera and
reconstruction performance through repeated global attention over all image
tokens, but their cost grows quadratically with the number of views. Existing
training-free block-sparse methods select interactions using approximated
attention scores, implicitly assuming that preserving attention probability
mass preserves downstream geometry. We show that this assumption is
unreliable: an exact attention-mass oracle does not outperform a simple
dual-pooling selector, and attention concentration correlates weakly with
causal pose sensitivity. We introduce GeoRoute, a calibration-based,
training-free sparse-attention framework that allocates an exact global block
budget according to single-layer task perturbations and ranks blocks using
pooled-QK consensus, value contribution, and camera-token routing signals. On
CO3Dv2, GeoRoute improves AUC@3/5/15/30 by 7.38/6.00/2.74/1.55 points over an
exact-50% concentration-based baseline. At 80% actual sparsity, it retains
essentially the same AUC@15/30 as the official baseline operating at only
50.7% actual sparsity. A precision-decoupled INT8/FP8 executor exposes the
accuracy-efficiency behavior across sequence lengths.

最终摘要中的速度数字必须等待 selector-enabled P3 长序列测量，不能直接使用
fixed-mask replay 的 64-frame 数字。

## 3. Introduction / Background

### 3.1 多视图几何模型的演进

1. 传统 SfM/MVS 依赖特征匹配、三角化和 bundle adjustment。
2. DUSt3R 类方法用学习式两视图几何替代部分传统模块，但多视图输出仍需对齐。
3. VGGT、Fast3R、Pi3、MapAnything 直接联合处理多视图，得到更一致的场景级预测。
4. 全局 attention 的计算随总 token 数近二次增长，限制长序列扩展。

本地性能测量：dense global-attention 占 E2E 的比例从 1 帧 15.3% 增长到 32 帧
48.4%，在独立 64 帧重测中达到 62.8%。

### 3.2 现有 sparse attention 的不足

官方 Sparse-VGGT 使用 pooled-QK、Top-K 和 CDF threshold 预测 block mask，
并保持 special-token attention 为 dense。它已证明 global attention 存在稀疏性，
也分析了中间层的重要性。

本文不能把“层重要性不同”本身作为创新。真正差异是：

- 以最终 task representation 的因果扰动生成逐层稀疏预算；
- 以 V contribution 和 camera-token routing 改善 block 排序；
- 使用 exact actual sparsity，避免 CDF 使高 requested ratio 的实际稀疏率饱和；
- 系统区分数值误差、mask selection error 和运行时 overhead。

### 3.3 低精度 attention

SageAttention/SpargeAttn 表明 INT8、INT4 和 FP8 可以显著提高 attention kernel
吞吐。当前实验中，在相同 50% mask 下，FP16、INT8-QK/FP16-PV、
INT8-QK/FP8-PV 的 AUC@30 分别为 86.12、86.12、86.06。这说明当前主要精度
瓶颈是 mask selection，而不是 INT8/FP8 数值格式。

## 4. Method

### 4.1 Exact-budget block-sparse attention

对第 l 个 global-attention layer：

```text
O_l = softmax(Q_l K_l^T / sqrt(d)) V_l
```

将 patch query/key 划分为 Q128 x K64 blocks，以二值 mask M_l 选择计算块。目标是：

```text
min_{M_1...M_L} L_task(f(X; M_1...M_L))
s.t. sum_l removed(M_l) = B
```

系统在强制保留 special-key blocks 后重新分配整数 removal budget，保证全网 actual
sparsity 精确命中目标。

### 4.2 Task-causal layer allocation

逐次只稀疏一个 global layer，其余层保持 dense，测量最终 pose encoding 相对扰动：

```text
s_l = E_X [ ||z_pose_dense(X) - z_pose_sparse(l)(X)||_2
            / ||z_pose_dense(X)||_2 ]
```

根据 sensitivity 排名生成有界、精确均值的 schedule：

```text
rho_l = Project_bounded_exact_mean(rho_bar - alpha * rank(s_l))
```

敏感层获得更低 sparsity。当前 sensitivity 与 attention concentration 排名的
Spearman 相关系数仅 0.245。

### 4.3 Multi-signal fixed-budget block routing

当前 P3 的 block priority：

```text
priority_ij = 10 * votes_ij
              + fused_rank_qk(i,j)
              + lambda_v * rank(P_qk(i,j) * RMS(V_j))
              + lambda_c * rank(A_camera(j))
```

- votes 为 Avg/Max 两路 selector 的 0/1/2 票；
- fused_rank_qk 为两路 pooled-QK 行内 rank 的均值；
- V RMS 避免 value vector 方向抵消；
- A_camera 是 camera queries 对 patch-key block 的精确 attention mass；
- `10 * votes` 保证共识层级优先于附加 cue；
- 最终使用 row-wise exact top-k，不增加保留 block 数。

### 4.4 Special tokens and numerical backend

- Patch queries 使用 block-sparse attention；
- camera/register queries 保持 dense；
- special-key blocks 强制保留；
- mask 与数值 backend 解耦；
- 支持 FP16、INT8-QK/FP16-PV、INT8-QK/FP8-PV；
- fake INT4 目前仅用于精度可行性，不是 packed-kernel 性能贡献。

## 5. Experiments

### 5.1 Research questions

| 问题 | 当前状态 | 核心证据 |
|---|---|---|
| Task-causal budget 是否优于 concentration？ | 完整 | P1 带来最大增益 |
| V 与 camera cue 是否有效？ | 完整 | P2/P3 逐步提升 |
| 是否改善 accuracy-actual sparsity frontier？ | 完整 | 0%-90% sweep |
| 数值误差还是 mask error 更关键？ | 完整 | INT8/FP8 与 fake INT4 |
| 完整 P3 是否带来长序列加速？ | 待补 | 现有长序列为 fixed-mask replay |
| 是否跨模型、跨任务泛化？ | 待补 | Omega/重建仅有旧 selector |

### 5.2 CO3Dv2 exact-50% ablation

| 方法 | AUC@3 | AUC@5 | AUC@15 | AUC@30 |
|---|---:|---:|---:|---:|
| Concentration + Dual | 34.40 | 51.81 | 77.62 | 86.56 |
| + Causal schedule | 40.53 | 56.91 | 80.01 | 87.93 |
| + V contribution | 40.95 | 57.22 | 80.12 | 87.99 |
| + Camera routing | **41.78** | **57.82** | **80.36** | **88.11** |

P3 相对旧 exact-50% baseline 提升 +7.38/+6.00/+2.74/+1.55 个百分点。

### 5.3 Accuracy-sparsity frontier

必须用 actual sparsity 作横轴：

- 10%-60%：P3 全面优于官方 baseline；
- P3 50% 相对官方 baseline 提升 +7.79/+5.92/+2.27/+1.21；
- P3 70% 实际稀疏率为 70%，baseline 实际只有 49.37%，P3 AUC@15/30 仍略高；
- P3 80% 实际稀疏率为 80%，baseline 实际 50.72%，二者 AUC@15/30 基本相同；
- P3 90% 明显退化并出现 11 个无效 pose，是当前 failure boundary。

### 5.4 Oracle analysis

- Exact attention-mass oracle 没有超过 dual-pooling heuristic；
- block PV oracle 的严格 AUC 明显更好；
- PV oracle 仍低于 dense，表明 block 间方向、抵消、残差传播和跨层作用仍未建模。

### 5.5 Efficiency and scaling

最终主表需要在同一进程、统一 warm-up 下比较：

- Dense VGGT；
- 官方 Sparse-VGGT；
- P3；
- 8/16/32/64 frames；
- selector/mask/kernel/global/E2E、mean/median/p95、peak memory。

当前 fixed-mask INT8/FP8 在 32 帧 E2E 降低 26.8%，64 帧独立重测降低约
48.3%，但 selector recomputation 被关闭，只能作为执行后端上界。

### 5.6 Cross-model and cross-task

已有 VGGT-Omega、7Scenes、NRGBD、DTU 和 RealEstate10K 基础结果，但尚未形成
P3 跨模型闭环：

- Omega 需要单独标定 causal schedule；
- reconstruction 需要 depth/point 或多任务 sensitivity；
- 7Scenes/NRGBD/DTU 正式主表需移除 200k metric-point cap；
- SparseVGGT 仓库中的 RE10K dense/sparse scene 集不一致，需要成对重跑。

## 6. Main figures and tables

1. **Figure 1：Proxy-task gap**：concentration vs sensitivity、mass oracle vs PV oracle。
2. **Figure 2：GeoRoute method**：calibration、layer budget、multi-signal routing、backend。
3. **Figure 3：AUC vs actual sparsity frontier**：dense、官方 baseline、P3。
4. **Figure 4：Latency vs frames**：E2E 与 global-attention breakdown。
5. **Table 1：CO3Dv2 主结果**。
6. **Table 2：P0-P3 exact-budget ablation**。
7. **Table 3：完整 P3 长序列效率**。
8. **Table 4：跨模型/跨任务泛化**。

## 7. 可以与不能宣称的结论

当前可以宣称：

- task-causal layer allocation 是当前最大精度增益来源；
- V 与 camera routing 在固定预算下提供互补信息；
- P3 明显改善 accuracy-actual-sparsity frontier；
- INT8/FP8 数值误差远小于 mask selection error；
- 高稀疏 regime 需要 layer cap，90% 是当前失效边界。

当前不能宣称：

- dense-lossless；
- P3 已比官方 baseline 更快；
- sparse attention 会降低峰值显存；
- camera-pose schedule 可直接泛化到 depth/point/reconstruction；
- fixed-mask 64-frame 速度就是完整 P3 速度。

## 8. 投稿前实验优先级

1. P3 selector-enabled 8/16/32/64-frame E2E 对照；
2. 3-5 组不重叠 calibration seeds，验证 causal schedule 稳定性；
3. 在 VGGT-Omega 上重新标定并运行 P1-P3；
4. 分别标定 pose/depth/point sensitivity，并构造 multi-task schedule；
5. 正式重跑无 metric-point cap 的 reconstruction；
6. 在完全相同 RE10K scene subset 上成对评测；
7. 融合 Avg/Max、V、camera score、rank 和 top-k selector；
8. packed INT4 kernel 为可选系统扩展，fake INT4 只报告精度。

## 9. 关键证据索引

- 总进展：`results/PAPER_PROGRESS_REPORT.md`
- P0-P3：`results/mask_selection_p0_p3/REPORT.md`
- 0%-90% sweep：`results/sparse_comparison_0_90/REPORT.md`
- 长序列：`results/co3d_frame_latency_sweep/REPORT.md`
- VGGT-Omega：`/home/pzz/vggt-omega/evaluation/REPORT.md`
- INT4 60%-90%：`results/fake_int4_p3_60_90/`（运行中）
