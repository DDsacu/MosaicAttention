# DualCalib feature ablation：clean split 与 static-interaction 验证

## 结论

本轮按上一版报告的建议修正了方法与实验：让原本只作为加性常数的
`frames/grid/aspect/fill` 进入 `block feature × context` interaction，并在与正式
CO3Dv2 seen test **sequence-level 零交集**的数据上重新执行逐 feature LOFO。Fit 与
validation 均覆盖 F4/F8/F10/F16；所有 selector 在每个样本、每个 layer 上匹配相同的
有效 token-pair 预算。

主要结论如下：

1. **Avg/Max 双分支、head identity 和 dynamic context 整组得到稳定支持。**去掉 Max
   分支（Avg-only）、去掉 Avg 分支（Max-only）、去掉 head identity、去掉 dynamic
   context 后，四层 macro relative-L2 分别增加 `11.65%`、`201.43%`、`7.46%`、
   `3.86%`，且 L12–L15 均退化。
2. **新 static interaction 只有很小且分布相关的收益。**111维 Full 相对严格 legacy
   对照（仅 dynamic interaction，69维）总体 relative-L2 仅改善 `0.085%`。它在 F4、
   F8 和 21×37 grid 上更好，但在 F10、F16 和 37×37 上略差，不能写成普遍有效。
3. **最稳定的单项证据来自** `avg_row_rank`、`max_row_rank`、`rank_product`、
   `valid_area` 和 `rank_disagreement`：删除后四层均不改善或基本不改善。
4. **跨-head可比性仍然必要，但不同 ECDF feature 呈 layer dependence。**去掉
   `avg_head_ecdf` 会使 L14 relative-L2 增加 `7.16%`；去掉 `max_head_ecdf` 在 L12–L14
   退化、在 L15 改善。因此应保留 head calibration，但不能宣称每个 head-ECDF 项在
   每一层都同样重要。
5. **`agreement` 没有独立贡献证据。**删除后 macro relative-L2 改善 `0.12%`；它本身
   又可由两条 row rank 确定，是优先裁剪候选。
6. **entropy/top-mass 单项归因不稳定，但不能据此删除整组。**删除全部 dynamic
   context 会退化 `3.86%`，说明信息的联合条件化有用；单项 LOFO 很小或正负混合，反映
   共线性和相互代偿。
7. **当前数据不能独立证明每个 geometry/fill feature 有用。**Validation 只有 21×37
   和 37×37，`grid_width=37` 恒定；ragged布局中 `query_fill` 与 `key_fill` 近乎相同。
   单项 LOFO 为零是“不可独立识别”，不是“已经证明无用”。

因此，当前最严谨的设计选择是：**保留现有 production 的 dynamic-context calibrator，
暂不把 all-static interaction 升为正式主方法**。新实现作为 opt-in 实验路径保留；若后续
补充 portrait/不同 width 的 calibration 数据并在独立 meta split 上确认 F4/landscape
收益，再冻结新 profile 并只做一次正式 task test。

## 1. 修改内容

### 1.1 Calibrator

[`dynamic_dual_calibration.py`](../../sparse_vggt/dynamic_dual_calibration.py) 现在支持把
interaction context 显式写入模型：

```text
legacy/default: 7 block + 11 context + 7×5 dynamic interaction + 16 head = 69
opt-in all:     7 block + 11 context + 7×11 all-context interaction + 16 head = 111
```

- 旧 profile 没有新字段时仍默认使用原来的5个 dynamic context；
- 新 profile 在 metadata 中保存 interaction feature 名称；
- inference 仍按四项线性/双线性计算，不 materialize `[H,Q,K,111]` 大张量；
- production 默认值、backend、mask格式和 kernel 均未修改。

### 1.2 Ablation driver

[`analyze_dual_calibrator_feature_ablation.py`](../../evaluation/analyze_dual_calibrator_feature_ablation.py)
新增：

- `--interaction-context dynamic|all`；
- 18个单 feature LOFO，删除 feature 时同步删除对应 interaction columns；
- static/dynamic/geometry/fill 与 interaction-only group ablation；
- `drop_max_head_ecdf + no_interactions` 联合候选；
- overall、逐 layer、逐 frame count、逐 patch-grid 汇总；
- 每个 variant 的完整 calibrator metadata，便于复现或导出 profile。

所有 variant 都从相同 fit data **重新拟合**，不是把完整模型权重事后置零。

## 2. 实验配置与数据边界

| 项目 | 配置 |
|---|---|
| 主机/GPU | `219.147.100.43:7114`，4×RTX 4090；L12–L15 各一张卡 |
| Backbone | `facebook/VGGT-1B`，FP16 Q/K/V capture |
| Layout | Anemoi ragged-2D，Q128 / physical K64×2 |
| Selector scope | 16 heads，all-head global shared budget |
| Sparsity | 50%，逐样本/逐层匹配 Dual reference 的 effective token pairs |
| Teacher | dense PV block utility，再转 all-head global percentile rank |
| Fit | 18条 sequence × F4/F8/F10/F16 = 72 samples/layer |
| Validation | 10条 held-out sequence × F4/F8/F10/F16 = 40 samples/layer |
| Validation grids | 21×37、37×37 |
| Layers | L12、L13、L14、L15 |
| Ridge | `1e-3` |
| Seed | 0 |
| Variants | 31个重新拟合模型 |

Clean split 定义和 overlap audit 见
[`clean_dual_calibration_v1/REPORT.md`](../clean_dual_calibration_v1/REPORT.md) 与
[`split.json`](../clean_dual_calibration_v1/split.json)。Fit、meta、validation sequence
互斥，且三者与正式41类/2080序列 CO3D test 的交集均为空。本实验不使用正式 test 来
选择 feature、ridge 或 policy。

四个 shard 均有40个 validation samples、31个 variants，所有 summary 数值 finite。
最大有效 token-pair 预算绝对误差为：L12 `3994`、L13 `3962`、L14 `3948`、L15
`3977`；相对于实际预算属于 ppm 级近似误差。

## 3. 指标

- `relative-L2 ↓`：相同有效预算下 sparse output 与 dense output 的全局相对L2；主指标。
- `global Spearman ↑`：预测 score 与 dense-PV teacher global rank 的排序相关性。
- `oracle IoU ↑`：预测 mask 与同预算 dense-PV oracle mask 的交并比。
- `retained mass ↑`：保留的 dense attention probability mass；只作辅助解释。

下表是 L12–L15 的 layer-macro average。`ΔL2` 相对111维 Full；正值表示删除后更差。

## 4. Block feature LOFO

| 删除项 | 在方法中的作用 | L2 ↓ | ΔL2 | Spearman ↑ | Oracle IoU ↑ | 结论 |
|---|---|---:|---:|---:|---:|---|
| none（Full） | 7 block + 11 context + 77 interaction + 16 head | **0.08564** | — | **0.8915** | **0.7744** | reference |
| `avg_row_rank` | 同一 query row 内的 Avg 相对重要性 | 0.08612 | +0.56% | 0.8911 | 0.7739 | 四层一致，保留 |
| `max_row_rank` | 同一 row 内的峰值显著性 | 0.08602 | +0.44% | 0.8909 | 0.7730 | 四层一致，保留 |
| `avg_head_ecdf` | 校准一个 head 内不同 rows 的 Avg 尺度 | 0.08593 | +0.34% | 0.8538 | 0.7397 | 排序作用强、layer-dependent，保留 |
| `max_head_ecdf` | 校准 Max 的跨-row尺度 | 0.08614 | +0.58% | 0.8855 | 0.7683 | 3/4层正向，暂保留 |
| `agreement` | `1-|r_avg-r_max|`，显式表示共识 | **0.08554** | **-0.12%** | 0.8912 | 0.7747 | 冗余，优先裁剪候选 |
| `rank_product` | Avg/Max 同时高时的软AND | 0.08675 | **+1.30%** | 0.8898 | 0.7736 | 明确有用，保留 |
| `valid_area` | 补偿ragged block真实面积不同 | 0.08624 | +0.70% | 0.8902 | 0.7728 | 四层一致，保留 |

两条分支的 group gate 更强：

| 模型 | L2 ↓ | ΔL2 | 结论 |
|---|---:|---:|---|
| Full Dual | **0.08564** | — | reference |
| Avg-only | 0.09562 | +11.65% | Max提供不可替代的局部峰值信息 |
| Max-only | 0.25815 | +201.43% | Avg是稳定主干，Max不能单独工作 |

`avg_head_ecdf` 的L2贡献集中在L14：删除后 L12/L13/L14/L15 的变化分别为
`-1.81%/-1.34%/+7.16%/+0.12%`。尽管 macro L2增幅不大，它的 Spearman 和 mask IoU
下降明显；这支持 head/row calibration 的必要性，也说明正式 feature set 可进一步做
per-layer裁剪，不能把四层强行解释为相同机制。

## 5. Context feature LOFO

| 删除项 | 理论作用 | L2 ↓ | ΔL2 | 判断 |
|---|---|---:|---:|---|
| `log_frames` | 序列长度条件 | 0.08549 | -0.18% | 当前总体略有害；短帧收益需独立确认 |
| `grid_height` | patch grid高度 | 0.08564 | +0.00% | 与aspect/fill共线，单项不可识别 |
| `grid_width` | patch grid宽度 | 0.08564 | -0.00% | validation恒为37，无法验证 |
| `log_aspect_ratio` | 横纵比/region几何 | 0.08564 | +0.00% | 与grid height共线，单项不可识别 |
| `query_fill` | Q region有效槽比例 | 0.08564 | +0.00% | 与key fill近重复，单项不可识别 |
| `key_fill` | K half-block有效槽比例 | 0.08564 | +0.00% | 与query fill近重复，单项不可识别 |
| `avg_entropy` | Avg DraftMap不确定性 | 0.08589 | +0.29% | 弱正向，layer-dependent |
| `max_entropy` | Max DraftMap不确定性 | 0.08562 | -0.03% | 单项近中性 |
| `rank_disagreement` | Avg/Max排序分歧 | 0.08616 | **+0.61%** | 四层一致，保留 |
| `avg_top10_mass` | Avg集中度 | 0.08558 | -0.07% | 单项近中性 |
| `max_top10_mass` | Max集中度 | 0.08568 | +0.04% | 单项近中性 |

单项很小不代表 dynamic context 整组无用：

| Group ablation | L2 ↓ | ΔL2 | Spearman ↑ | Oracle IoU ↑ |
|---|---:|---:|---:|---:|
| Full | **0.08564** | — | **0.8915** | **0.7744** |
| No dynamic context | 0.08894 | **+3.86%** | 0.8690 | 0.7522 |
| No dynamic interactions | 0.08631 | +0.78% | 0.8780 | 0.7646 |
| No context | 0.08904 | +3.97% | 0.8689 | 0.7519 |
| No head identity | 0.09203 | **+7.46%** | 0.8787 | 0.7609 |
| No interactions | 0.08641 | +0.90% | 0.8780 | 0.7642 |

因此正式叙述应是：distribution context 作为联合条件信号改善预测，尤其
`rank_disagreement` 有最稳定的单项证据；不能从高度共线的 LOFO 中声称每个 entropy/
top-mass 都分别必要。

## 6. Static interaction 是否值得采用

`no_static_interactions` 保留11维 context 的线性项、保留5个 dynamic interactions，只移除
新增的6×7=42个 static interactions，因而是旧69维设计的严格对照。

| Design | 有效拟合列数 | L2 ↓ | 相对 Full | Spearman ↑ | Oracle IoU ↑ |
|---|---:|---:|---:|---:|---:|
| All-context interactions（Full） | 111 | **0.085642** | — | **0.89147** | **0.77438** |
| Dynamic-only interactions（legacy） | 69 | 0.085715 | +0.085% | 0.89059 | 0.77336 |
| No static context | 63 | 0.085830 | +0.22% | 0.89037 | 0.77316 |
| No geometry context | — | 0.085606 | -0.04% | 0.89142 | 0.77420 |
| No fill context | — | 0.085638 | -0.00% | 0.89147 | 0.77438 |

为便于所有variant共用同一prediction实现，JSON中的消融模型仍以111维权重容器导出，
被删除列的权重为0；表中的69/63是 ridge 求解时真正保留的design columns，不代表当前
诊断导出器已经减少了inference FLOPs。

逐帧数对比揭示了总体均值掩盖的分布差异：

| Validation frames | Full L2 ↓ | Legacy L2 ↓ | Legacy相对Full |
|---:|---:|---:|---:|
| F4 | **0.10841** | 0.11019 | +1.65% |
| F8 | **0.08950** | 0.08982 | +0.35% |
| F10 | 0.08161 | **0.08143** | -0.22% |
| F16 | 0.07916 | **0.07862** | -0.68% |

逐grid也呈相同趋势：

| Patch grid | Full L2 ↓ | Legacy L2 ↓ | Legacy相对Full |
|---|---:|---:|---:|
| 21×37 | **0.08851** | 0.08948 | +1.09% |
| 37×37 | 0.08484 | **0.08465** | -0.22% |

这说明 static interaction 的合理作用不是“统一提高所有输入”，而可能是对短序列和
non-square layout 做条件修正。但当前 validation 只有两个grid，且 frame count 与同一
sequence重复采样，不足以冻结一个可靠的 routing policy。总体0.085%的收益也不足以抵消
模型维度从69增至111及额外过拟合风险。

## 7. 对正式方法的建议

### 证据充分，继续保留

- Avg + Max dual pooling；
- all-head shared selection 中的 head identity/calibration；
- `avg_row_rank`、`max_row_rank`、`rank_product`、`valid_area`；
- dynamic context 作为一组，尤其 `rank_disagreement`；
- head ECDF，但允许后续按 layer 裁剪。

### 优先裁剪候选

- 显式 `agreement`：由两条 rank 决定，删除后 proxy 不降；
- 单项 entropy/top-mass 不能直接裁剪，应先做预先注册的 group gate；
- 不再沿用旧报告中“删除 max_head_ecdf / 删除全部 interactions”的建议：clean split
  rerun 中二者分别使 L2 增加 `0.58%/0.90%`。

### 暂不进入正式 profile

- all-static interactions：总体收益太小且跨 frame/grid 反向；
- `grid_width` 的效用主张：当前 held-out 数据没有 width variation；
- 分别保留 `query_fill` 和 `key_fill` 的主张：当前布局中两者高度共线。

下一轮若要继续验证 static conditioning，应先扩充**不与正式test重叠**的 portrait、20×37、
37×20及更多aspect/grid数据，并在 meta split 上预先确定是否采用 static interaction。
feature/profile冻结后再在 CO3D/Re10K 正式 test 各跑一次 task evaluation，避免用 test AUC
反向选择 feature。

## 8. 产物、复现和回归

完整原始结果（每个JSON含31个summary、逐frame、逐grid、40个sample及全部模型参数）：

- [L12 JSON](clean_all_interactions/l12.json) / [log](clean_all_interactions/logs/l12.log) / [exit](clean_all_interactions/logs/l12.exit)
- [L13 JSON](clean_all_interactions/l13.json) / [log](clean_all_interactions/logs/l13.log) / [exit](clean_all_interactions/logs/l13.exit)
- [L14 JSON](clean_all_interactions/l14.json) / [log](clean_all_interactions/logs/l14.log) / [exit](clean_all_interactions/logs/l14.exit)
- [L15 JSON](clean_all_interactions/l15.json) / [log](clean_all_interactions/logs/l15.log) / [exit](clean_all_interactions/logs/l15.exit)
- [四GPU复现脚本](run_clean_all_interactions.sh)

远端 fit cache 保留在：

```text
/home/pzz/sparsevggt/results/dual_calibrator_feature_ablation/
  clean_all_interactions/fit_cache/l12..l15
```

回归结果：

- 本地完整 unittest：`Ran 196 tests ... OK (skipped=18)`；
- 远端定向测试：10项全部通过；
- 远端四个 CUDA experiment shard：exit均为0；
- 本机当前 NVIDIA driver/NVML 不可用，因此 GPU 实验在远端 RTX4090 完成。

本轮只增加 opt-in calibrator 表达能力和 offline analyzer；旧 profile、production默认路径、
attention backend及kernel保持不变，可无差异回退到已有69维 profile。
