# DualCalib-2D：论文实验优先级、进度与结果台账

> 更新：2026-09-09  
> 主方法：DualCalib-2D + Anemoi INT8-QK/FP8-PV  
> 原则：先冻结协议和 VGGT 主结果，再扩展 75% 与其他 backbone；smoke、proxy、partial output 不进入论文主表。

## 0. 当前状态

论文主方法已经确定：

```text
Sensitivity-driven layer budget
  -> Dual Avg/Max DraftMap
  -> L12-L15 Conditional-Dual calibrator + ragged-2D layout
  -> all_heads_global_safe exact budget
  -> Anemoi Q128/K64 INT8-QK + E4M3 FP8-PV sparse attention
```

当前最重要的正式结果：CO3Dv2 seen 41 类、2080 序列、10 帧、seed 0、无 BA，AUC@3/5/15/30 为 **46.57/60.83/81.40/88.66**；`skipped={}`、0 invalid。完整结果和实现边界见 [DualCalib-2D INT8/FP8 报告](dualcalib2d_int8_fp8/REPORT.md)。

状态标记：

- ✅ 正式完成：协议、规模、配对、有效输出和原始 JSON 均通过；
- 🟡 部分完成：只有 smoke、proxy、部分 scene 或历史非严格配对结果；
- ⏳ 运行中：存在可核验进程/日志，尚未通过完成门；
- ❌ 未开始或被前置条件阻塞；
- N/A：该 baseline 没有原生实现，且论文决定不做算法移植。

## 1. 执行优先级

### P0：冻结论文协议和配置

在继续批量运行前完成；否则后面的 GPU 时间可能无法用于论文。

| 项目 | 完成门 | 状态 |
|---|---|---:|
| DualCalib-2D 50% 配置 | schedule、calibrator、layout、precision、commit 全部写入冻结 config | 🟡 方法已确定；待生成单一 frozen config |
| Calibration/test 隔离 | sensitivity 和 calibrator 使用 category/scene-disjoint calibration split | ❌ 当前 CO3D calibrator 与 seen 类别未完全隔离 |
| 50%/75%预算定义 | 同时冻结 nominal、physical-block、effective token-pair sparsity | 🟡 50% physical mean 为51.08%；effective口径待固化 |
| 数据 manifest | 每个数据集生成唯一有序输入清单和 SHA256 | 🟡 CO3D配对已验证；其他数据集待统一 |
| 指标定义 | Camera、depth、point、N.C.、alignment 全部冻结 | 🟡 CO3D完成；重建协议已审计但ETH3D待最终确认 |
| 性能协议 | 固定GPU/toolchain、动态selector、ABBA、warm-up/repeat和timing boundary | 🟡 主平台冻结为RTX4090/SM89；CUDA12.8正式ABBA待跑 |

P0 是唯一应阻塞正式主表的阶段。calibration split 不隔离时，可以继续做工程调试，但不能把结果称为最终论文数字。

### P1：VGGT、50% 主表闭环

最高优先级。它直接验证论文核心方法，不等待 Pi3/DA3。

1. Camera：CO3Dv2 → Re10K；
2. Reconstruction：7Scenes → NRGBD → DTU → ETH3D；
3. 每个数据集按 Dense → Ours → SparseVGGT → FastVGGT 顺序完成；已有完整且输入逐项配对的结果直接复用，不重复烧卡；
4. depth 与 point-map/reconstruction 复用同一次 model forward，不拆成重复推理 job。

### P2：VGGT、75% 主表闭环

不能直接把 50% schedule/calibrator 平移到 75%。

1. 在 calibration split 重新测 sensitivity；
2. 将逐层 ratio 投影到平均 75%，第一版限制在 `[0.65, 0.85]`；
3. 重新拟合 75% calibrator；
4. 先跑 CO3D 41类×每类1序列 gate；只有 AUC@30 接近或超过 uniform-75% baseline 才跑2080序列；
5. CO3D通过后按 P1 数据集顺序扩展。

历史 `[0.55,0.95]` schedule 因个别层达到95%而失败，不能复用。边界见 [75% ratio报告](best_config_ratio_sweep/REPORT.md)。

### P3：必要消融

消融只在 **VGGT + CO3Dv2 + 50%** 上正式运行，不对所有数据集和backbone重复。这样可以回答方法贡献，同时避免无意义地乘大实验量。

| ID | 配置变化 | 回答的问题 | 状态/证据 |
|---|---|---|---:|
| A0 | Dense FP16 | 精度上界 | ✅ AUC@30 90.03 |
| A1 | Uniform ratio + Avg + per-head + FP16 | 基础稀疏损失 | ✅ AUC@30 86.12 |
| A2 | A1 + sensitivity allocation | 非均匀逐层预算是否有效 | ✅ AUC@30 88.11 |
| A3 | Avg → Dual Avg/Max | 双路局部/整体证据是否互补 | ✅ [Dual报告](dual_pooling_stage1/REPORT.md) |
| A4 | per-head → all-head shared safe | 跨head共享预算是否有效 | ✅ AUC@30 87.85→88.26，[报告](head_budget_ablation/REPORT.md) |
| A5 | + L12-L15 calibrator | 条件校准是否缩小teacher gap | ✅ AUC@30 88.44，[报告](dynamic_dual_selector_p0/REPORT.md) |
| A6 | 1D → calibrated ragged-2D | 匹配空间layout是否进一步恢复精度 | ✅ AUC@30 88.62 |
| A7 | FP16 → INT8-QK/FP8-PV | mixed precision 是否掉点 | ✅ AUC@30 88.66，[报告](dualcalib2d_int8_fp8/REPORT.md) |

这些结果来自不同阶段，不能全部解释成严格逐项累加；论文最终消融表应使用同一 frozen code/config 和相同 frame manifest 做一次 fresh rerun。

### P4：正式性能实验

在 P0 配置冻结后执行。帧数优先使用 `4/8/16/32/64/128`，再在目标GPU上增加最大可运行点。

| 维度 | 必须报告 |
|---|---|
| E2E | mean、median、p95；同步 model forward，不含I/O/预处理/指标 |
| Global attention | 24层累计及E2E占比 |
| Selector | pooling、DraftMap、calibrator累计 |
| Mask | all-head ranking、budget、route construction累计 |
| Backend | quantization、routing/padding、native kernel、backend total |
| Memory | peak allocated与最大可运行帧数 |

正式比较使用 Dense、Ours-50、Ours-75、SparseVGGT-50/75、FastVGGT-50/75。执行规则：独占同型号GPU、相同输入tensor/hash、2次warm-up、至少10次measured、ABBA顺序。mask replay只进入kernel附表，主表必须包含真实动态selector。

当前 Anemoi Q128/K64 D64 kernel 是 SM89 实现，因此第一版正式性能平台固定为 RTX 4090 + CUDA 12.8。RTX 5090 是 SM120，必须先完成独立 kernel port 和100% mask数值门，再作为第二硬件平台报告，不能直接拿SM89结果代替。

当前性能证据：

- DualCalib-2D INT8/FP8 的5-sequence配对smoke：native kernel `2.604x`、backend `1.505x`、E2E `1.024x`；
- 完整CO3D记录的median E2E为515.04 ms，历史FP16为579.88 ms，但不是同进程ABBA；
- 当前最大sparse-side单项为mask construction，24层median 44.18 ms。

因此 P4 首先补 DualCalib-2D 的正式 ABBA sweep，而不是继续写更大的融合kernel。

### P5：跨 backbone 扩展

顺序：`Pi3 → DA3`。每个backbone先完成一个最小闸门：

```text
Dense forward/task metric
-> 100% sparse mask 数值测试
-> CO3D 50% one-sequence-per-category
-> 一个 reconstruction dataset smoke
-> 独立 sensitivity/calibrator
-> 正式主表
```

VGGT 的 schedule 和 calibrator 不可直接用于其他backbone。SparseVGGT/FastVGGT若需要移植，表中必须标成 `ported SparseVGGT/FastVGGT`；如果无法保持原算法定义，则填 N/A 并解释，不能冒充官方原生支持。

VGGT-Ω 暂不进入 camera 与 reconstruction 两张主表，也不占用本轮实验预算；已有 Ω 代码和探索结果保留，后续只作为补充实验候选。

#### P5-B：Pi3 / DA3 external-baseline 公平对比（2026-09-10，进行中）

本轮把 external baseline 分成两种证据，避免把算法差异、precision 和实现成熟度混为一谈：

| Backbone | SparseVGGT | FastVGGT | 当前状态 |
|---|---|---|---|
| Pi3 | 上游原生支持；另提供同一FP16 executor的 controlled selector baseline | 无上游Pi3实现，使用 `ported FastVGGT-style` | Fast port CPU gate ✅；GPU/task gate 待跑 |
| DA3 | 无上游实现，使用 `ported SparseVGGT-style` | 无上游DA3实现，使用 `ported FastVGGT-style` | Fast port CPU gate ✅；GPU/task gate 待跑 |

- **SparseVGGT-style controlled baseline**：复用既有 `--attention sparse --pool-mode avg --selection-scope row --token-layout frame_major_1d --sparse-backend fp16_sparse`；Q128/K64、per-head/per-row top-k、uniform layer ratio。不触及 Ours 的 Dual/sensitivity/calibrator/ragged-2D 路径。
- **ported FastVGGT-style**：新增显式启动器 `evaluation.run_ported_baseline` 和独立 hook `sparse_vggt.integration.fast_vggt`。保留 FastVGGT 的2x2 bipartite destination、首帧保留、10% protection、seed=33、mean Q/K/V merge、dense SDPA 与 unmerge；仅将 special-token 数参数化为 Pi3=5、DA3=1，并只替换各自18/8个 global layers。
- **统一预算**：比较使用 `S_eff = 1 - sum(K_executed)/sum(N_dense^2)`。Fast 路径用实际 `N -> N_m` 记录；Sparse 路径新增 valid token-pair metadata，含 dense special-query rows。仍同时保留 physical-block sparsity，ragged Ours 的 reference/physical 口径不改。
- **已通过最小回归**：Fast merge=0 的 attention 输出与 dense bitwise一致；token merge随 ratio 单调缩短；effective-budget 单元测试通过。尚未取得 GPU numerical/task 结果，不能将该项标成已完成。
- **GPU preflight（2026-09-10）**：本机 `nvidia-smi` 无法与driver通信，PyTorch `cuda.is_available()=False`；历史219主机的SSH 22端口当前拒绝连接。备用243主机GPU1有约20GiB空闲、CO3D annotation完整（41类），但未找到Pi3/DA3 checkpoint；为避免向不完整环境同步/启动无效任务，尚未启动任何CO3D job，也没有把连接、driver或checkpoint缺失写成OOM或实验失败。

执行顺序：Pi3 merge=0 / Sparse 0% -> DA3 merge=0 / Sparse 0% -> 每个 backbone 的 CO3D 单序列 50/75% budget smoke -> CO3D 41/2080 -> Re10K matched manifest -> 独占GPU ABBA latency。重建任务必须先拟合 task-specific Ours schedule/calibrator，再扩展7Scenes/NRGBD/ETH3D。

## 2. 主结果矩阵

### 2.1 Camera pose

- Backbone：VGGT、Pi3、DA3；
- Dataset：CO3Dv2、Re10K；
- Sparsity：50%、75%；
- Sparse method：Ours、SparseVGGT、FastVGGT；
- Dense anchor：每个 `(backbone,dataset)` 只跑一次；
- 指标：AUC@3/5/15/30、rotation/translation error、invalid、latency、peak memory、actual budget。

总量上限：`3 × 2 × 2 × 3 = 36` 个 sparse dataset-level job，加6个Dense anchor，共 **42** 个。实际数量以 baseline 是否可移植为准。

### 2.2 Depth + point-map/reconstruction

- Backbone：VGGT、Pi3、DA3；
- Dataset：7Scenes、NRGBD、ETH3D、DTU；
- Sparsity/方法同camera；
- 一次forward同时导出depth和point map；
- Depth：AbsRel、δ1、RMSE及有效像素数；
- Reconstruction：Accuracy、Completeness、Chamfer、Normal Consistency、precision/recall/F1及alignment参数。

若四个数据集全部进入主表：`3 × 2 × 3 × 4 = 72` 个 sparse job，加12个Dense anchor，共 **84** 个。若论文主表按截图只保留7Scenes/NRGBD/ETH3D，则为54+9=63个。

## 3. 数据与协议进度

| 数据集 | 任务 | 数据状态 | Eval状态 | 下一步 |
|---|---|---:|---:|---|
| CO3Dv2 | camera | ✅ 41类/2080序列 | ✅ Dense、SparseVGGT-50/75、Ours-50、FastVGGT-50/75；Fast新旧结果2080组frame逐项一致 | P0隔离标定后重跑Ours；补Ours-75正式配置 |
| Re10K | camera | 🟡 split 1832，219仅1074场景具备10帧 | 🟡 FastVGGT-50/75、Pi3 Dense/Ours-50完成available-1074 | 补齐758个缺失项；补Pi3-75和DA3三组 |
| 7Scenes | depth/reconstruction | ✅ 数据存在 | 🟡 FastVGGT-50/75完成当前5个可用scene；0 failure，仍未满足计划中的完整序列口径 | 统一scene/sequence manifest后闭环四方法 |
| NRGBD | depth/reconstruction | ✅ 9 scenes | 🟡 FastVGGT-50/75、Pi3 Dense/Ours-50/Ours-75均9/9、0 failure | 补VGGT/SparseVGGT配对表和DA3三组 |
| DTU | depth/reconstruction | 🟡 其他环境曾有预处理包；219配置目标缺失 | ❌ FastVGGT启动前失败：`/home/pzz/data/dtu_test/dtu_test_mvsnet_release`不存在 | 修复数据根目录后重跑 |
| ETH3D | depth/reconstruction | ✅ 归档15 GiB，解压46 GiB，11目录 | 🟡 loader与阈值待最终门禁 | 参考LingBot跑1-scene loader/eval smoke |

重建任务默认使用全点指标，并将KD-tree worker固定为1，避免此前`workers=-1`触发主机`systemd-oomd`；这只改变并行度，不改变指标公式。

## 4. 正式结果台账

### 4.1 已完成的主方法结果

| Backbone | Dataset | Task | Sparsity | Method | AUC@3/5/15/30 | Median E2E | 完整性 | Artifact |
|---|---|---|---:|---|---|---:|---|---|
| VGGT | CO3Dv2 | camera | Dense | FP16 | 56.81/67.74/84.04/90.03 | 528.56 ms | 41/2080，0 invalid | [JSON](paper_main_tables/raw/vggt/co3d/co3d41x2080_dense_fp16.json) |
| VGGT | CO3Dv2 | camera | 50% | SparseVGGT | 29.35/47.87/76.56/86.12 | 468.43 ms | 41/2080，actual 49.36% | [JSON](paper_main_tables/raw/vggt/co3d/co3d41x2080_sparsevggt_s50.json) |
| VGGT | CO3Dv2 | camera | 75% | SparseVGGT | 17.93/35.83/70.50/82.50 | 446.33 ms | 41/2080，actual 74.39% | [JSON](paper_main_tables/raw/vggt/co3d/co3d41x2080_sparsevggt_s75.json) |
| VGGT | CO3Dv2 | camera | 50% | FastVGGT BF16 | 53.10/64.85/82.59/89.20 | 794.07 ms | 41/2080，0 invalid，actual 49.995% | [JSON](fastvggt_actual_budget/co3d/co3d41x2080_fastvggt_actual_s50.json) |
| VGGT | CO3Dv2 | camera | 75% | FastVGGT BF16 | 46.52/59.79/80.29/87.87 | 767.29 ms | 41/2080，0 invalid，actual 75.000% | [JSON](fastvggt_actual_budget/co3d/co3d41x2080_fastvggt_actual_s75.json) |
| VGGT | CO3Dv2 | camera | 50% | DualCalib-2D FP16 | 45.65/60.39/81.31/88.62 | 579.88 ms | 41/2080，0 invalid | [JSON](co3d_optimal_1d_vs_2d/co3d_seen_optimal_2d_calibrated_ragged2d.json) |
| VGGT | CO3Dv2 | camera | 50% | **DualCalib-2D INT8/FP8** | **46.57/60.83/81.40/88.66** | **515.04 ms** | 41/2080，0 invalid | [JSON](dualcalib2d_int8_fp8/full_co3d/co3d_seen_dualcalib2d_int8_fp8.json) |
| Pi3 | CO3Dv2 | camera | Dense | FP16 | 57.97/68.62/84.50/90.38 | 481.96 ms | 41/2080，0 invalid，0 skipped | [JSON](paper_main_tables/pi3/co3d/dense.json) |
| Pi3 | CO3Dv2 | camera | 50% | uniform Dual FP16 reference | 34.59/51.82/77.84/86.77 | 497.40 ms | 41/2080，actual 50.000% | [JSON](paper_main_tables/pi3/co3d/ours50_fp16.json) |
| Pi3 | CO3Dv2 | camera | 75% | uniform Dual FP16 reference | 12.97/27.18/64.17/78.78 | 461.82 ms | 41/2080，actual 74.986% | [JSON](paper_main_tables/pi3/co3d/ours75_fp16.json) |
| DA3 | CO3Dv2 | camera | Dense | FP16 | 49.32/61.68/80.47/87.57 | 373.74 ms | 41/2080，0 invalid，0 skipped | [JSON](paper_main_tables/da3/co3d/dense.json) |
| DA3 | CO3Dv2 | camera | 50% | uniform Dual FP16 reference | 44.19/57.48/78.16/86.01 | 377.24 ms | 41/2080，actual 50.000% | [JSON](paper_main_tables/da3/co3d/ours50_fp16.json) |
| DA3 | CO3Dv2 | camera | 75% | uniform Dual FP16 reference | 31.17/45.38/70.28/80.26 | 363.97 ms | 41/2080，actual 75.000% | [JSON](paper_main_tables/da3/co3d/ours75_fp16.json) |

FastVGGT 的两份新结果与旧FastVGGT结果逐项核对了全部2080个sequence及frame indices；CO3D其他方法此前已完成配对核验。它们不是同进程ABBA，因此E2E列只用于进度审计；最终性能主表仍等待P4。

### 4.2 FastVGGT 等有效预算补充结果

FastVGGT不能直接把`merge_ratio`当sparsity。本轮按24层global attention的实际token-pair预算 `1-sum(Nm^2)/sum(N^2)` 校准；完整协议、逐帧latency、原始JSON和结论见[专项报告](fastvggt_actual_budget/REPORT.md)。

| Dataset | Task | Budget | 关键指标 | Median E2E | 完整性 | Artifact |
|---|---|---:|---|---:|---|---|
| Re10K | camera | 50% | AUC@5/30 29.08/73.71 | 463.48 ms | available-1074，actual 49.992%，0 failure | [JSON](fastvggt_actual_budget/re10k/re10k_available_fastvggt_actual_s50.json) |
| Re10K | camera | 75% | AUC@5/30 27.36/72.21 | 470.01 ms | available-1074，actual 75.000%，0 failure | [JSON](fastvggt_actual_budget/re10k/re10k_available_fastvggt_actual_s75.json) |
| 7Scenes | depth/reconstruction | 50% | AbsRel 0.03719；Acc./Comp. 0.00914/0.01178 | 3701.27 ms | 当前5个scene，actual 50.000%，0 failure | [JSON](fastvggt_actual_budget/geometry/seven_scenes_fastvggt_actual_s50.json) |
| 7Scenes | depth/reconstruction | 75% | AbsRel 0.03737；Acc./Comp. 0.00921/0.01171 | 3247.19 ms | 当前5个scene，actual 75.000%，0 failure | [JSON](fastvggt_actual_budget/geometry/seven_scenes_fastvggt_actual_s75.json) |
| NRGBD | depth/reconstruction | 50% | AbsRel 0.01381；Acc./Comp. 0.01653/0.01473 | 2123.19 ms | 9/9，actual 50.000%，0 failure | [JSON](fastvggt_actual_budget/geometry/nrgbd_fastvggt_actual_s50.json) |
| NRGBD | depth/reconstruction | 75% | AbsRel 0.01550；Acc./Comp. 0.02086/0.01681 | 1962.74 ms | 9/9，actual 75.000%，0 failure | [JSON](fastvggt_actual_budget/geometry/nrgbd_fastvggt_actual_s75.json) |

FastVGGT正式latency sweep使用128张不同RGB帧、输入分辨率280x518/392x518/518x518、帧数4/8/16/32/64/128，每点2次warm-up+10次measured。128帧、518x518的median E2E为19.71 s（50%）和15.30 s（75%）。4帧受首帧保留和token protection约束，75%目标仅能达到约71.2%–72.0%；8帧起可命中75%。[曲线](fastvggt_actual_budget/latency_vs_frames.png)

### 4.3 Pi3 新完成的跨 backbone 结果（219）

| Dataset | 配置 | 关键精度 | Mean / Median / P95 E2E | Peak max | 完整性 / budget | Artifact |
|---|---|---|---:|---:|---|---|
| Re10K available-1074 | Dense FP16 | AUC@5/30 63.88/87.43 | 246.50 / 244.01 / 255.04 ms | 5.673 GiB | 1074/1832 requested；非 full split | [JSON](paper_main_tables/pi3/re10k_dense.json) |
| Re10K available-1074 | uniform Dual FP16 50% | AUC@5/30 55.28/83.92 | 282.17 / 278.79 / 296.25 ms | 5.667 GiB | 1074/1832；actual 50.000% | [JSON](paper_main_tables/pi3/re10k_ours50.json) |
| Re10K available-1074 | uniform Dual FP16 75% | AUC@5/30 38.53/75.12 | 257.21 / 254.31 / 265.80 ms | 5.666 GiB | 1074/1832；actual 74.978% | [JSON](paper_main_tables/pi3/re10k_ours75.json) |
| NRGBD | Dense FP16 | AbsRel 0.01311；Acc./Comp./Chamfer 0.01358/0.01049/0.01203 | 1612.16 / 1896.52 / 2286.13 ms | 7.117 GiB | 9/9，0 failure | [JSON](paper_main_tables/pi3/nrgbd_dense.json) |
| NRGBD | uniform Dual FP16 50% | AbsRel 0.01547；Acc./Comp./Chamfer 0.03874/0.01787/0.02830 | 1390.13 / 1518.88 / 2125.23 ms | 7.513 GiB | 9/9，actual 50.000% | [JSON](paper_main_tables/pi3/nrgbd_ours50.json) |
| NRGBD | uniform Dual FP16 75% | AbsRel 0.02158；Acc./Comp./Chamfer 0.06429/0.02482/0.04455 | 1285.18 / 1384.79 / 2010.80 ms | 7.515 GiB | 9/9，actual 74.997% | [JSON](paper_main_tables/pi3/nrgbd_ours75.json) |

**Observation：** Pi3在长序列NRGBD上50%/75% sparse相对dense的median E2E分别加速`1.25x/1.37x`，但reconstruction Accuracy明显恶化，且peak memory增加约0.40 GiB。Re10K 10帧下50%反而慢`14.3%`且AUC@30下降3.51个百分点。这些是uniform Dual FP16的跨backbone reference，证明适配可运行，也证明不能跳过backbone/task-specific sensitivity与calibration。

### 4.4 DA3 新完成的跨 backbone 结果（219）

| Dataset | 配置 | 关键精度 | Mean / Median / P95 E2E | Peak max | 完整性 / budget | Artifact |
|---|---|---|---:|---:|---|---|
| Re10K available-1074 | Dense FP16 | AUC@5/30 57.23/86.41 | 206.14 / 204.77 / 210.35 ms | 4.632 GiB | 1074/1832 requested；非 full split | [JSON](paper_main_tables/da3/re10k_dense.json) |
| Re10K available-1074 | uniform Dual FP16 50% | AUC@5/30 54.51/85.46 | 220.26 / 216.40 / 229.33 ms | 4.632 GiB | 1074/1832；actual 50.000% | [JSON](paper_main_tables/da3/re10k_ours50.json) |
| Re10K available-1074 | uniform Dual FP16 75% | AUC@5/30 47.01/82.33 | 225.51 / 222.75 / 232.05 ms | 4.632 GiB | 1074/1832；actual 75.000% | [JSON](paper_main_tables/da3/re10k_ours75.json) |
| 7Scenes current-5 | Dense FP16 | AbsRel 0.03383；Acc./Comp./Chamfer 0.01154/0.01014/0.01084 | 1937.49 / 1776.35 / 2421.31 ms | 8.457 GiB | 5×50帧，0 failure | [JSON](paper_main_tables/da3/seven_scenes_dense.json) |
| 7Scenes current-5 | uniform Dual FP16 50% | AbsRel 0.03429；Acc./Comp./Chamfer 0.01188/0.01027/0.01107 | 1823.97 / 1586.01 / 2499.76 ms | 8.459 GiB | 5×50帧，actual 50.000% | [JSON](paper_main_tables/da3/seven_scenes_ours50.json) |
| 7Scenes current-5 | uniform Dual FP16 75% | AbsRel 0.03531；Acc./Comp./Chamfer 0.01231/0.01028/0.01129 | 1658.82 / 1433.07 / 2339.83 ms | 8.459 GiB | 5×50帧，actual 75.000% | [JSON](paper_main_tables/da3/seven_scenes_ours75.json) |

**Observation：** DA3的uniform sparse在7Scenes 50帧上只有约`1.12x/1.24x` median加速（50%/75%），精度下降较Pi3温和；但Re10K 10帧上50%/75%均比dense慢。这再次说明加速来自长序列attention占比上升，而不是当前naive FP16 selector/kernel在短序列上有固定收益。

### 4.5 待完成主表计数

| 阶段 | 正式完成 | 目标 | 当前判断 |
|---|---:|---:|---|
| VGGT 50% camera | CO3D Dense/SparseVGGT/Ours/FastVGGT均完成 | Re10K补齐数据并闭环四方法 | **CO3D结果闭环；性能ABBA待补** |
| VGGT 50% reconstruction | FastVGGT已完成7Scenes当前5 scene与NRGBD 9/9 | 四方法配对；DTU/ETH3D | **最高优先级** |
| VGGT 75% | FastVGGT完成CO3D/Re10K available/7Scenes当前5 scene/NRGBD | Ours及SparseVGGT同协议结果 | 被Ours-75 calibration阻塞 |
| Pi3 | CO3D、7Scenes current-5、NRGBD三组完成；Re10K三组完成available-1074 | 50%/75%全表 | 数据补齐后重跑full Re10K；之后做Pi3独立sensitivity/calibrator |
| DA3 | CO3D、7Scenes current-5、Re10K available-1074三组完成；NRGBD运行中 | 50%/75%全表 | 补NRGBD；之后做DA3独立标定 |
| 正式frame sweep | FastVGGT 50/75完成3分辨率×6帧数 | Dense/Ours/SparseVGGT同输入ABBA | **FastVGGT单方法完成，主性能表未闭环** |

## 5. 每个实验必须记录什么

每个dataset-level job必须在JSON或同目录metadata中保存：

```text
identity:
  experiment_id, status, start/end time, exit_code
code:
  SparseVGGT git SHA + dirty diff hash
  Anemoi git SHA + extension SHA256
model:
  backbone, checkpoint path/hash, dtype
method:
  sparsity target/range, layer schedule
  pool/layout/calibrator profile and calibrated layers
  selection scope, block size, backend, QK/PV precision
data:
  dataset/split, manifest path/hash, sequence/scene/frame counts
  ordered frame indices or input tensor hash
metrics:
  task metrics, invalid/failures/skipped
efficiency:
  E2E/global/selector/mask/quant/route/kernel/backend latency
  peak memory, actual physical/effective sparsity
artifacts:
  command, config, log, raw JSON, summary CSV/report
```

正式完成门：数量正确、`exit_code=0`、无未知failure/invalid、输入hash配对、actual budget达标、所有数值finite。只存在PID、日志或输出文件不等于完成。

## 6. 目录与更新规则

统一使用：

```text
results/paper_main_tables/
  protocol.json
  manifests/{dataset}.json
  configs/{backbone}/{task}_{sparsity}.json
  raw/{backbone}/{dataset}/{method}_{sparsity}.json
  logs/{backbone}/{dataset}/{method}_{sparsity}.log
  TABLE_CAMERA.csv
  TABLE_RECONSTRUCTION.csv
  COMPLETION.json
  REPORT.md
```

更新规则：

1. 启动时登记为`running`并保存完整命令、GPU和日志路径；
2. category/scene结束时原子写盘，允许resume；
3. 结束后先跑完整性脚本，再把状态改为`complete`；
4. `PAPER_PROGRESS_REPORT.md`只同步已完成结论，本文件保留排队和失败状态；
5. 失败任务记录退出码、最后日志和归因，不能静默覆盖旧JSON。
6. 此后任何论文表格需要的实验，在通过完整性门后立即同步到本文件；partial/failed也要更新状态和原因，但不能填入正式结果行。

## 7. 下一批建议队列

```text
P0-A  生成并冻结 dataset manifests + metric protocol
P0-B  用隔离 calibration split 重拟合 VGGT-50 sensitivity/calibrator
P1-A  CO3D: 方法精度结果已闭环；隔离标定后重跑Ours，并补同进程ABBA性能
P1-B  7Scenes + NRGBD: 复用FastVGGT结果，补Dense/Ours/SparseVGGT严格配对
P1-C  DTU + ETH3D: loader smoke通过后VGGT-50四方法
P1-D  Re10K补齐758个缺失项；复用FastVGGT available-1074结果做开发对照
P2-A  标定VGGT-75并跑CO3D gate/full
P3    用冻结manifest重跑A0-A7消融
P4    CUDA12.8独占GPU完成4/8/16/32/64/128帧ABBA
P5    Pi3 -> DA3逐个过适配门后扩展主表
```

不要一次性提交全部126个潜在dataset-level job。每个优先级只有在前一阶段的协议和精度门通过后才展开，避免在错误schedule、错误baseline适配或不完整数据上浪费GPU。

## 8. Pi3/DA3 远端执行状态（219，更新至2026-09-10）

详细配置、gate结果、运行路径与已知限制见[跨backbone执行报告](paper_main_tables/cross_backbone_219/REPORT.md)。当前正式运行均使用CO3Dv2 seen、41类、2080序列、10帧、seed 0、无BA；Pi3和DA3分别使用18层与8层的独立exact uniform budget，没有错误复用VGGT的24层sensitivity schedule/calibrator。

| Backbone | Job | Backend | 状态 | 远端artifact |
|---|---|---|---:|---|
| Pi3 | CO3D Dense | FP16 | ✅ 41/2080，0 invalid | [JSON](paper_main_tables/pi3/co3d/dense.json) |
| Pi3 | CO3D uniform-reference-50 | Dual/all-head-safe，1D，FP16 sparse | ✅ 41/2080，actual 50.000% | [JSON](paper_main_tables/pi3/co3d/ours50_fp16.json) |
| Pi3 | CO3D uniform-reference-75 | Dual/all-head-safe，1D，FP16 sparse | ✅ 41/2080，actual 74.986% | [JSON](paper_main_tables/pi3/co3d/ours75_fp16.json) |
| Pi3 | 7Scenes current-5×50 frames | Dense/uniform-reference-50/75 | ✅ 三组5/5、0 failure | [Dense](paper_main_tables/pi3/seven_scenes_dense.json)、[50%](paper_main_tables/pi3/seven_scenes_ours50.json)、[75%](paper_main_tables/pi3/seven_scenes_ours75.json) |
| Pi3 | CO3D 41×2080 | uniform-reference-75 | ✅ AUC@30 78.78，actual 74.986%，0 invalid | [JSON](paper_main_tables/pi3/co3d/ours75_fp16.json) |
| Pi3 | CO3D 41×2080 | Dense FP16 | ✅ AUC@30 90.38，0 invalid | [JSON](paper_main_tables/pi3/co3d/dense.json) |
| Pi3 | CO3D 41×2080 | uniform-reference-50 | ✅ AUC@30 86.77，actual 50.000%，0 invalid | [JSON](paper_main_tables/pi3/co3d/ours50_fp16.json) |
| Pi3 | Re10K available-1074 | Dense/uniform-reference-50/75 | ✅ 三组1074 scenes；actual 50.000%/74.978% | [Dense](paper_main_tables/pi3/re10k_dense.json)、[50%](paper_main_tables/pi3/re10k_ours50.json)、[75%](paper_main_tables/pi3/re10k_ours75.json) |
| Pi3 | NRGBD 9 scenes | Dense/uniform-reference-50/75 | ✅ 三组9/9、0 failure | [Dense](paper_main_tables/pi3/nrgbd_dense.json)、[50%](paper_main_tables/pi3/nrgbd_ours50.json)、[75%](paper_main_tables/pi3/nrgbd_ours75.json) |
| DA3 | CO3D Dense | FP16 | ✅ 41/2080，0 invalid | [JSON](paper_main_tables/da3/co3d/dense.json) |
| DA3 | CO3D uniform-reference-50 | Dual/all-head-safe，1D，FP16 sparse | ✅ 41/2080，actual 50.000% | [JSON](paper_main_tables/da3/co3d/ours50_fp16.json) |
| DA3 | CO3D uniform-reference-75 | Dual/all-head-safe，1D，FP16 sparse | ✅ 41/2080，actual 75.000% | [JSON](paper_main_tables/da3/co3d/ours75_fp16.json) |
| DA3 | 0% sparse gate | FP16 sparse | ✅ 与dense逐项一致，0 invalid | `results/paper_main_tables/da3/smoke/co3d_zero_fp16.json` |
| DA3 | Re10K available-1074 | Dense/uniform-reference-50/75 | ✅ 三组1074 scenes；actual 50.000%/75.000% | [Dense](paper_main_tables/da3/re10k_dense.json)、[50%](paper_main_tables/da3/re10k_ours50.json)、[75%](paper_main_tables/da3/re10k_ours75.json) |
| DA3 | 7Scenes current-5×50 frames | Dense/uniform-reference-50/75 | ✅ 三组5/5、0 failure | [Dense](paper_main_tables/da3/seven_scenes_dense.json)、[50%](paper_main_tables/da3/seven_scenes_ours50.json)、[75%](paper_main_tables/da3/seven_scenes_ours75.json) |
| DA3 | NRGBD 9 scenes | Dense/uniform-reference-50/75 | 旧任务已停止；未形成完成结果 | `results/paper_main_tables/da3/nrgbd_*.json` |

上述文件名中的`ours`是历史命名，表格语义已统一纠正为 **uniform Dual FP16 reference**。论文主方法正在按 backbone-specific sensitivity + selective calibrator + ragged-2D 重跑；详细状态见[跨backbone执行报告](paper_main_tables/cross_backbone_219/REPORT.md)。Pi3/DA3 的 Anemoi D64 mixed-precision kernel 未通过数值门前，不填最终效率数字。

### 8.1 论文主selector的50% CO3D结果（2026-09-10）

新配置均为backbone-specific sensitivity schedule、Dual Avg/Max、`all_heads_global_safe`、selective Conditional-Dual calibrator及校准层ragged-2D；当前后端为`fp16_sparse`精度reference，不是最终mixed-precision效率结果。

| Backbone | 完整性 | AUC@3/5/15/30 | mean/median/p95 E2E | Peak mean/max | Reference / physical sparsity | Artifact |
|---|---|---|---:|---:|---:|---|
| Pi3 main-50 | 41类/2080序列/10帧；0 invalid/skipped | `28.97/46.97/76.05/85.87` | `417.68/494.09/496.38 ms` | `5.797/5.882 GiB` | `50.000/51.084%` | [JSON](paper_main_tables/main_method/pi3/co3d_main_s50_fp16.json) |
| DA3 main-50 | 41类/2080序列/10帧；0 invalid/skipped | `47.30/59.89/79.37/86.76` | `325.57/379.75/381.96 ms` | `5.834/6.532 GiB` | `50.000/51.636%` | [JSON](paper_main_tables/main_method/da3/co3d_main_s50_fp16.json) |

DA3相对uniform-reference-50在AUC@30提升`+0.75 pp`，Pi3下降`-0.90 pp`。因此DA3通过camera精度门，Pi3需要先定位calibrated layer window与task mismatch；不得把两者概括为统一正收益。详细calibration proxy与限制见[跨backbone报告](paper_main_tables/cross_backbone_219/REPORT.md)。

### 8.2 75% CO3D与50%/75% Re10K主selector结果

75%采用独立safe sensitivity schedule（layer range 65–85%）及独立75% meta policy。所有CO3D结果为41类/2080序列/10帧、0 invalid/skipped；Re10K四组共享同一1074个可用scene key，758个数据缺失项，不是完整1832 split。

| Dataset | Backbone | Ratio | AUC@3/5/15/30 | mean/median/p95 E2E | Ref./physical sparsity | Artifact |
|---|---|---:|---|---:|---:|---|
| CO3D | Pi3 | 75% | `13.17/26.98/63.75/78.56` | `414.02/478.90/499.77 ms` | `74.984/75.526%` | [JSON](paper_main_tables/main_method/pi3/co3d_main_s75_fp16.json) |
| CO3D | DA3 | 75% | `38.64/52.26/74.72/83.46` | `309.60/354.43/374.74 ms` | `75.000/75.818%` | [JSON](paper_main_tables/main_method/da3/co3d_main_s75_fp16.json) |
| Re10K available-1074 | Pi3 | 50% | `42.00/52.99/73.76/82.85` | `314.61/309.92/338.01 ms` | `50.000/52.494%` | [JSON](paper_main_tables/main_method/pi3/re10k_main_s50_fp16.json) |
| Re10K available-1074 | Pi3 | 75% | `25.95/36.89/61.26/73.80` | `309.22/304.69/333.31 ms` | `74.977/76.226%` | [JSON](paper_main_tables/main_method/pi3/re10k_main_s75_fp16.json) |
| Re10K available-1074 | DA3 | 50% | `44.07/55.81/77.11/85.90` | `236.81/231.33/261.84 ms` | `50.000/53.765%` | [JSON](paper_main_tables/main_method/da3/re10k_main_s50_fp16.json) |
| Re10K available-1074 | DA3 | 75% | `37.45/49.50/73.18/83.32` | `235.34/230.13/256.36 ms` | `75.000/76.883%` | [JSON](paper_main_tables/main_method/da3/re10k_main_s75_fp16.json) |

DA3主selector相对uniform在CO3D 50/75与Re10K 50/75的AUC@30分别提升`+0.75/+3.20/+0.44/+0.99 pp`；Pi3分别下降`-0.90/-0.22/-1.08/-1.32 pp`。这是稳定的backbone差异，而非单数据集波动。所有新结果仍是D64 `fp16_sparse`精度reference；D64 mixed-precision数值门和独占GPU ABBA未完成，因此表中latency不作为最终加速结论。
