# Pi3 / DA3 跨 backbone 执行报告（219）

> 日期：2026-09-10  
> 主机：`219.147.100.43`，8×RTX 4090  
> 状态：Pi3/DA3论文主selector的CO3Dv2 50%/75%与Re10K available-1074 50%/75%均已通过完成门；重建任务尚未做task-specific标定。

## 方法边界

- Pi3：36个decoder block中奇数block为18个global attention；5 special tokens/frame；head dim 64。
- DA3-Large：DINOv2-L backbone从L8开始交替local/global，实际8个global attention；1 special token/frame；head dim 64。
- 两者复用现有Q128/K64 Dual Avg/Max、`all_heads_global_safe`和exact integer budget，默认行为不变，适配路径仅在显式`--model-family pi3|da3`时启用。
- 当前跨backbone sparse backend为`fp16_sparse`。VGGT的24层sensitivity schedule、L12-L15 calibrator及Anemoi INT8/FP8结果不能直接迁移。

## 已通过 gate

| Backbone | Gate | 结果 |
|---|---|---|
| Pi3 | 原生dense forward | 2×224输入finite；checkpoint strict load；peak 5.38 GiB |
| Pi3 | CO3D apple单序列，10帧 | Dense AUC@30 94.44；exact-50 FP16 sparse AUC@30 94.07；实际sparsity 50.00% |
| Pi3 | 7Scenes chess/seq-03，10帧 | 三组均0 failure；见下表 |
| DA3 | 官方源码/权重 | 源码commit `3d835ec1a5802d64a8b8b15f817a1ab54809bfe4`；底层DA3-Large成功构造 |
| DA3 | CO3D apple单序列，10帧 | Dense AUC@30 93.70；FP16 sparse-50 AUC@30 92.22；均0 invalid |
| DA3 | CO3D 0% sparse gate | AUC@3/5/15/30与dense逐项一致；actual sparsity 0.0000；0 invalid |

Pi3 7Scenes单scene gate（只用于验证接口和趋势，不进入正式主表）：

| 配置 | AbsRel↓ | Accuracy↓ | Completion↓ | E2E | Peak | Actual sparsity |
|---|---:|---:|---:|---:|---:|---:|
| Dense FP16 | 0.02666 | 0.01180 | 0.01341 | 1085.72 ms | 5.769 GiB | 0 |
| Dual FP16 exact-50 | 0.02848 | 0.02073 | 0.01920 | 1744.41 ms | 5.764 GiB | 0.5000 |
| Dual FP16 exact-75 | 0.02932 | 0.03260 | 0.02526 | 1500.60 ms | 5.764 GiB | 0.74983 |

该gate显示未标定uniform Dual在Pi3重建任务上明显掉点，而且naive FP16 sparse E2E慢于dense；它证明的是adapter可运行，不证明当前移植方法有效。后续必须先做Pi3专属task sensitivity/calibrator，再决定是否投入全量重建。

DA3 checkpoint与当前官方源码只在3个unused auxiliary LayerNorm上缺6个参数。loader只放行这6个精确key，任何其他missing/unexpected key均失败；默认camera/depth分支不消费该auxiliary ray输出。

## Mixed-precision gate

- 当前219评测venv未安装SpargeAttn，`int8_fp16_sparse`明确失败为`ModuleNotFoundError: spas_sage_attn`。
- 最新Anemoi SM89扩展的attention入口只接受D128，不能用于Pi3/DA3的D64。
- 隔离旧D64扩展在Pi3真实shape上触发`CUDA error: unspecified launch failure`，关闭workspace/glue优化后仍复现。
- 因此全量任务使用FP16 reference kernel；不能把它们描述成最终mixed-precision结果。

## 论文主方法重跑（camera任务已完成）

历史全量 sparse 行只包含 uniform layer budget、1D frame-major Dual 和 FP16 sparse kernel，现统一降级标记为 **uniform Dual FP16 reference**，不得作为论文 `Ours`。

本轮主方法固定为：backbone-specific sensitivity schedule + Dual Avg/Max + `all_heads_global_safe` + selective Conditional-Dual calibrator + calibrated layer 上的 ragged-2D layout。由于 Pi3/DA3 的可用 global-attention head dim 均为 D64，而当前 Anemoi INT8-QK/FP8-PV D64 kernel 未通过数值门，本轮先以相同 selector/mask 的 `fp16_sparse` 跑精度 reference；mixed-precision 效率数字单独留空，不用 FP16 数字冒充。

| Backbone | 阶段 | 配置/覆盖 | 状态 | Artifact |
|---|---|---|---|---|
| Pi3 | Sensitivity | 18/18 global layers；F10；10 calibration categories | ✅ exit=0；mean sparsity=50%，range 30–70% | `../main_method_calibration/pi3/sensitivity_f10.json`、`schedule_s50.json` |
| DA3 | Sensitivity | 8/8 global layers；F10；10 calibration categories | ✅ exit=0；mean sparsity=50%，range 30–70% | `../main_method_calibration/da3/sensitivity_f10.json`、`schedule_s50.json` |
| Pi3 | Ragged-2D calibrator gate | L9–L11；1 fit/1 meta/1 held-out category | ✅ QKV/layout/profile/validation贯通 | `../main_method_calibration/pi3/calibrator_gate.json` |
| DA3 | Ragged-2D calibrator gate | L4–L5；1 fit/1 meta/1 held-out category | ✅ QKV/layout/profile/validation贯通 | `../main_method_calibration/da3/calibrator_gate.json` |
| Pi3 | 正式 calibrator | 17类fit F4/F8/F16；8类meta F4/F8/F16；23类held-out F10；L9–L11 | ✅ 51/24/23 samples；relative-L2 `0.20184→0.17236` | [JSON](../main_method_calibration/pi3/calibrator_f4_f8_f16_val_f10.json) |
| DA3 | 正式 calibrator | 同一隔离协议；L4–L5 | ✅ 51/24/23 samples；relative-L2 `0.08278→0.05552` | [JSON](../main_method_calibration/da3/calibrator_f4_f8_f16_val_f10.json) |
| Pi3 | CO3Dv2 main-50 FP16 reference | 41类/2080序列/10帧；sensitivity + calibrated L9–L11 ragged-2D | ✅ exit=0；0 invalid/skipped | [JSON](../main_method/pi3/co3d_main_s50_fp16.json) |
| DA3 | CO3Dv2 main-50 FP16 reference | 41类/2080序列/10帧；sensitivity + calibrated L4–L5 ragged-2D | ✅ exit=0；0 invalid/skipped | [JSON](../main_method/da3/co3d_main_s50_fp16.json) |
| Pi3 | 75% calibrator | 51/24/23；L9–L11；safe schedule 65–85% | ✅ relative-L2 `0.47454→0.35327` | [JSON](../main_method_calibration/pi3/calibrator_s75_f4_f8_f16_val_f10.json) |
| DA3 | 75% calibrator | 51/24/23；L4–L5；safe schedule 65–85% | ✅ relative-L2 `0.25268→0.19335` | [JSON](../main_method_calibration/da3/calibrator_s75_f4_f8_f16_val_f10.json) |
| Pi3 | CO3Dv2 main-75 FP16 reference | 41类/2080序列/10帧 | ✅ exit=0；0 invalid/skipped | [JSON](../main_method/pi3/co3d_main_s75_fp16.json) |
| DA3 | CO3Dv2 main-75 FP16 reference | 41类/2080序列/10帧 | ✅ exit=0；0 invalid/skipped | [JSON](../main_method/da3/co3d_main_s75_fp16.json) |

选择 Pi3 L9–L11、DA3 L4–L5 是把 VGGT L12–L15 的“中层选择性校准”按 normalized depth 预注册映射到不同深度 backbone；不是看 CO3D test AUC 后挑层。每个 backbone 的 sensitivity 和 calibrator 参数均重新拟合，没有复用 VGGT 的24层数值。

### 50% CO3Dv2正式结果

| Backbone / method | AUC@3 | AUC@5 | AUC@15 | AUC@30 | mean / median / p95 E2E | Peak mean / max | Budget |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pi3 Dense FP16 | 57.97 | 68.62 | 84.50 | 90.38 | — / 481.96 / — ms | — / 5.900 GiB | dense |
| Pi3 uniform Dual 1D FP16 reference | 34.59 | 51.82 | 77.84 | 86.77 | — / 497.40 / — ms | — / 5.898 GiB | 50.000% |
| **Pi3 main selector FP16 reference** | **28.97** | **46.97** | **76.05** | **85.87** | **417.68 / 494.09 / 496.38 ms** | **5.797 / 5.882 GiB** | reference 50.000%；physical 51.084% |
| DA3 Dense FP16 | 49.32 | 61.68 | 80.47 | 87.57 | — / 373.74 / — ms | — / 6.552 GiB | dense |
| DA3 uniform Dual 1D FP16 reference | 44.19 | 57.48 | 78.16 | 86.01 | — / 377.24 / — ms | — / 6.553 GiB | 50.000% |
| **DA3 main selector FP16 reference** | **47.30** | **59.89** | **79.37** | **86.76** | **325.57 / 379.75 / 381.96 ms** | **5.834 / 6.532 GiB** | reference 50.000%；physical 51.636% |

完整性检查：两套新结果均为41类、2080序列、每序列10帧、`skipped={}`、0 invalid，所有精度/latency/memory/budget数值finite。ragged布局改变了物理block总数，因此同时报告严格匹配的1D reference budget和physical block sparsity，不能混成一个口径。

**Observation：** DA3上主selector相对uniform在AUC@3/5/15/30分别提升`+3.11/+2.40/+1.21/+0.75 pp`，证明backbone-specific calibration有正迁移；Pi3却分别下降`-5.62/-4.85/-1.79/-0.90 pp`。Pi3的dense-PV proxy虽改善14.6%，但没有转化为camera AUC，说明proxy improvement不是下游收益的充分条件，也说明仅按normalized depth迁移VGGT的校准窗口不足以保证跨backbone最优。下一步应先做Pi3逐层task-paired window消融，而不是继续扩大全量任务。

当前E2E是dataset evaluator中的逐样本计时，不是同进程ABBA；Pi3/DA3主selector相对dense的median分别慢约2.5%/1.6%，不能作为最终kernel效率结论。D64 mixed-precision kernel通过数值门后再补正式效率列。

### 75% CO3Dv2正式结果

75%使用各backbone独立的sensitivity ranking，layer ratio限制在65–85%，并重新执行75% meta-policy选择；没有复用50% policy，也没有出现历史wide schedule的95%极端层。

| Backbone / method | AUC@3 | AUC@5 | AUC@15 | AUC@30 | mean / median / p95 E2E | Peak max | Reference / physical sparsity |
|---|---:|---:|---:|---:|---:|---:|---:|
| Pi3 uniform Dual 1D FP16 reference | 12.97 | 27.18 | 64.17 | 78.78 | — / 461.82 / — ms | 5.898 GiB | 74.986% / — |
| **Pi3 main selector FP16 reference** | **13.17** | **26.98** | **63.75** | **78.56** | **414.02 / 478.90 / 499.77 ms** | **5.882 GiB** | **74.984% / 75.526%** |
| DA3 uniform Dual 1D FP16 reference | 31.17 | 45.38 | 70.28 | 80.26 | — / 363.97 / — ms | 6.552 GiB | 75.000% / — |
| **DA3 main selector FP16 reference** | **38.64** | **52.26** | **74.72** | **83.46** | **309.60 / 354.43 / 374.74 ms** | **6.532 GiB** | **75.000% / 75.818%** |

**Observation：** DA3在75%高稀疏下收益放大，相对uniform的AUC@3/5/15/30为`+7.47/+6.88/+4.44/+3.20 pp`。Pi3仅AUC@3增加`+0.20 pp`，AUC@5/15/30下降`-0.20/-0.42/-0.22 pp`，仍未通过“主selector优于uniform”的迁移门。

### Re10K available-1074正式结果

四组使用完全相同的1074个scene key；split请求1832个scene，`len(skipped)=758`且无运行失败。现有evaluator的summary误写`num_skipped_scenes=102`，因此完整性以`1832-1074=758`和实际`skipped`条目为准。Re10K运行显式开启`threshold_safe`与`optimize_attention_glue`，但四卡并发，latency仍不是最终ABBA数字。

| Backbone | Ratio | AUC@3/5/15/30 | mean / median / p95 E2E | Peak max | Reference / physical sparsity | 相对uniform AUC@30 |
|---|---:|---|---:|---:|---:|---:|
| Pi3 main | 50% | `42.00/52.99/73.76/82.85` | `314.61/309.92/338.01 ms` | 5.650 GiB | `50.000/52.494%` | -1.08 pp |
| Pi3 main | 75% | `25.95/36.89/61.26/73.80` | `309.22/304.69/333.31 ms` | 5.650 GiB | `74.977/76.226%` | -1.32 pp |
| DA3 main | 50% | `44.07/55.81/77.11/85.90` | `236.81/231.33/261.84 ms` | 4.617 GiB | `50.000/53.765%` | +0.44 pp |
| DA3 main | 75% | `37.45/49.50/73.18/83.32` | `235.34/230.13/256.36 ms` | 4.617 GiB | `75.000/76.883%` | +0.99 pp |

Artifacts：[Pi3-50](../main_method/pi3/re10k_main_s50_fp16.json)、[Pi3-75](../main_method/pi3/re10k_main_s75_fp16.json)、[DA3-50](../main_method/da3/re10k_main_s50_fp16.json)、[DA3-75](../main_method/da3/re10k_main_s75_fp16.json)。

**跨数据集结论：** DA3在CO3D和Re10K、50%和75%四个点都优于uniform，且高稀疏收益更明显；Pi3在四个点的AUC@30都低于uniform。该一致性排除了单数据集偶然波动，指向Pi3的calibrated-window、teacher utility与camera head敏感性之间存在系统性mismatch。

## 执行状态

远端repo：`/home/pzz/experiments/anemoi_pool_20260907/sparsevggt`。

截至2026-09-10本次核验，下表只收录`exit=0`且JSON通过数量、failure/invalid和budget检查的结果。

Pi3 7Scenes dense正式当前协议结果：5个可用sequence（`chess/seq-03`、`chess/seq-05`、`fire/seq-03`、`fire/seq-04`、`heads/seq-01`），每个50帧，`failures={}`；AbsRel/Accuracy/Completion/Chamfer为`0.02548/0.00614/0.00835/0.00724`。该数据副本只有5个sequence，因此表中必须标记`current-5`，不能称完整官方7Scenes。

### 已完成正式结果

| Dataset | 配置 | 完整性 | 关键精度 | Median E2E | Peak max | Actual sparsity |
|---|---|---|---|---:|---:|---:|
| CO3Dv2 | Pi3 uniform Dual FP16 75% | 41类/2080序列、10帧、0 invalid、无skipped | AUC@3/5/15/30 `12.97/27.18/64.17/78.78` | 461.82 ms | 5.898 GiB | 74.986% |
| CO3Dv2 | Pi3 Dense FP16 | 41类/2080序列、10帧、0 invalid、无skipped | `57.97/68.62/84.50/90.38` | 481.96 ms | 5.900 GiB | 0 |
| CO3Dv2 | Pi3 uniform Dual FP16 50% | 41类/2080序列、10帧、0 invalid、无skipped | `34.59/51.82/77.84/86.77` | 497.40 ms | 5.898 GiB | 50.000% |
| 7Scenes current-5 | Pi3 Dense FP16 | 5×50帧、0 failure | AbsRel/Acc./Comp./Chamfer `0.02548/0.00614/0.00835/0.00724` | 2992.78 ms | 7.669 GiB | 0 |
| 7Scenes current-5 | Pi3 uniform Dual FP16 50% | 5×50帧、0 failure | `0.02657/0.01133/0.00875/0.01004` | 2206.75 ms | 8.241 GiB | 50.00% |
| 7Scenes current-5 | Pi3 uniform Dual FP16 75% | 5×50帧、0 failure | `0.02809/0.01868/0.01002/0.01435` | 1930.61 ms | 8.240 GiB | 75.00% |
| NRGBD | Pi3 Dense FP16 | 9 scenes、0 failure | AbsRel/Acc./Comp./Chamfer `0.01311/0.01358/0.01049/0.01203` | 1896.52 ms | 7.117 GiB | 0 |
| NRGBD | Pi3 uniform Dual FP16 50% | 9 scenes、0 failure | `0.01547/0.03874/0.01787/0.02830` | 1518.88 ms | 7.513 GiB | 50.000% |
| NRGBD | Pi3 uniform Dual FP16 75% | 9 scenes、0 failure | `0.02158/0.06429/0.02482/0.04455` | 1384.79 ms | 7.515 GiB | 74.997% |
| Re10K available-1074 | Pi3 Dense FP16 | 1074/1832 requested | AUC@3/5/15/30 `54.51/63.88/80.64/87.43` | 244.01 ms | 5.673 GiB | 0 |
| Re10K available-1074 | Pi3 uniform Dual FP16 50% | 1074/1832 requested | `44.37/55.28/75.33/83.92` | 278.79 ms | 5.667 GiB | 50.000% |
| Re10K available-1074 | Pi3 uniform Dual FP16 75% | 1074/1832 requested | `27.21/38.53/62.81/75.12` | 254.31 ms | 5.666 GiB | 74.978% |
| CO3Dv2 | DA3 Dense FP16 | 41类/2080序列、10帧、0 invalid、无skipped | AUC@3/5/15/30 `49.32/61.68/80.47/87.57` | 373.74 ms | 6.552 GiB | 0 |
| CO3Dv2 | DA3 uniform Dual FP16 50% | 41类/2080序列、10帧、0 invalid、无skipped | `44.19/57.48/78.16/86.01` | 377.24 ms | 6.553 GiB | 50.000% |
| CO3Dv2 | DA3 uniform Dual FP16 75% | 41类/2080序列、10帧、0 invalid、无skipped | `31.17/45.38/70.28/80.26` | 363.97 ms | 6.552 GiB | 75.000% |
| Re10K available-1074 | DA3 Dense FP16 | 1074/1832 requested | `45.71/57.23/77.94/86.41` | 204.77 ms | 4.632 GiB | 0 |
| Re10K available-1074 | DA3 uniform Dual FP16 50% | 1074/1832 requested | `42.55/54.51/76.44/85.46` | 216.40 ms | 4.632 GiB | 50.000% |
| Re10K available-1074 | DA3 uniform Dual FP16 75% | 1074/1832 requested | `34.71/47.01/71.62/82.33` | 222.75 ms | 4.632 GiB | 75.000% |
| 7Scenes current-5 | DA3 Dense FP16 | 5×50帧、0 failure | AbsRel/Acc./Comp./Chamfer `0.03383/0.01154/0.01014/0.01084` | 1776.35 ms | 8.457 GiB | 0 |
| 7Scenes current-5 | DA3 uniform Dual FP16 50% | 5×50帧、0 failure | `0.03429/0.01188/0.01027/0.01107` | 1586.01 ms | 8.459 GiB | 50.000% |
| 7Scenes current-5 | DA3 uniform Dual FP16 75% | 5×50帧、0 failure | `0.03531/0.01231/0.01028/0.01129` | 1433.07 ms | 8.459 GiB | 75.000% |

**Observation：** 长序列上有性能潜力：Pi3在7Scenes 50帧上50%/75%相对dense加速约`1.36x/1.55x`，NRGBD的median加速约`1.25x/1.37x`。但两个重建集的Accuracy都随稀疏明显恶化，且sparse peak memory增加。10帧camera任务则几乎没有速度收益：Pi3/DA3的50%分别比dense慢`3.2%/0.9%`，且AUC@30分别下降3.61/1.55个百分点。uniform mask/schedule只是reference port，不是论文最终跨backbone方法。

完成门：CO3D必须41类/2080序列、10帧、0 invalid、`skipped={}`；sparse还需核验actual global sparsity。7Scenes必须检查scene数、`failures={}`和每scene真实frame count。PID、日志和partial JSON不算完成。

## 下一步

1. Pi3先做task-paired calibrated-window诊断，解释proxy改善但camera AUC持续下降；DA3 camera主selector已通过两数据集、两稀疏率精度门。
2. 修复Re10K `num_skipped_scenes` summary计数，但不改已有raw result；修复后加小测试。
3. 重建Anemoi D64 extension并先过100% mask数值测试，再运行INT8-QK/FP8-PV与独占GPU ABBA效率实验。
4. 重建任务需要task-specific sensitivity；不能直接把camera-pose schedule称为multi-task主方法。
