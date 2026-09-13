# Test-disjoint DualCalib calibration v1

## 1. 结论

本轮重新建立了与正式 CO3Dv2 seen test **sequence-level 零交集**的 calibration pool，
在 fit、meta、validation 三段中都覆盖 F4/F8/F10/F16，并按 patch grid、aspect-ratio
geometry 和帧间 overlap proxy 分层。正式 CO3Dv2/Re10K test 只用于最终报告，不参与
feature、ridge、OOD threshold 或 policy 选择。

旧 `lofo_f10.json` 与正式 CO3D test 有 14 条 calibration/proxy sequence 重合，相关
正式结果仅保留为 development evidence，不再作为论文最终数字。

重拟合后的正式结果表明，50% INT8-QK/FP8-PV 在完整 CO3D 上达到 AUC@30
**88.69**，与同 mask FP16 的 **88.62** 持平；在 Re10K 上则为 **72.94 vs.
73.19**，说明“mixed precision 无损”目前只能在 CO3D 上成立，不能跨数据集泛化。
75% 稀疏时两个数据集都明显掉点，且量化误差更可见，因此50%仍是当前主配置。

## 2. Clean split

来源是本地 `CO3Dv2_sample` 中满足至少16帧、且不属于
`CO3Dv2_fewview_annotations/*_test.jgz` 的 sequence。共得到34条 sequence：

| split | sequence数 | overlap low/mid/high | geometry | patch grid |
|---|---:|---:|---:|---:|
| fit | 18 | 6 / 6 / 6 | square 12, landscape 6 | 20x37: 1, 21x37: 5, 37x37: 12 |
| meta | 6 | 2 / 2 / 2 | square 3, landscape 3 | 20x37: 1, 21x37: 2, 37x37: 3 |
| validation | 10 | 4 / 3 / 3 | square 7, landscape 3 | 21x37: 3, 37x37: 7 |

三段 sequence 互斥；与41类、2080条正式 test sequence 的集合交集为空。这里的
overlap 是由 CO3D GT camera pose 计算的 pose-affinity proxy，不是带 depth/visibility
occlusion 的真实像素重叠率，因此报告中不能写成精确 visible overlap。

完整 sequence、分层标签和阈值见 [split.json](split.json)。构建器见
[build_clean_dual_calibration_split.py](../../evaluation/build_clean_dual_calibration_split.py)，
最小回归测试见
[test_clean_dual_calibration_split.py](../../tests/test_clean_dual_calibration_split.py)。

## 3. Refit protocol

- backbone/checkpoint：`facebook/VGGT-1B`；
- calibrated global layers：L12-L15；其余20层保持稳定1D selector；
- heads：16；每个 sample/layer 最多采样1024个有效 block position；
- frame counts：fit、meta、validation 均为 F4/F8/F10/F16；
- teacher：dense PV block utility 的 all-head global percentile rank；
- scorer：7维 Dual block feature、11维 context、distribution-context interaction、head identity；
- objective：ridge regression，`lambda=1e-3`；
- budget：每个样本匹配相同 reference/effective token-pair target；
- fit 只拟合 ridge；meta 只比较并冻结候选 policy；validation 只报告 proxy，不能反向选模型。

50% 与75%分别独立拟合，产物为 [profile.json](profile.json) 和
[profile_s75.json](profile_s75.json)。

## 4. Test-disjoint proxy result

| target sparsity | selector | relative L2 ↓ | output cosine ↑ | retained dense mass ↑ |
|---:|---|---:|---:|---:|
| 50% | uncalibrated Dual | 0.10975 | 0.99411 | 0.91126 |
| 50% | conditional DualCalib | **0.07856** | **0.99703** | **0.93665** |
| 50% | dense oracle | 0.04467 | 0.99906 | 0.96046 |
| 75% | uncalibrated Dual | 0.29782 | 0.95730 | 0.73549 |
| 75% | conditional DualCalib | **0.18307** | **0.98461** | **0.76641** |
| 75% | dense oracle | 0.13707 | 0.99149 | 0.82459 |

相对 uncalibrated Dual，conditional calibrator 将50%/75%的 relative-L2 分别降低
28.42%/38.53%。该结果只验证 block selector proxy，不等价于下游 camera AUC。

50% meta 对 L12-L15 均选择 conditional。75% meta 选择 L12 fixed-rank、L13-L15
conditional；但当前 production loader 只读取 `conditional_calibrators`，不会解释
`frozen_policy` 或 OOD fallback。因此本轮正式 inference 的准确表述是：**L12-L15
固定使用 conditional calibrator**；meta policy 表仅是离线诊断，不能声称已部署。

## 5. Frozen formal-evaluation configuration

- datasets：CO3Dv2 seen（41类、2080序列、10帧、seed 0、无BA）与 Re10K test；
- sparsity：50%/75% sensitivity-driven 24层 schedule；
- selector：Dual Avg/Max、`all_heads_global_safe`；
- layout：L12-L15 `anemoi_ragged_2d_calibrated`，其余层保持1D；
- draft：Anemoi SM89 fused Avg/Max pool；
- mask：`threshold_safe`、attention glue optimization；
- accuracy reference：`fp16_sparse`；
- optimized execution：Anemoi/EVG `evg_d64_int8_fp8_sparse`，workspace reuse、route replay；
- 这轮 test 启动后不再根据结果修改 feature、ridge、layer scope、threshold 或 policy。

24层 schedule 与执行命令见 [schedule_s75.json](schedule_s75.json) 和
[run_main_table.sh](run_main_table.sh)。

## 6. 正式主表

本节重跑的是 calibration 变更直接影响的 **VGGT + DualCalib** 主方法行；dense、
SparseVGGT、FastVGGT 不读取该 profile，因此没有为了制造新数字而重复计算。Pi3/DA3/
VGGT-Ω 也不能直接加载 VGGT 的 calibrator，后续必须各自建立 test-disjoint profile 后
再更新跨-backbone master table。

### 6.1 Camera-pose accuracy

| Dataset | target sparsity | executor | AUC@3 ↑ | AUC@5 ↑ | AUC@15 ↑ | AUC@30 ↑ |
|---|---:|---|---:|---:|---:|---:|
| CO3Dv2 | 50% | FP16 | 45.72 | 60.42 | 81.30 | 88.62 |
| CO3Dv2 | 50% | INT8-QK/FP8-PV | **46.65** | **60.94** | **81.45** | **88.69** |
| CO3Dv2 | 75% | FP16 | 30.59 | **48.71** | **76.51** | **85.95** |
| CO3Dv2 | 75% | INT8-QK/FP8-PV | **30.74** | 48.30 | 75.99 | 85.59 |
| Re10K | 0% (Dense) | FP16 | **19.42** | **30.83** | **60.53** | **75.02** |
| Re10K | 50% | FP16 | **16.78** | **27.80** | **57.87** | **73.19** |
| Re10K | 50% | INT8-QK/FP8-PV | 16.77 | 27.63 | 57.51 | 72.94 |
| Re10K | 75% | FP16 | **12.78** | **22.83** | **52.91** | **69.52** |
| Re10K | 75% | INT8-QK/FP8-PV | 12.67 | 22.65 | 52.66 | 69.34 |

CO3D 四组均为41类/2080序列、每序列10帧、0 skipped、0 invalid。Re10K 五组均为
1832条 split entry，其中1074条有效 scene、758条因本地没有可用帧而跳过；每条有效
scene 为10帧。各数据集内部所有对照的 sequence key 和 frame indices/timestamps 均逐项
一致，所有 pose error 为 finite。

完整结果：

- [CO3D 50% FP16](main_table/co3d_s50_fp16.json)；
  [CO3D 50% INT8/FP8](main_table/co3d_s50_int8_fp8.json)；
- [CO3D 75% FP16](main_table/co3d_s75_fp16.json)；
  [CO3D 75% INT8/FP8](main_table/co3d_s75_int8_fp8.json)；
- [Re10K 50% FP16](main_table/re10k_s50_fp16.json)；
  [Re10K 50% INT8/FP8](main_table/re10k_s50_int8_fp8.json)；
- [Re10K 75% FP16](main_table/re10k_s75_fp16.json)；
  [Re10K 75% INT8/FP8](main_table/re10k_s75_int8_fp8.json)；
- [Re10K Dense FP16](main_table/re10k_dense_fp16.json)。

### 6.2 Sparsity and full-evaluator telemetry

| Dataset | target | actual physical sparsity | executor | latency mean / median / p95 | peak memory max |
|---|---:|---:|---|---:|---:|
| Re10K | Dense | 0% | FP16 | 249.78 / 249.20 / 249.88 ms | 6.386 GiB |
| CO3D | 50% | 51.08% | FP16 | 484.12 / 553.51 / 593.30 ms | 6.890 GiB |
| CO3D | 50% | 51.08% | INT8/FP8 | 456.00 / 516.81 / 557.62 ms | 6.963 GiB |
| CO3D | 75% | 75.54% | FP16 | 452.95 / 516.13 / 540.34 ms | 6.890 GiB |
| CO3D | 75% | 75.54% | INT8/FP8 | 449.56 / 512.78 / 536.90 ms | 6.964 GiB |
| Re10K | 50% | 52.49% | FP16 | 336.89 / 333.61 / 364.00 ms | 6.458 GiB |
| Re10K | 50% | 52.49% | INT8/FP8 | 324.72 / 321.42 / 342.29 ms | 6.501 GiB |
| Re10K | 75% | 76.25% | FP16 | 328.71 / 324.95 / 353.45 ms | 6.458 GiB |
| Re10K | 75% | 76.25% | INT8/FP8 | 331.91 / 327.84 / 356.63 ms | 6.501 GiB |

这些 evaluator 任务同时占用8张GPU，不能把上表的 latency 差直接当论文 speedup；它们
主要用于覆盖真实输入 shape 的运行稳定性与资源记录。nominal/reference sparsity 严格为
50%/75%，actual physical mask sparsity 因 ragged region、special block 和有效 block
约束分别略高，必须分开报告。

### 6.3 Exclusive camera-only ABBA latency

在空闲 RTX 4090 上，固定同一条10帧、模型输入 `518x518` 的 CO3D sequence；图像加载
不计入 E2E，camera head、selector、mask 和 sparse executor 均计入。每个 backend 预热2次，
按 FP16→INT8/FP8→INT8/FP8→FP16 交错10个 cycle，即每个 backend 20次：

| target | FP16 median / p95 | INT8/FP8 median / p95 | E2E speedup | peak memory FP16 → INT8/FP8 |
|---:|---:|---:|---:|---:|
| 50% | 556.91 / 565.37 ms | **516.85 / 522.89 ms** | **1.078x** | 6.917 → 6.988 GiB |
| 75% | 528.38 / 534.12 ms | **508.22 / 511.20 ms** | **1.040x** | 6.917 → 6.988 GiB |

原始20次采样见 [50% ABBA](latency_s50_abba.json) 与
[75% ABBA](latency_s75_abba.json)。当前 mixed-precision executor 确实降低 E2E latency，
但远未达到1.2x，且 workspace/adapter 令显存略增；75%时可被量化加速的 attention 工作量
已经更少，所以相对收益反而缩小。

### 6.4 Observations

1. **clean calibration 保住了主要收益。** CO3D 50% AUC@30 仍为88.62/88.69，说明旧
   结果不完全由精确 sequence leakage 造成；但这不消除研究者历史上看过 test 的边界。
2. **50% 是当前 Pareto 点。** 75% 在 CO3D/Re10K 的 AUC@30 分别降到约85.6/69.4，
   更严格的 AUC@3/AUC@5 降幅更大。
3. **mixed precision 不是跨数据集严格无损。** CO3D 50% 为轻微正波动，Re10K 50%
   为 -0.25 pp AUC@30；论文宜写成 near-lossless，而不是 universal lossless。
4. **selector 精度与 executor 效率要分开论证。** FP16 是同 mask accuracy reference；
   INT8/FP8 是实际优化 executor。独占 ABBA 只得到1.04x-1.08x E2E，加速瓶颈仍包括
   prediction head、非 global-attention 模块、selector/mask glue 和 adapter/workspace。
5. **Re10K 论文值与本地协议之间存在明显 protocol gap。** 同一1074 scene、相同10帧
   timestamp 的 Dense FP16 AUC@30 为75.02；50% sparse 为73.19，即真正配对掉点是
   1.84 pp，而不是相对论文85.3的12.11 pp。Dense FP16相对论文值仍低10.28 pp，主要
   应归因于尚未对齐的scene/frame manifest与数据可用性，FP32差距仍待单独测量。

## 7. Validity boundary

本轮实现了**程序和数据层面的 test-disjoint**。但研究过程中此前已多次观察公开 CO3D
test 指标，因此不能把它描述成研究者从未见过的 blind test。论文中应将本轮称为
strict sequence-disjoint recalibration，并用此前未用于方法选择的外部数据集补充真正的
external validation。
