# All-24 DualCalib-2D + INT8-QK/FP8-PV

## 结论

All-24 DualCalib-2D 已在真实 VGGT-1B 和完整 CO3Dv2 seen camera-pose 协议上跑通：
41 类、2080 序列、每序列 10 帧全部有效，AUC@3/5/15/30 为
**43.460/58.391/80.556/88.223**，median E2E 为 **587.27 ms**。

它没有超过当前论文候选的 L12-L15 DualCalib-2D INT8/FP8：AUC@30 下降
**0.436 pp**，AUC@15 下降 **0.843 pp**，median E2E 增加约 **14.0%**。
主要延迟代价来自将 Ragged-2D pooling 和 calibrator 扩展到全部24层：24层
selector median 从当前方法的约17.52 ms 增加到 **82.85 ms**，而 native sparse
kernel latency基本不变。

本次 nominal/reference sparsity 严格为50%，但 All-24 ragged布局的 physical-block
sparsity均值为55.52%，高于 L12-L15方法的51.08%。因此这是一组真实的 All-24
scope消融，但不是严格相同 physical-block work 的最终公平对照。

## 1. 实验配置

| 项目 | 设置 |
|---|---|
| 服务器 | `219.147.100.43:7114` |
| GPU | NVIDIA GeForce RTX 4090，GPU 0 |
| 模型 | VGGT-1B，FP16 backbone |
| 数据 | CO3Dv2 seen，41类、2080序列 |
| 输入 | 每序列10帧，seed 0，`min_num_images=50` |
| BA | 不使用 |
| Sparsity | sensitivity-driven 24层schedule，目标平均50% |
| Selector | 24层 Ragged-2D Avg/Max pooling + Conditional-Dual calibrator |
| Budget | `all_heads_global_safe`，`threshold_safe` exact Top-K |
| Block | logical Q128/K128 region，physical Q128/K64 |
| Backend | Anemoi `evg_d64_int8_fp8_sparse` |
| Precision | INT8 QK + E4M3 FP8 PV |
| 优化 | fused native pooling/DraftMap、indexed QKV pack、workspace reuse、optimized glue |
| Profile | `all24_profile.json`，共24个 calibrator，L0-L23 |

All-24 profile SHA256：
`dc26d21e59e3679c83efc53c9a8402d4114436e2245b8a57624add0a6a04069f`。

## 2. 完整性门禁

| 检查项 | 结果 |
|---|---:|
| Categories | 41/41 |
| Sequences | 2080/2080 |
| Frames per sequence | 10 |
| Skipped | 0 |
| Invalid/non-finite prediction | 0 |
| Calibrator layers | L0-L23，共24层 |
| 运行日志错误 | 无 traceback、CUDA error或OOM |

## 3. Accuracy

| 配置 | AUC@3 ↑ | AUC@5 ↑ | AUC@15 ↑ | AUC@30 ↑ |
|---|---:|---:|---:|---:|
| 当前 L12-L15 DualCalib-2D INT8/FP8 | **46.574** | **60.832** | **81.399** | **88.659** |
| All-24 DualCalib-2D INT8/FP8 | 43.460 | 58.391 | 80.556 | 88.223 |
| All-24 - L12-L15（pp） | -3.114 | -2.441 | -0.843 | -0.436 |

All-24 2D 相比历史 All-24 calibrator + 1D inference 的 AUC@30 `85.289` 明显恢复到
`88.223`，说明统一 calibration/inference 的2D表示修复了大部分 representation gap；
但把 calibrator 扩展到全部层仍没有超过选择性应用于 L12-L15 的配置。

## 4. Latency、显存和稀疏率

### 4.1 完整任务 E2E

| 配置 | Mean E2E | Median E2E | P95 E2E | Mean / max peak memory |
|---|---:|---:|---:|---:|
| L12-L15 DualCalib-2D INT8/FP8 | 446.77 ms | 515.04 ms | 519.15 ms | 6.791 / 6.965 GiB |
| **All-24 DualCalib-2D INT8/FP8** | **512.34 ms** | **587.27 ms** | **592.51 ms** | **6.895 / 7.080 GiB** |
| 相对变化 | +14.7% | +14.0% | +14.1% | +0.104 / +0.115 GiB |

两次完整任务结果采用相同数据协议和timing boundary，但不是同进程ABBA；因此百分比只作为
E2E趋势，最终性能表仍应补固定shape、同卡、warm-up后的交替测量。

### 4.2 All-24 每样本24层累计 profile

| Stage | Mean | Median | P95 |
|---|---:|---:|---:|
| Selector：pooling + DraftMap + calibrator | 82.98 ms | **82.85 ms** | 85.69 ms |
| Mask construction | 23.49 ms | **23.41 ms** | 24.14 ms |
| Sparse backend total | 26.89 ms | **32.21 ms** | 32.65 ms |
| Native attention kernel | 20.51 ms | **26.48 ms** | 26.65 ms |
| Quantization | 4.31 ms | 4.63 ms | 4.72 ms |
| Route construction | 1.22 ms | 0.66 ms | 2.08 ms |
| Ragged padding | 0.12 ms | 0.05 ms | 0.48 ms |
| Attention glue prepare / assembly | 6.90 / 0.63 ms | 5.78 / 0.71 ms | 9.87 / 0.72 ms |

当前 L12-L15方法的 selector/mask/backend/kernel median 分别约为
`17.52/44.18/32.42/26.14 ms`。All-24 的 native kernel没有显著变慢，新增开销主要是
20个额外layer的2D pooling、两张DraftMap和calibrator prediction。

### 4.3 Sparsity口径

| 口径 | Mean | Median | Min | Max |
|---|---:|---:|---:|---:|
| Target/reference network sparsity | 50.00% | 50.00% | 50.00% | 50.00% |
| Ragged physical-block sparsity | 55.52% | 52.68% | 50.50% | 66.71% |

physical sparsity随输入patch-grid和每帧ragged padding变化。下一轮若要隔离“calibrator层数”
本身，必须按逐样本有效token-pair预算匹配 L12-L15 和 All-24，而不是只匹配原1D schedule。

## 5. Observation 与结论

1. **All-24技术路径完整可运行。** 24层都实际进入 Ragged-2D pooling、calibrator、valid-count-aware INT8/FP8 sparse execution，而不是只在离线阶段生成2D teacher。
2. **2D train/inference一致性很重要。** All-24 AUC@30相对历史1D production恢复约2.93 pp。
3. **Calibrator并非越多越好。** L12-L15仍优于All-24，尤其严格阈值AUC@3下降3.11 pp，说明累计mask误差或不合适的calibration placement首先损害高精度姿态。
4. **All-24不适合作为当前主方法。** 它同时降低任务精度并增加约14% median E2E；实验支持“选择性校准关键中层”，而不是“所有global layer统一校准”。
5. **需要补严格预算消融。** 当前All-24的physical sparsity更高，可能贡献部分精度下降；在budget matching前不能把全部差异归因为layer scope。

## 6. 产物

- [完整 CO3Dv2 JSON](co3d_seen_all24_dualcalib2d_int8_fp8.json)，SHA256 `e9500b6761b23cdef1a058da4eeb4f6aadf5b09ad9f6b53ed0ce556de0d974e1`
- [完整运行日志](full_co3d.log)，SHA256 `21265c00c7fe5efbf3f972804764180b1ce2f5e6265485595d772f2413c8d306`
- [单序列 gate](smoke_apple_1seq.json)
- [All-24 frozen profile](all24_profile.json)
- 当前主方法对照：[DualCalib-2D INT8/FP8报告](../dualcalib2d_int8_fp8/REPORT.md)
- 历史All-24 1D对照：[Dynamic selector报告](../dynamic_dual_selector_p0/REPORT.md#1015-正式-co3dv2-seen41类2080序列)

