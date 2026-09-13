# FP8/FP4 dynamic routing：4090 fake-quant accuracy gate

## 结论

第一阶段 gate 通过。在完全相同的 ragged-2D production mask 和完全相同的
FP8/FP4 physical block-pair 数量下，按 Conditional-Dual calibrator score 把更重要
的 retained block 分给 FP8，显著优于 random 与 reverse-score routing。

这证明了当前 calibrator utility 与 block 的精度需求存在稳定相关性；但它还不是
完整 CO3Dv2 task accuracy，也不是 bit-exact NVFP4 或 kernel latency 证据。

## 实验设置

- GPU：RTX 4090；仅用于 reference computation。
- 模型：VGGT-1B，dense forward 捕获真实 global-attention Q/K/V。
- 数据：CO3Dv2 formal few-view 中 calibrator held-out 的 `motorcycle`、`bench`、
  `cake`；每类固定 1 个序列、10 帧、seed 0。
- 层：L12–L15；16 heads；head dimension 64。
- layout：Anemoi ragged-2D Q128，每个 logical K region 展开为两个 K64 block。
- sparse mask：Conditional-Dual calibrated score + sensitivity-driven layer ratios +
  all-head-safe selection；按现有方法匹配 uncalibrated Dual 的 effective-token-pair
  budget。
- FP8 proxy：E4M3，per-token、channel-group 32 scale，随后反量化为 FP32 reference。
- FP4 proxy：E2M1 codebook `{0, ±0.5, ±1, ±1.5, ±2, ±3, ±4, ±6}`，
  per-token、channel-group 16 scale，随后反量化。
- 比较基准：同一个 sparse mask 上的 FP16 attention output。
- mixed softmax：FP8/FP4 两个 phase 的 logits 在同一个 softmax 分母中归一化，
  再分别与 FP8/FP4 V 相乘并求和。
- special-key block：mixed route 中强制 FP8，并计入固定 FP8 physical-pair 预算；
  pure-FP4 endpoint 不作 rescue。

## 结果

汇总 3 类 × 4 层，共 12 个真实 Q/K/V case：

| FP8 pair 比例 | Routing | Relative-L2 ↓ | Cosine ↑ | 相对 random 的 L2 降低 |
|---:|---|---:|---:|---:|
| 0% | pure FP4 | 6.157% | 0.998104 | — |
| 25% | random | 5.568% | 0.998449 | — |
| 25% | reverse | 6.066% | 0.998160 | — |
| 25% | **score-aware** | **3.792%** | **0.999281** | **31.9%** |
| 50% | random | 4.797% | 0.998849 | — |
| 50% | reverse | 5.983% | 0.998209 | — |
| 50% | **score-aware** | **2.752%** | **0.999621** | **42.6%** |
| 75% | random | 3.787% | 0.999283 | — |
| 75% | reverse | 5.812% | 0.998310 | — |
| 75% | **score-aware** | **2.080%** | **0.999784** | **45.1%** |
| 100% | pure FP8 | 1.631% | 0.999867 | — |

在 50/50 routing 下，score-aware 在 12/12 case 均优于 random 和 reverse。
relative-L2 相对 random 降低 42.6%，相对 reverse 降低 54.0%。随着 FP8 budget
从 25% 增至 75%，score-aware 的优势没有消失，说明结果不是单一阈值偶然性。

Ragged region 的 valid area 并不完全相同，因此相同 physical-pair count 不会产生
逐 token 完全相同的 FP8 占比。50/50 配置的平均 effective FP8 token-pair 比例为：
score-aware 50.11%、random 49.91%、reverse 49.71%。差异只有 0.40 个百分点，
但仍应在后续 quantization-sensitivity 实验中作为协变量报告，不能直接忽略。

单个 smoke `apple/L12` 也得到相同排序：score-aware 2.16%、random 3.44%、
reverse 4.56%、pure FP4 4.95%、pure FP8 1.31%。`apple` 属于 calibrator fit
类别，因此只作实现 smoke，不计入上表 held-out 汇总。

## 可以与不能得出的结论

可以说：在固定 sparse mask 与固定 physical precision cost 下，calibrated utility
能够可靠地识别更值得使用 FP8 的 block，因此 score-aware FP8/FP4 routing 值得进入
下游任务 gate。

不能说：

- fake E2M1 等价于 5090 NVFP4 bit-exact 数值；
- attention-output relative-L2 等价于 CO3Dv2 AUC；
- PyTorch reference 路径能代表 native mixed kernel latency；
- 当前 fixed 25/50/75% FP8 fraction 已经是 input-adaptive precision ratio；
- utility score 已经是最优 quantization-sensitivity predictor。

## 下一步

1. 已完成 opt-in、可无损回退的 full-model fake FP8/FP4 reference backend 和
   camera-pose paired gate；默认 backend 与 stable/experimental backend 注册表均不变。
2. 下一阶段把每个 retained block 的 `FP4 distortion - FP8 distortion` 作为 precision teacher，
   比较 utility-only routing 与 quantization-sensitivity routing。
3. accuracy gate 通过后再在 RTX 5090 实现 Q128×K64×D64 的 MXFP8/NVFP4 两阶段 kernel，
   并重新做 bit-exact numerical、kernel、backend-total 与 E2E ABBA。

## Full-model task gate

已增加默认关闭的 `fake_fp8_fp4_sparse` reference backend。它在真实 VGGT forward
中复用 production mask；L12–L15 使用 Conditional-Dual score，其余20层使用
Avg/Max rank fusion，全部24层 retained block 只分配到 FP8 或 FP4。

协议：calibrator held-out 的 `motorcycle/bench/cake`，每类10个正式 CO3Dv2
sequence、每序列10帧、seed 0；六组的30个 sequence key 和 frame indices 完全一致，
0 invalid，实际 global sparsity 都为 51.173%。

| 配置 | AUC@3 ↑ | AUC@5 ↑ | AUC@15 ↑ | AUC@30 ↑ |
|---|---:|---:|---:|---:|
| Same-mask FP16 sparse | **60.765** | 72.089 | **85.679** | **90.321** |
| Pure fake FP8 | 60.938 | **72.104** | 85.649 | 90.279 |
| Pure fake FP4 | 59.086 | 70.963 | 85.195 | 89.825 |
| 50/50 random | 59.111 | 70.756 | 85.007 | 89.719 |
| 50/50 reverse | 58.593 | 70.667 | 85.190 | 90.032 |
| **50/50 score-aware** | 59.877 | 71.452 | 85.368 | 90.111 |

50/50 score-aware 相对 random 的 AUC@15/30 提升 `+0.360/+0.393 pp`，相对
pure FP4 提升 `+0.173/+0.286 pp`；相对 pure FP8 只低 `-0.281/-0.168 pp`。
在逐 sequence 比较中，score-aware 对 random 的 AUC@15 与 AUC@30 均为
20/10 和 19/1/10（win/tie/loss）。这与 attention-output proxy 的方向一致。

不过 score-aware 相对 reverse 的 AUC@30 只高 0.079 pp，说明30个序列仍不足以
确定 routing policy 的最终排序；需要更广类别和多 random seed。当前实现还有两个
已知边界：非 calibrator 层使用 scale-free Avg/Max rank fusion，但尚未复刻完整
consensus-vote priority；ragged logical K128 的两个 K64 half 尚未绑定为同一 precision。

### 效率边界

| 配置 | Mean E2E | Median E2E | Peak memory |
|---|---:|---:|---:|
| FP16 sparse | 464.7 ms | 316.2 ms | 6.887 GiB |
| 50/50 score-aware fake | 3721.3 ms | 2039.0 ms | 7.685 GiB |

fake backend 逐 Q128 row 启动 PyTorch matmul，并同时保存 E4M3/E2M1 的 Q/K/V
反量化副本；其延迟约为 FP16 sparse 的8倍。这是预期的 accuracy reference 开销，
不是未来 5090 two-phase kernel 的性能估计。

Task raw JSON：[`fp16`](task_gate_3cat10/fp16.json)、
[`score-50`](task_gate_3cat10/score_0.5.json)、
[`random-50`](task_gate_3cat10/random_0.5.json)、
[`reverse-50`](task_gate_3cat10/reverse_0.5.json)、
[`pure-FP4`](task_gate_3cat10/score_0.json)、
[`pure-FP8`](task_gate_3cat10/score_1.json)。

## 产物

- 实现：[`evaluation/analyze_fake_fp8_fp4_routing.py`](../../evaluation/analyze_fake_fp8_fp4_routing.py)
- fake quant：[`sparse_vggt/quantization.py`](../../sparse_vggt/quantization.py)
- 单测：[`tests/test_fake_fp8_fp4_routing.py`](../../tests/test_fake_fp8_fp4_routing.py)
- held-out raw：[`motorcycle`](motorcycle_l12_l15.json)、[`bench`](bench_l12_l15.json)、
  [`cake`](cake_l12_l15.json)
- smoke raw：[`apple/L12`](smoke_apple_l12.json)

## 复现命令

```bash
python -m evaluation.analyze_fake_fp8_fp4_routing \
  --checkpoint /path/to/VGGT-1B/snapshot \
  --calibration-json results/dynamic_dual_selector_p0/stage1_multiframe/lofo_f10.json \
  --sample-root /home/pzz/data/CO3Dv2_fewview \
  --annotations /home/pzz/data/CO3Dv2_fewview_annotations \
  --anemoi-root /path/to/anemoi \
  --categories motorcycle,bench,cake \
  --num-frames 10 \
  --layers 12,13,14,15 \
  --fp8-fractions 0,0.25,0.5,0.75,1 \
  --output results/fake_fp8_fp4_routing/proxy_3cat_l12_l15.json
```

本次为节省时间在三张 4090 上按类别分片运行；三份 JSON 使用相同 checkpoint、
calibrator、frame count、seed、layer schedule 和 routing matrix。
