# P3 QK fake-INT4：60%–90% CO3Dv2 evaluation

> 状态：运行中。启动日期：2026-08-17。  
> 当前进度：60% 为 509/2080；70% 为 461/2080；80%/90% 将由两路 worker 自动接续。

## 目的

验证在当前 accuracy-best P3 block selector 上，将 patch Q/K 降为 group-size 32
的 symmetric INT4 伪量化后，在 60%、70%、80%、90% actual global sparsity 下的
完整 CO3Dv2 pose 精度，并与相同 P3 selector 的 INT8-QK/FP16-PV 结果配对比较。

## 实验协议

| 项目 | 设置 |
|---|---|
| 模型 | `facebook/VGGT-1B` |
| 数据 | CO3Dv2 seen，41 类、2080 序列 |
| 帧数 | 每序列 10 帧，seed 0 |
| BA | 关闭 |
| Token layout | `frame_major_1d` |
| Layer budget | frozen P3 causal-pose schedule |
| Selector | `dual_budget` Avg/Max |
| Mask score | V RMS + camera-register attention |
| Budget | row-wise exact block budget |
| Q/K | symmetric fake INT4，group size 32 |
| Sparse execution | FP16 block-sparse backend |
| Special queries | 原始 dense attention，不做 INT4 |

INT4 路径会先将 patch Q/K 量化到 `[-7, 7]`，再反量化回 FP tensor，因此同时影响
mask selection 和 sparse QK execution。它用于隔离 INT4 数值误差，不代表 packed
INT4 CUDA kernel 的 latency 或显存。

## 运行矩阵

| Target/actual sparsity | 状态 | 原始输出 |
|---:|---|---|
| 60% | 运行中 | `outputs/co3d_p3_fake_int4_g32_s60.json` |
| 70% | 运行中 | `outputs/co3d_p3_fake_int4_g32_s70.json` |
| 80% | 排队 | `outputs/co3d_p3_fake_int4_g32_s80.json` |
| 90% | 排队 | `outputs/co3d_p3_fake_int4_g32_s90.json` |

## 最终精度表

四个完整结果结束后填写：

| Sparsity | INT4 AUC@3 | AUC@5 | AUC@15 | AUC@30 | INT8 AUC@3/5/15/30 | INT4-INT8 |
|---:|---:|---:|---:|---:|---:|---:|
| 60% | — | — | — | — | 36.54/53.84/78.82/87.29 | — |
| 70% | — | — | — | — | 31.90/49.86/77.12/86.35 | — |
| 80% | — | — | — | — | 29.74/47.49/75.61/85.42 | — |
| 90% | — | — | — | — | 8.66/20.44/55.40/71.57 | — |

## 完整性门禁

最终报告只有在以下条件全部满足后才标记完成：

- 每个稀疏率均为 41 类、2080 序列；
- 与相同稀疏率 INT8-P3 的 sequence/frame signature 完全一致；
- actual global sparsity 精确命中目标；
- 非有限预测不会被跳过，而是按 worst-case pose error 计入；
- 汇总同时报告 invalid prediction 数量。

## 相关对照

- P3 INT8 0%–90%：`../sparse_comparison_0_90/REPORT.md`
- 历史 uniform sparse50 fake INT4：
  `../../evaluation/outputs/co3d_seen_fake_int4_group32_full.json`
- 会议论文结构：`../../docs/PAPER_OUTLINE.md`
