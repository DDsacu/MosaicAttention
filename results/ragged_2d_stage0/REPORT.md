# Frame-aware ragged 2D layout：Stage-0 compute-matched oracle gate

## 结论

本轮完成了一个**完全隔离、默认不启用**的 EVG-style ragged 2D layout 和
valid-aware dual pooling 原型，并用 VGGT dense Q/K/V 做了严格等物理计算预算的
oracle 实验。

实现本身通过：exact cover、pack/unpack、full-mask dense invariant 和精确 block-pair
预算均正确；但当前 `ragged_2d_q128_k64` 的总体 oracle 输出误差高于稳定版本的真实
`production_frame_major_1d`。因此 **Stage-0 gate 失败，本轮不进入 FP16 production
kernel 接入阶段**，也没有修改默认 attention/config/backend 行为。

## 实现范围

新增且仅 opt-in 的文件：

- `sparse_vggt/ragged_2d_layout.py`
  - 参考 EVG Apache-2.0 ragged stripe compact 思路；
  - 任意 `H×W` 连通 exact-cover partition；
  - Q128 与 K/V64 使用独立 layout；
  - 每帧独立划分，不跨帧；
  - 提供 indices、valid lanes、真实 counts、inverse、pack/unpack 和 metadata。
- `sparse_vggt/ragged_2d_selector.py`
  - 按真实 counts 做 masked average pooling；
  - max pooling 对 synthetic lanes 使用 `-inf`；
  - 输出 `[B,H,Q_blocks,K_blocks]` 的 avg/max draft attention。
- `evaluation/analyze_ragged_2d_layout_oracle.py`
  - 只对 unmodified dense VGGT 注册临时 Q/K/V capture hook；
  - 不执行 sparse forward，不替换 production kernel；
  - 对 production 1D 与 ragged 2D 做 exact all-head-safe physical budget 对齐。

没有修改 `sparse_vggt/config.py`、`integration/attention.py`、`mask.py` 或任何 sparse
kernel；因此稳定功能不会自动进入本实验路径。

## 为什么重做 production baseline

旧 Stage-0 oracle 会先把 patch-only sequence 对齐，再拼 special tokens；这并不完全等于
稳定 SparseVGGT。稳定路径实际为：

```text
patch K/V -> concat special K/V -> 按 K64 分块
```

如果 patch 数不能整除 64，最后一段 patch 会与 special tokens 共享 K64 block，并从该
block 起强制保留。本轮新 baseline 复现了这个真实 block 边界，而不是沿用旧 oracle 的
近似语义。

## 实验设置

| 项目 | 设置 |
|---|---|
| 模型 | `facebook/VGGT-1B`，dense FP16 forward capture |
| 数据 | 本地 CO3Dv2 sample：`ball, apple, hydrant` |
| 输入 | 4 帧和 10 帧；模型输入均为 `518×518` |
| patch grid | 每帧 `37×37 = 1369` tokens |
| global layers | 全部 `0–23`；早期 gate 使用 `0,6,12,18,23` 的结果仅保留为 pilot |
| heads | 全部 16 heads |
| requested sparsity | 0.5 |
| block contract | Q128 × K64 |
| selection | dense oracle score + `all_heads_global_safe_exact` |
| budget | 与 production 1D 的物理 Q-block×K-block pair 数完全相等 |
| special tokens | 按真实 K64 边界计费并强制保留 |

`oracle_mass` 按 dense attention probability mass 给 block 排序；`oracle_pv` 按每个
block 的 PV contribution norm 排序。两者都是诊断上限，不是实际 draft selector，也不
是 CO3Dv2 AUC。

## 物理 layout

### 4 帧

| Layout | Q blocks | K blocks（含 special） | forced K blocks | Q lane padding | K lane padding |
|---|---:|---:|---:|---:|---:|
| Production 1D | 43 | 86 | 1 | 28 / 5504 | 8 / 5504 |
| Ragged 2D | 44 | 89 | 1 | 156 / 5632 | 200 / 5696 |

### 10 帧

| Layout | Q blocks | K blocks（含 special） | forced K blocks | Q lane padding | K lane padding |
|---|---:|---:|---:|---:|---:|
| Production 1D | 107 | 215 | 2 | 6 / 13696 | 20 / 13760 |
| Ragged 2D | 110 | 221 | 1 | 390 / 14080 | 404 / 14144 |

单帧 ragged partition 为 Q=`11×128`、K=`22×64`。它只引入 2.77% 的 patch
physical lanes，但因为 exact-cover partition 为保持空间连通和均衡尺寸，会产生较多
partial blocks；在固定物理 block-pair 预算下，这会降低真实 token-pair 利用率。

## Oracle 结果

### 4 帧：3 categories × 24 layers × 16 heads

| Layout | Mass retained ↑ | Mass-oracle L2 ↓ | PV retained ↑ | PV-oracle L2 ↓ | Useful-lane utilization ↑ |
|---|---:|---:|---:|---:|---:|
| Production 1D | 0.73990 | **0.26777** | 0.71463 | **0.19794** | **99.20%** |
| Ragged 2D | **0.74633** | 0.29885 | **0.72478** | 0.23084 | 92.92% |
| Ragged relative change | +0.87% | **+11.61% worse** | +1.42% | **+16.62% worse** | -6.34% |

### 10 帧：3 categories × 24 layers × 16 heads

| Layout | Mass retained ↑ | Mass-oracle L2 ↓ | PV retained ↑ | PV-oracle L2 ↓ | Useful-lane utilization ↑ |
|---|---:|---:|---:|---:|---:|
| Production 1D | 0.74327 | **0.26036** | 0.71751 | **0.19060** | **99.67%** |
| Ragged 2D | **0.75291** | 0.28934 | **0.73124** | 0.22582 | 94.25% |
| Ragged relative change | +1.30% | **+11.13% worse** | +1.91% | **+18.48% worse** | -5.44% |

简单可视化（越短越好）：

```text
PV-oracle output relative L2
4F   Production 1D  0.198  ██████████
     Ragged 2D      0.231  ████████████

10F  Production 1D  0.191  ██████████
     Ragged 2D      0.226  ███████████
```

全部 24 层实验的 physical budget error 都为 0；ragged full-mask reorder relative
L2 保持在约 `1e-7` 量级，说明数值映射正确。

### 全部24层的误差变化

负数表示 ragged relative L2 下降（收益），正数表示误差上升（受损）。数值对三个类别
按原始误差平方和聚合，而不是简单平均类别 L2。

| Layer | 4F Mass | 4F PV | 10F Mass | 10F PV | 结论 |
|---:|---:|---:|---:|---:|---|
| 0 | +37.28% | +43.38% | +38.27% | +45.86% | 受损 |
| 1 | +27.09% | +23.02% | +27.21% | +24.87% | 受损 |
| 2 | +9.79% | +11.11% | +10.45% | +15.57% | 受损 |
| 3 | +19.78% | +20.24% | +22.77% | +22.73% | 受损 |
| 4 | +13.00% | +19.90% | +16.22% | +21.60% | 受损 |
| 5 | +23.83% | +23.42% | +23.34% | +24.33% | 受损 |
| 6 | +8.48% | +12.83% | +9.08% | +18.55% | 受损 |
| 7 | +14.24% | +18.36% | +16.08% | +15.70% | 受损 |
| 8 | +24.78% | +10.08% | +23.00% | +10.65% | 受损 |
| 9 | +15.64% | +20.02% | +14.26% | +19.14% | 受损 |
| 10 | **−4.32%** | +0.74% | **−6.50%** | **−3.83%** | 条件性收益 |
| 11 | **−11.12%** | **−12.77%** | **−15.60%** | **−16.14%** | 稳定收益 |
| 12 | **−17.59%** | **−20.49%** | **−21.90%** | **−24.47%** | 稳定收益 |
| 13 | **−25.90%** | **−28.00%** | **−28.28%** | **−30.54%** | 稳定收益 |
| 14 | **−43.40%** | **−47.51%** | **−47.11%** | **−50.39%** | 最强收益 |
| 15 | **−32.05%** | **−31.78%** | **−33.15%** | **−32.66%** | 稳定收益 |
| 16 | **−6.46%** | **−8.46%** | **−8.18%** | **−8.11%** | 稳定收益 |
| 17 | +13.10% | +4.49% | +7.16% | **−5.90%** | 混合/主要受损 |
| 18 | +3.43% | +21.91% | +2.23% | +56.61% | 受损 |
| 19 | +4.25% | +10.51% | +0.93% | +8.16% | 受损 |
| 20 | +15.64% | +24.64% | +15.21% | +25.73% | 受损 |
| 21 | **−4.56%** | **−1.02%** | **−3.39%** | **−7.74%** | 稳定但较小收益 |
| 22 | +17.17% | +33.23% | +15.71% | +36.88% | 受损 |
| 23 | +23.65% | +50.80% | +23.00% | +35.14% | 受损 |

## 现象分析

1. **保留 attention mass 不等于保留 attention output。** Ragged 两组 retained mass
   都略高，但 PV output L2 明显更差。仅以 top-k attention mass 优化 mask 不足以保证
   VGGT 几何输出稳定。
2. **物理预算相同不代表有效 token-pair 相同。** Ragged 为保持 frame-local 2D 连通性，
   产生了更多 partial blocks；同样数量的 Q128×K64 kernel blocks 内，真实 token-pair
   利用率低约 5–6 个百分点。
3. **问题不只是 padding。** 10 帧全24层 PV L2 恶化 18.48%，明显大于 lane-utilization 降幅，
   说明改变 block grouping 后，Q row 内共享 K-block budget 的语义也在影响结果。
4. **收益集中在中层。** L11–L16 在两种帧数和两种 oracle 下均稳定受益，其中 L14
   最强；L21 也有稳定但较小的收益。L0–L9 与 L18–L20、L22–L23 稳定受损，L10/L17
   属于条件性或混合结果。这强烈提示 layout 应 layer-aware，而不是24层统一替换。

## Stage gate

| Gate | 结果 |
|---|---|
| Layout exact cover / pack-unpack | PASS |
| Exact physical block-pair budget | PASS |
| Full-mask dense invariant | PASS |
| Ragged oracle mass L2 不差于 production 1D | **FAIL** |
| 进入 production FP16 sparse kernel | **STOP** |

停止接入 kernel 是预先定义的质量门槛，不是实现阻塞。当前实验已经说明：即使给
ragged layout 使用不可实现的 dense oracle selector，它仍未在总体输出误差上超过 1D；
此时投入 valid-aware Triton/Sparge kernel 只会验证一个精度上限已失败的设计。

## 下一步

> 更新：Temporal-paired ragged 3D 已完成，结果见
> `results/temporal_ragged_3d_stage0/REPORT.md`。它小幅优于ragged 2D，但24层统一应用
> 仍未超过production 1D；L11–L16的layer-aware hybrid oracle则出现小幅正收益。

优先继续做不改 production 的 Stage-0 layout oracle：

1. **Temporal-paired ragged 3D**：K64 保持每帧空间 region，Q128 改为相邻两帧的同一
   ragged spatial region，而不是当前“单帧内 Q128 partition”。这更符合“3D tiling +
   2D pooling”的原始假设。
2. **Layer-aware layout**：先在稳定获益的 L11–L16 和 L21 使用 spatial layout，L10
   作为可选边界层，其他层保留 production 1D；先计算这个 hybrid schedule 的全网
   aggregate oracle，再决定是否值得进入 kernel。
3. **Fill-aware partition objective**：在空间 perimeter/compactness 之外增加 physical-lane
   utilization 约束，比较 balanced ragged 与“尽量 full block + 少量 boundary block”。
4. 只有新候选在 4F/10F compute-matched gate 都通过后，才进入 opt-in FP16
   valid-aware kernel 和 100% mask 数值门槛。

## 结果与复现

- 4 帧24层完整 JSON：`results/ragged_2d_stage0/oracle_3cat_4f_24layer_allheads.json`
- 10 帧24层完整 JSON：`results/ragged_2d_stage0/oracle_3cat_10f_24layer_allheads.json`
- 早期5层 pilot：`oracle_3cat_{4f,10f}_5layer_allheads.json`
- 单点 smoke：`results/ragged_2d_stage0/smoke_ball_4f_l0.json`

```bash
export CUDA_HOME=/usr/local/cuda-12.8
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/extras/CUPTI/lib64:/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}

/home/pzz/miniforge3/envs/sparsevggt/bin/python \
  -m evaluation.analyze_ragged_2d_layout_oracle \
  --categories ball,apple,hydrant \
  --num-frames 4 \
  --layers 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23 \
  --heads all \
  --sparse-ratio 0.5 \
  --output results/ragged_2d_stage0/oracle_3cat_4f_24layer_allheads.json

/home/pzz/miniforge3/envs/sparsevggt/bin/python \
  -m evaluation.analyze_ragged_2d_layout_oracle \
  --categories ball,apple,hydrant \
  --num-frames 10 \
  --layers 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23 \
  --heads all \
  --sparse-ratio 0.5 \
  --output results/ragged_2d_stage0/oracle_3cat_10f_24layer_allheads.json
```
