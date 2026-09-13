# Frame-aware 3D tiling + 2D pooling：Stage 0 gate 报告

## 结论

当前 **padded 3D tiling 不应接入 SparseVGGT 的 production attention/kernel**。

在相同名义稀疏率 50% 下，3D tiling 的 dense-oracle 指标看起来优于当前 1D block；但 518×518 模型输入产生 37×37 patch grid，按 8×8 spatial tile 补齐到 40×40 后，有 14.44% synthetic padding。由于 attention 在 Q、K 两个轴上都扩张，4 帧时 3D layout 实际执行的 selected Q×K block pairs 从 1D 的 1849 增至 2500（+35.21%）。

把各 layout 的物理 block-pair 数校准到相同后，结论稳定反转：

- 4 帧小 gate：ST3D-A 的 PV-oracle output relative L2 为 0.4884，1D 为 0.3484；
- 10 帧、全部 16 heads：ST3D-B（两个 3D 候选中更好）为 0.3962，1D 为 0.2998；
- apple、hydrant 两个额外类别也重复相同方向。

因此，第一轮中观察到的“3D 精度提升”主要来自额外计算，而不是当前 3D token 邻接关系本身。按照预先设定的 stage gate，本轮停在 Stage 0/隔离原型，不修改现有 VGGT forward、mask builder 或 FP16/INT8/FP8 sparse kernel。

## 目标与安全边界

本轮验证的假设是：对 `(frame, patch_y, patch_x)` 做 3D tiling，同时只在空间维执行 masked 2D pooling，是否能在同等计算量下比现有 frame-major 1D block 更好地保留 attention/PV 输出。

安全边界：

- 新实现位于独立模块，production path 没有 import；
- oracle 通过临时 forward pre-hook 捕获 dense Q/K/V，模型 forward 不变；
- synthetic padding 在 patch embedding 与 RoPE **之后**插入，只用 `-1` gather index 表示；
- special tokens 不参与空间 tiling，oracle 中始终保留；
- 默认 SparseVGGT 配置、现有 1D/Hybrid-2D 路径和三个 sparse backend 均未修改。

## Stage 设计与执行状态

| Stage | 原计划 | 本轮状态 | 决策 |
|---|---|---|---|
| 0 | dense oracle：先判断布局上限 | **完成** | compute-matched gate 未通过 |
| 1 | 可逆 3D pack/unpack 与 padding metadata | **隔离原型完成** | 不接 production |
| 2 | frame-local masked 2D avg/max pooling | **隔离原型完成** | 不接 production |
| 3 | FP16 kernel 支持 internal valid tokens | **未执行** | 被 Stage 0 gate 阻止 |
| 4 | sparse forward smoke/numerical test | **未执行** | 无必要修改 production |
| 5 | CO3Dv2 fast/full AUC 与 latency | **未执行** | oracle 上限已失败 |
| 6 | INT8-QK/FP16-PV、INT8-QK/FP8-PV 移植 | **未执行** | 避免高成本无收益移植 |

这不是实验中断，而是 gate 按设计生效：如果连使用 exact dense attention 构造的 oracle mask 都不能在相同 block-pair 预算下优于 1D，继续实现近似 draft selector 和 sparse kernel 不可能恢复这部分上限差距。

## 候选布局

| 名称 | K64 block | Q128 block | 说明 |
|---|---|---|---|
| `frame_major_1d` | 连续 64 tokens | 连续 128 tokens | 当前基准，只有 sequence 尾部 padding |
| `compact_2d_historical` | 完整 8×8 interior + 紧凑边界 | 连续两个 K blocks | 复现旧 Hybrid-2D 顺序，无 per-tile padding |
| `padded_2d` | 1 frame × 8×8 | 两个相邻 spatial tiles | 严格 2D tile，但边界补齐 |
| `st3d_a_k1x8x8_q2x8x8` | 1 frame × 8×8 | 同一 spatial tile × 2 frames | K 保持单帧，Q 跨两帧 |
| `st3d_b_k2x8x4_q2x8x8` | 2 frames × 8×4 | 2 frames × 8×8 | Q、K 都显式跨帧 |

ST3D-A 的 selector 原型执行：

1. Q/K 保持 `(B,H,F,Y,X,D)`；
2. 每帧独立做 8×8 masked avg pooling 和 max pooling；
3. 边界 tile 的 avg 分母只统计真实 patch，max padding 使用 `-inf`；
4. 先为每个 view-tile 计算 draft attention；
5. 再融合共享同一 Q128 block 的两个 frame rows；
6. 输出与物理 `[B,H,Q_blocks,K_blocks]` mask 对齐的 avg/max 两路分数和 valid metadata。

## 实验设置

- 模型：`facebook/VGGT-1B`，dense FP16 forward；
- 数据：本地 CO3Dv2 sample；
- 输入：模型默认 crop/resize 后 518×518；
- patch size：14，因此 patch grid 为 37×37，每帧 1369 patch tokens；
- global layers：0、6、12、18、23；
- 稀疏率：nominal 0.5；
- special keys：100% 保留；
- block：Q128 × K64；
- 主要 oracle：
  - `oracle_mass`：按 block 内 dense attention mass 排序；
  - `oracle_pv`：按 block 的 `||P_block V_block||` 排序；
- 主要判据：sparse-renormalized attention output 相对 dense output 的 relative L2（越低越好）和 cosine（越高越好）。

### 两种预算协议

`nominal`：每个 layout 都删除 50% eligible K blocks。它能比较相同比例，但不能比较相同 FLOPs。

`compute_matched`：以 frame-major 1D 的

```text
active Q blocks × retained K blocks per row
```

作为目标，为每个候选取最接近的整数 retained-K budget。这更接近当前固定 Q128×K64 kernel 的实际计算量。

## 结果一：相同 nominal 50% 会产生额外计算

4 帧、ball、4 个代表 heads：

| Layout | Padding | Selected pairs/head | 相对 1D 计算 | PV mass ↑ | PV output L2 ↓ | PV cosine ↑ |
|---|---:|---:|---:|---:|---:|---:|
| frame-major 1D | 0.51% | 1849 | 1.000× | 0.6849 | 0.3484 | 0.9676 |
| compact 2D | 0.51% | 1849 | 1.000× | 0.7105 | 0.3295 | 0.9712 |
| padded 2D | 14.44% | 2500 | 1.352× | 0.7368 | 0.3309 | 0.9693 |
| ST3D-A | 14.44% | 2500 | 1.352× | 0.7383 | 0.3332 | 0.9693 |
| ST3D-B | 14.44% | 2500 | 1.352× | **0.7411** | **0.3218** | **0.9714** |

这个表只能说明“多算 35.21% block pairs 时，padded/3D layout 能保留更多信息”，不能证明 tiling 在相同成本下更好。

## 结果二：compute-matched 4 帧 gate

同一 ball 输入、同一 layers/heads。1D 目标为 1849 pairs/head；padded/3D 使用 37/100 个 K blocks，即实际 row sparsity 63%，得到 1850 pairs/head。

| Layout | Pairs/head | PV mass ↑ | PV output L2 ↓ | PV cosine ↑ |
|---|---:|---:|---:|---:|
| frame-major 1D | 1849 | 0.6849 | **0.3484** | **0.9676** |
| compact 2D | 1849 | **0.7105** | 0.3295 | **0.9712** |
| padded 2D | 1850 | 0.6309 | 0.4898 | 0.9453 |
| ST3D-A | 1850 | 0.6327 | 0.4884 | 0.9463 |
| ST3D-B | 1850 | 0.6273 | 0.4910 | 0.9453 |

严格 3D 候选全部明显差于无 per-tile padding 的 1D/compact-2D。

## 结果三：10 帧、全部 16 heads 确认

ball 序列、10 帧、5 个代表 layers、全部 16 heads。1D 为 11449 pairs/head；3D 为 11500 pairs/head（仅 +0.45% 的整数误差）。

| Layout | Pairs/head | Micro-query top-k IoU ↑ | PV mass ↑ | PV output L2 ↓ | PV cosine ↑ |
|---|---:|---:|---:|---:|---:|
| frame-major 1D | 11449 | **0.8827** | 0.6725 | **0.2998** | **0.9705** |
| compact 2D | 11449 | 0.7891 | **0.6950** | 0.3085 | 0.9699 |
| padded 2D | 11500 | 0.7599 | 0.6174 | 0.4174 | 0.9487 |
| ST3D-A | 11500 | 0.8285 | 0.6194 | 0.4168 | 0.9488 |
| ST3D-B | 11500 | 0.8510 | 0.6246 | 0.3962 | 0.9533 |

ST3D-B 相比 ST3D-A 更好，说明让 K64 也跨两个 view 有一定价值；但仍不足以抵消 per-tile padding 引起的预算收缩。

## 结果四：跨类别复验

4 帧、全部 16 heads、compute-matched，报告 PV-oracle output relative L2：

| 类别 | frame-major 1D ↓ | compact 2D ↓ | ST3D-A ↓ | ST3D-B ↓ |
|---|---:|---:|---:|---:|
| apple | **0.3026** | 0.3055 | 0.4369 | 0.4445 |
| hydrant | **0.3852** | 0.4113 | 0.5762 | 0.5614 |
| ball（10 帧） | **0.2998** | 0.3085 | 0.4168 | 0.3962 |

三个类别/设置方向一致，当前结论不是单个 ball 4-frame 样本造成的偶然结果。

## 原因分析

### 1. 37×37 与 8×8 tile 不整除是主矛盾

每帧真实 patch 数为 `37×37=1369`，padded tile grid 为 `40×40=1600`：

```text
padding ratio = 1 - 1369 / 1600 = 14.4375%
```

对于固定 block kernel，padding token 即使被 softmax mask，也仍占物理 Q/K block 槽位。Q、K 两轴共同扩大，因此 attention block grid 的开销近似平方放大。

### 2. 相同 sparse ratio 不是相同计算量

4 帧 nominal 50%：

```text
1D:    43 active Q × 43 kept K = 1849 pairs/head
3D:    50 active Q × 50 kept K = 2500 pairs/head
delta: +35.21%
```

compute-matched 后，3D 每行只能保留 37/100 个 K blocks（63% sparse），因此保留的真实 attention mass 明显下降。

### 3. ST3D 改善了局部一致性，但没有改善全局预算效率

10 帧时，ST3D-B 的 micro-query top-k IoU 为 0.8510，高于 compact-2D 的 0.7891，说明跨帧 Q/K tile 的局部选择更一致；但 1D 仍为 0.8827，而且最终 PV output error 更低。局部拓扑更“规整”不等于相同物理预算下保留更多任务相关信息。

### 4. 这不是 padding mask 数值错误

oracle 对 synthetic K logits 使用 `-inf`，synthetic Q 不计入任何统计，avg pooling 分母只统计真实 patch，max pooling padding 使用 `-inf`。负结果来自固定 block 计算预算，而不是 padding token 误入 softmax。

## 下一版建议

当前方案若要继续，优先级应改为“先消除 padding 的物理成本”，而不是先写 production kernel：

1. **Ragged boundary blocks**：interior 使用规则 8×8 tile，右/下边界使用紧凑 block，并让 selector/kernel 识别 block 内有效 token 数；关键是不要为边界产生额外完整 Q/K blocks。
2. **Compact-2D + frame metadata**：保留已经表现较好的 compact-2D token packing，仅为 block 增加 frame/spatial coverage metadata，在 mask selection 阶段做 same/cross-frame policy，而不强制全网 padded 3D remap。
3. **只对 interior 做 ST3D**：32×32 interior 用 3D tiles，剩余 345 patches/frame 走 compact boundary bucket；必须保证 boundary bucket 数量不超过当前 1D tail budget。
4. **Frame-aware scoring，不做物理 remap**：在当前 1D block 上汇聚 per-frame/per-region draft scores或 overlap prior；已有 sensitivity/view-overlap 路径更接近这一方向。
5. 在任何新 kernel 实现前继续使用本报告的 compute-matched oracle gate；最低要求是多个类别上 PV output L2 不差于 1D，并且 selected physical block pairs 误差小于 1%。

只有上述 gate 通过后，才按顺序进入 FP16 internal-valid mask、full-mask numerical test、CO3Dv2 fast AUC，再决定是否移植到 INT8/FP8。

## 实现与结果文件

- 可逆 layout 原型：[`sparse_vggt/spatiotemporal_layout.py`](../../sparse_vggt/spatiotemporal_layout.py)
- masked 2D dual-pooling 原型：[`sparse_vggt/spatiotemporal_selector.py`](../../sparse_vggt/spatiotemporal_selector.py)
- Stage 0 oracle：[`evaluation/analyze_spatiotemporal_layout_oracle.py`](../../evaluation/analyze_spatiotemporal_layout_oracle.py)
- nominal 4-frame JSON：[`stage0_oracle_small.json`](stage0_oracle_small.json)
- compute-matched 4-frame JSON：[`stage0_oracle_small_compute_matched.json`](stage0_oracle_small_compute_matched.json)
- compute-matched 10-frame/all-head JSON：[`stage0_oracle_10f_allheads_compute_matched.json`](stage0_oracle_10f_allheads_compute_matched.json)
- apple all-head JSON：[`stage0_oracle_4f_allheads_apple_compute_matched.json`](stage0_oracle_4f_allheads_apple_compute_matched.json)
- hydrant all-head JSON：[`stage0_oracle_4f_allheads_hydrant_compute_matched.json`](stage0_oracle_4f_allheads_hydrant_compute_matched.json)
- layout 测试：[`tests/test_spatiotemporal_layout.py`](../../tests/test_spatiotemporal_layout.py)
- selector 测试：[`tests/test_spatiotemporal_selector.py`](../../tests/test_spatiotemporal_selector.py)
- oracle/budget 测试：[`tests/test_spatiotemporal_oracle.py`](../../tests/test_spatiotemporal_oracle.py)

## 复现命令

在 `/home/pzz/sparsevggt` 下：

```bash
export CUDA_HOME=/usr/local/cuda-12.8
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/extras/CUPTI/lib64:/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}

/home/pzz/miniforge3/envs/sparsevggt/bin/python \
  -m evaluation.analyze_spatiotemporal_layout_oracle \
  --sample-root /home/pzz/data/CO3Dv2_sample \
  --category ball \
  --num-frames 10 \
  --layers 0,6,12,18,23 \
  --heads 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15 \
  --sparse-ratio 0.5 \
  --compute-matched \
  --output results/spatiotemporal_3d/stage0_oracle_10f_allheads_compute_matched.json
```

回归测试：

```bash
CUDA_VISIBLE_DEVICES='' /home/pzz/miniforge3/envs/sparsevggt/bin/python \
  -m unittest discover -s tests -q
```

## 验证

- layout round-trip、奇数 frame、边界 padding、avg/max padding exclusion、draft shape、oracle budget 均有独立单元测试；
- 新模块没有被 production `sparse_vggt/integration`、backend 或 kernel import；
- 本轮未执行 sparse CO3Dv2 AUC/latency，因为 Stage 0 exact-dense oracle 已未通过相同计算量 gate。
