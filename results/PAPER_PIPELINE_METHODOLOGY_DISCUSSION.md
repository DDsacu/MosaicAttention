# SparseVGGT Model Pipeline 与 Paper Methodology 讨论稿

> 更新时间：2026-09-04  
> 用途：与负责论文方法、符号和公式推导的同学对齐当前实现、证据边界和候选 paper story。  
> 原则：明确区分代码已经实现的内容、实验观察、可在假设下推导的理论解释，以及尚未完成的工作。

## 0. 核心判断

1. VGGT point head 并不把 token 离散为 3D voxel 或 point bin。它先把 patch token 恢复成二维 patch grid，再通过 DPT 多尺度解码器上采样到像素网格，最后为每个像素直接回归连续的三维坐标。
2. 当前 Conditional-Dual calibrator 使用 Avg/Max rank、entropy、frame count 和 grid size 等输入，但“特征被输入模型”不等于“这些特征已被证明有效”。尤其是当前 `frame_nums/frame_size` 只进入公共加性项，在 all-head Top-K 下会被排序的平移不变性抵消，不能直接改变最终 mask。
3. sensitivity-driven allocation 来自对单个 global-attention layer 的受控稀疏干预，不是观察 attention pattern 后手工指定；但当前 sensitivity 到 `[0.3,0.7]` sparsity ratio 的 rank-linear 映射仍是启发式近似，不能称为理论最优分配。
4. 当前项目最自然的统一方法是：任务敏感度负责“每层保留多少”，Conditional-Dual selector 负责“每层保留哪些 head/block”，mixed-precision kernel 负责“怎样低成本执行”。三者可以统一成带精度、延迟和安全约束的分层资源分配问题。

---

## 1. 符号

| 符号 | 含义 |
|---|---|
| `B` | batch size |
| `F` | 输入帧数 |
| `H,W` | 模型输入图像分辨率 |
| `H_p,W_p` | patch grid 高和宽，`H/14,W/14` |
| `P` | 每帧 patch 数量，`H_p W_p` |
| `C` | token embedding dimension，VGGT-1B 中为 1024 |
| `N_h` | attention head 数量，当前为 16 |
| `d` | head dimension，当前为 64 |
| `I_i,J_j` | 第 `i` 个 Q block 和第 `j` 个 K block 对应的 token 集合 |
| `rho_l` | 第 `l` 个 global-attention layer 的 sparsity ratio |
| `M_lhij` | layer/head/Q-block/K-block 对应的 binary mask |
| `K_l` | 第 `l` 层允许保留的 block-pair budget |
| `p_l` | 第 `l` 层使用的数值精度配置 |

---

## 2. VGGT 完整模型 Pipeline

### 2.1 输入和 patch token

输入图像序列为：

$$
X\in\mathbb{R}^{B\times F\times3\times H\times W}.
$$

VGGT 默认 patch size 为 14。以 `518x518` 输入为例：

$$
H_p=W_p=518/14=37,\qquad P=37\times37=1369.
$$

每帧还包含 1 个 camera token 和 4 个 register token，因此每帧 token sequence 为：

$$
Z_f=[z_f^{cam},z_f^{reg},z_f^{patch}]
\in\mathbb{R}^{(5+P)\times C}.
$$

代码入口：

- `vggt/models/aggregator.py`：图像 normalization、patch embedding、camera/register token 拼接；
- `patch_start_idx=5`：prediction head 从该位置开始读取 patch tokens。

### 2.2 Alternating attention

Aggregator 交替执行：

```text
Frame Attention -> Global Attention -> Frame Attention -> Global Attention -> ...
```

一共有 24 组 frame/global blocks。

Frame attention 将每帧独立作为一个 batch：

$$
[B,F,P,C]\rightarrow[BF,P,C].
$$

Global attention 把所有帧 token 合并为一条序列：

$$
[B,F,P,C]\rightarrow[B,FP,C].
$$

因此 dense global attention 的主要复杂度为：

$$
O\left(N_h(FP)^2d\right).
$$

帧数增加时，global attention 的 QK/PV 工作量近似二次增长，这正是 SparseVGGT 的目标瓶颈。

### 2.3 Multi-level aggregated features

Aggregator 保存第 4、11、17、23 层的中间输出，并拼接对应的 frame/global feature：

$$
Z_l^{out}=\operatorname{Concat}
\left(Z_l^{frame},Z_l^{global}\right)
\in\mathbb{R}^{B\times F\times(P+5)\times2C}.
$$

这些 feature 同时供 camera、depth、point 和 tracking heads 使用。

### 2.4 当前 SparseVGGT 替换边界

项目只替换 24 个 global-attention module 的 forward：

- 保持原 frame attention；
- 保持原 MLP、residual 和 normalization；
- 保持原 camera/depth/point/track heads；
- 保持 checkpoint 权重结构；
- selector 与 sparse execution backend 解耦。

当前一层 sparse global attention 的数据流为：

```text
input tokens
  -> QKV projection
  -> Q/K normalization
  -> 2D RoPE
  -> split special tokens and patch tokens
  -> Dual Avg/Max DraftMaps
  -> heuristic Dual priority or frozen calibrated score
  -> sensitivity schedule provides layer budget
  -> all-head shared safe exact Top-K
  -> binary block mask
  -> FP16 / INT8-FP16 / INT8-FP8 sparse backend
  -> unpack patch output
  -> merge dense special-query output
  -> original output projection
```

### 2.5 Special-token 和数值安全约束

当前实现不是对所有 token 统一稀疏：

1. special query 对完整 K/V 执行 dense attention；
2. 含 special key 的 block 强制保留；
3. 每个 `(head, query block)` 至少保留一个 patch-key block；
4. 剩余 budget 才允许在全部 head/query rows 之间共享。

安全选择可以写成：

$$
M_l^*=\arg\max_{M_l}\sum_{h,i,j}M_{l,hij}\hat u_{l,hij},
$$

subject to：

$$
\sum_{h,i,j}M_{l,hij}=K_l,
$$

$$
\sum_jM_{l,hij}\ge1,\quad\forall h,i,
$$

并强制保留所有 special-key blocks。最后一个约束用于避免空 softmax row 和非有限输出，不是可选 heuristic。

---

## 3. Prediction Head：token sequence 怎样得到 point cloud

### 3.1 结论：不是 3D 离散化

Point head 不执行：

- voxelization；
- 3D bin classification；
- 显式 triangulation；
- 从有限三维候选中分类。

它执行的是：

```text
patch tokens
  -> 恢复二维 patch grid
  -> DPT multi-scale decoding
  -> 上采样到像素网格
  -> 每个像素直接回归连续 XYZ + confidence
```

因此，离散的是二维 patch/pixel 索引，连续的是每个像素对应的三维坐标。

### 3.2 从 token sequence 恢复二维 grid

DPTHead 使用 `aggregated_tokens_list` 中的第 4、11、17、23 层。对每一层先删除 special tokens：

$$
Z_l^{patch}=Z_l[:,:,5:].
$$

patch embedding 的 token 顺序是二维图像的 raster order：

$$
p=yW_p+x.
$$

因此可以 reshape：

$$
[B,F,P,2C]
\rightarrow
[BF,2C,H_p,W_p].
$$

这个 reshape 是从 sequence 到 spatial grid 的关键，不涉及三维空间离散化。

### 3.3 DPT 多尺度解码

四层 feature 分别经过：

- LayerNorm；
- `1x1` convolution projection；
- 4x、2x、1x、0.5x 尺度变换；
- RefineNet 自顶向下融合；
- bilinear interpolation 到输入图像分辨率；
- 最后的 convolution head。

即：

$$
\{Z_4,Z_{11},Z_{17},Z_{23}\}
\xrightarrow{\Phi_{DPT}}
O\in\mathbb{R}^{BF\times4\times H\times W}.
$$

前三个 channel 为未经激活的三维坐标 `u`，第四个 channel 为 confidence logit。

### 3.4 连续坐标回归

Point head 使用逐元素 inverse-log activation：

$$
p_{xy}=\operatorname{sign}(u_{xy})
\left(\exp(|u_{xy}|)-1\right).
$$

置信度为：

$$
c_{xy}=1+\exp(\hat c_{xy}).
$$

最终输出：

$$
P\in\mathbb{R}^{B\times F\times H\times W\times3}.
$$

每个二维像素对应一个连续 world-space point：

$$
\mathcal P_f=\{p_{f,y,x}\mid y=1\ldots H,\ x=1\ldots W\}.
$$

Visualization 中的 confidence filtering、下采样和 GLB 构建属于后处理，不是 prediction head 的离散化过程。

### 3.5 Sparse attention 为什么会影响 point cloud

Sparse global attention 不直接删除最终点，而是改变 DPT 使用的跨帧 patch representation：

$$
M_l\rightarrow Y_l^{sparse}\rightarrow Z_{4,11,17,23}^{patch}
\rightarrow\Phi_{DPT}\rightarrow\mathcal P.
$$

因此 block-selection error 会传播为：

- 跨帧 correspondence feature 偏差；
- depth/scale inconsistency；
- point coordinate 偏移；
- confidence 分布变化。

---

## 4. Dual Draft Attention

### 4.1 Avg 分支

对于 layer `l`、head `h`、Q block `I_i` 和 K block `J_j`：

$$
\bar q_{lhi}=\frac1{|I_i|}\sum_{t\in I_i}q_{lht},
$$

$$
\bar k_{lhj}=\frac1{|J_j|}\sum_{s\in J_j}k_{lhs},
$$

$$
A^{avg}_{lhij}=\operatorname{softmax}_j
\left(\frac{\bar q_{lhi}^T\bar k_{lhj}}{\sqrt d}\right).
$$

Avg descriptor 表达区域整体相关性，但可能稀释 block 内少数显著 token。

### 4.2 Max 分支

Max 分支对 token 维执行 channel-wise maximum：

$$
q^{max}_{lhi,c}=\max_{t\in I_i}q_{lht,c},
$$

$$
k^{max}_{lhj,c}=\max_{s\in J_j}k_{lhs,c},
$$

$$
A^{max}_{lhij}=\operatorname{softmax}_j
\left(\frac{(q^{max}_{lhi})^Tk^{max}_{lhj}}{\sqrt d}\right).
$$

Max descriptor 用于补充局部显著响应，但它不是 tile 内真实最大 QK logit，也不是严格上界。

两张 DraftMap 都具有：

$$
[B,N_h,Q_b,K_b].
$$

### 4.3 首先澄清：Pooling 的对象是什么

当前方法不是先计算完整的 token-level attention matrix 再对 attention 做 pooling。它执行的是：

```text
normalized + RoPE Q/K
  -> 删除 special tokens，只保留 patch Q/K
  -> 分别对 Q block 和 K block 聚合成 descriptor
  -> descriptor QK^T / sqrt(d)
  -> 在 K-block 维做 softmax
  -> 低分辨率 DraftMap
```

因此 Avg/Max pooling 的对象是每个 head 的 **Q/K token vector**，不是 `V`，也不是已经形成的完整 attention matrix。相关入口是：

- `sparse_vggt/integration/attention.py:100-120`：Q/K norm、RoPE 和 patch/special token 分离；
- `sparse_vggt/selector.py:55-114`：稳定一维 Avg/Max pooling；
- `sparse_vggt/anemoi_ragged_2d.py:178-225`：RaggedCalib 的 valid-aware 二维 region pooling。

设一个 Q block 为 $I_i$、K block 为 $J_j$。Avg 分支具有一个有用的精确等式：

$$
\bar q_i^T\bar k_j
=\frac{1}{|I_i||J_j|}
\sum_{t\in I_i}\sum_{s\in J_j}q_t^Tk_s.
$$

也就是说，在 softmax 之前，Avg descriptor 的点积正好等于该 block 内所有 token-pair QK logit 的均值。它是区域整体相关性的低频近似。

Max 分支没有对应等式，因为每个 channel 的最大值可能来自不同 token：

$$
(q_i^{max})_c=\max_{t\in I_i}q_{t,c}.
$$

所以 $q_i^{max}$ 可能不是任何一个真实 token 的 Q vector，$(q_i^{max})^Tk_j^{max}$ 也不等于 $\max_{t,s}q_t^Tk_s$。它应被理解为补充 Avg 的显著通道探测器，而不是严格的最大 attention 或数学上界。

### 4.4 稳定版 frame-major 1D pooling 的代码实现

稳定一维路径接收：

$$
Q,K\in\mathbb{R}^{B\times N_h\times T_p\times d},
$$

其中 $T_p=F H_pW_p$，special tokens 已经通过 `get_patch_tokens()` 移除。`predict_block_probabilities()` 的执行步骤如下。

#### Step 1：把 head 合入 batch，并把 token 维放到 Pool1d 最后一维

代码：

```python
query_channels_first = query.reshape(B * N_h, T_p, d).transpose(1, 2)
key_channels_first = key.reshape(B * N_h, T_p, d).transpose(1, 2)
```

形状变为：

$$
[B N_h,d,T_p].
$$

这意味着 pooling 对每个样本、每个 head、每个 channel 独立执行；不同 head 的 Q/K 不会在 pooling 阶段混合。

#### Step 2：沿展平 token sequence 做非重叠 pooling

当前 sparse kernel 的 block contract 是 Q128/K64，所以：

```python
pooled_query = pool(query_channels_first, kernel_size=128, ceil_mode=True)
pooled_key = pool(key_channels_first, kernel_size=64, ceil_mode=True)
```

代码未显式给出 `stride`，PyTorch 默认 `stride=kernel_size`，因此窗口不重叠。`ceil_mode=True` 让最后不足 128/64 个 token 的尾块仍产生一个 descriptor。

Avg 模式选择 `F.avg_pool1d`：

$$
\widehat Q^{avg}_{bhi,:}
=\frac{1}{|I_i|}\sum_{t\in I_i}Q_{bht,:}.
$$

Max 模式选择 `F.max_pool1d`：

$$
\widehat Q^{max}_{bhi,c}
=\max_{t\in I_i}Q_{bht,c}.
$$

K 使用完全相同的方法，只是 block size 为 64。输出形状分别为：

$$
\widehat Q\in\mathbb{R}^{B\times N_h\times\lceil T_p/128\rceil\times d},
\qquad
\widehat K\in\mathbb{R}^{B\times N_h\times\lceil T_p/64\rceil\times d}.
$$

#### Step 3：计算低分辨率 QK 和 DraftMap

代码重新拆出 batch/head 后执行：

```python
logits = pooled_query @ pooled_key.transpose(-1, -2) / sqrt(d)
probabilities = softmax(logits, dim=-1)
```

得到：

$$
A^{draft}\in
\mathbb{R}^{B\times N_h\times\lceil T_p/128\rceil\times\lceil T_p/64\rceil}.
$$

`predict_dual_block_probabilities()` 对同一份 patch Q/K 调用两次上述函数：第一次固定为 `avg`，第二次默认为 `max`，两张图保持分离并返回。它们是两个并行分支，并不是“先 Avg 再 Max”或“先 Max 再 Avg”的二级 pooling。项目中虽然保留了 `max_avg/avg_max` 的层级 pooling 消融实现，但它不属于当前 RaggedCalib 主方法。

#### 1D 路径的局限

token 顺序是：

```text
frame 0 raster patches -> frame 1 raster patches -> ... -> frame F-1
```

固定长度的连续 128/64 token block 不理解二维坐标。因此 block 可以跨图像行；当单帧 patch 数不能整除 block size 时，也可能跨越帧边界。这是 Ragged-2D layout 要解决的问题。

### 4.5 RaggedCalib 的 Ragged-2D pooling 实现

RaggedCalib 使用 `anemoi_ragged_2d_calibrated` layout。这里的“2D pooling”不是对规则矩形窗口调用 `F.avg_pool2d/F.max_pool2d`，而是：

1. 在每帧 $H_p\times W_p$ patch grid 上构造二维连通区域；
2. 每个区域最多包含 128 个真实 patch token；
3. 区域数量固定为 $R_f=\lceil H_pW_p/128\rceil$；
4. 各区域真实 token 数尽量均衡，只相差至多 1；
5. 每帧独立 partition，因此 region 不会跨帧；
6. 通过 index packing 把不规则 region 放入固定容量的 Q128 physical slots。

partition 由 Anemoi 的 `make_ragged_2d_partition()` 生成。它搜索连通的 serpentine/band partition，并按 perimeter、bounding-box waste、spatial moment 和 aspect-ratio error 选择较紧凑的区域。SparseVGGT 在 `build_anemoi_ragged_2d_layout()` 中把同一份单帧 partition 复制到全部帧，并记录：

- `packed_to_original`：physical slot 对应哪个原始 raster token；
- `slot_valid`：该 slot 是真实 token 还是内部 padding；
- `valid_counts`：每个 Q128 region 的真实 token 数；
- `original_to_packed`：attention 输出恢复到原 raster 顺序的 inverse mapping。

#### Step 1：将 raster token 按二维 region gather

`layout.pack(tensor)` 创建零初始化的 physical tensor，只把真实 token gather 到 `slot_valid=True` 的位置：

$$
[B,N_h,FH_pW_p,d]
\rightarrow
[B,N_h,R,128,d],
$$

其中 $R=F R_f$。padding 只为满足 Q128 kernel 的物理形状存在，不属于逻辑 region。

#### Step 2：valid-aware Average pooling

`_pool_regions(..., maximum=False)` 显式执行：

```python
result = (blocked.float() * valid).sum(dim=-2) / valid_counts
```

即：

$$
\widehat q^{avg}_{r}
=\frac{\sum_{u=1}^{128}m_{ru}q_{ru}}
       {\sum_{u=1}^{128}m_{ru}},
$$

其中 $m_{ru}\in\{0,1\}$ 是 `slot_valid`。分母使用真实 token 数而不是固定的 128，因此内部 padding 不会压低均值。计算前通过 `.float()` 转为 FP32。

#### Step 3：valid-aware Max pooling

`_pool_regions(..., maximum=True)` 执行：

```python
result = blocked.float().masked_fill(~valid, -inf).amax(dim=-2)
```

即无效 slot 在每个 channel 上先被设为 $-\infty$，再对 128 个 physical slots 求最大值。这样 padding 中的零不会错误战胜真实的负值。代码还检查结果是否全部 finite，以捕获空 region 或错误 layout。

Q 和 K 分别进行 Avg 与 Max pooling：

```text
Q -> q_mean, q_max : [B, N_h, R, d]
K -> k_mean, k_max : [B, N_h, R, d]
```

随后形成两张逻辑 region-level DraftMap：

$$
A^{avg}=\operatorname{softmax}
\left(\widehat Q^{avg}(\widehat K^{avg})^T/\sqrt d\right),
$$

$$
A^{max}=\operatorname{softmax}
\left(\widehat Q^{max}(\widehat K^{max})^T/\sqrt d\right),
$$

形状均为：

$$
[B,N_h,R,R].
$$

#### Step 4：从逻辑 K128 region 映射到物理 K64 block

当前 sparse FP16 kernel 使用 Q128/K64，而 ragged partition 的逻辑 region 容量是 128。`expand_region_scores_to_k64()` 因此在 K 维执行：

```python
scores.repeat_interleave(2, dim=-1)
```

得到：

$$
[B,N_h,R,R]\rightarrow[B,N_h,R,2R].
$$

这表示每个逻辑 K128 region 被拆成两个物理 K64 block，两个 K64 子块暂时继承同一个 region score。需要明确：当前实现并没有分别对两个 K64 half 计算独立的 K descriptor；这是 layout 与 Q128/K64 kernel 对接时的近似，也是后续可继续优化 selector resolution 的位置。

`physical_k64_counts` 会分别记录两个 K64 half 的有效 token 数。没有真实 token 的物理 K block 会在 mask selection 前被设为 $-\infty$。

### 4.6 以 10 帧、518×518 输入为例的 shape

VGGT patch size 为 14，因此每帧 patch grid 为：

$$
37\times37=1369\text{ patches}.
$$

10 帧共有 $T_p=13690$ 个 patch tokens。

| 路径 | Q blocks | K blocks | 每个 head 的 DraftMap |
|---|---:|---:|---:|
| frame-major 1D | $\lceil13690/128\rceil=107$ | $\lceil13690/64\rceil=214$ | `107 × 214` |
| ragged-2D logical | $10\lceil1369/128\rceil=110$ | 110 个 K128 regions | `110 × 110` |
| ragged-2D physical | 110 个 Q128 regions | $2\times110=220$ 个 K64 blocks | `110 × 220` |

对 `[B=1,N_h=16]`，最终用于 calibrator/mask 的 ragged DraftMap shape 是 `[1,16,110,220]`。

每帧 1369 个 token 被分成 11 个 region，每个 region 含 124 或 125 个真实 token；physical packing 为每帧 `11×128=1408` slots。padding 只存在于各 region 尾部，并由 `slot_valid/valid_counts` 排除。

### 4.7 DraftMap 如何进入 calibrator 和真实 sparse attention

RaggedCalib 的完整调用链是：

```text
attention.py
  -> q_norm/k_norm + RoPE
  -> get_patch_tokens()
  -> build/resolve AnemoiRagged2DLayout
  -> predict_anemoi_ragged_dual_probabilities()
       -> _pool_regions(avg) for Q/K
       -> _pool_regions(max) for Q/K
       -> two region-level softmax DraftMaps
  -> expand_region_scores_to_k64()
  -> predict_calibrated_dual_scores()
       -> Dual rank/area/agreement/context features
       -> frozen ConditionalDualCalibrator.predict()
  -> resolve_anemoi_ragged_2d_mask()
       -> match stable-1D reference block-pair budget
       -> all_heads_global_safe exact Top-K
       -> append forced special-token K blocks
  -> FP16 block-sparse attention on packed original Q/K/V
  -> layout.unpack() restores raster token order
```

关键边界如下：

1. **Pooling 只决定选哪些 block。** Sparse kernel 计算被选 block 时使用原始、未被 pooling 的 token-level Q/K/V。
2. **V 不参与 Avg/Max DraftMap。** V 只在真实 PV 阶段使用；dense-teacher calibration 在离线拟合目标时才读取 V utility。
3. **special query 单独走 dense SDPA。** patch-query 对 special-key block 的连接在 mask 中被强制保留，special tokens 不参加 ragged Avg/Max pooling。
4. **Calibrator 层不再执行普通 Dual vote fusion。** Avg/Max DraftMap 被转换成 7 维 block features 和 context，由 frozen calibrator 输出一张 score map；随后直接做 safe exact Top-K。
5. **不同 head 在 pooling 阶段始终独立。** 跨 head 只发生在最终 `all_heads_global_safe` 预算排序；calibrator 使用 row/head rank 和 head bias，使不同 head 的 score 更适合放在同一排序空间，但其跨分布泛化仍需 held-out calibration 实验验证。
6. **当前 2D 路径是 FP32 selector + FP16 sparse attention。** `_pool_regions()` 显式 `.float()`；配置检查要求 `anemoi_ragged_2d_calibrated` 使用 `fp16_sparse`，尚未接入 INT8-QK/FP8-PV ragged kernel。

### 4.8 Average 与 Max 分支各自保留和丢失的信息

| 分支 | 主要保留 | 主要风险 | 在方法中的角色 |
|---|---|---|---|
| Average | region 的整体方向、平均 token-pair logit | 少数强 correspondence 被均值稀释 | 稳定的区域相关性基线 |
| Max | 各 channel 的峰值激活 | descriptor 可能由多个 token 拼接；对异常峰值敏感 | 找回 Avg 漏掉的局部显著证据 |

因此 Dual 的核心不是声称某个 pooling 普遍更准确，而是利用两种归纳偏置的互补性。普通 Dual 用 consensus/XOR 显式编码互补关系；RaggedCalib 则通过离线 dense teacher 学习，在给定 layer/head/input context 下怎样组合这两路 rank evidence。

### 4.9 未校准层的 consensus/disagreement

Avg/Max 分支分别在相同预算下得到：

$$
M^{avg},M^{max}.
$$

定义投票：

$$
v_{hij}=M^{avg}_{hij}+M^{max}_{hij}.
$$

| vote | 含义 | 优先级 |
|---:|---|---:|
| 2 | consensus | 最高 |
| 1 | disagreement/XOR | 中间 |
| 0 | both reject | 最低 |

同一 vote group 内使用 Avg/Max row percentile rank 的均值打破并列，然后通过 exact Top-K 填满固定预算。

`intersection` 和 `union` 仅用于消融，因为它们不能保持相同的计算预算。

### 4.10 校准层的实际行为

校准层并不是在最终 Dual consensus mask 上继续加权，而是：

```text
Avg DraftMap + Max DraftMap
  -> Dual block features
  -> frozen Conditional-Dual calibrator
  -> one calibrated score map
  -> safe all-head exact Top-K
```

因此论文中更准确的名称是 **Conditional-Dual score calibration**。只有 profile 未覆盖的层继续使用显式 consensus/XOR priority。

---

## 5. Conditional-Dual Calibrator

### 5.1 Dense-teacher block utility

Dense teacher 对 block `(h,i,j)` 的 PV utility 定义为：

$$
u_{hij}=\frac1{|I_i|}\sum_{t\in I_i}
\left\|\sum_{s\in J_j}A^{dense}_{hts}V_{hs}\right\|_2.
$$

它衡量一个 K block 对 dense attention output 的真实贡献，而不只是 attention probability mass。

所有有效的 `head x query block x key block` 被联合转换为 global percentile rank：

$$
y_{hij}=\operatorname{GlobalRank}(u_{hij}).
$$

该 target 与 production 的 all-head shared budget 对齐。

### 5.2 Block features

每个 block 使用 7 维特征：

$$
f_{hij}=
[r^{avg,row},r^{max,row},r^{avg,head},r^{max,head},
1-|r^{avg,row}-r^{max,row}|,
r^{avg,row}r^{max,row},a_j].
$$

分别表示：

1. Avg row percentile rank；
2. Max row percentile rank；
3. Avg head ECDF；
4. Max head ECDF；
5. Avg/Max agreement；
6. rank product；
7. valid area ratio。

### 5.3 Input/head context

每个 sample/head 使用 11 维 context：

$$
c_h=[
\log F,H_p,W_p,\log(W_p/H_p),
q_{fill},k_{fill},
E_{avg},E_{max},D_{rank},T_{avg},T_{max}
].
$$

其中：

- `E_avg/E_max`：normalized entropy；
- `D_rank`：Avg/Max rank disagreement；
- `T_avg/T_max`：top-10% mass；
- `q_fill/k_fill`：ragged region 的有效 token 占比。

### 5.4 当前预测函数

当前 calibrator 是带 block/context interaction 和 head identity 的 ridge regressor：

$$
\hat u_{hij}=w_f^Tf_{hij}+w_c^Tc_h
+f_{hij}^TWc_h^{dyn}+\beta_h+b,
$$

其中只有 distribution context 进入交互项：

$$
c_h^{dyn}=[E_{avg},E_{max},D_{rank},T_{avg},T_{max}].
$$

拟合目标为：

$$
\min_{\theta}
\sum_n\left(g_\theta(f_n,c_n,h_n)-y_n\right)^2
+\lambda\|\theta\|_2^2.
$$

VGGT backbone 和 prediction heads 全部冻结；dense Q/K/V 只在离线 calibration 阶段构造 teacher target。正式推理只加载冻结后的线性参数。因此它应称为 **post-training calibration**，而不是完全 training-free。

---

## 6. Calibrator 特征依赖：当前能证明与不能证明的内容

### 6.1 Avg/Max rank 的直接作用

Avg/Max row rank 和 head ECDF 是 block-level features。只要对应权重或 interaction 非零，它们就直接改变不同 block 的 score difference：

$$
\hat u_{hij}-\hat u_{hi'j'}.
$$

但是 fitted coefficient 非零仍不能单独证明该特征有泛化价值，因为特征之间存在相关性；需要 held-out feature ablation 或 permutation test。

### 6.2 Distribution context 的作用

Entropy、rank disagreement、top-mass：

- 在不同 head 之间数值不同；
- 加性项可以移动不同 head 的整体 score；
- interaction 可以改变同一个 head 内部的 block ordering。

因此它们在结构上确实能够实现 input-conditioned head/block selection。

### 6.3 Frame number 和 frame size 的关键边界

当前 `log_frames/grid_height/grid_width/aspect_ratio/q_fill/k_fill` 对同一个样本内所有 head/block 相同，而且没有进入 interaction term。它们只能贡献一个公共常数：

$$
\hat u'_{hij}=\hat u_{hij}+g(F,H_p,W_p).
$$

但 Top-K 对整体平移不变：

$$
\operatorname{TopK}(\hat u+c)=\operatorname{TopK}(\hat u).
$$

因此当前 production mask 对这些显式 geometry context 项具有排序不变性。

严格地说，当前只能声称：

> 帧数和分辨率会改变 DraftMap shape、score distribution、entropy、top-mass、rank disagreement 和 ragged valid counts，从而间接改变 mask。

不能声称：

> 当前 calibrator 已直接学习到根据 frame number 或 frame size 改变 block ranking。

### 6.4 让 geometry context 真正参与排序

需要把选定的 geometry context 加入交互项，例如：

$$
f_{hij}\otimes
[\log F,\log H_p,\log W_p,\log(W_p/H_p),q_{fill},k_{fill}].
$$

不建议直接无选择地扩大模型；应先做 nested ablation，证明 geometry interaction 在 held-out frame count/resolution 上有增益。

### 6.5 建议的证明实验

| 模型 | 输入特征 |
|---|---|
| M0 | Avg/Max row rank |
| M1 | M0 + head ECDF + head identity |
| M2 | M1 + entropy/disagreement/top-mass |
| M3 | M2 + distribution interaction |
| M4 | M3 + frame/grid interaction |

所有模型在相同 calibration split、相同有效 token-pair budget 下比较：

- global Spearman/Kendall correlation；
- NDCG@K；
- oracle Top-K recall/IoU；
- retained dense PV mass；
- sparse-output relative L2；
- camera/depth/point 下游指标；
- category-stratified bootstrap 95% confidence interval；
- context permutation test；
- F4/F8/F10/F16 和不同 resolution 的外推结果。

有说服力的证据应是：加入某组 context 后 held-out 指标稳定提高，随机打乱该组 context 后收益消失，而不是只展示某个 fitted weight 非零。

---

## 7. Sensitivity-driven Layer Sparsity

### 7.1 当前 sensitivity 定义

对每个 global-attention layer `l` 做受控干预：

- 只将第 `l` 层稀疏到 `rho_0=0.5`；
- 其余 23 层保持原 dense forward；
- 比较 dense 与干预模型的最终 pose encoding。

定义：

$$
S_l=\mathbb E_{x\sim\mathcal D_{cal}}
\left[
\frac{
\|g_{pose}(f^{(l,\rho_0)}(x))-g_{pose}(f^{dense}(x))\|_2
}{
\|g_{pose}(f^{dense}(x))\|_2+\epsilon
}
\right].
$$

该指标来自对模型计算图的 controlled intervention，因此不是通过 attention-map pattern 猜测层重要性。

更准确的名称是：

> perturbation-derived task sensitivity

### 7.2 当前 sparsity 映射

将 sensitivity 的 layer rank 标准化：

$$
z_l=2\frac{\operatorname{rank}(S_l)}{L-1}-1.
$$

构造初始 ratio：

$$
\tilde\rho_l=\bar\rho-\alpha z_l.
$$

随后投影到可行集合：

$$
\mathcal C=\left\{\rho:\frac1L\sum_l\rho_l=\bar\rho,
\rho_{min}\le\rho_l\le\rho_{max}\right\},
$$

$$
\rho^*=\arg\min_{\rho\in\mathcal C}
\|\rho-\tilde\rho\|_2^2.
$$

当前配置为：

$$
\bar\rho=0.5,\qquad
\rho_{min}=0.3,\qquad
\rho_{max}=0.7,\qquad
\alpha=0.2.
$$

最后通过 integer removal-budget projection 保证整网实际 global sparsity 达到 exact target。

### 7.3 当前证据

在完整 CO3Dv2 camera evaluation、相同 exact 50% sparsity 下：

| Schedule | AUC@3 | AUC@5 | AUC@15 | AUC@30 |
|---|---:|---:|---:|---:|
| Concentration-driven | 34.40 | 51.81 | 77.62 | 86.56 |
| Sensitivity-driven | **40.53** | **56.91** | **80.01** | **87.93** |
| 提升 | **+6.13** | **+5.10** | **+2.39** | **+1.37** |

Sensitivity 与 concentration layer ranking 的 Spearman correlation 只有约 0.245，说明“attention map 容易压缩”和“该层对最终 camera task 重要”不是同一概念。

### 7.4 当前仍属于 heuristic 的部分

- 每层只在 `rho_0=0.5` 测一个 operating point；
- 使用 sensitivity rank，而不是原始损失幅度；
- amplitude=0.2 和 `[0.3,0.7]` 是经验超参数；
- 忽略 layer-layer interaction；
- calibration target 是 pose encoding relative L2，而不是最终 pose AUC 或 GT task loss；
- 当前 schedule 是 camera-specific，不能直接声称适用于 depth/point。

因此论文不应写：

> We derive the optimal layer-wise sparsity.

应写：

> We estimate layer-wise task sensitivity through controlled sparse interventions and construct a budget-preserving non-uniform schedule.

### 7.5 具有优化依据的下一版

对每层测量多个稀疏率：

$$
\rho\in\{0.1,0.25,0.5,0.75\},
$$

构建任务损失曲线：

$$
D_l(\rho)=\mathbb E[
\mathcal L_{task}(f^{(l,\rho)}(x),y)
-\mathcal L_{task}(f^{dense}(x),y)].
$$

同时测量不同 precision 下的 latency/cost：

$$
C_l(\rho,p).
$$

求解：

$$
\min_{\{\rho_l,p_l\}}
\sum_l\widehat D_l(\rho_l,p_l)
$$

subject to：

$$
\sum_lC_l(\rho_l,p_l)\le B_{latency},
$$

$$
\rho_{min}\le\rho_l\le\rho_{max}.
$$

在可分、连续和凸近似下，KKT 条件为：

$$
\frac{\partial D_l/\partial\rho_l}
{-\partial C_l/\partial\rho_l}=\lambda.
$$

含义是：所有没有触及上下界的 layer 应具有相同的“每节省一单位计算所造成的边际任务损失”。当前 rank schedule 可作为该优化的低成本初始化。

验证时应比较：

- uniform schedule；
- random matched schedules；
- concentration schedule；
- 当前 rank-sensitivity schedule；
- marginal-utility optimized schedule。

还应测量少量相邻层或关键层 pair 的联合干预，以检查可分离假设：

$$
\Gamma_{lm}=D_{lm}(\rho_l,\rho_m)-D_l(\rho_l)-D_m(\rho_m).
$$

若 `Gamma_lm` 相对单层损失较小，才可以为 additive layer-cost model 提供证据。

---

## 8. 统一 Paper Methodology

### 8.1 Layer level：每层保留多少

$$
\rho_l=\text{layer sparsity ratio}.
$$

当前由离线 task sensitivity 静态确定，未来由 task distortion/latency curve 联合优化。

### 8.2 Head/block level：每层保留哪些

$$
M_{l,hij}(x)\in\{0,1\}.
$$

当前输入的 Dual DraftMaps 和 context 生成 block utility：

$$
\hat u_{l,hij}(x)=g_{\theta_l}
\left(A^{avg}_{l,hij},A^{max}_{l,hij},c_l(x),h\right).
$$

然后在 exact budget 和 row-safety 下选择 mask：

$$
M_l^*=\arg\max_{M_l\in\mathcal F(K_l)}
\langle M_l,\hat u_l\rangle.
$$

### 8.3 Precision level：保留 block 怎样执行

$$
p_l\in\{
\mathrm{FP16/FP16},
\mathrm{INT8/FP16},
\mathrm{INT8/FP8}
\}.
$$

当前 mixed precision 主要作为整条 backend 配置切换；尚未完成逐层 precision 自动分配。

### 8.4 统一目标

对 camera、depth、point/reconstruction 等任务 `t`：

$$
\min_{\rho,p,M(\cdot)}
\mathbb E_{(x,y)}
\left[
\sum_t\lambda_t
\mathcal L_t(f(x;\rho,p,M(x)),y_t)
\right]
$$

subject to：

$$
\mathbb E[T(x;\rho,p,M)]\le T_{max},
$$

$$
\mathbb E[\operatorname{Mem}(x;\rho,p,M)]\le M_{max},
$$

$$
M\in\mathcal F_{budget,safe}.
$$

该目标把“每层删多少、每层删哪些、保留块用什么精度”统一起来。

---

## 9. 1D、2D Calibrated 和 Mixed Precision 的关系

### 9.1 Stable 1D

- patch token 维持 frame-major raster sequence；
- Q128/K64 连续 block；
- sensitivity-driven layer sparsity；
- Dual Avg/Max；
- all-head shared safe budget；
- 支持 FP16、INT8-QK/FP16-PV 和 INT8-QK/FP8-PV backend。

### 9.2 Ragged-2D calibrated

Calibrator 生效层执行：

```text
frame-major patch Q/K/V
  -> 每帧 ragged spatial Q128 regions
  -> valid-aware Avg/Max 2D pooling
  -> logical K128 score expands to two physical K64 scores
  -> Conditional-Dual calibration
  -> safe all-head mask
  -> pack and FP16 sparse execution
  -> inverse unpack
```

当前 `lofo_f10.json` 只包含 L12-L15，因此其余 20 层仍走 stable 1D，是 selective hybrid，而不是所有层 2D。

### 9.3 最新完整 CO3Dv2 结果

相同 sensitivity schedule、Dual inputs、all-head safe selector 和 FP16 sparse backend：

| 配置 | AUC@3 | AUC@5 | AUC@15 | AUC@30 | Mean E2E | 实际 sparsity |
|---|---:|---:|---:|---:|---:|---:|
| Optimal Dual FP16 1D | 44.28 | 59.24 | 80.70 | 88.25 | 548.84 ms | 50.00% |
| 2D calibrated + ragged-2D | **45.65** | **60.39** | **81.31** | **88.62** | 507.28 ms | 51.08% |

两组均为 CO3Dv2 seen 41 类、2080 序列、每序列 10 帧、seed 0、无 BA，并通过相同 sequence key 和 frame index 检查。

该结果说明 2D calibrated 是当前 FP16 精度最佳候选，但要注意：

- 2D 实际 sparsity 比 1D 高约 1.08 个百分点；
- 当前依据 stable-1D reference physical block-pair budget，不是完全相同的 effective token-pair budget；
- 两组在两张 RTX 4090 上并行执行，latency 只能作为 full-evaluation observation，不能替代同卡 ABBA benchmark；
- ragged internal padding 当前只由 FP16 kernel 正确处理，尚不能与量化 backend 合并。

### 9.4 不能拼接成“虚拟最优配置”

当前不能把以下两个结果直接合并成同一个方法数字：

- 2D calibrated 的精度来自 FP16 sparse backend；
- INT8-QK/FP8-PV 的长序列速度来自 stable-1D/EVG 路径。

在量化 kernel 支持 ragged internal valid mask 之前，它们不是同一个实际可运行配置。

---

## 10. 项目方法问题、当前解释和缺失证据

| 问题 | 当前解释 | 仍需补齐 |
|---|---|---|
| 为什么只稀疏 global attention？ | global attention 随帧数近二次增长；frame attention 每帧独立 | 多帧数完整 latency breakdown |
| token 怎样得到 point cloud？ | DPT 将 patch token 恢复为 2D grid并为每像素回归连续 XYZ | 无需提出 3D 离散公式 |
| 为什么使用 Avg+Max？ | Avg 表示整体相关性，Max 补充局部显著响应 | block 类型和 same/cross-frame error analysis |
| 为什么可以跨 head 排序？ | head ECDF、head identity 和 global teacher rank改善可比性 | calibration curve、head-feature ablation和 permutation test |
| 为什么是 L12-L15？ | 连续中层窗口在完整 CO3D 上最好，可能处于跨帧几何形成和下游读取之间 | representation/Jacobian/task-head feature perturbation |
| 为什么 All-24 失败？ | proxy-target gap、累积误差和错误 placement | 每层 downstream marginal gain 与 layer interaction |
| sensitivity 是否可迁移？ | 当前 schedule 是 camera-specific | depth/point sensitivity 或 multi-task Pareto schedule |
| calibrator 是否 training-free？ | 不是，是冻结 backbone 后的 ridge post-training calibration | 论文术语必须修正 |
| frame/grid context 是否已生效？ | 通过 DraftMap distribution 间接影响 | 当前显式加性 geometry term 排序不生效，需 interaction ablation |
| 2D 与 1D budget 是否公平？ | 当前匹配 reference physical block pairs | effective token-pair exact matching |
| 2D 是否支持 mixed precision？ | 当前只支持带 valid mask 的 FP16 kernel | INT8/FP8 ragged-valid kernel |
| kernel 加速为什么没有完全转化为 E2E？ | selector、rank、mask、packing和 prediction heads仍有成本 | 独占卡 ABBA 与 Nsight component evidence |
| 是否达到 dense 无损？ | AUC@30 接近，但 AUC@3/AUC@5差距仍大 | 更好的 selector 和任务闭环 |
| calibration 是否完全隔离？ | 当前 L12-L15 profile 与 seen split未完全类别隔离 | category-disjoint calibration profile |
| precision 是否已逐层自动分配？ | 尚未，当前主要按 backend切换 | layer-wise precision distortion/cost curves |

---

## 11. Candidate Paper Stories

### 11.1 Story A：层—头—块的任务感知资源分配（推荐）

候选标题：

> **GeoBudget Attention: Task-Sensitive and Input-Calibrated Sparse Attention for 3D Foundation Models**

核心叙事：

1. 多视图 3D Transformer 的冗余在 layer、head 和 block 三个尺度上高度非均匀；
2. layer budget 由 controlled task intervention 决定；
3. head/block budget 由 Conditional-Dual DraftMap 动态决定；
4. 保留 block 由 mixed-precision sparse kernel 执行。

优点：

- 覆盖 sensitivity、Dual、all-head、calibrator 和 mixed precision；
- 可统一成一个约束优化问题；
- 最符合项目的完整技术积累。

风险：

- 组件较多，必须明确主次；
- 需要将 layer allocation 从 rank heuristic 升级为 marginal-utility optimization；
- 需要正式多任务验证。

建议把 Conditional-Dual selector 作为核心算法贡献，把 mixed precision 作为 execution contribution，把 sensitivity 作为 hierarchical prior。

### 11.2 Story B：聚焦 Selector 的 Conditional Dual Attention

候选标题：

> **DualRank Attention: Input-Conditioned Block Selection for Multi-View 3D Transformers**

核心叙事：

- 单一 Avg DraftMap 无法同时表示区域整体相关性和局部显著响应；
- Avg/Max 提供互补 block evidence；
- dense PV teacher 将 proxy 校准到跨 head 可比较的 block utility；
- safe exact-budget mask 在固定预算下逼近 oracle。

优点：

- 方法集中，公式清晰；
- 当前 2D calibrated 精度结果最强；
- 容易围绕 selector quality 和 oracle gap组织实验。

风险：

- geometry context 当前没有直接改变 mask；
- calibration split 需要严格隔离；
- dense PV proxy 与最终 task loss 仍有 gap；
- effective token-pair budget 尚未完全匹配。

如果多任务 layer allocation 来不及完成，这条故事比 Story A 更容易写干净。

#### 11.2.1 用两个新观察重构 Story B

当前两个观察可以被组织成一条比“Avg+Max 比 Avg 更准”更完整的因果链：

```text
多视图 attention 具有二维空间结构和输入相关的帧间拓扑
  -> 1D block 会破坏部分二维空间邻域
  -> ragged-2D 提供更合理的候选 region
  -> 但改变 layout 后，raw Avg/Max score 不再天然可比较
  -> naive 2D selector 无法兑现 layout 的潜力
  -> RaggedCalib 将 Dual evidence 校准成 block utility
  -> 在固定安全预算下选择对当前输入真正有用的 block
```

因此 Story B 的核心不应是：

> 2D tiling 本身比 1D tiling 好。

更准确也更符合现有证据的表述是：

> Spatially coherent blocks provide a better candidate space, but their benefit can only be realized by an input-conditioned, cross-head-calibrated selector.

中文可表述为：

> 二维空间分块提供了更合理的候选交互单元，但只有经过输入条件化和跨 head 校准的 block ranking，才能把这种结构优势转化为下游精度。

这使 **RaggedCalib** 成为 Story B 的主方法，而 ragged-2D layout 是候选空间设计，Avg/Max 是观测证据，dense teacher 是离线监督，exact safe Top-K 是部署约束。

#### 11.2.2 Observation 1 的关键含义：问题主要在 ranking，不只在 layout

现有结果呈现了一个很适合论文的“失败—诊断—修复”过程。

未校准的48类、L12–L15 expanded proxy 中：

| 方法 | Output relative-L2 ↓ | 结论 |
|---|---:|---|
| Stable 1D Dual | **0.11653** | naive selector baseline |
| Ragged-2D Dual | 0.12581 | 相对1D恶化7.96% |
| Stable 1D PV-oracle | 0.05792 | 1D layout上界 |
| Ragged-2D PV-oracle | **0.05551** | 相对1D改善4.16% |

这个组合比单纯的下游AUC更能解释机制：

1. ragged-2D 的 oracle 更好，说明二维候选空间里确实存在质量更高的 mask；
2. naive ragged Dual 更差，说明 Avg/Max raw score 没有正确找出这些 block；
3. 因此主要 gap 是 **draft-to-utility ranking gap**，而不是“二维 layout 没用”；
4. calibrator 的作用就是学习这个从低成本 Dual evidence 到 dense-teacher block utility 的映射。

随后完整CO3Dv2任务评测中：

| 方法 | AUC@3 | AUC@5 | AUC@15 | AUC@30 |
|---|---:|---:|---:|---:|
| Optimal Dual FP16 1D | 44.28 | 59.24 | 80.70 | 88.25 |
| RaggedCalib selective 2D | **45.65** | **60.39** | **81.31** | **88.62** |

它与oracle诊断的方向一致：经过校准后，二维候选空间开始产生下游收益。但这两组证据还不能直接组成严格因果证明，因为：

- proxy实验与完整task evaluation不是同一指标；
- 当前RaggedCalib只在profile覆盖层使用2D，并不是24层全2D；
- 2D结果实际sparsity为51.08%，1D为50.00%；
- 当前匹配的是reference physical block-pair budget，不是严格相同的有效token-pair预算。

论文定稿前必须补齐同协议的 $2\times2$ factorial ablation：

| Layout | Heuristic Dual | Calibrated Dual |
|---|---|---|
| Stable 1D | 1D-Heuristic | 1D-Calibrated |
| Ragged 2D | 2D-Heuristic | 2D-Calibrated |

四组必须使用相同数据、相同生效层、相同FP16 backend、相同逐样本有效token-pair预算。定义 calibration 与 layout 的交互收益：

$$
\Delta_{interaction}=
\left(P_{2D,cal}-P_{2D,heur}\right)
-\left(P_{1D,cal}-P_{1D,heur}\right).
$$

若 $\Delta_{interaction}>0$ 且跨类别/任务稳定，才能严格支持“calibration 特别能释放2D layout潜力”，而不是两个独立组件偶然叠加。

#### 11.2.3 为什么2D layout反而更需要 calibration

1D连续block虽然空间语义较弱，但 block size 几乎固定，raw score distribution 相对规整。Ragged-2D引入了更强的空间语义，同时也引入更多分布偏移：

- region真实面积不同，`valid_count`不同；
- 不同输入patch grid产生不同region形状和padding比例；
- K128 logical region被lower成两个K64 physical blocks；
- same-frame与cross-frame region承担不同功能；
- 不同head的QK scale、entropy和峰度不同；
- Avg与Max对纹理、边缘和少量correspondence的响应不同。

因此“几何上更合理”并不推出“raw score排序更正确”。RaggedCalib真正解决的是：

$$
(A^{avg},A^{max},\text{head},\text{context},\text{valid area})
\longrightarrow
\widehat U_{lhij},
$$

其中 $\widehat U_{lhij}$ 是对dense-teacher block utility rank的估计。论文应把calibrator解释为 **layout-induced score miscalibration correction**，而不是泛化地说“加一个回归器提高精度”。

#### 11.2.4 Observation 2 的作用：证明 selector 必须依赖输入拓扑

第二个观察描述的是输入变化导致最优attention topology变化：

- strong-overlap sequence：多个视图包含可匹配的共同区域，几何信息可通过多条cross-frame correspondence传播，frame-level attention更分散；
- no-overlap sequence：跨帧没有可靠视觉对应，强制大量cross-frame连接只会消耗预算，模型更依赖same-frame appearance与局部几何特征。

这为 Story B 提供了“为什么不能使用一个固定mask prior”的理由。即使输入帧数、分辨率和总sparsity相同，最优same/cross-frame预算也可能不同：

$$
M^*(x_1)\ne M^*(x_2).
$$

因此 selector 应当估计：

$$
\widehat U_{lhij}(x)
=g_{\theta_l}
\left(z^{dual}_{lhij}(x),c_{lh}(x),r_{ij}\right),
$$

其中：

- $z^{dual}_{lhij}$：Avg/Max rank、agreement、joint rank和valid area；
- $c_{lh}(x)$：输入/head级entropy、top mass、rank disagreement等context；
- $r_{ij}$：same-frame/cross-frame关系以及可选的frame-pair overlap feature。

但是当前实现实际为：

$$
\widehat U_{lhij}(x)=g_{\theta_l}(z^{dual}_{lhij},c_{lh}),
$$

还没有显式输入 $r_{ij}$ 或 visual-overlap feature。现有calibrator可能通过DraftMap entropy、top mass和disagreement间接感知输入分布，但不能声称已经显式实现overlap-aware routing。

#### 11.2.5 对 overlap observation 的证据边界

当前可视化观察可以作为方法动机，但现有8序列定量pilot没有证明它是跨层普遍规律：

- 只有L18呈现“affinity越高、frame entropy越高”的预期趋势，Spearman约为+0.548；
- 其他观测层方向不一致；
- edge attention与pose-affinity的相关性只有约0.003–0.160；
- 当前pose-affinity只使用相机旋转和baseline，缺少depth、遮挡、视场交集和外观可匹配性，不等价于真实visual overlap。

此外，不能直接比较raw cross-frame attention mass。对 $F$ 帧输入，即使attention对所有token完全均匀，cross-frame key数量也约为same-frame的 $F-1$ 倍，raw cross-frame mass天然接近 $(F-1)/F$。应使用消除组合数量偏差的指标，例如：

$$
E_{cross}=
\log
\frac{M_{cross}/N_{cross}}
     {M_{same}/N_{same}},
$$

其中 $M$ 是attention mass，$N$ 是相应有效token-pair数量。也可以同时报告normalized frame entropy、off-diagonal enrichment和每个frame-pair的attention density。

因此论文中当前可以写：

> Qualitative observations suggest that inter-frame attention topology varies with view overlap, motivating input-conditioned block selection.

在补完分层实验前不应写：

> We demonstrate that strong-overlap scenes always use more cross-frame attention.

#### 11.2.6 最小的 overlap-conditioned RaggedCalib 扩展

不建议恢复此前失败的硬编码camera/point policy。`task-policy camera`统一偏向cross-frame block，已经在旧实验中低于无task Dual；原因正是这种规则没有根据每个输入和frame pair变化。

更合适的最小扩展是在现有calibrator中增加可学习的关系交互项：

$$
s_{lhij}=
s^{dual}_{lhij}
+\beta_l(c_x)\mathbb 1[f_i\ne f_j]
+\gamma_l\,o_{f_if_j}\mathbb 1[f_i\ne f_j],
$$

其中：

- $o_{fg}$ 是低成本frame-pair overlap/affinity；
- $\beta_l(c_x)$ 允许不同输入动态改变整体cross-frame偏好；
- $\gamma_l$ 学习具体frame pair overlap对block utility的贡献。

关键是让overlap与block relation发生乘法交互。只把一个sequence-level overlap scalar作为公共加性项加入所有block，会被Top-K的平移不变性抵消，无法改变mask。

第一版无需训练额外视觉网络。可以直接从已经生成的pooled Q/K得到frame affinity：

$$
o_{fg}=\frac{1}{N_hR_fR_g}
\sum_{h,i\in f,j\in g}
\phi(A^{avg}_{hij},A^{max}_{hij}),
$$

再把它作为calibrator feature。只有当该cheap affinity不能预测teacher topology时，才考虑引入外部matching/depth模型。

#### 11.2.7 Story B 最有说服力的实验链

1. **Layout potential**：同有效预算比较1D/2D的PV oracle，证明2D候选空间存在潜力；
2. **Selector failure**：展示naive 2D Dual低于1D，定位draft-to-oracle gap；
3. **Calibration recovery**：完成严格 $2\times2$ ablation，证明RaggedCalib专门修复2D ranking；
4. **Dual necessity**：比较Avg-only、Max-only、Avg+Max和calibrated Dual；
5. **Cross-head calibration**：比较per-head equal budget、raw all-head和calibrated all-head safe；
6. **Input topology**：按high/medium/low visual-overlap分组，验证normalized same/cross-frame attention结构差异；
7. **Conditioning necessity**：比较不带context、只带distribution context、加入relation、加入overlap interaction；
8. **Task closure**：在camera、depth、point/reconstruction上报告accuracy、selector recall、E2E和memory。

其中第3和第6项是当前 Story B 最关键的缺口。前者排除“2D和calibrator各自独立”的解释，后者把input-conditioned从术语变成有数据支持的必要设计。

#### 11.2.8 推荐的 Story B 表述

**Problem.** Multi-view global attention has spatially structured yet input-dependent redundancy. Fixed 1D grouping and uncalibrated draft scores fail to preserve task-critical interactions under a tight block budget.

**Observation.** Ragged spatial regions expose a better oracle mask space, but naive Avg/Max ranking performs worse than stable 1D; the missing component is utility calibration. Meanwhile, view overlap changes the balance between same-frame evidence and cross-frame correspondence, so one static ranking rule cannot fit all inputs.

**Method.** RaggedCalib builds valid-aware 2D Avg/Max DraftMaps and uses a frozen, layer-specific Conditional-Dual scorer to map block evidence and input context into cross-head-comparable utility. A row-safe global Top-K then enforces an exact sparse budget.

**Result.** On the current full CO3Dv2 camera evaluation, selective RaggedCalib improves all four pose AUC thresholds over the optimal 1D Dual baseline, with the largest absolute gain at strict thresholds. Effective-budget matching, overlap-conditioned ablation and multi-task validation remain necessary before making the final paper claim.

### 11.3 Story C：Sparse 与 Mixed Precision 系统协同

候选标题：

> **GeoMP Attention: Sparse and Mixed-Precision Global Attention for Long-Context 3D Models**

核心叙事：

- selector 控制算法误差；
- INT8-QK/FP8-PV 降低保留 block 的执行成本；
- fused pooling、compact route 和 native sparse kernel 实现长序列加速。

优点：

- 系统方向明确；
- 已有 FP16/INT8/FP8 同 mask 数值实验；
- 已有 32-128 帧 latency sweep。

风险：

- 当前尚未达到稳定 1.2x E2E；
- 2D calibrated 还不能连接量化 kernel；
- FastVGGT 的峰值显存仍更低。

当前更适合作为 Story A 的 execution 部分，而不是独立主 story。

### 11.4 Story D：自动 precision+sparsity agent

目标形式：

$$
\text{task, input profile, hardware}
\rightarrow
\{\rho_l,p_l,selector_l\}_{l=1}^{24}.
$$

但当前：

- agent 尚未实现；
- precision 尚未逐层自动分配；
- multi-task Pareto schedule 尚未建立。

因此它只能作为 future work，不能作为当前论文主贡献。

### 11.5 推荐排序

| 优先级 | Story | 当前成熟度 | 建议定位 |
|---:|---|---|---|
| 1 | Story A：hierarchical resource allocation | 中高 | 主论文方向 |
| 2 | Story B：Conditional-Dual selector | 高 | 更聚焦、低风险备选 |
| 3 | Story C：mixed-precision system | 中 | Story A 的系统实现部分 |
| 4 | Story D：automatic agent | 低 | Future work |

---

## 12. 与公式同学重点讨论的六个公式

### Equation 1：Dense global attention

$$
Y_l=\operatorname{softmax}(Q_lK_l^T/\sqrt d)V_l.
$$

### Equation 2：Dual pooled DraftMaps

$$
A_l^{avg},\quad A_l^{max}.
$$

### Equation 3：Dense-teacher block utility

$$
u_{l,hij}=\frac1{|I_i|}\sum_{t\in I_i}
\left\|\sum_{s\in J_j}A_{hts}V_{hs}\right\|_2.
$$

### Equation 4：Conditional-Dual score

$$
\hat u=w_f^Tf+w_c^Tc+f^TWc^{dyn}+\beta_h+b.
$$

### Equation 5：Safe exact-budget mask

$$
M_l^*=\arg\max_{M_l\in\mathcal F(K_l)}
\langle M_l,\hat u_l\rangle.
$$

### Equation 6：Layer sparsity/precision allocation

$$
\min_{\rho_l,p_l}\sum_lD_l(\rho_l,p_l)
\quad\text{s.t.}\quad
\sum_lC_l(\rho_l,p_l)\le B.
$$

---

## 13. 建议的最小闭环实验顺序

### P0：修正并证明 calibrator context

1. 增加有限的 geometry interaction，而不是盲目扩充所有交互；
2. 跑 M0-M4 nested ablation；
3. 对 frame/grid context 做 permutation test；
4. 使用 category-disjoint fit/meta/test；
5. 保持逐样本有效 token-pair budget 完全相同。

### P1：把 sensitivity 变成 marginal-utility allocation

1. 每层测多个 sparsity operating points；
2. 拟合 monotonic distortion curve；
3. 测量对应 latency/compute curve；
4. 解 constrained allocation；
5. 与 uniform、random、concentration、rank-sensitivity 做 matched-budget 比较。

### P2：验证 layer independence

1. 选择 sensitivity 最高/最低和 DPT cache 边界附近的 layer pairs；
2. 测量联合干预损失；
3. 报告 interaction residual `Gamma_lm`；
4. 根据结果选择 additive model 或保留少量 pairwise term。

### P3：统一 2D calibrated 与 mixed precision

1. 为 INT8/FP8 backend 增加 ragged internal valid-token mask；
2. 通过 100% mask dense numerical gate；
3. 对同一 mask 做 FP16、INT8-FP16、INT8-FP8 数值对比；
4. 同卡 ABBA 测 selector、mask、kernel、global attention和 E2E；
5. 最后跑完整 camera/depth/point tasks。

---

## 14. 推荐的一句话 Paper Story

> 我们把多视图 3D Transformer 的 global-attention 加速建模为分层预算分配：通过任务干预估计 layer-level sensitivity，通过输入条件化的 Dual DraftMap 预测跨 head 的 block utility，并以 safe exact-budget sparse mask 和 mixed-precision kernel 执行，从而统一“每层删多少、每层删哪些、保留块用什么精度”。

当前实验已经支持该方向，但 marginal-utility layer optimizer、frame/grid interaction、effective token-pair budget、category-disjoint calibration 和逐层 precision optimization 仍是论文定稿前需要补齐的环节。

---

## 15. 关键代码与结果入口

### VGGT 主模型与 heads

- `vggt/models/vggt.py`
- `vggt/models/aggregator.py`
- `vggt/heads/dpt_head.py`
- `vggt/heads/head_act.py`
- `vggt/heads/camera_head.py`

### Sparse attention

- `sparse_vggt/integration/attention.py`
- `sparse_vggt/selector.py`
- `sparse_vggt/mask.py`
- `sparse_vggt/schedule.py`
- `sparse_vggt/backends/`

### Calibrator 与 2D layout

- `sparse_vggt/dual_oracle_calibration.py`
- `sparse_vggt/dynamic_dual_calibration.py`
- `sparse_vggt/anemoi_ragged_2d.py`
- `sparse_vggt/anemoi_ragged_2d_inference.py`
- `evaluation/analyze_dynamic_dual_selector.py`

### Sensitivity

- `evaluation/calibrate_mask_sensitivity.py`
- `results/mask_selection_p0_p3/REPORT.md`

### 综合报告

- `results/PAPER_PROGRESS_REPORT.md`
- `results/dynamic_dual_selector_p0/REPORT.md`
- `results/e2e_1p2x_profiling/REPORT.md`
- `results/anemoi_ragged_2d_p2/REPORT.md`

### 最新完整 CO3Dv2 2D 对比结果（远端 243）

- `/home/pzz/sparsevggt/evaluation/outputs/co3d_seen_optimal_dual_fp16_1d.json`
- `/home/pzz/sparsevggt/evaluation/outputs/co3d_seen_optimal_2d_calibrated_ragged2d.json`
- `/home/pzz/sparsevggt/results/co3d_optimal_1d_vs_2d/optimal_1d.log`
- `/home/pzz/sparsevggt/results/co3d_optimal_1d_vs_2d/optimal_2d.log`

---

## 16. Score-aware FP8/FP4 dynamic precision routing

### 16.1 目标与可行性结论

目标不是再独立实现一套 selector，而是让当前已经验证的
RaggedCalib score 同时决定：

1. block 是否保留（`0 bit` 或 retained）；
2. retained block 使用 FP4 还是 FP8；最终方法不使用 FP16 route。

方法上可行，但必须分清硬件能力：

| GPU | 可用的 Anemoi phase | 对本项目的意义 |
|---|---|---|
| RTX 4090 / SM89 | E4M3 可运行；无 NVFP4 Tensor Core | 用 E4M3/E2M1 fake quant 先验证 FP8/FP4 routing 的精度因果，不报告 kernel latency |
| RTX 5090 / SM120 | NVFP4、MXFP8 | 验证通过后实现真正 FP4/FP8 两阶段 D64 kernel |

需要严格统一术语：SM89 代码中的 `FP8 phase` 并不是 Q/K/V 全部
FP8；Q/K 是对称 INT8，V 是 E4M3。SM120 的 `MXFP8` 才是 microscaling
FP8 Q/K/V phase，`NVFP4` 是 4-bit Q/K/V phase。

当前最大的工程约束是：VGGT global attention 的 head dimension 是 64，
而本地 Anemoi SM120 目前只注册了 D128 的 Q64/Q128 x K64 instantiation。
CUDA template 中已有 `HeadDim == 64` 分支，但这不等于 D64 FP4 kernel 已经可用；
仍需补 D64 instantiation、host dispatch、binding、preparation shape 检查和 SM120 真机数值测试。

### 16.2 Anemoi 现有 routing 到底做了什么

Anemoi 的 DraftMap 产生 `probability[B,H,R,R]`后，对每个 `(B,H)` 的
`R x R` block 联合排序。设保留总数为 `K`，固定 precision fractions 通过
Hamilton rounding 变成整数个数：

$$
(K_{16},K_8,K_4)
=\operatorname{Hamilton}
\left(K(\pi_{16},\pi_8,\pi_4)\right).
$$

然后按 score 从高到低赋值：

$$
p_b=
\begin{cases}
16,&\operatorname{rank}(s_b)<K_{16},\\
8,&K_{16}\le\operatorname{rank}(s_b)<K_{16}+K_8,\\
4,&K_{16}+K_8\le\operatorname{rank}(s_b)<K,\\
0,&\operatorname{rank}(s_b)\ge K.
\end{cases}
$$

所以它当前的“dynamic”是 **block identity 随输入变化**，precision fraction 仍是人工
给定的固定值。如果论文要声称“每个输入的 FP4/FP8 数量也动态变化”，
还需要后文 16.6 的 cost-aware policy，不能用现有固定 ratio routing 代替。

相关实现：

- Anemoi precision routing：`anemoi/layers/attention/mpa/routing.py`；
- native route/sort/compact：`csrc/attention/cuda/sm120/h3_route_precision.cu`；
- SM89 FP8/FP16 executor：`anemoi/layers/attention/mpa/backends/sm89_k64.py`；
- SM120 phase composer：`csrc/attention/cuda/sm120/q64_attention_phase_composer.inl`。

### 16.3 为什么不能直接调用 Anemoi 高层 API

直接将 VGGT Q/K/V 传给 `anemoi_attention()` 会同时替换 layout、DraftMap、
sparse selection 和 precision routing，因而会破坏当前论文方法的四个不变量：

1. sensitivity-driven 24-layer sparsity schedule；
2. Dual Avg/Max + frozen Conditional-Dual calibrator；
3. `all_heads_global_safe` 跨 head 共享预算；
4. 与当前 baseline 一致的逐样本 effective token-pair budget。

特别是 Anemoi 现有 router 在每个 head 内排序，而 SparseVGGT 的最优配置允许
不同 head 保留不同数量的 block。两者直接替换不是执行优化，而是方法变更。

正确接法是：保留 SparseVGGT 的 production mask 和 calibrated score，只复用
Anemoi 的 QKV pack/quantization、route materialization、mixed mainloop 和 output assembly。

### 16.4 拟采用的统一数据流

```text
VGGT QKV projection + Q/K norm + RoPE
  -> patch/special split
  -> ragged-2D pack
  -> native Avg/Max DraftMaps
  -> frozen Conditional-Dual calibrator
  -> calibrated utility score s[l,h,i,j]
  -> sensitivity-driven exact sparse budget K_l
  -> all-head-safe production mask M[l,h,i,j]       (0 bit / retained)
  -> score-aware precision labeling inside M        (FP4 / FP8)
  -> compact per-row phase route + valid-token counts
  -> Anemoi mixed-precision sparse mainloop
  -> inverse ragged unpack + VGGT output projection
```

对于当前 L12–L15，precision score 直接使用 calibrator 输出的
`probabilities`。对其他20层，必须使用实际生成 mask 的 Avg/Max consensus priority，
不能只使用 Avg map。否则 sparsity selection 和 precision selection 优化的不是同一个
utility。

special-key block 当前被强制保留，第一版应将它们也强制到最高精度，
且计入高精度预算；不允许在不计成本的情况下额外“rescue”。

### 16.5 第一版 precision assignment

先使用固定 precision budget 验证因果，而不立即引入第二个学习器。对已保留集合

$$
\mathcal R_l=\{b\mid M_{l,b}=1\},
$$

按当前跨 head 可比的 calibrated/consensus score 排序，在全层而不是每个 head
内分配精度：

$$
\mathcal R_l=\mathcal R_l^{8}\,\dot\cup\,\mathcal R_l^{4}.
$$

- 4090 accuracy proxy：`high=E4M3 fake FP8`，`low=E2M1 fake FP4`；
- 5090 native executor：`high=MXFP8`，`low=NVFP4`；
- 未保留 block 恒为 `0 bit`。

这个版本能回答“在相同 sparsity 和相同 precision counts 下，按重要性分配是否
优于 random、reverse 和 block-ID split”，但不声称 precision ratio 本身已经输入自适应。

跨 head 精度排序也需要单独验证。L12–L15 calibrator 的 teacher target 是 global
percentile rank，并含 head identity，因而具有明确的跨 head calibration。其他层的
Dual consensus 主要通过 row percentile 统一数值范围，但这并不证明不同 head
的同一 rank 代表相同量化 sensitivity。因此实验必须同时对比 per-head
precision budget 和 all-head shared precision budget；若后者不稳定，再增加 head ECDF/
temperature calibration，不应默认跨 head 可比性已被证明。

### 16.6 真正 input-adaptive precision ratio

RaggedCalib 目前预测的是 block 对 dense output 的 utility，不是 block 对量化的
sensitivity。“高 utility block 必然需要高 precision”是合理 proxy，但不是已证明的等价关系。

正式方法应为每个 retained block 估计在不同 precision 下的扭曲：

$$
\widehat D_b(p)
=g_p\!\left(s_b,\Delta_b^{avg/max},a_b,
\operatorname{range}(Q_b),\operatorname{range}(K_b),
\operatorname{range}(V_b),l,h\right),
\quad p\in\{4,8\}.
$$

其中 `s_b` 是 calibrated utility，`Avg/Max disagreement` 表示 selector uncertainty，
Q/K/V dynamic range 表示量化难度。离线 teacher target 是同一 block 在各 precision
执行后相对 FP16/dense output 的局部误差或下游扭曲。

推理时解以下成本受限问题：

$$
\min_{p_b\in\{4,8\}}
\sum_{b\in\mathcal R}\widehat D_b(p_b)
\quad\text{s.t.}\quad
\sum_{b\in\mathcal R}C_b(p_b)\le C_{budget}.
$$

因 precision 只有两档，无需复杂 agent；使用 Lagrangian

$$
p_b(\lambda)=\arg\min_p
\left[\widehat D_b(p)+\lambda C_b(p)\right]
$$

并对 $\lambda$ 二分搜索即可满足预算。这会自然产生随输入、layer、head 和
block 变化的 FP4/FP8 比例，并比“固定 50/50 split”更适合支撑论文中的
dynamic claim。

### 16.7 分阶段执行计划

#### Stage 0：冻结契约，不改变现有结果

1. 保留现有 backend 和默认配置；新路径使用 opt-in backend name；
2. 固定当前 41x2080 CO3D JSON、mask capture 和 ABBA 作为 rollback baseline；
3. 定义 route invariant：precision sets 不重叠、并集精确等于 production mask、
   每行不为空、ragged padding 不可进入 route。

#### Stage 1：4090 上的 fake FP8/FP4 accuracy gate

1. 固定 ragged-2D production mask 与 sensitivity-driven layer budget；
2. FP8 使用 per-token/channel-group E4M3 dequant proxy，FP4 使用 E2M1 dequant proxy；
3. 固定 FP8/FP4 physical-pair count，对比 pure FP8、pure FP4、random、reverse 和 score-aware；
4. 先报告相对同 mask sparse-FP16 output 的 relative-L2/cosine，再接下游任务；
5. fake 路径只验证 routing accuracy，不用于 latency、吞吐或 bit-exact NVFP4 声明。

#### Stage 2：当前最优 ragged-2D 方法闭环

1. L12–L15 直接使用 Conditional-Dual score；
2. 其他20层复用产生 mask 的 Dual consensus priority；
3. 将 logical Q128 region 精确降为两个 physical K64 stage，两个 half 绑定为
   同一 precision，避免一个 logical block 被拆成不同精度；
4. 强制保留的 special-key blocks 进入最高精度且计入预算；
5. 复用 Anemoi fused preparation、compact route、mixed attention 和 inverse assembly。

#### Stage 3：5090 / SM120 D64 NVFP4+MXFP8

1. 仅增加 VGGT 需要的 Q128 x K64 x D64 specialization，不扩展未使用的 geometry；
2. 补 D64 NVFP4、MXFP8 两阶段 instantiation 和 host/binding dispatch；
3. 校验 NVFP4 Q/K/V tensor scales，不直接复用 MiniMax-H3 的 layer calibration；
4. 通过 100% mask、single-phase 和 two-phase 数值 gate；
5. 然后做同 mask、同 precision-count 的 kernel/backend/E2E ABBA。

#### Stage 4：input-adaptive ratio 和正式任务评测

1. 收集 FP4/FP8 逐 block teacher distortion；
2. 拟合轻量 $\widehat D_b(p)$，并与 utility-only policy 做消融；
3. 用 measured kernel latency 而不是只用 bit width 作 $C_b(p)$；
4. 在相同 sparsity、相同 measured cost 下跑 camera、depth、point/reconstruction；
5. 最后跑 CO3Dv2、Re10K、7Scenes、NRGBD、DTU/ETH3D 的完整配对结果。

### 16.8 实验矩阵与通过标准

| Gate | 固定项 | 比较项 | 目的 |
|---|---|---|---|
| Route invariant | production mask、precision counts | score/random/reverse/ID | 证明预算和路由正确 |
| Numerical | 同 Q/K/V、同 mask | FP16/FP8/FP4/mixed | relative-L2、max-abs、finite |
| Selector mechanism | 同 sparsity、同 phase counts | score/random/reverse | 证明重要性排序有效 |
| Precision budget | 同 sparsity | 多个 FP4/FP8 split | 绘制 accuracy-cost Pareto curve |
| Kernel/backend | 同 shape/mask/route | 各 phase及 mixed | 拆分 quant/route/kernel/assembly |
| E2E/task | 同 checkpoint/sample/frame | stable best vs dynamic mixed | 验证真实收益 |

每个结果必须同时报告：reference/effective sparsity、FP4/FP8 实际 block count、
special rescue 数量、quantization latency、route latency、kernel latency、global-attention latency、
E2E latency 和 peak memory。

### 16.9 当前应如何表述

当前可以说：

> Anemoi 已提供按 DraftMap rank 将保留 block 组织成多精度 phase 的 native
> routing 和 mixed mainloop；SparseVGGT 已有更强的 calibrated block utility、
> sensitivity-driven sparsity 与 all-head exact budget。下一步是保持后三者不变，
> 将 calibrated utility 降为 Anemoi 可执行的 FP4/FP8 route。

当前不能说：

- VGGT 已经支持 FP4；
- 当前 `evg_d64_mixed_sparse` 已按 block importance 分配 precision；
- Anemoi 的 MiniMax-H3 calibration scales 可直接用于 VGGT；
- 固定 precision fractions 已经等价于 input-adaptive precision budget。

### 16.10 4090 fake-quant Stage-1 结果（2026-09-07）

已完成 3 个 calibrator held-out CO3Dv2 类别（`motorcycle/bench/cake`）×
L12–L15 的真实 VGGT Q/K/V gate。固定相同 production mask 和相同 FP8/FP4
physical-pair counts 时，50/50 score-aware routing 的 relative-L2 为 **2.752%**，
random 为 4.797%，reverse 为 5.983%；score-aware 在 12/12 case 都更优。
25%/50%/75% FP8 budget 下，相对 random 的 L2 分别降低 31.9%/42.6%/45.1%。

这个 observation 支持以下 story：Conditional-Dual calibrator 不仅能改善 block
keep/drop selection，其 global-rank utility 也能作为 precision importance 的有效 proxy。
但它仍不能证明 utility 等价于 quantization sensitivity；下一步需要用
`FP4 distortion - FP8 distortion` teacher 和正式下游 task evaluation 验证。

完整设置、限制和 raw JSON：
[`results/fake_fp8_fp4_routing/REPORT.md`](fake_fp8_fp4_routing/REPORT.md)。

## 17. Dual Calibrator 的 Avg/Max 融合口径

当前 Conditional-Dual 不对 Avg/Max 分支分别 top-k 后取交并集。它在 top-k 之前将
两张连续 DraftMap 转为7维 block feature和11维 sample/head context，再由每层独立的
frozen ridge scorer 输出一个 calibrated utility：

$$
\hat y_{hij}=w_f^Tf_{hij}+w_c^Tc_h
+f_{hij}^TWc_h^{dyn}+\beta_h+b.
$$

输出 $\hat y$ 不是 attention probability，只用于 `all_heads_global_safe` 的固定预算
block排序；真正的 sparse attention softmax 仍由保留 block 内的原始或量化 Q/K 重新计算。
当前 profile 只在 L12–L15 使用该融合，其余20层仍是未校准 Dual。

离线 target 是 dense PV block-contribution norm 的跨 head global percentile rank；正式
推理不再使用 dense teacher。完整特征定义、训练目标、生产调用链、与未校准 Dual 的区别
及 K128-to-K64 tie-rank 边界见独立报告：
[`DUAL_CALIBRATOR_DATAFLOW_REPORT.md`](DUAL_CALIBRATOR_DATAFLOW_REPORT.md)。

## 18. 当前 Ragged-2D tiling 的完整实现

### 18.1 它解决什么问题

稳定1D路径把每帧 raster-order patch token 首尾相接，再按连续 Q128/K64 切块。
这种块可能跨图像行，也可能在帧边界附近跨帧，因此 block 的空间语义不稳定。

当前 `anemoi_ragged_2d_calibrated` 路径改为：先在每一帧自己的
$H_p\times W_p$ patch grid 上构造二维连通 region，再把不规则 region pack 到
固定容量的物理槽中。二维结构只决定哪些真实 token 属于同一个 region；CUDA kernel
看到的仍是连续的 Q128/K64 physical layout。

这条路径是 selective hybrid：只有 dynamic-selector profile 中存在 calibrator 的层
才进入 ragged-2D。当前正式候选 profile 是 L12–L15，因此这4层使用 ragged-2D，
其余20层仍走稳定的 `frame_major_1d`。

### 18.2 单帧怎样划分 region

设单帧真实 patch 数为

$$
P=H_pW_p.
$$

逻辑 region 容量固定为128，因此每帧使用理论最少的 region 数

$$
R_f=\left\lceil\frac{P}{128}\right\rceil.
$$

令 $q=\lfloor P/R_f\rfloor$、$m=P\bmod R_f$，则 $m$ 个 region 含
$q+1$ 个真实 token，其余含 $q$ 个。因此任意两个 region 的真实 token 数至多相差1，
且都不超过128。

Anemoi partitioner 在水平/垂直 stripe 与 compact ragged-band 候选中选择。每个候选
使用蛇形路径切出四连通区域，并按以下字典序 shape cost 选较优者：

1. 离散周长；
2. bounding-box 空洞面积；
3. token 到区域中心的二阶矩；
4. 与正方形的 aspect-ratio 偏差。

所以 region 不要求是矩形，但必须满足：四连通、完整覆盖、不重叠、不跨帧、数量最少、
真实 token 数全局均衡。partition 只依赖 $(H_p,W_p,128)$，不依赖图像内容；同一
request geometry 会缓存并复用。

以 $37\times37$ patch grid 为例：$P=1369$，$R_f=11$。其中5个 region 含125个
真实 token，6个含124个；物理容量为 $11\times128=1408$，因此每帧仅增加39个
padding slot，而不是把图像补成某个大矩形。

### 18.3 Index packing

对 $F$ 帧分别复制同一几何 partition，并给原始 token index 加 frame offset。布局保存：

- `packed_to_original[FR_f,128]`：每个物理槽对应哪个原始 patch；
- `slot_valid[FR_f,128]`：该槽是真实 token 还是 padding；
- `valid_counts[FR_f]`：每个 region 的真实 token 数；
- `original_to_packed[FP]`：从原顺序恢复输出的逆映射。

padding 槽的 index 为 `-1`，pack 后数值写0，但“写0”本身不是正确性保证；pooling
和 attention 仍必须显式使用 valid metadata。原始 patch tensor

$$
[B,N_h,FP,D]
$$

被重排为

$$
[B,N_h,FR_f\cdot128,D].
$$

这里没有删除或复制任何真实 token，`unpack(pack(x))=x`。

### 18.4 Ragged-2D Dual pooling 与 DraftMap shape

对每个逻辑 Q128 region 分别计算 Avg 和 Max descriptor：

$$
\bar q_i=\frac{1}{|I_i|}\sum_{t\in I_i}q_t,
\qquad
q_i^{max}[d]=\max_{t\in I_i}q_t[d],
$$

K 同理。padding 不进入计算：Avg 除以 `valid_counts`，Max 先把 invalid slot 置为
$-\infty$。随后得到两张逻辑 region DraftMap：

$$
S^{avg}=\operatorname{softmax}(\bar Q\bar K^T/\sqrt D),\qquad
S^{max}=\operatorname{softmax}(Q^{max}(K^{max})^T/\sqrt D),
$$

shape 都是 `[B, heads, F*R_f, F*R_f]`。

实际 sparse kernel 的 K tile 是64，所以一个逻辑 K128 region 被降低为两个连续 K64
physical blocks。region score 先 `repeat_interleave(2)`，shape 变成
`[B, heads, F*R_f, 2*F*R_f]`。Native Anemoi pooling 也是先得到两份 K64
descriptor，再用各 half 的真实 token 数加权恢复逻辑 K128 Avg，并对两份 half Max
取最大值，因此与上述 region 定义一致。

例如10帧、$37\times37$ patch、16 heads 时，逻辑 Avg/Max DraftMap 为
`[1,16,110,110]`；展开给 calibrator/mask 后为 `[1,16,110,220]`。

### 18.5 Calibrator、mask 与预算

L12–L15 的 frozen Conditional-Dual calibrator 接收 Avg/Max rank、head ECDF、
agreement、valid-area 和输入分布 context，输出每个 physical block 的 calibrated
utility。两份 K64 half 初始继承同一逻辑 region score，但 calibrator 可以利用不同的
`key_valid_counts/64` 修正边界 half。

mask 预算不是按 ragged block 数重新随意定义。代码先用原始 token 数和 sensitivity-
driven layer ratio 计算稳定1D reference 的 selected physical-pair 数，再扣除强制保留的
special-token pairs，把剩余预算交给 `all_heads_global_safe` 跨 head 排序。该策略同时保证：

- 整层选中 physical-pair 总数精确命中预算；
- 每个有效 head/query row 至少保留一个 patch K block；
- special K blocks 始终保留；
- invalid K64 block 不可能被选择。

当前记录并匹配的是 reference physical-block-pair budget；由于不同 ragged region/half 的
真实 token 数不同，它不必然等于逐样本完全相同的 effective token-pair budget。报告时
必须区分 `reference_global_sparsity`、physical mask sparsity 与 effective sparsity。

### 18.6 Sparse execution 与恢复

完整执行顺序是：

```text
QKV projection + Q/K norm + RoPE
  -> special token 与 patch token 分离
  -> 每帧 ragged-2D partition
  -> raster patch Q/K 生成 Avg/Max DraftMaps
  -> Conditional-Dual calibrator
  -> sensitivity budget + all-head-safe binary mask
  -> Q/K/V 按 packed_to_original 重排到 Q128 slots
  -> special K/V 追加到 packed patch K/V 尾部
  -> sparse attention，使用 valid mask/count 排除 padding
  -> patch output 按 original_to_packed inverse unpack
  -> 与 dense special-query output 合并，恢复 VGGT 原 token sequence
```

FP16 reference kernel同时接收 `query_valid_mask` 与 `key_valid_mask`：invalid key 在
softmax 前被屏蔽，invalid query output 最终被丢弃。Anemoi INT8-QK/FP8-PV kernel
接收每个 K64 block 的 `valid_k_counts`；padding key 不进入归一化，padding query 的输出
同样不会被 inverse unpack 读取。普通 Sparge INT8 backend 尚不支持这种 per-frame
internal padding，因此不能直接运行该 layout。

special query 不走 sparse patch-query kernel，而是对完整原始 K/V 运行 dense SDPA；
special K/V 作为尾部 block 追加并在所有 patch-query row 中强制保留。

### 18.7 当前边界

1. 当前一个 sample 内的所有帧共享同一个 $H_p\times W_p$ patch geometry；不同 sample
   可以使用不同分辨率并分别构建/cache layout，但尚不支持同一 batch 内每帧不同 grid。
2. 当前主方法只有 L12–L15 使用2D，其余层保持1D；不能表述为“全24层2D attention”。
3. 逻辑 K128 region 在执行层被拆为两个 K64 mask entry；当前 binary mask 和 FP8/FP4
   precision route 可以独立处理两个 half，尚未强制两者共享同一 keep/precision 决策。
4. Ragged-2D 改善的是 block 的空间一致性，不自动保证更高任务精度；本项目的关键结果是
   它与同表示训练的 Conditional-Dual calibrator 配合后才取得提升。

关键代码：`sparse_vggt/anemoi_ragged_2d.py`、
`sparse_vggt/anemoi_ragged_2d_inference.py`、
`sparse_vggt/integration/attention.py` 和 Anemoi 的
`anemoi/layers/attention/mpa/ragged_2d.py`。

### 18.8 37×37 patch grid 的实际分区示例

对当前 Anemoi partitioner 直接运行 `make_ragged_2d_partition(37,37,128)`，得到
11个 region，真实 token 数依次为：

```text
B00-B05: 124 tokens/region
B06-B10: 125 tokens/region
total:   6×124 + 5×125 = 1369
```

下面每个字符表示原始37×37 grid 上该 patch 所属的 region；`A` 表示 B10：

```text
0000000000111111111122222222333333333
0000000000111111111222222222333333333
0000000000111111111222222222333333333
0000000000111111111222222222333333333
0000000000111111111222222222333333333
0000000000111111111222222222333333333
0000000000111111111222222222333333333
0000000001111111111222222222333333333
0000000001111111111222222222333333333
0000000001111111111222222222333333333
0000000001111111111222222222333333333
0000000001111111111222222222333333333
0000000001111111111222222222233333333
4444444455555555556666222222233333333
4444444455555555556666666667777777777
4444444445555555556666666667777777777
4444444445555555556666666667777777777
4444444445555555556666666667777777777
4444444445555555556666666667777777777
4444444445555555556666666667777777777
4444444445555555556666666667777777777
4444444445555555556666666667777777777
4444444445555555556666666667777777777
4444444445555555566666666667777777777
4444444445555555566666666667777777777
4444444445555555566666666667777777777
44444444455555555666666666677777AAAAA
8888888888888999999999999AAAAAAAAAAAA
8888888888888999999999999AAAAAAAAAAAA
8888888888888999999999999AAAAAAAAAAAA
8888888888888999999999999AAAAAAAAAAAA
8888888888888999999999999AAAAAAAAAAAA
8888888888889999999999999AAAAAAAAAAAA
8888888888889999999999999AAAAAAAAAAAA
8888888888889999999999999AAAAAAAAAAAA
8888888888889999999999999AAAAAAAAAAAA
8888888888889999999999999AAAAAAAAAAAA
```

region 的 bounding box 大约是 `13×10`、`14×9`、`10×13` 等，但边界允许有少量
阶梯形变化，所以每个 region 能同时满足四连通和124/125的全局均衡约束。

原始 flatten index 仍是 `original_id = row*37 + column`。Pack 时按 B00、B01、…、
B10 排列，每个 region 内再按原始 raster index 排序：

```text
physical slots   0..127    <- B00 的124个真实patch + 4个invalid slots
physical slots 128..255    <- B01 的124个真实patch + 4个invalid slots
...
physical slots 768..895    <- B06 的125个真实patch + 3个invalid slots
...
physical slots1280..1407   <- B10 的125个真实patch + 3个invalid slots
```

因此一帧从1369个真实 patch 变成1408个 physical slots，但仍只有1369个有效 token。
对 K64 kernel，每个 region 再物理拆成两个 half：124-token region 对应 `64+60` 个
有效 key，125-token region 对应 `64+61` 个有效 key；剩余4或3个槽由
`valid_k_counts` 屏蔽。下一帧完全重复这一分区，只给 original index 和 physical
slot 加帧偏移，不会与上一帧共享 region。

## 19. Full-model FP8/FP4 camera-pose gate（2026-09-07）

已增加默认关闭的 `fake_fp8_fp4_sparse` reference backend，并把 FP8/FP4 routing
接入完整 VGGT forward。现有默认 backend、stable backend 和 experimental backend
注册表均未改变；只有显式指定新 backend 才进入该路径。

评测使用 calibrator held-out 的 `motorcycle/bench/cake`，每类10个正式 CO3Dv2
sequence、每序列10帧、seed 0。所有六组使用相同30个 sequence key 和 frame indices，
0 invalid，实际 global sparsity 均为 51.173%。Sparse mask 固定为 sensitivity-driven
24层 schedule、Dual Avg/Max、`all_heads_global_safe`、Conditional-Dual L12-L15 和
ragged-2D layout；precision route 是唯一变化量。

| 配置 | AUC@3 ↑ | AUC@5 ↑ | AUC@15 ↑ | AUC@30 ↑ |
|---|---:|---:|---:|---:|
| Same-mask FP16 sparse | **60.765** | 72.089 | **85.679** | **90.321** |
| Pure fake FP8 | 60.938 | **72.104** | 85.649 | 90.279 |
| Pure fake FP4 | 59.086 | 70.963 | 85.195 | 89.825 |
| 50/50 random | 59.111 | 70.756 | 85.007 | 89.719 |
| 50/50 reverse | 58.593 | 70.667 | 85.190 | 90.032 |
| **50/50 score-aware** | 59.877 | 71.452 | 85.368 | 90.111 |

50/50 score-aware 相对 random 的 AUC@15/30 分别提高 **0.360/0.393 pp**，
相对 pure FP4 提高 **0.173/0.286 pp**，而相对 pure FP8 只低
**0.281/0.168 pp**。这说明 Stage-1 attention-output proxy 的方向能够传递到真实
camera-pose task，但30个序列不足以证明最终 policy 排序：score-aware 相对 reverse
的 AUC@30 仅高 0.079 pp。

当前 full-model backend 是 correctness/accuracy reference：50/50 score-aware 的
mean E2E 为 3721.3 ms，而 same-mask FP16 为 464.7 ms。该实现逐 Q128 row 调用
PyTorch matmul，并保留两套反量化 Q/K/V，因此不能作为 5090 native kernel 的性能预测。

仍需解决两个方法细节后再扩到完整数据集：其余20层当前使用 scale-free Avg/Max
rank fusion，尚未精确复刻 production consensus-vote priority；ragged logical K128
region 的两个 physical K64 half 尚未绑定到同一 precision。完整设置、逐 sequence
结果和 raw JSON 见
[`results/fake_fp8_fp4_routing/REPORT.md`](fake_fp8_fp4_routing/REPORT.md)。

## 20. DualCalib feature 是否真的必要（2026-09-10）

不能用“feature 在公式里有直觉解释”代替实证。当前已在 219.147.100.43 的四张
RTX 4090 上，对 L12–L15 的 7 个 block feature、11 个 sample/head context 以及
interaction/head identity 做 retrained leave-one-feature-out ablation。所有配置使用
相同的 17 个 fit 类别、23 个 held-out 类别、dense-PV global-rank teacher 和逐样本
有效 token-pair budget。

核心结果（L12–L15 macro relative-L2，相对 Full）：

- `avg_only`：`+13.43%`；`max_only`：`+220.25%`。Avg 是主信号，但 Max 提供不可替代
  的补充，因此 Dual pooling 的设计得到支持；
- 删除 `avg_head_ecdf`：`+3.02%`，是最重要的单个 block feature；
- 删除 head identity：`+7.73%`，说明 all-head shared budget 必须显式校准 head 差异；
- 删除全部 context：`+4.68%`，说明 context 作为一组有用；
- 删除 `max_head_ecdf`：`-1.40%`；删除全部 interaction：`-0.52%`。二者是需要通过
  真实 pose task 配对实验确认的裁剪候选。

不能声称所有 11 个 context 都已经分别证明有效。fit/held-out 实际包含 37×37、21×37、
20×37 三种 patch grid；但 `frames/grid/aspect/fill` 六项当前不进入 interaction，其线性项
对同一样本所有 head/block 添加相同常数，所以排序时严格抵消，数学上不可能改变 mask。
entropy/top-mass/disagreement 会按 head 变化并参与 interaction，但彼此存在共线性，单项
LOFO 容易被其他项补偿。后续应删除静态无效项或让它们与 block/head 特征交互，再做跨帧数、
跨 patch-grid 验证和同序列 task gate。

完整公式解释、每个 feature 的理论作用、24 组结果、逐层分析、预算检查和可复现产物见
[`results/dual_calibrator_feature_ablation/REPORT.md`](dual_calibrator_feature_ablation/REPORT.md)。

## 21. 当前 calibration set、选择依据与数据泄漏边界（2026-09-10）

当前 VGGT frozen profile
[`lofo_f10.json`](dynamic_dual_selector_p0/stage1_multiframe/lofo_f10.json) 使用
`CO3Dv2_sample` 的三段互斥 category split：

- **Fit：17 类**：`banana, baseballbat, broccoli, car, handbag, kite, apple, ball,
  bicycle, bottle, carrot, chair, donut, hairdryer, hydrant, mouse, parkingmeter`；
- **Meta：8 类**：`suitcase, toyplane, umbrella, plant, sandwich, toilet, toytrain,
  wineglass`；
- **Held-out proxy validation：23 类**：`motorcycle, bench, cake, couch, keyboard,
  skateboard, teddybear, toytruck, backpack, baseballglove, book, bowl, cellphone,
  cup, frisbee, hotdog, laptop, orange, pizza, remote, toaster, toybus, vase`。

Fit 与 meta 都使用 F4/F8/F16；`lofo_f10` 将 F10 留作 held-out frame-count validation。
每类选择按 sequence name 排序后的第一条有效本地 sequence，帧由 seed 0 稳定抽样。因而
fit 实际为 `17 categories × 3 frame counts = 51` 个 sample instance，但每类三个实例来自
同一 sequence。每个 sample/layer 最多采样 1024 个有效 Q×K block position，并保留全部
16 heads。Fit 用于拟合逐层 ridge；meta 不参与 ridge 拟合，只在 `current/fixed/
conditional/OOD fallback` 中冻结每层 policy；23 类 validation 只用于报告 held-out proxy。

这个 split 的合理部分是：fit/meta/validation category 严格不相交；多帧数 fit 覆盖
sequence-length shift；meta 与最终 proxy validation 分离；列表一旦冻结后所有消融复用，
避免反复挑有利类别。但**具体类别并不是由数学优化、随机分层、scene overlap 或语义覆盖
算法选出的**，而是 P0 开发阶段硬编码的可复现实验划分。因此论文中只能称为 fixed
development split，不能声称它天然代表完整输入分布。

更重要的是，当前 split 与正式 `CO3Dv2_fewview_annotations/*_test.jgz` 不是严格隔离。
按 `(category, sequence_id)` 核对，17 条 fit sequence 中有 5 条直接出现在正式 41 类/
2080-sequence test：

```text
apple      110_13051_23361
broccoli   372_41112_81867
donut      391_47032_93657
hydrant    167_18184_34441
mouse      107_12753_23606
```

Meta 还有 2 条、held-out proxy validation 还有 7 条与正式 test sequence 重合。即使使用的
具体 frame 不完全相同，sequence-level overlap 仍使当前 calibrator 的完整 CO3D task
数字不满足最严格的 test-independence 要求。

最终论文协议应改为：从 CO3Dv2 train/dev annotation 建立 calibration pool；先按
sequence ID 与 41 类 test annotation 做集合差，强制交集为零；再按 frame count、patch
grid/aspect ratio，以及可获得时的 frame-overlap 强弱分层抽样。fit/meta 可以保持同类别
但必须 sequence-disjoint；正式 2080 test sequence 只运行一次，不参与 feature、ridge、
OOD threshold 或 policy 选择。重拟合后需要重跑主表，当前结果保留为 development evidence。

## 22. Test-disjoint recalibration 与正式复验（2026-09-10）

上述协议已经落地。新的 calibration pool 从 `CO3Dv2_sample` 中排除所有正式
`*_test.jgz` sequence 后得到34条 sequence，按 sequence 划为18 fit、6 meta、10
validation；三段互斥，与41类/2080条正式 CO3D test 的精确交集为零。三段都覆盖
F4/F8/F10/F16，并分别覆盖 low/mid/high pose-affinity overlap proxy、20x37/21x37/37x37
patch grid 以及 square/landscape geometry。这里的 overlap 是 GT pose-affinity proxy，
不能表述为带 visibility/occlusion 的真实像素 overlap。

50%/75% 都独立重新拟合 L12-L15 conditional ridge。在 test-disjoint proxy validation
上，relative-L2 从 0.10975 降到0.07856（-28.42%），以及从0.29782降到0.18307
（-38.53%）。正式 test 启动前已经冻结 feature、ridge lambda、layer scope、sensitivity
schedule 和 inference policy；test 只用于最终一次报告。

完整 CO3D 复验结果：

| target | FP16 AUC@3/5/15/30 | INT8-QK/FP8-PV AUC@3/5/15/30 |
|---:|---:|---:|
| 50% | 45.72 / 60.42 / 81.30 / 88.62 | **46.65 / 60.94 / 81.45 / 88.69** |
| 75% | 30.59 / 48.71 / 76.51 / 85.95 | 30.74 / 48.30 / 75.99 / 85.59 |

完整 Re10K 复验结果：

| target | FP16 AUC@3/5/15/30 | INT8-QK/FP8-PV AUC@3/5/15/30 |
|---:|---:|---:|
| 50% | **16.78 / 27.80 / 57.87 / 73.19** | 16.77 / 27.63 / 57.51 / 72.94 |
| 75% | **12.78 / 22.83 / 52.91 / 69.52** | 12.67 / 22.65 / 52.66 / 69.34 |

因此 clean calibration 后，CO3D 50% 主结果没有塌陷，说明旧收益不完全来自精确
sequence leakage；但 INT8/FP8 在 Re10K 上有0.25 pp AUC@30 损失，当前正确说法是
`near-lossless on matched 50% masks`，不能宣称跨数据集绝对无损。75% 对严格阈值掉点
明显，仍不是主 Pareto 配置。

独占 RTX4090、camera-only、10帧518x518、每 backend 20次 ABBA 下，INT8/FP8 相对
FP16 的 E2E speedup 为1.078x（50%）和1.040x（75%），显存反而约增加0.07 GiB。
这进一步支持把 selector 精度和 executor 效率分开讲：DualCalib 改善选块质量，native
mixed-precision kernel 有加速，但现有 adapter/glue 与非 attention 模块限制全模型收益。

完整 split、profile、命令、8个正式 JSON、完整性审计和 latency 原始采样见
[`results/clean_dual_calibration_v1/REPORT.md`](clean_dual_calibration_v1/REPORT.md)。

最后仍需保留研究过程边界：程序上已经做到 test sequence 零直接参与，但研究者此前已
多次观察公开 CO3D test 指标，因此它不是从未看过的 blind test；论文还应使用未参与
方法选择的外部数据集做最终 external validation。

## 23. 为什么当前 Re10K AUC@30 明显低于 VGGT 论文的 85.3

当前 `73.19` 是 **50% sparsity 的 DualCalib-2D + FP16 sparse executor**，而论文
`85.3` 是 dense VGGT feed-forward 结果；两者首先不是相同方法。更关键的是，本项目的
Re10K evaluator 使用 Fast3R 发布的 `re10k_test_1800.txt`：文件实际包含1832个 scene，
当前只能获得其中1074个 scene 的所需图像，758个因视频/帧不可用而跳过。每个可用 scene
再按 `(seed=0, scene_id)` 从现有 timestamp 中稳定随机抽10帧。因此它不是论文85.3所用
数据实例和 frame selection 的已证实复刻。

这个差异不是 SparseVGGT 独有：VGGT 官方 issue #207 中已有用户报告，采用相似的
PoseDiffusion 1832-scene split 和随机10帧时，CO3D可以复现约0.88，但 Re10K 同样只有约
0.74。VGGT官方公开的 evaluation branch 提供了CO3D复现代码，却没有提供可直接复现
Re10K 85.3的冻结 scene/frame manifest；因此85.3与当前本地协议之间不能做严格绝对值
比较。

同一1074 scene、逐项相同的10帧 timestamp 上补跑 Dense FP16 后，AUC@3/5/15/30 为
`19.42/30.83/60.53/75.02`；50% sparse 为`16.78/27.80/57.87/73.19`。因此50% sparse
相对本地 Dense 的真实 AUC@30 掉点是1.84 pp，而不是相对论文85.3的12.11 pp；本地
Dense FP16与论文之间仍有10.28 pp protocol/dtype复合差距。

两条本地路径的误差都主要来自 translation direction。Dense FP16的
`RRA@30/RTA@30=100.00%/92.11%`，50% sparse为`99.95%/91.62%`。这与 Re10K 随机抽取
长视频帧后可能出现弱重叠、大运动的特点一致；稀疏化进一步影响了跨帧几何关联，但不是
绝对值偏低的主要来源。Dense FP16单次全量 evaluator telemetry 为249.78/249.20/249.88
ms（mean/median/p95），peak memory 6.386 GiB；该数字不是与 sparse 交错重复的ABBA
benchmark，不应用来宣称正式speedup。

正式诊断顺序应固定为：

1. 已完成同一1074 scene/frame manifest 的 dense FP16；继续跑 dense FP32量化dtype gap；
2. 在同一预测上复算当前/官方相对位姿与AUC实现，量化 metric gap；
3. 已完成 dense FP16 与50% sparse配对，AUC@30 sparsity gap为-1.84 pp；
4. 在获得论文所用冻结 Re10K scene/frame manifest 前，把当前结果标记为
   `Fast3R-split available-1074 protocol`，不声称直接复现或低于论文85.3。

## 24. DualCalib feature 的 clean LOFO 与公式边界（2026-09-11）

针对第20节中“static context 只产生排序不变的加性常数”这一问题，代码现已支持把
`log_frames/grid_height/grid_width/log_aspect_ratio/query_fill/key_fill` 显式放入
`block feature × context` 双线性交互。旧 profile 默认仍只使用5个 distribution context
interaction；新 all-context 版本是 opt-in，metadata 会保存实际 interaction feature。

在与正式 CO3D test 零 sequence 交集的 clean split 上，使用18条 fit sequence、10条
validation sequence，二者均覆盖F4/F8/F10/F16，对L12–L15执行31个重新拟合的LOFO/
group ablation。所有配置逐样本匹配相同有效 token-pair budget。核心结果是：

- Avg-only、Max-only、无head identity、无dynamic context分别使macro relative-L2增加
  11.65%、201.43%、7.46%、3.86%，因此Dual分支、head calibration和动态分布上下文是
  方法中的稳定组成；
- `avg_row_rank/max_row_rank/rank_product/valid_area/rank_disagreement` 的删除在四层
  一致或近一致退化；
- `agreement` 删除后反而改善0.12%，且它可由两条row rank确定，因此是冗余候选；
- entropy/top-mass单项LOFO正负混合，但删除整个dynamic context明显退化，正确表述是
  “联合distribution context有用”，而不是“每个统计量分别被证明必要”；
- head ECDF对global shared budget有显著排序作用，但贡献随layer变化，应允许per-layer
  feature choice，不能声称所有层机制完全相同。

最重要的新边界是：111维all-context interaction相对严格的69维dynamic-only legacy
对照，总体relative-L2只改善0.085%。它在F4/F8、21×37上更好，在F10/F16、37×37上
略差。这说明static conditioning可能只是在短序列/non-square输入上修正score，而不是
普遍收益。当前validation的`grid_width`恒为37，且ragged布局下`query_fill/key_fill`
高度共线，所以这些feature的单项零变化只能解释为“不可独立识别”。

据此，当前paper公式应区分两层：

1. **已冻结主方法**：7维block feature、5维dynamic distribution context interaction、
   head identity；static输入量可以作为候选条件变量描述，但不能声称已逐项证明有效；
2. **待验证扩展**：all-static interaction。只有补充portrait、37×20、20×37等不同width/
   aspect的test-disjoint calibration数据，并在独立meta split冻结策略后，才能升级为主方法。

完整逐feature表、逐frame/grid结果、四层JSON、日志和复现脚本见
[`results/dual_calibrator_feature_ablation/REPORT.md`](dual_calibrator_feature_ablation/REPORT.md)。

## 25. Paper Method 中 DualCalib 公式的最终写法建议（2026-09-11）

正文应描述与当前正式 task 结果一致的69维 frozen scorer，而不是尚未冻结的111维
all-static-interaction扩展。七维block feature应写成横向向量，避免竖式占版面。最新clean
LOFO支持保留Avg/Max两路、row rank、rank product、valid area、head calibration和
dynamic context整组；`agreement`目前没有独立收益，但为了与已报告task结果严格对应，
正文仍应说明它包含在当前frozen profile中，把裁剪结论放到ablation部分。

11维context应拆成

\[
c_h=[c^{static};c_h^{dyn}],\quad
c^{static}=[F',H',W',A',q_{fill},k_{fill}],\quad
c_h^{dyn}=[E_{avg},E_{max},D_{rank},T_{avg},T_{max}].
\]

其中static部分在一个sample内对所有head/block相同，所以当前
\(w_c^Tc_h\)中的static加性项对all-head global ranking也是共同常数，不改变mask；只有
dynamic部分能产生跨head offset。正式方法没有使用
\(f^TW_{static}c^{static}\)，因为clean ablation的总体收益只有0.085%且随frame/grid反向。

此外，当前expanded K64 DraftMap在K128-to-K64 lowering后只复制score、不重新归一化；
因此\(T_{avg/max}\)应称为`top-10% score sum`，不能写成严格probability mass。

在数学上，当前69维实现的排序可写成

\[
s_{hip}\overset{rank}{\equiv}
w_f^Tf_{hip}+w_d^Tc_h^{dyn}
+f_{hip}^TWc_h^{dyn}+\beta_h,
\]

其中省略的是对同一样本所有候选共同的static offset和layer intercept。这个
rank-equivalent公式最直接地表达了真正决定production mask的量；实现细节中再说明完整
拟合式包含11维context与intercept即可。

## 26. 删除 agreement 后的 DualCalib 公式（2026-09-11）

`agreement` 是原7维block feature的第5项：

\[
g_{hip}=1-\left|r^{avg,row}_{hip}-r^{max,row}_{hip}\right|.
\]

它只度量两路row rank是否接近：两路都高和两路都低时都可能接近1。真正强调“两路同时
重要”的是rank product。Clean LOFO中删除agreement后macro relative-L2改善0.12%，
因此它是裁剪候选；这表示其信息可被其他feature经验性代偿，不表示absolute difference
能由剩余feature的线性组合精确重建。

如果正式采用裁剪版本，block feature应改为6维：

\[
f_{hip}=[r^{avg,row}_{hip},r^{max,row}_{hip},r^{avg,head}_{hip},
r^{max,head}_{hip},r^{avg,row}_{hip}r^{max,row}_{hip},a_p]^{\mathsf T}.
\]

scorer形式不变，但 \(f_{hip}\in\mathbb R^6\)、\(W\in\mathbb R^{6\times5}\)，总design
从69列降到 \(6+11+6\times5+16=63\) 列（另加intercept）。必须用6维design重新拟合
ridge并重新跑独立task gate；不能直接从现有7维profile删除一列或只把对应权重置零。
在task gate完成前，已有CO3D/Re10K结果仍应描述为7维frozen scorer。
