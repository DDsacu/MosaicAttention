# Overlap-aware SparseVGGT：两条路线的设计与验证

> 状态：实验代码、回归测试和两条路线的首轮 GPU pilot 均已完成。

## 研究问题

已有可视化显示：有较强视图重叠的序列，其 global attention 更倾向于跨帧分布；弱重叠序列则更依赖帧内信息。本阶段将这一观察拆成两条可独立证伪的路线：

1. **路线 A：overlap-conditioned attention topology**。验证视图关系是否能够预测 global-attention 的帧间拓扑，并研究固定稀疏预算下保留跨帧连通骨架的价值。
2. **路线 B：more sparse views vs. fewer dense views**。比较 100 帧稀疏推理和 50 帧 dense 推理，判断“减少 token”与“保留更多视图但减少 interaction”哪一种更优。

所有新增功能均位于独立的 opt-in 分析脚本中，不修改默认 VGGT/SparseVGGT inference 路径。

## 路线 A：Overlap-conditioned topology

### 假设

- H1：序列的视图 affinity 越高，global attention 的帧内对角质量越低、帧间熵越高。
- H2：单条 frame-to-frame attention edge 的强度与对应视图 affinity 正相关。
- H3：在相同 frame-edge 保留预算下，强制保留视图图的 spanning tree 能保证全序列连通，仅损失很少的 attention mass。

### 实验设置

- 数据：本地 CO3Dv2 sample；首轮 8 个序列，每序列均匀抽取 10 帧。
- 模型：VGGT-1B，dense FP16，camera-only feed-forward inference，无 BA。
- 观测层：24 个 global-attention layer 中的 L00/L06/L12/L18/L23。
- Draft frame attention：对每帧 Q/K patch grid 做 `4 x 4` adaptive average pooling，再计算低分辨率 QK softmax，并聚合成 `[head, frame, frame]`。
- 视图关系：由 CO3Dv2 GT pose 的相对旋转和归一化相机 baseline 构造 affinity proxy。由于本地 sample 没有 depth，这不是严格的可见区域 IoU，只用于 oracle/correlation 分析。
- 图消融：固定保留 50% directed frame edges，并始终保留 self edge：
  - `Attention Top-K`：按 draft frame attention 直接排序；
  - `Graph-preserving`：先保留 GT-affinity maximum spanning tree 的双向边，再用 attention 分数填满完全相同的预算。

### 指标

- sequence affinity 与 diagonal attention mass 的 Spearman 相关系数；
- sequence affinity 与 normalized frame entropy 的 Spearman 相关系数；
- edge attention 与 pose affinity 的 Spearman 相关系数；
- 两种等预算 mask 的连通率、保留 attention mass、affinity-MST edge recall。

### Pilot 结果

8 个序列的 pose-affinity 范围约为 0.083–0.346。结果没有支持“pose affinity 可以统一解释所有 global layer”的强假设：

| Layer | Affinity vs. diagonal mass ρ | Affinity vs. frame entropy ρ | Mean edge attention-affinity ρ |
|---:|---:|---:|---:|
| L00 | +0.214 | -0.762 | +0.003 |
| L06 | -0.167 | -0.643 | +0.063 |
| L12 | -0.143 | -0.143 | +0.160 |
| L18 | +0.214 | **+0.548** | +0.120 |
| L23 | +0.167 | -0.381 | +0.155 |

只有 L18 呈现“affinity 越高、跨帧分布越均匀”的预期趋势；其余层方向不一致。edge-level 相关性也仅为 0.003–0.160。这意味着：

1. 用户观察到的 attention pattern 可能真实存在，但不是单一的相机距离/旋转规律；
2. 当前 pose-affinity proxy 缺少深度、遮挡、视场交集和外观可匹配性，不能等同于真实 visual overlap；
3. 不同 global layer 承担的功能不同，不能期望一个 overlap 指标对 24 层表现出相同方向。

在 50% directed frame-edge 保留率下，Attention Top-K 已在所有层和所有 8 个序列保持连通。Graph-preserving 方法因而没有连通性收益，并损失 0.6%–4.5% 的 frame-attention proxy mass。

进一步离线扫描更低 edge budget 后发现，MST safeguard 只在极稀疏/特定层有价值：

| 有效 frame-edge 预算 | Layer | Attention Top-K 连通率 | Graph-preserving 连通率 | Attention mass 变化 |
|---:|---:|---:|---:|---:|
| ≈28%（MST 最小预算） | L00 | 62.5% | **100%** | -2.34% |
| ≈28%（MST 最小预算） | L12 | 87.5% | **100%** | -9.02% |
| 30% | L00 | 75.0% | **100%** | -2.21% |
| 30% | L12 | 87.5% | **100%** | -7.44% |

其他观测层在相同预算下原本已是 100% 连通。因此路线 A 的正确后续不是“所有层统一加入 MST”，而是：只对被诊断为 topology-fragile 的层启用软连通约束，并将 GT-pose proxy 替换成 depth/feature correspondence 定义的真实 overlap 或无监督 visual affinity。

## 路线 B：More sparse views vs. fewer dense views

### 公平比较协议

从同一 CO3Dv2 序列中均匀抽取 100 帧，再从这 100 帧的位置中均匀选出 50 个共享帧：

- `Dense-50` 只输入共享 50 帧；
- `Sparse-100@50%` 输入全部 100 帧；
- `Sparse-100@75%` 输入全部 100 帧。

100 帧预测的**主指标只切回相同的共享 50 帧计算 pose AUC**。因此主精度差异来自额外 50 帧上下文和 attention 稀疏化，而不是评测帧不同。100 帧全部预测的 AUC 另作补充指标。

### 理论 attention work

忽略 block 对齐、selector 和非 attention 模块，global attention 主项与 `(1-s)F^2` 成正比。以 `Dense-50` 为 1：

| 配置 | 相对 attention work | 回答的问题 |
|---|---:|---|
| Dense-50 | 1.0x | 基准 |
| Sparse-100@50% | 2.0x | 更多上下文能否换来足够精度收益 |
| Sparse-100@75% | 1.0x | 理论 attention-FLOPs 匹配下哪种 token/edge 分配更优 |

### Sparse 配置

- INT8-QK / FP16-PV sparse backend；
- dual-budget pooling selector；
- all-heads global-safe block selection；
- 24 个 global layer 使用相同目标稀疏率，并启用 exact global budget；
- 默认 crop 预处理，模型输入宽度 518，实际高度记录在 JSON 的 inference stats 中；
- 同时报告 common-frame AUC@3/@5/@15/@30、E2E latency、peak allocated memory、实际稀疏率和 sparse profiler breakdown。

### Pilot 结果

首轮使用 `apple/110_13051_23361`：本地序列有 202 帧，原始图像为 `479 x 640`，默认 crop 后模型输入为 `518 x 518`。每个配置执行 3 次完整 shape warm-up 和 5 次正式推理；下表 latency 使用 5 次样本的 median，显存为 PyTorch peak allocated memory。

| 配置 | Common AUC@3 | AUC@5 | AUC@15 | AUC@30 | Median E2E | Peak memory | 实际稀疏率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Dense-50 | **9.90** | **25.65** | **72.08** | **85.99** | **4.776 s** | **10.256 GiB** | 0% |
| Sparse-100@50% | 8.08 | 24.82 | 71.74 | 85.72 | 8.569 s | 17.540 GiB | 50.00% |
| Sparse-100@75% | 5.22 | 18.87 | 68.40 | 83.89 | 6.705 s | 17.542 GiB | 75.00% |

相对 Dense-50：

| 配置 | ΔAUC@3 | ΔAUC@5 | ΔAUC@15 | ΔAUC@30 | Median latency | Peak memory |
|---|---:|---:|---:|---:|---:|---:|
| Sparse-100@50% | -1.82 pp | -0.83 pp | -0.33 pp | -0.27 pp | **+79.4%** | **+71.0%** |
| Sparse-100@75% | -4.68 pp | -6.78 pp | -3.68 pp | -2.09 pp | **+40.4%** | **+71.0%** |

5 次正式 latency 原始样本为：

- Dense-50：`7.401 / 6.268 / 4.768 / 4.769 / 4.776 s`；dense backend 的前两次正式调用仍有明显 transient，因此使用 median，后三次已稳定在约 4.77 s。
- Sparse-100@50%：`8.581 / 8.567 / 8.577 / 8.569 / 8.561 s`。
- Sparse-100@75%：`6.738 / 6.694 / 6.738 / 6.705 / 6.694 s`。

Sparse profiler 的每次推理均值：

| 配置 | Selector | Mask | Sparse attention kernel | Backend total |
|---|---:|---:|---:|---:|
| Sparse-100@50% | 90.2 ms | 805.9 ms | 3171.7 ms | 3259.6 ms |
| Sparse-100@75% | 90.2 ms | 584.4 ms | 1552.8 ms | 1636.7 ms |

### 路线 B 结论

1. **更多高重叠帧没有自动提高姿态精度。** 100@50% 在宽松阈值 AUC@15/AUC@30 接近 Dense-50，但没有超过它，严格 AUC@3 反而下降 1.82 个百分点。额外的近邻重复视图提供的信息不足以抵消稀疏 mask 误删的关键 interaction。
2. **相同理论 attention work 不等于相同 E2E。** 100@75% 与 Dense-50 的 `(1-s)F²` 相同，但仍需处理两倍 patch embedding、local attention、MLP、normalization 和输出 head；另外还有约 674.5 ms 的 selector+mask，以及 block-sparse kernel 的利用率损失，所以 median E2E 仍慢 40.4%。
3. **Attention sparsity 不会自动降低所有 activation memory。** 两个 100 帧 sparse 配置的 peak memory 几乎相同，均比 Dense-50 高约 71%；大量显存随 token 数线性增长，而不是随保留 attention block 数下降。
4. **当前更有希望的路线是联合预算。** 先进行 overlap-aware frame/keyframe selection，去除低增益重复帧；再在保留的 view graph 内进行 block sparsity。也就是同时优化“保留哪些节点”和“保留哪些边”，而不是只对 100 帧全体做 edge pruning。

该结果目前只是 1 个高重叠序列的 pilot，不能直接推广到完整 CO3Dv2。下一轮应分层选择 high/medium/low-overlap 序列各至少 10 个，并报告精度收益与 sequence affinity 的相关性；如果 sparse-100 只在 low/medium-overlap 序列获益，就能形成 input-adaptive frame/edge budget 的直接依据。

## 复现命令

在 `/home/pzz/sparsevggt` 下运行：

```bash
export CUDA_HOME=/usr/local/cuda-12.8
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/extras/CUPTI/lib64:/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}

# 路线 A：8 个序列的 overlap-attention topology pilot
/home/pzz/miniforge3/envs/sparsevggt/bin/python -m evaluation.analyze_overlap_attention_topology \
  --categories apple,ball,cellphone,toaster \
  --max-sequences 8 --num-frames 10 \
  --layers 0,6,12,18,23 --frame-keep-ratio 0.5 \
  --output results/overlap_topology/overlap_attention_topology.json

# 路线 B：100 sparse vs. 50 dense，稳定 latency benchmark
/home/pzz/miniforge3/envs/sparsevggt/bin/python -m evaluation.run_view_budget_tradeoff \
  --categories apple --max-sequences 1 \
  --runs dense50,sparse100_50,sparse100_75 \
  --warmup-runs 3 --repeats 5 \
  --output results/view_budget_tradeoff/view_budget_tradeoff_r5.json
```

## 可复现产物

- 路线 A 实现：[`evaluation/analyze_overlap_attention_topology.py`](../../evaluation/analyze_overlap_attention_topology.py)
- 路线 B 实现：[`evaluation/run_view_budget_tradeoff.py`](../../evaluation/run_view_budget_tradeoff.py)
- 共用采样/affinity/graph 工具：[`evaluation/view_overlap.py`](../../evaluation/view_overlap.py)
- 单元测试：[`tests/test_view_overlap.py`](../../tests/test_view_overlap.py)
- 固定帧选择协议：[`results/view_budget_tradeoff/protocol.json`](../view_budget_tradeoff/protocol.json)
- 路线 A 原始结果：[`results/overlap_topology/overlap_attention_topology.json`](../overlap_topology/overlap_attention_topology.json)
- 路线 B 首轮结果：[`results/view_budget_tradeoff/view_budget_tradeoff.json`](../view_budget_tradeoff/view_budget_tradeoff.json)
- 路线 B 稳定 benchmark：[`results/view_budget_tradeoff/view_budget_tradeoff_r5.json`](../view_budget_tradeoff/view_budget_tradeoff_r5.json)

## 回归与回退

- 新增测试 6 项通过；项目完整测试 58 项通过。
- 新路线均为独立命令入口，未传入任何新参数时，原有 evaluation、mask selection 和 kernel 行为不变。
- 无需回滚核心代码即可停用：不调用上述两个脚本即可。
