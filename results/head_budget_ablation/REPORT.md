# Draft-attention 跨 head 共享预算消融

## 结论

在相同 draft attention、相同 sensitivity-driven 24 层稀疏率分布、相同 INT8-QK/FP16-PV kernel，以及整网实际稀疏率严格为 50% 的条件下，当前 dual + all-head safe heuristic 在CO3Dv2 camera pose上明显优于每个head独立使用等额预算。这个结论目前只适用于该任务和当前score构造；不同head的score calibration与depth/point/reconstruction泛化尚未验证。

完整 CO3Dv2（41 类、2080 序列）结果：

| Block budget | AUC@3 ↑ | AUC@5 ↑ | AUC@15 ↑ | AUC@30 ↑ |
|---|---:|---:|---:|---:|
| Per-head equal budget | 39.91 | 56.47 | 79.87 | 87.85 |
| All-head shared budget + row safeguard | **44.26** | **59.24** | **80.72** | **88.26** |
| 绝对变化（百分点） | **+4.35** | **+2.76** | **+0.85** | **+0.41** |

收益在严格姿态阈值 AUC@3/AUC@5 上最大，说明跨-head分配主要减少高精度姿态估计的失败，而不是只改善宽松阈值。AUC@15 在 41/41 个类别上均提升，结果不是少数类别拉高的平均值。

## 比较的定义

pooling 后的 draft attention 始终保持 kernel 兼容形状：

```text
[B, H, Q_blocks, K_blocks]
```

这里没有在特征维拼接 Q/K，也没有改变 sparse kernel 的 mask layout；“拼接”只发生在 block score 排序阶段。

- `head_global`：对每个 `(B,H)` 独立展平 `Q_blocks × K_blocks` 并排序；每个 head 的总预算相同。为每个 `(head, query block)` 预留至少一个 patch block，剩余预算在该 head 内竞争。
- `all_heads_global_safe`：先对每个 `(head, query block)` 保留一个最高分 patch block，再把所有 head 的剩余候选逻辑展平为 `H × Q_blocks × K_blocks`，在同一个总预算内全局排序。最终再还原为 `[B,H,Q_blocks,K_blocks]` boolean mask。
- 两者都继续强制保留包含 VGGT special tokens 的 key blocks，并使用完全相同的整层整数 removal budget。

因此，本实验真正隔离的变量是：**剩余 block budget 是否允许在 head 之间重新分配**。

需要补充一个实现层面的限制：dual分支并不是先得到完全校准的统一score再做一次跨-head top-k。Avg和Max分支首先各自使用当前selection scope生成mask；在`all_heads_global_safe`下，这一步已经会跨head比较raw row-softmax probability。随后代码用两路mask的2/1/0投票表示共识/分歧/共同拒绝，并以两路row-local rank均值作tie-break，最后再次执行all-head safe exact-budget选择。row rank只校准同一query row内的顺序，不能消除前置raw-probability选择中的head entropy/peakiness偏差。

## 为什么必须有 row safeguard

同时实现了与 DraftAttention 官方实现更接近的纯展平模式：

- `head_global_pure`：每个 head 内直接做纯全局 top-k；
- `all_heads_global`：所有 head 直接做纯全局 top-k。

纯 per-head 版本在 fast evaluation 运行到 `pizza/380_44969_89951` 时产生 NaN：

- 从 global layer 13 开始出现没有任何 patch key 的 query row；
- layer 14–23 每层有 272–592 个空 patch row；
- 最终 90/90 个 pose encoding 值和 120/120 个 extrinsic 值均为非有限值；
- special-token block 虽然仍被强制保留，但不足以阻止该数值失败。

同一序列换回 `head_global` 或 `all_heads_global_safe` 后，24 层空 patch row 均为 0，pose 全部有限，实际整网稀疏率仍为 0.5。因此纯全局 top-k 不能作为当前 VGGT kernel 下的有效精度基线；row safeguard 是数值正确性约束，而不是为了偏向某个实验组。

失败日志与部分结果：

- [`head_global_pure` 日志](fast/avg_head_global_pure.log)
- [`head_global_pure` 部分结果](fast/avg_head_global_pure.json)

## 实验设置

| 项目 | 设置 |
|---|---|
| 模型 | `facebook/VGGT-1B` |
| 数据 | CO3Dv2 official-style seen evaluation |
| 完整规模 | 41 类、2080 序列、每序列 10 帧 |
| Fast 规模 | 41 类、每类最多 10 序列，共 399 序列 |
| 帧选择 | seed 0；成对实验的 sequence key 与 frame index 完全一致 |
| 输入预处理 | balanced、目标长边 512；实际模型输入宽 518，高度 196–518 |
| BA | 不使用 |
| Sparse backend | INT8-QK / FP16-PV |
| Draft selector | avg/max dual pooling、`dual_budget` fusion |
| Token layout | `frame_major_1d` |
| Block size | Q=128、K=64 |
| Layer schedule | sensitivity-driven，逐层 0.30–0.70，整网目标 0.50 |
| 实际整网稀疏率 | 两组所有样本 min/mean/max 均为 0.5000 |
| GPU | NVIDIA GeForce RTX 4090 |

逐层 schedule 来源：[`p1_causal_schedule_50.json`](../mask_selection_p0_p3/p1_causal_schedule_50.json)。

## Fast 筛选实验

Fast 阶段同时比较 avg pooling 与 dual pooling，用于确认跨-head共享预算是否依赖 score 质量。

| Selector | Budget | AUC@3 | AUC@5 | AUC@15 | AUC@30 |
|---|---|---:|---:|---:|---:|
| Avg | Per-head | 39.55 | 56.25 | **80.33** | **88.36** |
| Avg | All-head safe | **39.86** | **56.38** | 80.11 | 88.17 |
| 变化（百分点） |  | +0.31 | +0.13 | -0.22 | -0.19 |
| Dual | Per-head | 39.40 | 56.38 | 80.47 | 88.38 |
| Dual | All-head safe | **43.74** | **59.23** | **81.33** | **88.78** |
| 变化（百分点） |  | **+4.33** | **+2.85** | **+0.86** | **+0.40** |

观察：

1. Avg draft score 直接跨 head 比较时，只改善 AUC@3/AUC@5，却小幅损伤 AUC@15/AUC@30，说明单路 raw score 的跨-head可比性不足。
2. Dual pooling 把avg/max共识作为主要优先级，并用两路row rank打破同一vote组内的并列；这可能提高priority的鲁棒性，但不能证明head间概率已经校准。此时跨-head共享预算在camera pose四个指标上全部提升。
3. 因此，“拼接全部head”本身不是充分条件。当前实验支持“dual voting/rank + shared budget”是camera任务上的有效heuristic；是否来自真正的head重要性分配，仍需raw probability、row-rank、empirical-CDF、entropy/temperature calibration的同预算消融。

Fast 完整结果：

- [Avg / per-head](fast_safe/avg_head_global.json)
- [Avg / all-head safe](fast_safe/avg_all_heads_global_safe.json)
- [Dual / per-head](fast_safe/dual_budget_head_global.json)
- [Dual / all-head safe](fast_safe/dual_budget_all_heads_global_safe.json)

## 完整 CO3Dv2 评测

Fast 中最优的 dual pooling 组合在完整数据上复验：

| 指标 | All-head safe | Per-head | Δ（百分点） | 类别 Win/Tie/Loss |
|---|---:|---:|---:|---:|
| AUC@3 | **44.26** | 39.91 | **+4.35** | 39 / 0 / 2 |
| AUC@5 | **59.24** | 56.47 | **+2.76** | 39 / 0 / 2 |
| AUC@15 | **80.72** | 79.87 | **+0.85** | 41 / 0 / 0 |
| AUC@30 | **88.26** | 87.85 | **+0.41** | 39 / 0 / 2 |

结果文件：

- [Per-head equal budget，2080 sequences](full_safe/dual_budget_head_global.json)
- [All-head shared budget + safeguard，2080 sequences](full_safe/dual_budget_all_heads_global_safe.json)
- [机器可读汇总](summary.json)

两份结果已经核验：类别、序列 key、每个序列的 `frame_indices` 全部一致，`skipped=0`，所有数值有限。

## 延迟与显存

完整评测的分项均为每个样本 24 个 global-attention layer 的累计值：

| Budget | Selector | Mask | Sparse kernel | Backend total | E2E mean / median | Peak mean |
|---|---:|---:|---:|---:|---:|---:|
| Per-head | 9.24 ms | 13.60 ms | 24.94 ms | 31.78 ms | 409.29 / 476.85 ms | 6.849 GiB |
| All-head safe | 9.24 ms | 14.95 ms | 25.18 ms | 31.79 ms | 431.28 / 478.65 ms | 6.849 GiB |

两种方法选择的 block 总量相同，所以 sparse kernel、backend 和显存基本不变，这是预期现象。跨-head mask 排序本身比逐-head排序约多 1.35 ms/样本。

完整任务运行时曾被其他 GPU 进程抢占并通过按类别原子 checkpoint 重试；Fast 中 all-head E2E 反而比 per-head 略低，而完整集 mean E2E 略高，方向不一致。因此这些 E2E 数字只能证明没有量级上的额外开销，不能作为严格性能结论。论文 latency 应在独占 GPU、固定输入 shape、充分 warm-up 后重复测量。

## 与相关工作的关系

- [DraftAttention](https://arxiv.org/abs/2505.14708) 用低分辨率 Q/K attention 指导 block sparsity。其[官方代码](https://github.com/shawnricecake/draft-attention/blob/master/draft_attention.py#L1135-L1171)逐 head 展平和 top-k，更接近本实验的 `head_global_pure`，没有直接验证 VGGT 中的跨-head共享 block budget。
- [Ada-KV](https://arxiv.org/abs/2407.11550) 明确指出统一的 per-head KV budget 忽略 head 异质性；其算法将各 head attention weight 拼接、执行全局 top-budget，再统计每个 head 获得的自适应预算。这与本实验的预算分配逻辑高度相似，但任务是 LLM KV eviction，不是 VGGT block-sparse attention。
- [MoA](https://arxiv.org/abs/2406.14909) 同样利用 layer/head 异质性分配不同 attention span，为非均匀 head budget 提供旁证。

本实验补充的直接证据是：在VGGT的CO3Dv2 camera-pose任务中，跨-head共享block budget可行，而且在当前dual heuristic下稳定改善AUC；同时，未经保护的纯全局top-k会产生空query row和数值失败。它尚未证明不同head raw score天然可比，也没有完成depth/point/reconstruction验证。

## 实现与回归

- Scope 配置与兼容说明：[`sparse_vggt/config.py`](../../sparse_vggt/config.py)
- 跨-head精确预算和 row safeguard：[`sparse_vggt/mask.py`](../../sparse_vggt/mask.py)
- Evaluation CLI：[`evaluation/model_runner.py`](../../evaluation/model_runner.py)
- 单元测试：[`tests/test_mask.py`](../../tests/test_mask.py)、[`tests/test_schedule.py`](../../tests/test_schedule.py)

默认 `selection_scope="row"` 未修改；所有新策略均为显式 opt-in，因此原有配置可以无差距回退。`py_compile` 和完整 `unittest` 共 45 项全部通过。

## 复现命令

在 `/home/pzz/sparsevggt` 下运行：

```bash
export CUDA_HOME=/usr/local/cuda-12.8
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/extras/CUPTI/lib64:/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}

SPARSE_RATIOS=$(/home/pzz/miniforge3/envs/sparsevggt/bin/python -c \
  'import json; print(",".join(map(str,json.load(open("results/mask_selection_p0_p3/p1_causal_schedule_50.json"))["ratios"])))')

/home/pzz/miniforge3/envs/sparsevggt/bin/python -m evaluation.evaluate_co3d \
  --attention sparse \
  --sparse-backend int8_fp16_sparse \
  --sparse-ratio 0.5 \
  --layer-sparse-ratios "$SPARSE_RATIOS" \
  --pool-mode dual_budget \
  --selection-scope all_heads_global_safe \
  --token-layout frame_major_1d \
  --dtype float16 \
  --seed 0 \
  --profile \
  --output results/head_budget_ablation/full_safe/dual_budget_all_heads_global_safe.json
```

把 `--selection-scope all_heads_global_safe` 改为 `head_global` 即得到严格匹配的 per-head 对照；增加 `--fast-eval` 即运行 fast protocol。中断后可追加 `--resume` 从已完成类别继续。

## 下一步

1. 将最少每 row 一个 block 推广为可调 safeguard（例如最少 1/2/4 个），寻找稳定性与全局分配自由度的 Pareto 点。
2. 统计每层、每 head 获得的实际 block budget，以及不同输入间 budget 的稳定性，验证收益是否来自持续重要的几何 head。
3. 比较 raw probability、row-rank、head-normalized score 和可学习温度，进一步提高跨-head score calibration。
4. 把共享预算与现有 P0–P3 的 special-token/value-aware score 组合，优先尝试 dual + special/value proxy，而不是继续提高纯 QK selector 复杂度。
5. 在独占 GPU 上做固定 shape latency benchmark；全局 top-k 若成为瓶颈，再实现分层 top-k（head-local候选预筛 + cross-head merge）。
