# Concentration-driven layer-wise sparsity：Stage 2 完整评测

## 结论

在所有 24 个 VGGT global-attention layer 的**平均稀疏率严格保持 50%**时，使用 calibration attention concentration 分配逐层稀疏率，比旧的 uniform 50% baseline 得到更好的 CO3Dv2 pose AUC：

| 配置 | AUC@3 ↑ | AUC@5 ↑ | AUC@15 ↑ | AUC@30 ↑ |
|---|---:|---:|---:|---:|
| Uniform 50%, INT8-QK/FP16-PV | 29.32 | 47.86 | 76.55 | 86.12 |
| Concentration-driven 50%, INT8-QK/FP16-PV | **32.80** | **50.44** | **76.99** | **86.18** |
| 绝对变化（百分点） | **+3.49** | **+2.59** | **+0.44** | **+0.07** |

结果表明 layer-wise 分配是可行的，而且严格阈值 AUC@3/AUC@5 的收益最明显。当前结果应视为开发阶段证据，而不是最终论文数字：calibration 使用了本地 CO3Dv2 sample，类别与完整 seen split 有重叠，后续应改用严格隔离的 calibration split 再复验。

## 实验设置

- 模型：`facebook/VGGT-1B`
- 数据协议：本项目的 `VGGT official CO3Dv2 feed-forward pose evaluation`
- 完整评测：41 类、2080 序列、每序列 10 帧、seed 0、无 BA
- 后端：`int8_fp16_sparse`（INT8 QK、FP16 PV）
- 推理 dtype：FP16
- 目标平均稀疏率：0.50
- 逐层边界：0.30–0.70
- concentration amplitude：0.20
- GPU：NVIDIA GeForce RTX 4090

新旧结果的类别、序列 key 和每个序列的 `frame_indices` 均完全一致，因此 AUC 对比使用了相同输入。

## 方法

Calibration 使用 48 个 CO3Dv2 sample 类别，每类 1 个序列、每序列 10 帧。收集阶段运行 FP16 sparse 路径但使用 100% block mask，不预先丢弃注意力块。统计对象与实际 selector 一致，是 pooled-QK 得到的 block probability。

每层统计：

- top-10% block attention mass；
- normalized attention entropy；
- Gini coefficient；
- 三项 rank-normalize 后等权融合成 `concentration_score`。

分数越集中，分配的 sparsity ratio 越高。映射后再做有上下界约束的均值投影，并通过整数 block-removal budget 保证整网实际平均稀疏率精确等于目标值。

## 冻结后的 24 层 schedule

```text
layer    00    01    02    03    04    05    06    07
ratio  .352  .317  .422  .474  .457  .509  .526  .491

layer    08    09    10    11    12    13    14    15
ratio  .387  .439  .543  .596  .630  .648  .700  .683

layer    16    17    18    19    20    21    22    23
ratio  .665  .561  .404  .613  .335  .578  .300  .370
```

简单可视化（条越长表示越稀疏）：

```text
L00 35%  ███████
L01 32%  ██████
L02 42%  ████████
L03 47%  █████████
L04 46%  █████████
L05 51%  ██████████
L06 53%  ███████████
L07 49%  ██████████
L08 39%  ████████
L09 44%  █████████
L10 54%  ███████████
L11 60%  ████████████
L12 63%  █████████████
L13 65%  █████████████
L14 70%  ██████████████
L15 68%  ██████████████
L16 67%  █████████████
L17 56%  ███████████
L18 40%  ████████
L19 61%  ████████████
L20 33%  ███████
L21 58%  ████████████
L22 30%  ██████
L23 37%  ███████
```

## 完整 evaluation 结果

| 检查项 | 结果 |
|---|---:|
| 类别数 | 41 |
| 序列数 | 2080 |
| 跳过序列 | 0 |
| actual global sparsity，mean/min/max | 0.5000 / 0.5000 / 0.5000 |
| mean layer sparsity，mean/min/max | 0.5000 / 0.5000 / 0.5000 |
| 最大 global target error | 0.0000 |
| 推理 latency，mean / median | 386.59 / 465.77 ms |
| peak memory，mean / max | 6.848 / 7.026 GiB |

相对旧 uniform baseline：

| 指标 | Concentration | Uniform | 变化 |
|---|---:|---:|---:|
| mean latency | 386.59 ms | 377.72 ms | +2.35% |
| median latency | 465.77 ms | 453.08 ms | +2.80% |
| mean peak memory | 6.848 GiB | 6.848 GiB | 0 |
| max peak memory | 7.026 GiB | 7.026 GiB | 0 |

逐类别 win/tie/loss（Concentration 对 Uniform）：

| 指标 | Win | Tie | Loss |
|---|---:|---:|---:|
| AUC@3 | 37 | 0 | 4 |
| AUC@5 | 37 | 0 | 4 |
| AUC@15 | 31 | 0 | 10 |
| AUC@30 | 25 | 0 | 16 |

延迟差异很小，并且当前是单次、非专用 benchmark 的端到端逐样本计时，因此不能据此断言 layer-wise schedule 固有地慢 2.35%。它至少说明当前版本没有带来 latency 优化；要做性能结论，应固定输入 shape，warm-up 后重复测量 kernel 与 E2E。

旧 uniform 结果记录的平均 `mean_layer_sparsity` 为 0.49364，而新路径通过全局整数预算做到精确 0.50000。新配置在略高的真实稀疏率下仍提升 AUC，是正向信号，但这也意味着两者不是“逐层相同整数预算”的严格消融；下一轮应使用新 exact-budget 实现重新跑 uniform 0.5。

## 复现命令

在 `/home/pzz/sparsevggt` 下运行：

```bash
export CUDA_HOME=/usr/local/cuda-12.8
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/extras/CUPTI/lib64:/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}

/home/pzz/miniforge3/envs/sparsevggt/bin/python -m evaluation.evaluate_co3d \
  --attention sparse \
  --sparse-backend int8_fp16_sparse \
  --sparse-ratio 0.5 \
  --layer-sparsity-profile results/layerwise_concentration_stage2/co3d_sample_pooled_qk_profile.json \
  --layer-sparsity-min 0.3 \
  --layer-sparsity-max 0.7 \
  --layer-sparsity-amplitude 0.2 \
  --dtype float16 \
  --seed 0 \
  --output evaluation/outputs/co3d_seen_concentration50_int8_fp16_sparse_full.json
```

## 产物与实现位置

- Calibration profile：`results/layerwise_concentration_stage2/co3d_sample_pooled_qk_profile.json`
- Frozen schedule：`results/layerwise_concentration_stage2/concentration_schedule_50.json`
- 完整结果：`evaluation/outputs/co3d_seen_concentration50_int8_fp16_sparse_full.json`
- Uniform 对照：`evaluation/outputs/co3d_seen_int8_fp16_sparse.json`
- Concentration 统计：`sparse_vggt/concentration.py`
- 分数到 ratio 映射：`sparse_vggt/schedule.py`
- Attention selector 采样：`sparse_vggt/integration/attention.py`
- Evaluation CLI/profile 加载：`evaluation/model_runner.py`

## 回归验证

`py_compile` 通过；`python -m unittest discover -s tests -q` 共 14 项测试全部通过，包括 CUDA backend/full-mask、mask 和 layer-wise schedule 测试。
