# Anemoi ragged 2D pooling：P2.0 离线门禁

更新日期：2026-08-31

## 结论

P2.0及扩样本门禁已完成，结论是：**当前Anemoi-native ragged 2D dual pooling不进入pack/execute或task evaluation。** 在相同物理`Q128×K64` block-pair预算和50%目标稀疏率下：

- 4 帧：dual output relative-L2 从 `0.23123` 上升到 `0.26360`，恶化 **14.00%**；
- 10 帧：从 `0.21968` 上升到 `0.24772`，恶化 **12.76%**；
- 100% mask dense invariant 和整数 block budget 均通过，因此这不是 mask 数量错误或 pack/unpack 数值错误；
- 有效 lane utilization 从约 `99.2%/99.7%` 降到 `93.0%/94.3%`，说明 per-frame spatial region 的边界容量损失是重要原因；
- 最初3个`37×37`类别中，L12–L15在4帧和10帧上均优于1D，hybrid relative-L2分别降低2.49%和2.43%；
- 但预注册L12–L15扩大到全部48个sample类别后，ragged actual-dual relative-L2由`0.11653`恶化到`0.12581`，即**+7.96%**，只在19/48类别获胜；
- ragged PV-oracle仍改善4.16%，并在35/48类别获胜，说明layout存在上界，但当前dual selector无法实现；
- 失败高度依赖输入shape：`37×37`和`20×37`分别改善2.39%/5.08%，而`21×37`因13.28% ragged lane padding恶化33.82%。

因此，24层uniform和L12–L15 expanded gate都失败，按预设顺序停止在selector/layout阶段。不能用最初3类结果继续开发kernel；下一步必须先解决shape-dependent partition效率和ragged draft-to-oracle gap。当前稳定路径和默认配置均未修改。

**后续selector更新（2026-08-31）：** 训练自由的score calibration在48类上只能小幅缩小ragged gap；严格25类calibration/23类held-out validation的dense-teacher rank模型将L12–L15 aggregate relative-L2从`0.10093`降到`0.09386`（-7.00%），但L13仍恶化且PV oracle为`0.04484`。因此结论仍是“不进入production execution”，但下一步已从泛化的score搜索收敛到calibration-only layer policy、joint head-calibrated teacher和严格有效预算，详见第10节。

## 1. 实现边界

本轮增加的是旁路诊断，不替换 VGGT forward：

- [`anemoi_ragged_2d.py`](../../sparse_vggt/anemoi_ragged_2d.py)：从最新 Anemoi 源码动态加载 exact-cover spatial partition，记录源文件 SHA256；提供 pack/unpack、valid count 和 masked FP32 Avg/Max pooling；
- [`analyze_anemoi_ragged_2d_p2.py`](../../evaluation/analyze_anemoi_ragged_2d_p2.py)：捕获 dense VGGT 的 Q/K/V，在相同物理 block-pair budget 下比较 1D 与 ragged 2D；
- [`analyze_ragged_2d_layout_oracle.py`](../../evaluation/analyze_ragged_2d_layout_oracle.py)：扩展为可评估额外 draft selection，并报告与 PV oracle 的 overlap；默认旧接口保持不变；
- [`test_anemoi_ragged_2d.py`](../../tests/test_anemoi_ragged_2d.py)：验证精确分区、round-trip、Avg/Max reference、two-K64 lowering 和扩展 oracle metrics。

Anemoi partition 源文件 SHA256 为 `02720c652cab59538d1667436e1ad6495d5029f03f2a9200810df4863fb34a33`。这避免用 SparseVGGT 早期近似 ragged partition 冒充最新 Anemoi 实现。

## 2. 比较方法

### 稳定 1D baseline

```text
frame-major patch sequence
  -> Q 每连续 128 tokens pooling
  -> K 每连续 64 tokens pooling
  -> Avg/Max dual draft scores
  -> exact all-head-safe block budget
```

### Anemoi-native ragged 2D

```text
每帧 [37,37] patch grid
  -> Anemoi exact-cover spatial regions，每个 region 容量 Q128
  -> Q/K 在同一 spatial region 上分别做 masked Avg/Max pooling
  -> logical region DraftMap
  -> 每个 logical K region materialize 为相邻两个 physical K64 blocks
```

同时测试两种 lowering：

1. `dual_expanded_k64`：将 region score复制到两个 K64 半块，允许当前 exact-budget selector独立选择半块；
2. `dual_region_coupled`：忠实复现 Anemoi route，选中 region 后同时保留两个 K64 半块。

两者结果非常接近，说明本轮退化主要不是 two-K64 coupling 导致，而是 spatial grouping、pooling语义和边界 lane utilization共同造成。

## 3. 实验设置

- 模型：`facebook/VGGT-1B`，dense forward仅用于捕获每层 Q/K/V；
- 数据：CO3Dv2 sample 中 `ball`、`apple`、`hydrant` 各一个序列；
- 输入：分别取4帧和10帧，模型输入均为 `518×518`，patch grid为 `37×37`；
- global layers：全部24层；heads：全部16个；
- sparsity：0.5；Q/K物理块：`128×64`；
- selector：Avg/Max dual，all-head global safe exact budget；
- 比较预算：每层选中的物理 `Q128×K64` block-pair 数与稳定1D路径完全相同；
- 指标：dense attention mass、PV/output relative-L2、cosine、PV-oracle overlap、真实token-pair IoU和useful lane utilization；
- 诊断限定：没有运行任务head，不能把这些proxy直接写成CO3D AUC或多任务精度。

## 4. 总体结果

### 4 帧，3 categories × 24 layers × 16 heads

| Layout / selection | Retained mass ↑ | Output relative-L2 ↓ | Cosine ↑ | PV-oracle recall ↑ | Useful lanes ↑ |
|---|---:|---:|---:|---:|---:|
| Stable 1D dual | 0.71254 | **0.23123** | **0.97540** | **0.73799** | **99.20%** |
| Ragged 2D expanded-K64 dual | 0.70601 | 0.26314 | 0.96910 | 0.72175 | 92.98% |
| Ragged 2D region-coupled dual | 0.70593 | 0.26360 | 0.96900 | 0.72162 | 92.95% |

Ragged region-coupled 与 stable 1D 的真实token-pair IoU为 `0.54388`。ragged 2D不是对原mask的小扰动，而是明显改变了被保留的token pair。

### 10 帧，3 categories × 24 layers × 16 heads

| Layout / selection | Retained mass ↑ | Output relative-L2 ↓ | Cosine ↑ | PV-oracle recall ↑ | Useful lanes ↑ |
|---|---:|---:|---:|---:|---:|
| Stable 1D dual | **0.71541** | **0.21968** | **0.97767** | **0.73302** | **99.67%** |
| Ragged 2D expanded-K64 dual | 0.71476 | 0.24764 | 0.97245 | 0.72106 | 94.31% |
| Ragged 2D region-coupled dual | 0.71473 | 0.24772 | 0.97243 | 0.72100 | 94.30% |

真实token-pair IoU为 `0.54873`。另外，ragged oracle虽保留更多attention mass，但PV-oracle relative-L2仍由1D的`0.19061`恶化到`0.22194`。这再次说明“保留attention probability更多”不等于“更接近dense PV输出”。

## 5. Layer-wise 现象

下表是 ragged region-coupled dual 相对 stable 1D dual 的 output relative-L2变化；负数代表ragged更好。

| Layer | 4 frames | 10 frames | 判定 |
|---:|---:|---:|---|
| L10 | +7.05% | +2.87% | 1D更好 |
| L11 | +5.08% | +0.13% | 基本持平/1D更好 |
| L12 | **-3.07%** | **-8.11%** | ragged更好 |
| L13 | **-15.73%** | **-19.06%** | ragged更好 |
| L14 | **-22.54%** | **-30.68%** | ragged更好 |
| L15 | **-23.87%** | **-25.85%** | ragged更好 |
| L16 | +4.17% | +0.13% | 基本持平/1D更好 |
| L17 | +13.71% | +15.79% | 1D更好 |

24层中只有L12–L15在两种帧数上均获益，而且边界非常一致。由原始误差平方重新聚合的hybrid proxy如下：

| Route | 4-frame relative-L2 ↓ | 10-frame relative-L2 ↓ | 4f/10f retained mass ↑ |
|---|---:|---:|---:|
| Stable 1D all layers | 0.23123 | 0.21968 | 0.71254 / 0.71541 |
| Ragged 2D all layers | 0.26360 | 0.24772 | 0.70593 / 0.71473 |
| **Ragged only L12–L15** | **0.22548** | **0.21433** | **0.71606 / 0.72070** |
| Hybrid相对stable变化 | **-2.49%** | **-2.43%** | +0.00352 / +0.00528 |

这是3-category离线proxy，不是task metric。它只用于预注册L12–L15扩样本门禁；后续48-category结果否定了直接进入P2.1 execution的条件。

## 6. 48-category扩样本门禁

为避免最初3类的`37×37`单一shape造成选择偏差，在修改production前冻结L12–L15，然后对CO3Dv2 sample全部48类、每类一个序列、每序列10帧进行验证。中途曾启动全24层版本，但确认门禁只依赖预注册4层后主动停止，partial log保留但不进入结果；正式JSON只包含L12–L15。

### 总体结果

| Route | Output relative-L2 ↓ | Retained mass ↑ | Useful lanes ↑ | 类别wins |
|---|---:|---:|---:|---:|
| Stable 1D dual | **0.11653** | 0.87712 | **99.17%** | — |
| Ragged 2D dual | 0.12581 | **0.87772** | 88.23% | 19/48 |
| Stable 1D PV-oracle | 0.05792 | 0.93269 | **99.18%** | — |
| Ragged 2D PV-oracle | **0.05551** | **0.93977** | 88.58% | 35/48 |

Actual dual恶化7.96%，但oracle改善4.16%。因此当前瓶颈不是“ragged layout完全没有有用mask”，而是Avg/Max region score、跨region排序和固定物理预算无法稳定找出这些block。

### 按layer

| Layer | Stable dual L2 ↓ | Ragged dual L2 ↓ | 变化 | Oracle变化 |
|---:|---:|---:|---:|---:|
| L12 | **0.13499** | 0.16030 | +18.75% | -1.19% |
| L13 | **0.12055** | 0.13376 | +10.95% | -5.22% |
| L14 | 0.10590 | **0.10408** | **-1.73%** | -11.35% |
| L15 | **0.12915** | 0.14898 | +15.35% | -5.04% |

扩大样本后只有L14 actual-dual仍略优，不能继续把L12–L15整体称为稳定候选。

### 按patch grid

| Patch grid | 类别数 | Ragged padding | Stable dual L2 ↓ | Ragged dual L2 ↓ | 变化 | Oracle变化 |
|---|---:|---:|---:|---:|---:|---:|
| `37×37` | 31 | 2.77% | 0.11336 | **0.11064** | **-2.39%** | -14.39% |
| `20×37` | 2 | 3.65% | 0.12521 | **0.11885** | **-5.08%** | -13.82% |
| `21×37` | 15 | 13.28% | **0.12574** | 0.16826 | **+33.82%** | +21.30% |

`21×37`每帧有777 tokens，Anemoi Q128 region需要7 blocks，即896 slots，空119 lanes/frame；稳定1D跨frame连续分块只产生很少tail。当前“每帧独立exact-cover”在block数意义上最少，但相对允许跨frame连续装填的1D路径仍有明显物理容量损失。这里的exact-cover指真实token不重复、不遗漏，不等于物理lane无padding。

一个按`padding_ratio`回退1D的shape-aware策略从这批结果看可能有效，但该阈值是在观察48类后提出，不能用同一数据当作无偏验证。它只能作为新假设，在独立序列/数据集上预注册阈值后再测试。

### 扩样本门禁结论

| Gate | 结果 |
|---|---|
| Exact physical block-pair budget | Pass |
| 100% mask dense invariant | Pass |
| Ragged PV-oracle不差于1D | Pass（-4.16%） |
| Ragged actual dual不差于1D | **Fail（+7.96%）** |
| Proceed to pack/execute | **No** |

## 7. 原始24层门禁判定

| Gate | 4 frames | 10 frames |
|---|---|---|
| Exact physical block-pair budget | Pass | Pass |
| 100% mask dense invariant | Pass | Pass |
| Ragged oracle-PV L2不差于1D | **Fail** | **Fail** |
| Expanded-K64 dual L2不差于1D | **Fail** | **Fail** |
| Native region-coupled dual L2不差于1D | **Fail** | **Fail** |
| Uniform 24-layer P2.0 overall | **Fail** | **Fail** |

因此停止全层ragged production接入；后续扩样本也已否定L12–L15直接进入execution。不能用小样本proxy跳过expanded、真实pack/execute、full-mask和任务评测门禁。

## 8. 下一步：先修selector/layout，不进入P2.1 execution

1. **当前停止项**：不实现ragged Q/K/V production pack、attention executor、task evaluation或E2E；这些步骤依赖的expanded actual-dual gate没有通过。
2. 分析`21×37`的7个Q128 regions及其two-K64 lowering，比较Q64 native regions、允许跨frame配对的Q128、以及保持per-frame语义但减少半空K64的非对称Q/K partition。
3. 缩小ragged draft-to-oracle gap：比较Avg-only、Dual、oracle-calibrated rank、valid-count/area calibration和head calibration；仍保持相同有效token-pair预算。
4. 将`padding_ratio`或useful-lane下限定义为**预注册**shape fallback规则，在未用于阈值选择的独立序列上验证；不能直接报告本轮post-hoc收益。
5. 只有新的selector/layout在多shape expanded proxy中通过，才恢复原P2.1顺序：pack/restore dense invariant → fixed-mask A/B → task evaluation → E2E。

## 9. 结果与复现

完整JSON：

- [4-frame gate](p2_gate_3cat_4f_24layer.json)
- [10-frame gate](p2_gate_3cat_10f_24layer.json)
- [48-category 10-frame L12–L15 gate](p2_gate_48cat_10f_l12_l15.json)
- [48-category分层/shape汇总](p2_gate_48cat_10f_l12_l15_summary.json)
- [48-category运行日志](p2_gate_48cat_10f_l12_l15.log)
- [4-frame all-layer pilot](pilot_ball_4f_24layer.json)
- [L0 smoke](smoke_ball_4f_l0.json)

在GPU机器的SparseVGGT目录执行：

```bash
export CUDA_HOME=/usr/local/cuda-12.8
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/extras/CUPTI/lib64:/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}

python -m evaluation.analyze_anemoi_ragged_2d_p2 \
  --anemoi-root /home/pzz/anemoi-sparsevggt \
  --categories ball,apple,hydrant \
  --num-frames 4 \
  --layers 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23 \
  --heads all --sparse-ratio 0.5 \
  --output results/anemoi_ragged_2d_p2/p2_gate_3cat_4f_24layer.json

python -m evaluation.analyze_anemoi_ragged_2d_p2 \
  --anemoi-root /home/pzz/anemoi-sparsevggt \
  --categories ball,apple,hydrant \
  --num-frames 10 \
  --layers 0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23 \
  --heads all --sparse-ratio 0.5 \
  --output results/anemoi_ragged_2d_p2/p2_gate_3cat_10f_24layer.json
```

验证：新增汇总器单测通过；截至本次更新完整本地suite为142项通过、14项因本机无CUDA跳过；远程P2 layout/oracle相关7项测试通过。

扩样本结果可离线重新汇总，无需加载模型：

```bash
python -m evaluation.summarize_anemoi_ragged_p2 \
  results/anemoi_ragged_2d_p2/p2_gate_48cat_10f_l12_l15.json \
  --output results/anemoi_ragged_2d_p2/p2_gate_48cat_10f_l12_l15_summary.json
```

## 10. Dual selector score optimization：S0–S1（2026-08-31）

### 10.1 当前结论

本轮只优化Dual pooling之后的selector score，不改VGGT forward、pooling descriptor或sparse kernel。得到三个结论：

1. **当前Dual的主要问题之一是score/rank calibration，而不只是pooling表示能力。** 在48类、L12–L15上，production 1D去掉raw-probability consensus vote、改为Avg/Max row-rank fusion后，output relative-L2从`0.11653`降到`0.10306`，改善11.56%。
2. **不存在一个对所有layer都最优的training-free公式。** production 1D的rank fusion在L14改善30.00%，但在L12/L15分别恶化2.92%/5.22%；ragged area+head在L14改善19.00%，但在L13/L15分别恶化5.83%/4.77%。因此后续必须在calibration split上做layer-specific selector policy，而不能用同一验证集post-hoc挑层。
3. **dense-teacher calibration有真实但有限的泛化收益。** 在按patch-grid分层、类别不重叠的25类calibration/23类validation上，per-layer/per-head ridge rank calibrator将held-out relative-L2从`0.10093`降到`0.09386`，改善7.00%，23类中15胜8负；但PV oracle为`0.04484`，当前方法只关闭了约12.6%的current-to-oracle gap。

这些结果仍是captured-QKV上的PV/output proxy，不是CO3Dv2 pose AUC或多任务结果。当前production selector默认值没有改变，也没有进入ragged pack/execute。

### 10.2 四种training-free score定义

所有分支首先得到Avg/Max DraftMap：

```text
A_avg = softmax(pool_avg(Q) pool_avg(K)^T / sqrt(d))
A_max = softmax(pool_max(Q) pool_max(K)^T / sqrt(d))
```

候选方法均只读取这两张map：

| 名称 | 定义 | 目的 |
|---|---|---|
| `current_consensus` | Avg和Max各自用raw probability做all-head global-safe top-k；两分支投票权重为10，再用row-rank打破同组平局 | 精确复现当前实验路径 |
| `rank_fusion` | 每个head/query row内将Avg和Max分别映射到`[0,1]` percentile rank，再取均值；不使用raw-score branch vote | 消除不同row/head softmax sharpness对全局排序的直接影响 |
| `head_ecdf_consensus` | 分支投票前，将每个head的全部Q×K score映射为经验CDF；最终仍融合row-rank和两分支共识 | 使不同head的score distribution可比较 |
| `area_head_ecdf_consensus` | 在head ECDF前对每个K region加入`log(valid_k_count)`，即`softmax(log A + log n_k)` | 修正ragged region代表真实token数量不同造成的mass偏差 |

head ECDF和area correction是本项目提出并验证的假设，不是已有论文已证明对VGGT最优的方法。

### 10.3 S0：48类training-free结果

设置：CO3Dv2 sample全部48类、每类1序列、每序列10帧、L12–L15、16 heads、sparsity 0.5。所有方法先使用相同物理`Q128×K64` pair预算；ragged结果采用expanded-K64 lowering，因此logical K128 region的score复制给两个K64半块，并允许半块独立选择。

| Layout / score | Relative-L2 ↓ | 相对current | Retained mass ↑ | 类别W/L |
|---|---:|---:|---:|---:|
| 1D current | 0.11653 | — | 0.87712 | — |
| 1D rank fusion | **0.10306** | **-11.56%** | 0.87044 | 40/8 |
| 1D head ECDF | 0.10352 | -11.17% | 0.87347 | 39/9 |
| Ragged current | 0.12557 | — | 0.87784 | — |
| Ragged rank fusion | 0.12655 | +0.79% | 0.86405 | 16/32 |
| Ragged head ECDF | 0.12333 | -1.78% | 0.86974 | 21/27 |
| Ragged area + head ECDF | **0.12078** | **-3.81%** | 0.87050 | 29/19 |
| Ragged PV oracle | 0.05551 | — | 0.93977 | — |

按layer观察，ragged area+head相对current的变化为：L12 `+0.61%`、L13 `+5.83%`、L14 `-19.00%`、L15 `+4.77%`。统一公式的整体改善完全不能掩盖三个layer的退化。

按shape观察，ragged area+head在`20×37`、`21×37`、`37×37`上分别改善1.94%、6.09%、2.41%。其中`21×37`改善最大，但它也恰好有最多ragged padding，必须控制有效token-pair预算。

### 10.4 有效预算与native coupling门禁

同物理block数不代表同真实计算量。有效预算定义为：

```text
B_eff(M) = sum_h sum_i sum_j M[h,i,j] * q_valid_count[i] * k_valid_count[j]
```

新增binary-search matcher通过微调物理keep count，使候选mask的`B_eff`尽量贴合current Dual；剩余误差显式记录，不做静默归一化。

在覆盖`37×37`与`21×37`的3类smoke上：

| Ragged expanded-K64 | Relative-L2 ↓ | 相对current | Mean real token pairs |
|---|---:|---:|---:|
| Current | 0.11623 | — | 1.076603B |
| Area+head，同物理预算 | 0.11377 | -2.11% | 1.079999B |
| Area+head，同有效预算 | 0.11538 | **-0.73%** | 1.076603B |

因此同物理预算下约三分之二的表观收益来自选择了更多/更满的真实token pairs，score本身仍提供约0.73%的改善。

native region-coupled smoke强制一个logical K128 region的两个K64半块同时保留。统一area+head整体从`0.11647`恶化到`0.12069`（+3.62%），但L14仍改善12.39%。这说明expanded-K64 tie/lowering会影响幅度，却不是“只有L14稳定获益”这一现象的唯一原因。

### 10.5 S1：dense-teacher rank calibration

依据SeerAttention式self-distillation思路，增加一个只用于诊断的轻量calibrator：

- 特征：Avg/Max row rank、Avg/Max head ECDF、分支一致度、rank乘积、valid-area，共7维；
- 标签：calibration split上dense PV-oracle的head-calibrated block rank；
- 模型：每个layer、每个head一个带ridge正则的仿射模型；
- validation推理：只读取Dual DraftMap与valid count，不读取dense QK/V或oracle mask；
- 分割：按`20×37`、`21×37`、`37×37`分层交错，25个calibration类别与23个validation类别完全不重叠。

完整held-out结果：

| Selector | Relative-L2 ↓ | 相对current | Retained mass ↑ |
|---|---:|---:|---:|
| Current Dual | 0.10093 | — | 0.90104 |
| Rank fusion | 0.10169 | +0.75% | 0.88756 |
| Head ECDF | 0.10126 | +0.33% | 0.89249 |
| Area + head ECDF | 0.10031 | -0.62% | 0.89288 |
| **Oracle-calibrated rank** | **0.09386** | **-7.00%** | **0.90944** |
| PV oracle | 0.04484 | — | 0.95327 |

teacher selector平均真实token pairs比current多0.13%，远小于7.00%的误差改善，但尚未做逐样本严格有效预算匹配。

| Validation group | Current | Teacher | 变化 |
|---|---:|---:|---:|
| L12 | 0.12912 | 0.12778 | -1.03% |
| L13 | **0.10708** | 0.11463 | **+7.05%** |
| L14 | 0.08080 | **0.05909** | **-26.87%** |
| L15 | 0.12719 | **0.12231** | -3.84% |
| `20×37` | 0.11717 | **0.09575** | -18.28% |
| `21×37` | 0.10452 | **0.09807** | -6.17% |
| `37×37` | 0.09911 | **0.09248** | -6.70% |

teacher在三种shape上都泛化，但L13明确失败。因此不能直接把all-layer teacher score接入生产；下一阶段必须在calibration内部再留policy-selection split，决定每层使用current、training-free或teacher，再在外部23类上一次性验证。

### 10.6 与论文证据的关系

- [DraftAttention](https://arxiv.org/abs/2505.14708)明确定义对Q/K区域做Avg pooling、构造低分辨率draft attention并在固定计算预算下选择top region；其误差界假设region等大小。我们的ragged valid-area实验正是在检查不等大小region破坏该假设后的修正，但当前结果不支持把area correction全层统一使用。
- [SpargeAttn](https://arxiv.org/abs/2502.18137)使用block mean Q/K构造compressed attention，并对低self-similarity block强制保留；论文也观察到sparsity随layer/head变化。这支持下一步加入block self-similarity safeguard与layer-specific policy，而不是只继续调全局融合权重。
- [SeerAttention](https://arxiv.org/abs/2410.13276)用full attention的2D-maxpooled block map自蒸馏可学习gate，并指出不同context/head的稀疏位置与比例动态变化。它为S1 dense-teacher路线提供直接方法依据；但本项目当前只是7维ridge rank模型，不等同于SeerAttention gate，也未使用其KL目标或训练kernel。
- [Voita et al., ACL 2019](https://arxiv.org/abs/1905.09418)显示不同attention head具有不同重要性与专门化功能，可作为“不能默认raw score跨head可比”的间接证据；它不直接证明ECDF是正确校准方法。

### 10.7 下一阶段顺序

1. **S2.0 calibration-only policy selection**：将25类calibration再拆成fit/meta-validation；为每层冻结`current/rank/head/area/teacher`选择，外部23类只评一次。重点验证L13是否应回退。
2. **S2.1 更直接的teacher目标**：比较当前PV rank回归、oracle block-mask分类、Seer式attention-map KL；优先实现一个joint layer-level、带head identity的global scorer，避免per-head模型输出后再ECDF丢失真实head重要性。
3. **S2.2 严格预算**：对teacher、native region-coupled和oracle都匹配逐样本有效token-pair预算，并同时报告物理block数；不能只保留一个公平性口径。
4. **S2.3 selector safeguard**：加入SpargeAttn式Q/K block self-similarity，低相似度block强制保留；报告额外预算与false-negative mass。
5. 只有expanded proxy在独立validation上稳定接近oracle，才进入production mask、CO3Dv2 camera以及depth/point/reconstruction任务评测；relative-L2不能替代最终任务指标。

### 10.8 新增实现与结果

实现：

- [`dual_score_calibration.py`](../../sparse_vggt/dual_score_calibration.py)
- [`dual_oracle_calibration.py`](../../sparse_vggt/dual_oracle_calibration.py)
- [`effective_budget.py`](../../sparse_vggt/effective_budget.py)
- [`analyze_dual_score_optimization.py`](../../evaluation/analyze_dual_score_optimization.py)
- [`analyze_dual_teacher_calibration.py`](../../evaluation/analyze_dual_teacher_calibration.py)
- [`summarize_dual_score_optimization.py`](../../evaluation/summarize_dual_score_optimization.py)

完整结果：

- [S0 48类原始JSON](selector_score/s0_48cat_l12_l15.json)
- [S0 48类分层汇总](selector_score/s0_48cat_l12_l15_summary.json)
- [Native region-coupled smoke](selector_score/s0_coupled_smoke_3cat.json)
- [Matched-effective-budget smoke](selector_score/s0_effective_smoke_3cat.json)
- [S1 6/6 smoke](selector_score/s1_teacher_smoke_6cal_6val.json)
- [S1完整25/23 held-out评测](selector_score/s1_teacher_full_25cal_23val.json)
- [S1完整运行日志](selector_score/s1_teacher_full_25cal_23val.log)

截至本节，本地完整测试为152项通过、14项因本机无CUDA跳过；远端新增selector/effective-budget相关测试通过。所有新路径均为opt-in diagnostic，production默认配置未改变。
