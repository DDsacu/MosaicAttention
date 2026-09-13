# Dynamic Dual Selector P0：输入条件化的 layer/head/block 动态分配

## 结论

本阶段完成了一个**独立、opt-in、可无损回退**的动态 selector 诊断路径；没有修改 VGGT production forward、默认 mask、配置或 sparse kernel。

在 CO3Dv2 sample 的严格 `17 fit / 8 meta-validation / 23 held-out validation` 划分上，10帧、L12–L15、16 heads、50% sparsity，并对每个样本匹配真实有效 token-pair 预算：

| 方法 | Dense-output relative-L2 ↓ | 相对 Current | Retained mass ↑ |
|---|---:|---:|---:|
| Current Dual | 0.10093 | — | 0.90104 |
| Fixed per-head ridge | 0.09422 | -6.65% | 0.90896 |
| **Conditional global-rank selector** | **0.07980** | **-20.93%** | **0.92427** |
| Meta冻结的 OOD fallback | 0.08059 | -20.15% | 0.92315 |
| OOD fallback + dynamic layer budget | 0.08021 | -20.53% | 0.92732 |
| PV oracle | 0.04484 | — | 0.95327 |

Conditional selector关闭了约 **37.67% 的 Current-to-oracle L2 gap**，23个held-out类别中21胜2负，92个sample-layer中85胜7负。它是目前 ragged 2D、L12–L15 上最好的非oracle selector proxy。

但三个结论必须分开：

1. **动态 block/head 校准通过P0。** Joint global-rank模型显著优于旧per-head rank，并真正改变了输入相关的跨head预算分布。
2. **当前动态layer heuristic尚未通过。** 它相对meta fallback小幅改善`0.08059→0.08021`，但仍不如所有层直接使用conditional的`0.07980`；基于entropy/disagreement/OOD的“难度”不能替代任务敏感度。
3. **仍不是production或task结果。** 当前只有captured-QKV上的PV/output proxy；没有接入真实sparse kernel，也没有CO3D pose/depth/point/reconstruction指标。

![P0 summary](summary.png)

## 1. 实验目的

旧S1对每层、每个head拟合固定ridge：

```text
score[l,h,i,j] = w[l,h]^T x[l,h,i,j] + b[l,h]
```

它存在两个问题：

- 同一组权重无法根据输入分辨率、DraftMap分布和Avg/Max分歧动态调整；
- teacher和prediction都做per-head ECDF，会丢失head之间的绝对重要性，不完全适合all-head shared budget。

P0改成每层一个joint conditional scorer：

```text
score[l,h,i,j] = f_l(block_feature[l,h,i,j], sample_context[l,h], head_id)
```

权重离线拟合；推理侧只读取Dual DraftMap与layout元数据，不读取dense attention、V、oracle mask或下游GT。

## 2. 方法定义

### 2.1 Block特征

继续使用旧S1的7维Dual特征：

1. Avg row rank；
2. Max row rank；
3. Avg head ECDF；
4. Max head ECDF；
5. Avg/Max agreement；
6. Avg/Max rank product；
7. K-region valid-area。

### 2.2 输入条件

每个样本、layer、head构造11维context：

| 类型 | 特征 |
|---|---|
| Shape/layout | `log_frames`、grid height、grid width、log aspect ratio、Q fill、K fill |
| Draft distribution | Avg entropy、Max entropy、Avg/Max rank disagreement、Avg top-10% mass、Max top-10% mass |

本次所有样本固定10帧，因此`frames`特征在本实验中是常量；当前只验证了对patch-grid和DraftMap统计变化的适应性，**尚未证明跨帧数泛化**。

### 2.3 Conditional ridge

设计包含：

```text
7 block features
+ 11 context features
+ 7 × 5 block/context interaction terms
+ 16 head identity terms
= 69 features per layer
```

模型直接拟合所有head联合的dense PV utility global rank，不再将target拆成per-head rank：

```text
target = GlobalRank_h,q,k(PV-oracle block utility)
```

因此输出score保持跨head绝对顺序，可直接送入`all_heads_global_safe`进行exact top-k。

预测代码已优化为4项直接einsum，不物化`[B,H,Q,K,69]`设计张量。以10帧`37×37`为例，避免了约107 MB FP32临时张量；拟合阶段只对采样block构建设计矩阵。

### 2.4 Layer/head/block动态性

- **Block：** 当前样本的block feature与context共同决定排序。
- **Head：** 所有head共享global-rank标尺，在一个exact budget内竞争；每个样本的head share可变化。
- **Layer：** 根据Avg/Max entropy、disagreement和OOD distance生成layer difficulty，在L12–L15间重分配预算；总有效token-pair预算保持与Current baseline一致。
- **Row safeguard：** 每个有效head/query row至少保留一个selectable K block，special K block强制保留。

## 3. 数据与隔离协议

| Split | 类别数 | 用途 |
|---|---:|---|
| Fit | 17 | 拟合fixed和conditional ridge |
| Meta-validation | 8 | 冻结每层`current/fixed/conditional/OOD threshold`策略 |
| Held-out validation | 23 | 最终只评一次，不参与拟合或策略选择 |

其他设置：

- 模型：`facebook/VGGT-1B` dense QKV capture；
- 数据：CO3Dv2 sample，每类1序列，每序列10帧；
- patch grid：`20×37`、`21×37`、`37×37`；
- layers：L12–L15；
- heads：16；
- logical layout：Anemoi ragged 2D Q128 region；
- physical lowering：每个logical K128 region展开为两个K64 block；
- sparsity：reference 50%；
- GPU：243机器 GPU 0，NVIDIA RTX 4090；
- ridge：`1e-3`；每个fit类别/layer最多采样1024个QK位置，保留所有heads。

Current与PV oracle恰好复现旧S1的`0.1009284/0.0448425`，说明held-out样本、layer、layout和dense proxy边界一致。

## 4. 严格预算

每个样本以Current Dual mask为基准：

```text
B_eff = sum(mask[h,i,j] * q_valid[i] * k_valid[j])
```

Fixed、conditional和meta policy分别搜索物理keep count，使每个layer的`B_eff`贴近Current。Dynamic-layer版本允许L12–L15之间重分配，但四层总`B_eff`贴近Current。

| 检查项 | 结果 |
|---|---:|
| Fixed/conditional最大逐层有效预算相对误差 | 7.27 ppm |
| Dynamic-layer最大逐样本总有效预算相对误差 | 1.67 ppm |
| Conditional物理block数相对Current，mean/min/max | -298 / -1260 / -9（每sample-layer） |
| Dynamic-layer物理block总数相对Current，mean/min/max | -1132 / -3198 / -90（每sample） |

质量比较使用有效token-pair口径；物理block数并不完全相同，因此本实验**不能用于kernel latency结论**。

## 5. Held-out结果分析

### 5.1 分层结果

| Layer | Current | Fixed ridge | Conditional | Dynamic layer | PV oracle | Conditional相对Current |
|---|---:|---:|---:|---:|---:|---:|
| L12 | 0.12912 | 0.12801 | **0.10810** | 0.09938 | 0.07624 | -16.28% |
| L13 | 0.10708 | 0.11458 | **0.09540** | 0.08210 | 0.05995 | -10.91% |
| L14 | 0.08080 | 0.05975 | **0.05480** | 0.06797 | 0.01701 | -32.17% |
| L15 | 0.12719 | 0.12308 | **0.09769** | 0.09886 | 0.04298 | -23.20% |

旧per-head S1在L13恶化7.05%；新的joint global-rank conditional在同一外部23类上改善10.91%。这强烈支持“旧L13失败至少部分来自per-head target/ECDF破坏跨-head标尺”的解释，但仍是proxy evidence。

Conditional仍有7个sample-layer退化：`couch-L12`、`keyboard-L13`、`bowl-L13/L15`、`cellphone-L13/L15`和`frisbee-L13`。其中keyboard-L13恶化28.59%，说明平均提升不能替代uncertainty/fallback研究。

### 5.2 不同shape

| Patch grid | 类别数 | Current | Conditional | 改善 |
|---|---:|---:|---:|---:|
| `20×37` | 1 | 0.11717 | **0.07324** | -37.49% |
| `21×37` | 7 | 0.10452 | **0.08251** | -21.05% |
| `37×37` | 15 | 0.09911 | **0.07922** | -20.08% |

三种shape均改善，但`20×37`只有1个held-out类别，不能单独形成shape泛化结论。

### 5.3 类别与head分配

- Conditional：类别win/tie/loss=`21/0/2`；sample-layer=`85/0/7`。
- 最好类别：pizza `-43.22%`、teddybear `-41.13%`、backpack `-39.09%`。
- 退化类别：keyboard `+1.00%`、cellphone `+3.58%`。
- Conditional相对Current的归一化head budget向量平均total-variation为`8.74%`，说明mask收益不只是block内部重排，跨head份额也实质改变。
- Conditional的单个head预算份额随输入变化；按layer统计的跨输入head-share CV均值约为L12 `10.31%`、L13 `13.40%`、L14 `11.59%`、L15 `10.49%`。

这些数字证明“动态head分配确实发生”，但不能单独证明每个head份额具有因果最优性。

## 6. 两个失败的动态机制

### 6.1 OOD fallback未通过

Meta split为L12选择了`OOD threshold=1.0`，因为meta L2只从conditional的`0.11049`微幅改善到`0.11032`。外部validation有4个L12样本触发fallback：keyboard、baseballglove、frisbee和toybus；这4个样本上conditional全部优于Current，fallback全部做错。

因此，简单的context z-score距离不是selector regret的可靠估计。下一阶段应直接监督预测`conditional-vs-current regret`或Top-K false-negative risk，而不是把“远离fit分布”直接等同于“conditional不可靠”。

### 6.2 Entropy/disagreement layer difficulty未通过

动态layer平均相对reference分配：

| Layer | 平均物理预算变化 | Fixed conditional → Dynamic L2 |
|---|---:|---:|
| L12 | +9.55% | 0.11209 → **0.09938** |
| L13 | +6.45% | 0.09540 → **0.08210** |
| L14 | -14.44% | **0.05480** → 0.06797 |
| L15 | -2.84% | **0.09769** → 0.09886 |

它把预算从低entropy、低disagreement的L14转给L12/L13，导致L14明显退化。现象与本项目此前“attention concentration不等于task sensitivity”的观察一致。Layer router必须预测**增加/删除block对dense PV或下游任务loss的边际影响**，而不是只看selector分布形状。

## 7. 代码与回退边界

新增文件：

- [`dynamic_dual_calibration.py`](../../sparse_vggt/dynamic_dual_calibration.py)：context、global target、conditional ridge、OOD距离、dynamic layer allocator；
- [`analyze_dynamic_dual_selector.py`](../../evaluation/analyze_dynamic_dual_selector.py)：fit/meta/held-out实验与逐样本有效预算匹配；
- [`run_dynamic_dual_selector_p0.py`](../../evaluation/run_dynamic_dual_selector_p0.py)：单命令smoke→full runner；
- [`test_dynamic_dual_calibration.py`](../../tests/test_dynamic_dual_calibration.py)：4项新增单测。

没有修改：

- `sparse_vggt/config.py`；
- `sparse_vggt/integration/attention.py`；
- `sparse_vggt/mask.py`；
- sparse backend/kernel；
- production默认配置。

删除上述4个新增文件即可无差距回到实验前代码状态；已有用户修改不受影响。

## 8. 产物与复现

- [完整结果JSON](full.json)
- [完整运行日志](full.log)
- [Smoke JSON](smoke.json)
- [Smoke日志](smoke.log)
- [汇总图](summary.png)

在243的隔离仓库`/home/pzz/sparsevggt-anemoi-p0`运行：

```bash
cd /home/pzz/sparsevggt-anemoi-p0
export CUDA_VISIBLE_DEVICES=0
export CUDA_HOME=/usr/local/cuda-12.8
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/extras/CUPTI/lib64:/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}

/home/pzz/miniforge3/envs/sparsevggt/bin/python \
  -m evaluation.run_dynamic_dual_selector_p0 \
  --stage all \
  --python /home/pzz/miniforge3/envs/sparsevggt/bin/python \
  --anemoi-root /home/pzz/anemoi-sparsevggt \
  --output-dir results/dynamic_dual_selector_p0
```

当前验证：本机完整`tests/`为168项通过、14项因本机无GPU跳过；243隔离仓库新增target相关4项测试通过。P0 Smoke为`3/2/3`类别、L12/L14，完整实验为`17/8/23`类别、L12–L15；两者均正常退出并生成非空JSON与完整日志。

## 9. 下一阶段

按以下顺序推进，不直接接production：

1. **补齐多帧正式质量 gate：** 已完成F32隔离质量评测；下一步只需把F32结果与下游任务闭环，不再把capacity gate误写成质量结论。
2. **扩大 routing 验证：** 当前 teacher-calibrated layer marginal utility 在F10 proxy上有效，但仍需跨帧数、跨任务确认，不能直接替代 sensitivity schedule。
3. **Selector target 复验：** PV global-rank 是当前 target ablation 最优；需增加 query-row/block 采样量并在固定相同训练样本下复验，确认它相对 P0 conditional 的差异不是拟合预算造成。
4. **Production门禁：** 将冻结 score 以opt-in方式接入现有`all_heads_global_safe`；先做100% mask和fixed-mask数值测试，再跑CO3D camera，最后depth/point/reconstruction与E2E latency。

当前推荐结论是：**保留conditional global-rank block/head selector作为下一阶段主候选；暂不采用当前OOD fallback和entropy-driven layer router。**

---

## 10. Stage 1推进记录（2026-09-01，已完成）

本节记录报告第9节后续工作的实际执行状态。未完成的GPU结果不会写成实验结论。

### 10.1 Multi-frame distribution gate实现

`evaluation/analyze_dynamic_dual_selector.py`新增三个opt-in参数：

- `--fit-frames`；
- `--meta-frames`；
- `--validation-frames`。

不传入这些参数时仍回退到旧的`--num-frames`，原P0单帧命令与数值路径保持不变。新路径允许一个calibrator在多个帧数上联合拟合，并只在未参与fit/meta的帧数上评测；输出新增`summary_by_validation_frame`，避免把不同帧数聚合后掩盖分布外退化。

新增单命令runner：

- `evaluation/run_dynamic_dual_selector_stage1.py`；
- 默认帧数集合：`4/8/10/16/32`；
- full模式对每个帧数执行leave-one-frame-count-out；
- 每折使用其余帧数进行fit/meta，held-out帧数只用于validation。

为避免五折重复执行相同dense capture，新增`--fit-cache-dir`。缓存只包含采样后的Dual block feature、context和teacher rank；validation QKV、mask和proxy metric不会缓存。缓存key包含category、frame count、layers、heads、采样数和seed，写入采用临时文件后原子替换。

### 10.2 Teacher routing基础实现

新增`sparse_vggt/dynamic_selector_routing.py`，但尚未接入production forward，包括：

1. inference-visible context的head mean/std descriptor；
2. 直接拟合`loss(conditional)-loss(current)`的regret ridge；
3. context-conditioned marginal-loss曲线：`context + delta + delta² + context×delta`；
4. 四层、五动作场景下的确定性全局枚举器，在精确总预算约束下选择layer action。

这只是下一阶段实验所需的基础组件。单类别、单层GPU marginal-curve smoke和正式F10 fit/meta/validation曲线均已完成；正式结果见下文，但仍属于dense PV proxy，不能直接声称下游任务收益。

同时新增了GPU/CPU解耦的实验闭环：

- `evaluation/collect_dynamic_selector_routing.py`：读取已经冻结的conditional calibrator，按`-10%/-5%/0/+5%/+10%`有效token-pair预算采集每个样本/层的dense PV-output曲线；
- `evaluation/fit_dynamic_selector_routing.py`：仅从采集JSON拟合marginal-loss和regret模型，在meta split冻结fallback threshold，再在validation执行精确预算的四层五动作全局枚举；
- `ConditionalDualCalibrator.from_metadata()`：正式区分离线拟合产物和无teacher预测，恢复的模型不包含dense Q/K/V或oracle状态。

Layer router的训练target不是各层L2的简单平均，而是：

```text
layer contribution = layer diff_sq / sum_layer(reference ref_sq)
```

所以四层预测值之和对应整体relative-L2的平方，避免不同层输出能量不同却被等权处理。枚举器只有`5^4=625`个组合，直接求满足总有效token-pair预算约束的全局最优，不使用entropy heuristic。

### 10.3 回归检查

本机CUDA驱动不可用，但在CUDA 12.8/CUPTI运行库可加载的CPU测试路径上：

- dynamic calibration/routing/汇总新增测试：12项通过；
- 连同Dual oracle、effective budget、Anemoi ragged layout和oracle测试：23项通过；
- 本地完整`tests/`：168项通过、14项因本机CUDA驱动不可用而明确skip；
- production config、attention forward、mask和kernel均未改动。

### 10.4 Multi-frame GPU结果

在243机器GPU 0上完成了smoke、四个leave-one-frame-count-out（LOFO）fold，以及一个使用`4/8/10/16`帧联合拟合、在F10验证的冻结calibrator。四折均使用相同的`17 fit / 8 meta / 23 held-out`类别划分、L12–L15、16 heads和逐样本有效token-pair预算匹配。

| Held-out帧数 | Current L2 ↓ | Conditional L2 ↓ | 相对变化 | Current-to-oracle gap closed | Dynamic-layer L2 ↓ | PV oracle L2 ↓ |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0.12001 | **0.10636** | -11.37% | 20.38% | 0.11160 | 0.05305 |
| 8 | 0.10232 | **0.08096** | -20.87% | 37.45% | 0.08097 | 0.04529 |
| 10 | 0.10093 | **0.07918** | -21.55% | 38.78% | 0.07910 | 0.04484 |
| 16 | 0.09308 | **0.07139** | -23.30% | 42.76% | 0.07055 | 0.04236 |

主要观察：

- Conditional在`4/8/10/16`四个held-out帧数上全部优于Current，说明P0收益不是10帧单点特例；
- F4收益最小，仍有`17/6`类别win/loss，说明短序列分布仍是主要风险；F8/F10/F16分别为`23/0`、`22/1`、`22/1`；
- 固定策略的最大有效预算误差随帧数为`36.785/13.492/6.858/3.434 ppm`，比较没有靠放宽有效token-pair预算获益；
- 旧entropy/disagreement dynamic-layer heuristic在F4明显差于fixed conditional，在F8基本持平，只在F10/F16微幅改善。因此它缺乏跨帧稳健性，仍判定为**未通过**。
- F32 单类别/单层 capacity gate 已成功完成：`20×37` patch grid、L12、50% sparsity，正常生成非空结果，没有 OOM；随后已完成23类、4层的正式F32质量 gate（见下）。

F32正式质量结果（4/8/16帧联合fit，8类meta，23类held-out，L12–L15，16 heads，50%有效token-pair预算）：

| 策略 | Relative-L2 ↓ | 相对 Current | Retained mass |
|---|---:|---:|---:|
| Current Dual | 0.08586 | — | 0.90829 |
| Fixed rank | 0.07918 | -7.78% | 0.92061 |
| Conditional | 0.06085 | **-29.14%** | 0.93399 |
| Dynamic-layer | **0.05840** | **-31.98%** | 0.93858 |
| PV oracle | 0.03899 | -54.59% | 0.96049 |

Conditional和dynamic-layer在23/23类别上优于Current；预算匹配最大相对误差约`0.65 ppm`。该结果证明selector可从F4/F8/F16迁移到F32，仍是dense-PV proxy证据，不等价于CO3D任务精度或kernel latency。
完整产物：[formal F32 JSON](stage1_multiframe/formal_f32_lofo.json)。

完整汇总和逐折JSON：

- [Stage 1总表](stage1_multiframe/SUMMARY.md)；
- [F4 JSON](stage1_multiframe/lofo_f4.json)、[F8 JSON](stage1_multiframe/lofo_f8.json)、[F10 JSON](stage1_multiframe/lofo_f10.json)、[F16 JSON](stage1_multiframe/lofo_f16.json)；
- [跨帧smoke](stage1_multiframe/smoke_f4_f8_to_f10.json)；
- [4/8/10/16联合calibrator，F10验证](stage1_multiframe/multiframe_all_val10.json)。

### 10.5 Teacher-routing smoke与当前执行状态

正式routing之前先在`banana / F10 / L12`上采集`-10%/-5%/0/+5%/+10%`五档有效token-pair预算。结果满足两个基本门禁：

1. 最大有效预算误差为`8.918 ppm`；
2. 随预算增加，dense-output relative-L2单调下降：`0.10382 → 0.09429 → 0.08486 → 0.07612 → 0.06862`。

Smoke产物为[routing smoke JSON](stage2_routing/smoke.json)。它只证明采集器、动作定义和预算匹配正确，**不证明router能够预测最优动作**。

该真实smoke JSON还完整通过了一次CPU fitter接口检查，输出已显式包含`Current Dual / fixed conditional / regret fallback / predicted router / teacher action oracle`。检查同时暴露并修复了一个保存边界：meta若选择“全部conditional”或“全部Current”，旧实现会冻结`±inf`阈值，最终被`allow_nan=False`的原子JSON writer拒绝；现在使用观测预测范围外的有限阈值表达同一策略，并有回归测试覆盖。

GPU1/GPU4之前在`VGGTInferenceRunner`构造期间被外部`SIGTERM`终止，退出码`143`；随后GPU0释放，正式fit/meta/validation collection已在GPU0顺序完成。production forward仍未接入或改动。

正式 routing 结果（F10，17/8/23 split，L12–L15，全16 heads）：

| 策略 | Global PV-output relative-L2 ↓ | 相对 Current |
|---|---:|---:|
| Current Dual | 0.10093 | — |
| Fixed conditional（所有层0%动作） | 0.07923 | -21.51% |
| Regret fallback | 0.08494 | -15.85% |
| **Predicted marginal layer router** | **0.07718** | **-23.53%** |
| Teacher action oracle（5档动作穷举上界） | 0.07642 | -24.28% |

Predicted router 相对 fixed conditional 再降低 `2.58%`，达到 teacher action oracle 与 fixed 差距的约 `72.9%`；23 个 validation 类别中 `22/1` 胜负，四层总有效 token-pair 预算误差最大约 `20 ppm`。这说明边际 utility router 有效，但仍是 dense PV proxy，不是下游任务结果。

正式产物：[fit collection](stage2_routing/fit_f10.json)、[meta collection](stage2_routing/meta_f10.json)、[validation collection](stage2_routing/validation_f10.json)、[routing result](stage2_routing/routing_result_f10.json)。

复现Stage 1的核心命令为：

```bash
cd /home/pzz/sparsevggt-anemoi-p0
export CUDA_VISIBLE_DEVICES=0
export CUDA_HOME=/usr/local/cuda-12.8
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/extras/CUPTI/lib64:/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}

/home/pzz/miniforge3/envs/sparsevggt/bin/python \
  -m evaluation.run_dynamic_dual_selector_stage1 \
  --stage smoke \
  --python /home/pzz/miniforge3/envs/sparsevggt/bin/python \
  --output-dir results/dynamic_dual_selector_p0/stage1_multiframe
```

### 10.6 Selector-target消融实现与正式结果

新增了完全独立的target消融路径：

- [`dynamic_selector_targets.py`](../../sparse_vggt/dynamic_selector_targets.py)：在不改变P0 inference scorer结构的前提下，新增membership BCE和sample-global KL离线拟合；
- [`analyze_dynamic_selector_targets.py`](../../evaluation/analyze_dynamic_selector_targets.py)：使用同一fit/held-out split、Dual feature/context、采样query rows和逐样本有效token-pair预算比较三种teacher target；
- `tests/test_dynamic_selector_targets.py`和`tests/test_dynamic_selector_target_driver.py`：覆盖目标合法性、BCE/KL拟合、跨head联合分布，以及ragged tile内部padding不进入2D max。

三种target定义为：

| 名称 | Dense teacher | 拟合目标 | Validation mask |
|---|---|---|---|
| `pv_rank` | 每个block对dense PV输出的utility | 所有可选`H×Q×K` block的global rank ridge | all-head-safe、有效预算匹配 |
| `pv_membership_bce` | 在Current有效预算下的PV-oracle mask | block keep/drop BCE | 同上 |
| `seer_global_kl` | dense attention probability的Q128×K64 2D max | 每个样本所有可选`H×Q×K` block上的global KL | 同上 |

[SeerAttention论文](https://arxiv.org/html/2410.13276)使用dense attention map的2D max pooling作为teacher，并以KL蒸馏gate；其推理Top-K是逐row执行。本项目的候选production mask使用all-head shared budget，因此直接照搬row-wise KL会使不同head/query row的加性score标尺不可辨识。这里保留2D-max teacher，但把归一化域改成每个样本联合`H×Q×K`，明确记作**Seer-inspired global-KL**，不是SeerAttention复现。

所有模式在held-out validation上都先匹配Current Dual的真实有效token-pair预算，再计算dense PV/output proxy；不允许通过保留更多有效token获得更低L2。production config、attention forward、mask和kernel仍未修改。

本地完整回归为`168 passed / 14 skipped`；243隔离仓库的4项新增target测试全部通过。target smoke 已在 F4、banana→motorcycle、L12、8 个 query rows 上跑通，随后完成正式 F10、17 fit / 23 validation、L12–L15、16 heads 的 target ablation。

正式结果（所有模式逐样本/逐层匹配 Current Dual 的有效 token-pair 预算，最大误差 `7.33 ppm`）：

| Target / selector | Global PV-output relative-L2 ↓ | 相对 Current | 类别 W/L | Sample-layer W/L | Retained mass |
|---|---:|---:|---:|---:|---:|
| Current Dual | 0.10093 | — | — | — | 0.90104 |
| PV global-rank | **0.08049** | -20.25% | 20/3 | 85/7 | 0.92425 |
| PV membership BCE | 0.08158 | -19.17% | 21/2 | 85/7 | 0.92396 |
| Seer-inspired global-KL | 0.18771 | +85.98% | 0/23 | 7/85 | 0.85701 |
| PV oracle | 0.04484 | — | — | — | 0.95327 |

结论：在当前 all-head shared budget 和 Dual feature 下，直接学习 PV-oracle 的 global rank 仍是最好的 target；membership BCE 接近但略差。Seer 的 2D-max teacher 本身可以运行，但 global-KL 目标与本项目的 PV/output utility、ragged valid-area及跨head共享预算不匹配，导致明显掉点，因此不纳入正式方法。这个结果不否定 SeerAttention 在 LLM row-wise Top-K 设置下的有效性，而是说明不能把其 teacher/loss 无校准地移植到 VGGT 的 all-head shared budget。

Target ablation 使用每个 fit 样本固定最多32个 query rows，而 P0 conditional 主结果使用最多1024个 block位置；因此表中 target 结果是严格的 target 对比，不应把 PV-rank 的 `0.08049` 直接当作 P0 `0.07923` 的同训练预算复现。完整产物：[target full JSON](stage3_targets/full_f10.json)，smoke 结果：[target smoke JSON](stage3_targets/smoke_f4.json)。

为检查该限制，使用完全相同的 F10、17/8/23 split、L12–L15、16 heads 和逐样本预算，
将 fit query rows 从 32 增加到 64，并独立保存为
[`full_f10_rows64.json`](stage3_targets/full_f10_rows64.json)。结果如下：

| Target / selector | Relative-L2 | 相对 Current Dual | Retained mass |
|---|---:|---:|---:|
| Current Dual | 0.10093 | — | 0.90104 |
| PV global-rank (64 rows) | **0.08014** | **-20.60%** | 0.92426 |
| PV membership BCE (64 rows) | 0.08081 | -19.94% | 0.92412 |
| Seer-inspired global-KL (64 rows) | 0.18557 | +83.86% | 0.85670 |
| PV oracle | 0.04484 | — | 0.95327 |

64-row 复验与 32-row 结果保持相同排序：PV-rank 最优、BCE 次之、global-KL 明显最差；
相对提升幅度仅小幅变化，且最大预算误差仍低于 8.1 ppm。因此，之前的结论不是 32-row
采样偶然造成的，但这仍不是 P0 的 1024-position 完全同样本数复现。正式方法接入前，
仍应完成 production mask gate 和下游 CO3Dv2 camera/depth/point 闭环。

### 10.7 Production gate：frozen selector（opt-in）

已加入默认关闭的 frozen selector 入口：`--dynamic-selector-profile PATH`。
它加载离线 `conditional_calibrators`，在推理时仅使用 Avg/Max pooled QK、有效块计数、
帧数和输入网格等 inference-visible 特征生成 calibrated score；随后仍复用现有
`all_heads_global_safe` mask builder 和 sparse kernel。未提供该参数时，forward、mask、
backend 和 replay 行为保持原路径。

当前第一版约束为 `dual_*` pooling、`all_heads_global_safe` 和 `frame_major_1d`，profile 中不存在的层继续使用原 selector。

已完成门禁：

- 本地：169 项测试通过，14 项 CUDA driver 不可用而 skip；
- 243 GPU：selector→mask CUDA smoke 通过，50% mask 每行非空，100% mask 全部为 True；
- 243 targeted：42 项 selector/mask/replay/backend 测试全部通过，三种 backend 的 full-mask 数值测试通过；
- 243 真实 VGGT forward：`banana / 1 sequence / F4 / FP16 / fp16_sparse` 正常完成，`num_invalid_predictions=0`。
  由于只有一个 sample 序列，AUC 仅作运行门禁，不能作为任务结论：[production smoke JSON](production_gate/banana_f4_dynamic_allseq.json)。

第一次 `qvggt-compatible` smoke 因 sample annotation 不满足协议得到 0 个有效序列，已明确丢弃。
243 完整测试集合另有一个与本次改动无关的旧 fixture/schema mismatch
（`test_reports_only_completed_lofo_artifacts` 缺少 `selected_policy_dynamic_layer`），记录为
`166 tests, 1 pre-existing failure, 7 skipped`；本次 targeted gate 不受影响。

### 10.8 CO3Dv2 camera production smoke（20类）

在相同的 sample/all-sequences 协议下，固定20个类别、每类3个序列、每序列10帧，
比较 dense FP16、原 dual sparse 和 frozen Conditional-Dual。三组均为60个有效序列、
`num_invalid_predictions=0`；该协议与旧 manyview-dev1 结果不同，不能直接横向比较旧 AUC。

| 配置 | AUC@30 ↑ | AUC@15 ↑ | mean E2E (ms) | median E2E (ms) | peak memory mean (GiB) |
|---|---:|---:|---:|---:|---:|
| Dense FP16 | 0.71936 | 0.68422 | 446.65 | 504.82 | 6.608 |
| Dual sparse 50% | 0.69605 | 0.63521 | 506.75 | 520.42 | 6.829 |
| Frozen Conditional-Dual 50% | 0.69878 | 0.64062 | 563.93 | 532.23 | 6.829 |

相对 dual sparse，frozen selector 的 AUC@30 提升 `+0.00273`、AUC@15 提升 `+0.00541`，
但 mean E2E 增加 `11.28%`；相对 dense 仍低 `2.06` 个 AUC@30 百分点，并慢 `26.26%`。
这说明当前 selector 的 proxy 改善可以传递到真实 camera 任务，但校准推理开销尚未抵消，
不能宣称 production speedup。完整产物：[dense](production_gate/co3d20_f10_dense.json)、
[dual](production_gate/co3d20_f10_dual.json)、[frozen dynamic](production_gate/co3d20_f10_dynamic.json)。

### 10.9 7Scenes depth smoke

在 `chess/seq-03` 上固定10帧、518×392输入，比较同一协议的 dense、dual sparse 和 frozen
Conditional-Dual。该结果只有1个scene，只作为多任务接入门禁：

| 配置 | AbsRel ↓ | RMSE ↓ | δ1 ↑ | Edge-F1 ↑ | E2E (ms) |
|---|---:|---:|---:|---:|---:|
| Dense FP16 | 0.04093 | 0.23320 | 0.94203 | 0.04477 | 3191.12 |
| Dual sparse 50% | 0.04362 | 0.22529 | 0.94547 | 0.04471 | 2218.98 |
| Frozen Conditional-Dual 50% | **0.04217** | 0.22678 | 0.94458 | **0.04542** | 2427.60 |

在这个单 scene smoke 上，frozen selector 相对 dual 的 AbsRel 和 edge-F1 略有改善，同时仍比
dense 快约 `23.9%`；但它相对 dual 增加约 `9.4%` 延迟。由于样本量不足，不将该结果写成
正式 depth 结论。完整产物：[dense](production_gate/seven_scenes_chess_f10_dense.json)、
[dual](production_gate/seven_scenes_chess_f10_dual.json)、
[frozen dynamic](production_gate/seven_scenes_chess_f10_dynamic.json)。

### 10.10 7Scenes depth + point reconstruction smoke

为闭环 point/reconstruction 任务，在同一个 `chess/seq-03`、10 帧、518×392 输入上运行
`evaluation.evaluate_geometry`。三组使用相同的 scene、帧和 `max_metric_points=10000`；为控制
运行时间跳过法线指标，但保留 depth 和 point-reconstruction 几何指标。重建指标采用仓库中
已有的 scene-global alignment 与 Chamfer/accuracy/completion 协议。

| 配置 | AbsRel ↓ | δ1 ↑ | Accuracy ↓ | Completion ↓ | Chamfer ↓ | completion@0.05 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| Dense FP16 | 0.04093 | 0.94203 | 0.03306 | 0.03888 | 0.03597 | 0.8382 |
| Dual sparse 50% | 0.04362 | 0.94547 | 0.03463 | 0.04028 | 0.03746 | 0.8219 |
| Frozen Conditional-Dual 50% | **0.04217** | 0.94458 | **0.03405** | **0.03976** | **0.03690** | **0.8262** |

相对 Dual，Frozen Conditional-Dual 的 AbsRel 降低 `0.00145`，重建 accuracy/completion/chamfer
分别改善 `0.00058/0.00052/0.00055`，completion@0.05 提升 `0.0043`；相对 Dense 仍有小幅
差距。该结果与前面的 camera/depth smoke 一致：冻结 selector 的收益可以传到多任务输出，
但目前只有一个 scene，不能作为正式 point/reconstruction 结论，也不能用于宣称无损。

完整产物：[dense geometry](production_gate/seven_scenes_chess_f10_geometry_dense.json)、
[dual geometry](production_gate/seven_scenes_chess_f10_geometry_dual.json)、
[frozen dynamic geometry](production_gate/seven_scenes_chess_f10_geometry_dynamic.json)。

### 10.11 当前多任务闭环状态

- **Camera**：CO3Dv2 20 类/60 序列 paired smoke 已完成；frozen selector 相对 Dual 有小幅 AUC 提升，
  但 E2E 增加约 11%。
- **Depth**：7Scenes 全部 7 scene 的 paired smoke 已完成；Dynamic 的 AbsRel 接近 Dense、优于 Dual，
  但 RMSE/δ1/Edge-F1 并非全面最好。
- **Point/reconstruction**：7Scenes 全部 7 scene 的 depth+point 定量 smoke 已完成；Dynamic 的
  重建距离指标优于 Dual，但仍略差于 Dense。
- **未完成**：更多数据集上的正式配对评测、通过目标任务 loss 训练或校准 layer/head routing、
  以及把 selector 额外开销降到足以形成稳定 E2E speedup。

### 10.12 7Scenes 全部 7 scene 配对结果

随后将同一 point/reconstruction 协议扩展到 `7scenes` 的全部 7 个 scene；每个 scene 固定
10 帧、518×392、`max_metric_points=10000`，三组输入完全一致，法线指标仍关闭。这里的
`Accuracy/Completion/Chamfer` 是距离误差，越低越好。

| 配置 | AbsRel ↓ | RMSE ↓ | δ1 ↑ | Edge-F1 ↑ | Accuracy ↓ | Completion ↓ | Chamfer ↓ | completion@0.05 ↑ | scene median E2E (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Dense FP16 | 0.03967 | 0.15773 | 0.96310 | 0.03077 | 0.03280 | 0.03725 | 0.03503 | 0.8095 | 488.8 |
| Dual sparse 50% | 0.04385 | 0.15290 | **0.96593** | 0.03067 | 0.03570 | 0.03847 | 0.03709 | 0.7924 | 527.2 |
| Frozen Conditional-Dual 50% | **0.03986** | **0.15361** | 0.96489 | 0.03067 | **0.03385** | **0.03809** | **0.03597** | 0.7946 | 535.7 |

相对 Dual，Frozen Conditional-Dual 将 AbsRel 降低 `0.00399`，重建 accuracy、completion 和
Chamfer 分别降低 `0.00186/0.00038/0.00112`，completion@0.05 增加 `0.0023`；但 RMSE、δ1
和 Edge-F1 没有全面改善。相对 Dense，Dynamic 的 AbsRel 基本持平（高 `0.00018`），RMSE 和
δ1 更好，但重建距离指标仍略差。因此它支持“selector 改善可传递到 point 输出”的方向，
不支持“已经无损”的结论。

7 scene 的逐 scene 首次 forward 含 kernel/model 初始化抖动，所以表中 latency 使用 scene
median；该测量不是专门的稳态 kernel benchmark。Dynamic 的中位 E2E 比 Dual 高约 `1.6%`，
说明当前 frozen score 仍有小额 selector/adaptor 开销。

完整产物：[dense 7-scene](production_gate/seven_scenes_f10_geometry_dense_7scenes.json)、
[dual 7-scene](production_gate/seven_scenes_f10_geometry_dual_7scenes.json)、
[frozen dynamic 7-scene](production_gate/seven_scenes_f10_geometry_dynamic_7scenes.json)。

本次多任务闭环仍属于 smoke/formal-gate 之间的开发结果：camera 为 CO3Dv2 20 类，geometry
为 7Scenes 7 scene；后续正式论文表格还应扩大到完整数据协议并固定 warm-up/repeat 的 latency
边界。

### 10.13 NRGBD/DTU 跨数据集 geometry smoke

为检查 selector 是否只对 7Scenes 有效，又在 NRGBD 和 DTU 各取数据集首个有效 scene，仍使用
10 帧、`max_metric_points=10000`、相同 Dense/Dual/Dynamic 配置。每个数据集只有 1 个 scene，
因此只作跨数据集接入 gate，不作最终平均性能结论。

| 数据集/配置 | AbsRel ↓ | δ1 ↑ | Accuracy ↓ | Completion ↓ | Chamfer ↓ | completion@0.05 ↑ |
|---|---:|---:|---:|---:|---:|---:|
| NRGBD Dense | 0.02018 | 0.99521 | 0.04345 | 0.04411 | 0.04378 | 0.7731 |
| NRGBD Dual | 0.02625 | 0.99403 | 0.05085 | 0.04865 | 0.04975 | 0.7288 |
| NRGBD Dynamic | **0.02566** | **0.99521** | 0.05089 | **0.04854** | **0.04971** | 0.7110 |
| DTU Dense | 0.00441 | 0.99966 | 0.00206 | 0.00215 | 0.00210 | 0.9998 |
| DTU Dual | 0.00547 | 0.99966 | 0.00230 | 0.00244 | 0.00237 | 0.9998 |
| DTU Dynamic | 0.00560 | 0.99966 | 0.00234 | 0.00249 | 0.00241 | 0.9998 |

NRGBD 上 Dynamic 相对 Dual 的深度 AbsRel 略有改善，但重建 accuracy 基本持平且
completion@0.05 下降；DTU 上 Dynamic 没有优于 Dual。这个跨数据集结果表明 selector 的
收益具有任务/场景依赖性，不能由 7Scenes smoke 外推到所有 RGB-D 数据集；下一步应扩大
scene 数量并针对各任务重新做 calibration，而不是复用 CO3D/F10 profile。

完整产物：[NRGBD dense](production_gate/nrgbd_f10_geometry_dense_1scene.json)、
[NRGBD dual](production_gate/nrgbd_f10_geometry_dual_1scene.json)、
[NRGBD dynamic](production_gate/nrgbd_f10_geometry_dynamic_1scene.json)、
[DTU dense](production_gate/dtu_f10_geometry_dense_1scene.json)、
[DTU dual](production_gate/dtu_f10_geometry_dual_1scene.json)、
[DTU dynamic](production_gate/dtu_f10_geometry_dynamic_1scene.json)。

### 10.14 24层 utility screening：Top-4 与 All-24 calibrator

本轮回答两个问题：离线逐层估计 calibrator 收益后选择 Top-K 是否优于固定 L12–L15，
以及把 calibrator 扩展到全部24层是否继续改善。实验只新增离线聚合脚本和 profile，
默认生产 forward、旧 profile 与旧结果均未修改。

#### 协议

- 模型与 selector：VGGT-1B，F10，16 heads，Dual Avg/Max，all-head shared safe budget；
- 固定 sparsity ratio 为 0.5，每个样本/层使用相同的有效 token-pair budget；
- 17个 fit 类别独立拟合每层 conditional calibrator；
- 8个 meta 类别只用于层排序，收益定义为
  `sum(current diff_sq - conditional diff_sq)`；
- Top-K 固定为4，与旧 L12–L15 calibrator 的层数和模型容量一致；
- 23个 held-out 类别只用于冻结 Top-4 后的 proxy 验证，不参与拟合或层选择；
- 最后在旧 production gate 完全相同的 CO3Dv2 20类、60序列、每序列10帧协议上，
  对 Top-4 与 All-24 分别运行真实 camera pose evaluation。

选择 metric 使用可跨层相加的绝对 `diff_sq` reduction，而不是每层相对百分比，避免低能量层
仅因分母小而被排到前面。完整 split、逐样本结果和 calibrator 参数均保存在六个 shard JSON 中。

#### 实验1：逐层离线收益排序与 Top-4

24层 meta utility 排序如下。相对收益只用于解释，不参与排序：

| Rank | Layer | meta `diff_sq` reduction ↑ | 相对 reduction |
|---:|---:|---:|---:|
| 1 | 1 | 91,225.7 | 7.70% |
| 2 | 14 | 82,274.8 | 51.20% |
| 3 | 5 | 67,764.4 | 26.26% |
| 4 | 8 | 64,154.7 | 15.29% |
| 5 | 22 | 62,869.0 | 25.43% |
| 6 | 9 | 58,160.5 | 25.47% |
| 7 | 15 | 45,880.6 | 51.59% |
| 8 | 21 | 45,337.2 | 34.54% |
| 9 | 12 | 44,065.3 | 33.04% |
| 10 | 2 | 42,244.8 | 10.79% |
| 11 | 0 | 38,005.9 | 25.77% |
| 12 | 10 | 37,111.2 | 21.47% |
| 13 | 13 | 36,975.1 | 26.04% |
| 14 | 11 | 29,095.8 | 27.47% |
| 15 | 20 | 28,019.3 | 10.30% |
| 16 | 7 | 27,885.5 | 13.85% |
| 17 | 3 | 25,901.9 | 24.13% |
| 18 | 4 | 22,980.9 | 25.25% |
| 19 | 6 | 22,666.1 | 15.69% |
| 20 | 17 | 19,617.8 | 29.65% |
| 21 | 16 | 12,041.1 | 22.27% |
| 22 | 19 | 7,652.6 | 14.23% |
| 23 | 18 | -98,899.2 | -58.26% |
| 24 | 23 | -122,637.0 | -48.39% |

因此冻结的 Top-4 为 **L1/L5/L8/L14**。在未参与排序的23个 held-out 类别上：

| 离线 selector | Global output relative-L2 ↓ | 相对 Current | Current→Oracle gap closed | Sample W/L |
|---|---:|---:|---:|---:|
| Current Dual | 0.24805 | — | — | — |
| Top-4 calibrator | 0.24152 | -2.63% | 16.46% | 22/1 |
| All-24 calibrator | **0.23589** | **-4.90%** | **30.66%** | 20/3 |
| PV oracle | 0.20839 | — | — | — |

离线 proxy 上，Top-4 和 All-24 都更接近 dense PV teacher；但这只是 draft-to-oracle
operator 证据，不等价于 camera pose 精度。

#### 实验2：Top-4 与 All-24 production camera evaluation

下面四组的60个 sequence key 和 `frame_indices` 已逐项核对一致，均无 invalid prediction：

| 配置 | Calibrated layers | AUC@30 ↑ | AUC@15 ↑ | mean E2E (ms) | median E2E (ms) | mean peak memory (GiB) | mean sparsity |
|---|---|---:|---:|---:|---:|---:|---:|
| Current Dual | none | 0.69605 | 0.63521 | 506.75 | 520.42 | 6.829 | 0.49253 |
| 旧固定层 | L12–L15 | **0.69878** | **0.64062** | 563.93 | 532.23 | 6.829 | 0.49256 |
| Utility Top-4 | L1/L5/L8/L14 | 0.68783 | 0.62185 | 480.88 | 533.97 | 6.829 | 0.49283 |
| All-24 | L0–L23 | 0.66328 | 0.57822 | 527.65 | 580.66 | 6.828 | 0.49269 |

相对 Current Dual，Top-4 的 AUC@30/AUC@15 分别下降 `0.82/1.34` 个百分点，类别
win/loss 为 `4/16` 和 `3/17`；All-24 分别下降 `3.28/5.70` 个百分点，类别 win/loss
为 `2/18` 和 `3/17`。All-24 的 median E2E 比 Current Dual 高约 `11.6%`。Top-4 的
mean latency 偶然较低，但 median 并未降低；当前是任务运行中的单次逐序列计时，不能将该
mean 差异解释为 kernel speedup。

#### 结论

1. **离线 calibration 本身有效，但当前层 utility proxy 不能直接用于下游层选择。**
   Top-4/All-24 在 held-out output-L2 上改善，却在 pose AUC 上下降；旧 L12–L15 反而仍最好。
2. **不是 calibrator 越多越好。** L18/L23 的 meta utility 已为负，All-24 仍强制应用它们；
   更关键的是，其余大多数正 proxy utility 也没有保证正 pose utility。
3. **当前存在明确的 train/production representation gap。** 离线 analyzer 使用 Anemoi
   ragged-2D DraftMap，production gate 仍将同一 calibrator 应用于 `frame_major_1d` Dual
   pooled scores；两者 block 语义和 score distribution 不完全一致。这个 gap 与
   output-L2 teacher 和 camera pose 目标不一致共同构成最可能原因。
4. **论文当前不应采用本轮 Top-4 或 All-24。** 在完成同-layout calibration、score
   normalization 检查以及 task-aware layer utility 验证前，正式 camera 配置仍保留已验证的
   L12–L15 opt-in profile；All-24 仅作为负消融。

下一步最小实验应先让离线拟合与 production 使用同一 `frame_major_1d` DraftMap，再复跑相同
24层 ranking；若 proxy/task 仍不一致，再用小型 camera meta split 的 pose delta 选择层，
同时保持23类 held-out 不参与选择。暂不增加新的 learned router。

#### 产物

- [24层 utility、Top-4 与 held-out 汇总](all_layer_calibration/layer_utility_summary.json)
- [Top-4 frozen profile](all_layer_calibration/top4_profile.json)
- [All-24 frozen profile](all_layer_calibration/all24_profile.json)
- [Top-4 CO3Dv2完整结果](all_layer_calibration/co3d20_f10_top4.json)
- [All-24 CO3Dv2完整结果](all_layer_calibration/co3d20_f10_all24.json)
- 离线原始分片：[L0–L3](all_layer_calibration/shard_00_03.json)、
  [L4–L7](all_layer_calibration/shard_04_07.json)、
  [L8–L11](all_layer_calibration/shard_08_11.json)、
  [L12–L15](all_layer_calibration/shard_12_15.json)、
  [L16–L19](all_layer_calibration/shard_16_19.json)、
  [L20–L23](all_layer_calibration/shard_20_23.json)
- 新增可回退聚合入口：`evaluation/select_dynamic_calibrator_layers.py`
- 防止 validation 泄漏的回归测试：`tests/test_select_dynamic_calibrator_layers.py`
- 回归验证：本地 `170 passed / 14 skipped`；243上的两个真实 VGGT profile smoke 与
  120次正式 forward 均完成，`num_invalid_predictions=0`。

### 10.15 正式 CO3Dv2 seen：41类、2080序列

为消除第10.14节 sample gate 与旧 `88.26%` 结果的协议差异，在243机器GPU5上重新串行运行
四组完整评测。四组均使用：

- `CO3Dv2_fewview` official-style seen split，41类、2080序列、每序列10帧；
- sensitivity-driven 24层 sparsity schedule，范围0.30–0.70、整网exact mean 0.50；
- Dual Avg/Max、`all_heads_global_safe`、Q128/K64、`frame_major_1d`；
- INT8-QK/FP16-PV，推理dtype FP16，seed 0，无BA；
- 同一RTX 4090单进程串行执行，每组均重新运行而非复用旧summary。

四组的category、sequence key和全部`frame_indices`完全一致；每组均为2080/2080有效预测，
实际global sparsity的mean/min/max均为`0.5000/0.5000/0.5000`。

#### 精度结果

| 配置 | Calibrated layers | AUC@3 ↑ | AUC@5 ↑ | AUC@15 ↑ | AUC@30 ↑ |
|---|---|---:|---:|---:|---:|
| Current Dual | none | 0.44257 | 0.59199 | 0.80681 | 0.88229 |
| **Contiguous window** | **L12–L15** | **0.44686** | **0.59687** | **0.80986** | **0.88443** |
| Scattered utility Top-4 | L1/L5/L8/L14 | 0.44169 | 0.59096 | 0.80541 | 0.88136 |
| All-24 | L0–L23 | 0.31878 | 0.48283 | 0.75495 | 0.85289 |

相对本轮配对 Current Dual：

| 配置 | ΔAUC@3 | ΔAUC@5 | ΔAUC@15 | ΔAUC@30 | AUC@30 category W/T/L |
|---|---:|---:|---:|---:|---:|
| **L12–L15** | **+0.429 pp** | **+0.488 pp** | **+0.305 pp** | **+0.214 pp** | **35/0/6** |
| Scattered Top-4 | -0.087 pp | -0.103 pp | -0.140 pp | -0.093 pp | 13/0/28 |
| All-24 | -12.378 pp | -10.916 pp | -5.186 pp | -2.940 pp | 1/0/40 |

L12–L15在严格阈值上的类别win/loss同样为AUC@3 `31/10`、AUC@5 `34/7`、
AUC@15 `33/8`，因此改善不是单个宽松阈值或少数类别造成的。旧完整 baseline 为
`0.882611` AUC@30；本轮重新运行得到`0.882292`，仅差`-0.032`个百分点，说明旧结果已在
新代码快照下近似复现。所有正式delta均使用本轮重新运行的baseline。

#### E2E和显存

| 配置 | mean E2E (ms) | median E2E (ms) | 相对Dual median | mean peak memory (GiB) |
|---|---:|---:|---:|---:|
| Current Dual | 423.84 | 493.24 | — | 6.849 |
| L12–L15 | 435.13 | 502.88 | +1.95% | 6.849 |
| Scattered Top-4 | 433.64 | 503.19 | +2.02% | 6.849 |
| All-24 | 480.67 | 551.46 | +11.80% | 6.848 |

四组分别单次遍历完整任务集，包含不同shape和首次编译/初始化样本；这些E2E适合说明calibrator
开销量级，不替代固定shape、warm-up/repeat的专用latency benchmark。峰值显存没有变化，说明
calibrator主要增加计算而不是常驻buffer。

#### 解释与边界

这组正式结果支持**受限连续窗口校准**，不支持“按独立layer proxy选散点Top-4”或“所有层
都校准”：L12–L15以约2% median E2E代价在四个pose AUC上全部提升；All-24则同时损失精度
和延迟。它为论文中“calibration placement is selective and budgeted”的叙事提供了直接任务证据。

但这仍不是完全干净的layer-scope消融：

- L12–L15 profile是multi-frame LOFO版本，使用F4/F8/F16拟合并在F10推理；
- Top-4和All-24 profile使用本轮F10 all-layer calibration；
- calibrator fit/meta类别与official seen类别存在分布重叠，并有7个fit/meta sequence出现在2080
  序列中。移除这7个精确重叠sequence后，Dual/L12–L15的AUC@30分别为
  `0.88209/0.88424`，提升仍为`+0.215`个百分点，说明当前收益不是由这7个序列单独驱动；
  但最终论文结果仍应使用完全隔离的calibration categories重新冻结profile。

因此当前可以将L12–L15列为**正式方法候选**，但在论文定稿前还需补一组同fit protocol的
`L12–L15 vs scattered Top-4 vs All-24`纯scope消融，并在category-disjoint calibration后复验。

#### 完整产物

- [Current Dual，41类/2080序列](full_co3d_41x2080/dual_no_calibrator.json)
- [L12–L15 calibrator，41类/2080序列](full_co3d_41x2080/calibrator_l12_l15.json)
- [Scattered Top-4，41类/2080序列](full_co3d_41x2080/calibrator_top4_l1_l5_l8_l14.json)
- [All-24 calibrator，41类/2080序列](full_co3d_41x2080/calibrator_all24.json)
- [完整运行日志与exit code](full_co3d_41x2080/logs/)

### 10.16 Opt-in：2D calibration + ragged-2D inference

此前第10.14/10.15节的 production 结果仍是 `frame_major_1d` inference，因此离线
Anemoi ragged-2D calibration 与推理时 block 表示不一致。现已新增独立、默认关闭的
`anemoi_ragged_2d_calibrated` 路径，使 calibrator 生效层使用同一种2D表示完成
DraftMap 构造、score calibration 和 sparse attention execution；原有命令和结果不变。

```text
frame-major patch Q/K/V
  -> 每帧按 Anemoi Q128 ragged-2D region 建图
  -> Avg/Max 2D pooling，得到 [B,H,R,R] 两张 DraftMap
  -> 每个逻辑 K128 region 展开成两个物理 K64 score
  -> frozen Conditional-Dual calibrator
  -> all-head shared safe exact-budget mask [B,H,R,2R+special_blocks]
  -> Q/K/V pack 到 ragged-2D physical order
  -> FP16 sparse kernel（内部 valid mask 屏蔽 padding）
  -> inverse unpack 回 frame-major token order
```

只有 profile 内含 calibrator 的层进入该2D路径。例如 `lofo_f10.json` 只包含 L12–L15，
其余20层继续走稳定1D路径。这是 selective hybrid，不会把未校准层也强制改成2D。

实现边界：

- sparse kernel 仍采用 Q128/K64；一个逻辑 K128 region 映射到两个物理 K64 block；
- special-token blocks 强制保留，每个 head/query row 至少保留一个 patch block；
- 第一版匹配稳定1D的**物理 block-pair 数量**并记录 `reference_global_sparsity`，尚未实现
  逐样本 effective token-pair 完全匹配；
- 内部 per-frame padding 依赖 FP16 Triton kernel 的 valid-token mask，因此当前明确拒绝
  Sparge/EVG 量化 backend，不能据此声称 mixed-precision E2E 收益；
- `frame_major_1d` 仍是默认值和无差距回退入口。

快速评测命令：

```bash
export SPARSEVGGT_ANEMOI_ROOT=/home/pzz/anemoi-sparsevggt
export CUDA_HOME=/usr/local/cuda-12.8
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/extras/CUPTI/lib64:/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}

/home/pzz/miniforge3/envs/sparsevggt/bin/python -m evaluation.evaluate_co3d \
  --attention sparse --sparse-backend fp16_sparse --sparse-ratio 0.5 \
  --pool-mode dual_budget --selection-scope all_heads_global_safe \
  --global-topk-impl threshold_safe \
  --dynamic-selector-profile results/dynamic_dual_selector_p0/stage1_multiframe/lofo_f10.json \
  --token-layout anemoi_ragged_2d_calibrated --dtype float16 \
  --num-frames 10 --seed 0 --fast-eval \
  --output results/dynamic_dual_selector_p0/ragged_2d_inference/co3d_fast.json
```

当前验证状态：

- 全量回归：174项通过、15项因本机无CUDA跳过；
- CPU覆盖 partition/round-trip、Avg/Max DraftMap、K128到K64 lowering、exact budget、
  row safeguard 和无效 padding block 屏蔽；
- 新增 SM89 CUDA integration gate，要求带内部 padding 的0% sparsity路径与 dense
  attention 数值一致；当前机器无法初始化CUDA，所以该项尚未实际执行；
- 当时尚无 CO3Dv2 task 数字；后续 manyview_dev1 首轮结果见第10.18节。第10.15节的
  88.44%不能标记为本2D inference方法的结果。

实现入口：[`anemoi_ragged_2d_inference.py`](../../sparse_vggt/anemoi_ragged_2d_inference.py)、
[`attention.py`](../../sparse_vggt/integration/attention.py)、
[`test_anemoi_ragged_2d_cuda.py`](../../tests/test_anemoi_ragged_2d_cuda.py)。

### 10.17 真实数据评测门禁状态（2026-09-03）

本次尝试使用远程 `10.71.106.243` 的 GPU1，在隔离目录
`/tmp/sparsevggt_2d_eval_20260903` 中运行一个 cellphone、10帧、单序列的
CO3Dv2 paired smoke；原 `/home/pzz/sparsevggt` 工作树未覆盖。远程 GPU1 的
`torch.cuda.is_available()`、4090 capability `(8,9)` 和小型 CUDA tensor 均通过。

但 VGGT-1B 在模型初始化/上卡阶段约一分钟内被外部 `SIGTERM` 终止，日志只有
`Terminated`、没有 Python traceback；远程内核日志也没有 OOM/CUDA/NVRM 记录。
CPU-only 加载同一权重可以完成（约70秒），所以当前不能把这次终止归因于 2D
mask 或 sparse kernel。后续 GPU5 已完成正式 manyview_dev1 首轮 accuracy/E2E/peak
记录（见第10.18节）；独立 kernel latency 尚未做 warm-up/repeat benchmark，不能从首轮
E2E 数字推导。

诊断产物和复现位置：远程隔离目录的
`results/real_smoke/cellphone_2d.log`、`cellphone_2d.exit`（exit 143），以及
`modelcpu_20260903`/`modelgpu_20260903` tmux 会话记录。下一次应在远程作业调度器
允许的 GPU allocation 中启动，或直接使用已有稳定的模型进程；启动成功后先跑
FP16 dense 与 frame-major Dual 对照，再跑本节 2D calibrated 配置。

### 10.18 manyview_dev1 正式协议首轮结果（GPU5）

在 GPU5 释放后，按历史结果 `co3d_sample_complete_manyview_dev1_dense_fp16.json`
使用的协议重新运行：`root=/home/pzz/data/CO3Dv2_sample`、
`annotations=/home/pzz/data/CO3Dv2_vggt_annotations_manyview_dev1`、
`num_frames=10`、`min_num_images=50`、`seed=0`、无 BA。当前远程 sample/annotation
实际有15个共同有效类别、每类1个序列；另外26个 seen 类别缺少对应 annotation，全部记录为
skipped，不能与历史20类结果直接横比。三组使用相同类别、sequence key、帧选择和模型权重。

| 配置 | AUC@15 | AUC@30 | mean E2E (ms) | median E2E (ms) | mean peak (GiB) | 实际 sparsity |
|---|---:|---:|---:|---:|---:|---:|
| Dense FP16 | 0.86025 | 0.91852 | 416.17 | 505.91 | 6.585 | 0 |
| Stable Dual FP16, 1D | 0.78459 | 0.88193 | 542.67 | 549.77 | 6.798 | 0.4918 |
| **2D calibrated + ragged-2D inference** | **0.80188** | **0.89067** | 651.53 | 572.67 | 6.798 | 0.5142 |

相对 stable Dual，2D calibrated 在 AUC@30/AUC@15 分别恢复 `+0.87/+1.73` 个百分点，
但 median E2E 增加约 `4.2%`，峰值显存基本相同。2D 的实际 mask sparsity 高于目标0.5，
因为当前实现按稳定1D **物理 block-pair**预算并叠加内部 padding/forced special blocks；
尚未做逐样本 effective token-pair 完全匹配。mean latency 受首个序列初始化/编译影响，
这里只作首轮可运行性记录，不作最终 kernel speedup 结论。

结果文件：

- [2D calibrated JSON](real_protocol_manyview_dev1_gpu5/co3d_2d.json)
- [Stable Dual JSON](real_protocol_manyview_dev1_gpu5/co3d_dual.json)
- [Dense FP16 JSON](real_protocol_manyview_dev1_gpu5/co3d_dense.json)
- [manyview_dev1 config](../../evaluation/configs/datasets.co3d_sample_manyview.yaml)

复现命令（将 `--token-layout`、`--dynamic-selector-profile` 替换即可得到三组）：

```bash
CUDA_VISIBLE_DEVICES=5 python -m evaluation.evaluate_co3d \
  --config evaluation/configs/datasets.co3d_sample_manyview.yaml \
  --categories seen --num-frames 10 --min-num-images 50 --fast-eval --seed 0 \
  --attention sparse --sparse-backend fp16_sparse --sparse-ratio 0.5 \
  --pool-mode dual_budget --selection-scope all_heads_global_safe \
  --dynamic-selector-profile results/dynamic_dual_selector_p0/stage1_multiframe/lofo_f10.json \
  --token-layout anemoi_ragged_2d_calibrated --dtype float16 \
  --output results/dynamic_dual_selector_p0/real_protocol_manyview_dev1_gpu5/co3d_2d.json
```

### 10.19 manyview_dev1 20类完整配对结果（正式首轮）

第10.18节的15类结果是因为 `--categories seen` 使用固定41类列表，遗漏了
`ball/book/remote/skateboard/suitcase`；它只保留作诊断。现已显式指定历史20类：
`apple,ball,bench,book,bowl,broccoli,cake,donut,hydrant,mouse,orange,plant,remote,skateboard,suitcase,teddybear,toaster,toytrain,toytruck,vase`，完成20/20类别、每类1序列、10帧的严格配对。

| 配置 | AUC@15 | AUC@30 | mean E2E (ms) | median E2E (ms) | mean peak (GiB) | 实际 sparsity |
|---|---:|---:|---:|---:|---:|---:|
| Dense FP16 | 0.88007 | 0.93078 | 408.98 | 505.55 | 6.591 | 0 |
| Stable Dual FP16, 1D | 0.79459 | 0.88881 | 530.48 | 551.54 | 6.806 | 0.4919 |
| **2D calibrated + ragged-2D inference** | **0.81363** | **0.89856** | 602.34 | 573.39 | 6.807 | 0.5138 |

相对 stable Dual，2D inference 恢复 AUC@30 `+0.974 pp`、AUC@15 `+1.904 pp`，但 median
E2E 增加约 `4.0%`，并没有带来 latency speedup；相对 dense 仍有 AUC@30 `-3.22 pp`。
实际 sparsity 高于目标0.5，原因仍是 ragged padding/forced special block 和当前物理
block-pair budget，而非 effective token-pair budget。首轮 elapsed 包含每个进程的模型
初始化和 kernel 编译，不是最终性能 benchmark。

该 dense 结果与历史20类结果 AUC@30 `0.930815` 只差 `0.004 pp`，说明 manyview_dev1
协议、数据和帧选择已正确复现。完整产物：

- [2D calibrated 20类 JSON](real_protocol_manyview_dev1_gpu5/co3d_2d_20.json)
- [Stable Dual 20类 JSON](real_protocol_manyview_dev1_gpu5/co3d_dual_20.json)
- [Dense FP16 20类 JSON](real_protocol_manyview_dev1_gpu5/co3d_dense_20.json)
- [三组运行日志目录](real_protocol_manyview_dev1_gpu5/)
