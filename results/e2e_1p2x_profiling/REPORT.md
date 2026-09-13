# SparseVGGT E2E 1.2×目标：P0/P1/P2优化与本机4090验证

## 1. 最新结论

2026-08-28至2026-08-29已在本机 `cad218` 的RTX 4090上补齐同机matched
sweep，并按本报告原定优先级实现、验证了P0/P1/P2的可部署部分。测量
开始时没有其他 compute process，GPU utilization 为0%，约913 MiB为系统/
显示占用。相比此前243机器的shared-GPU开发结果，本轮5次测量的标准差明显
更小，应作为当前主要性能证据。

核心结论：

1. **P0+P1+P2把32/64/96帧E2E从2276/5391/9498 ms降到
   2152/4867/8362 ms。** 相对原始方法分别降低5.42%/9.72%/11.96%。最新
   路径在32/64/96帧分别比最快baseline快4.05%/6.40%/0.29%；但尚未达到
   “比最快baseline快1.2×”。
2. **P2首次让128帧在单卡4090上完整跑通。** 5次clean forward均值为
   12396.16 ms，峰值21.237 GiB；此前P0+EVG P1在backend输出dtype恢复时
   申请约686 MiB并OOM。P2的128帧仍比FastVGGT慢1.43%。
3. **1.2×剩余预算仍然显著。** 最新路径在32/64/96/128帧还需削减
   283/534/1373/2212 ms，对自身E2E分别是13.2%/11.0%/16.4%/17.8%。
4. **原始96帧profiling中global attention占51.95% E2E，native sparse kernel
   占30.44%。** P0/P1证明mask和backend都能优化，但仍不足以填平全部差距；
   P2已处理第一轮output assembly/lifetime，下一步必须继续处理native kernel、
   mask compact-route以及非global-attention模块。
5. **P0在不改变mask的前提下修复了最异常的增长项。** 真实32帧输入上24/24
   层mask逐block完全一致（XOR=0、无空row、全局稀疏率精确为0.5）。96帧
   mask construction由725.14降至393.98 ms（-45.7%），E2E由9498.35降至
   9244.46 ms（-2.67%）。
6. **同精度Sparge buffer reuse没有可测加速，应拒绝作为主优化。** 在相同P0
   mask路径下，INT8-QK/FP16-PV的P1 buffer版本为2260/5258/9246 ms，和P0
   的2257/5253/9244 ms基本持平，却将96帧peak从17.56提高到18.44 GiB。
7. **有效的P1是bounded route生命周期 + EVG FP8 native data path。** P0+EVG
   在32/64/96帧达到2183.72/4935.03/8497.07 ms，相对原始方法加速
   1.04×/1.09×/1.12×；旧EVG在96帧OOM，新路径可运行到18.19 GiB。但该行是
   INT8-QK/FP8-PV，不是与INT8-QK/FP16-PV等精度的单变量结果。
8. **P2优化的是attention glue，不是native kernel。** 它把与backend实际等价的
   FP16转换提前到mask之后，及时释放FP32 RoPE/QKV/selector临时量；backend
   因而直接返回FP16，不再恢复成FP32；输出按sequence-major一次拼接，避免
   head-major拼接后再做一次完整transpose/reshape拷贝。96帧P1→P2时native
   kernel仅变化-0.23%，而E2E降低1.58%、峰值降低0.824 GiB，归因边界清楚。
9. **P2没有改变数值。** 同一模型、同一10帧输入下24/24层mask逐block一致，
   所有模型tensor输出bit-exact（max abs=0、max relative L2=0）。该优化默认
   关闭，通过`optimize_attention_glue`显式开启，旧路径仍是零差异回退路径。

![P0/P1/P2 E2E progress](p0_p2_e2e_local4090.png)

![P2 attention glue ablation](p2_component_ablation_local4090.png)

![Local matched E2E](e2e_latency_comparison_local4090.png)

## 2. 实验协议

| 项目 | 设置 |
|---|---|
| 机器 / GPU | 本机 `cad218` / NVIDIA GeForce RTX 4090 24 GiB |
| 初始GPU状态 | 0% utilization，无compute process，约913 MiB系统/显示占用 |
| 输入 | CO3Dv2 `wineglass/589_88409_176220` 前N张有序真实图像 |
| 模型输入 | `[N, 3, 518, 518]` |
| checkpoint | 相同本地VGGT-1B权重 |
| E2E边界 | synchronized model forward；不含图像读取、预处理和task metric |
| 重复 | 2次warm-up，5次clean measurement |
| 分项profiling | 额外2次forward，CUDA events；跨方法只比较clean E2E |
| 当前方法 | sensitivity schedule + dual pooling + `all_heads_global_safe`，exact 50% sparsity，INT8-QK/FP16-PV |
| Sparse-VGGT | upstream `7e8824f`，ratio 0.5 + CDF 0.7，FP16 |
| FastVGGT | release `6526e27`，global layer 0起merge，merge ratio 0.9，release强制BF16 |
| EVG方向实验 | 同一selector/mask，EVG P1 INT8-QK/FP8-PV，可选实验后端 |
| P2方向实验 | P0 mask + EVG P1 FP8 + FP16 backend operands/lifetime + sequence-major output assembly |

所有方法在共享帧数上具有相同的input tensor SHA-256和ordered image-path
SHA-256。三个正式方法不是单一kernel替换：Sparse-VGGT使用CDF选择，FastVGGT
使用token merging，当前方法使用exact block budget。因此以下是**方法级E2E
对比**，不能直接解释为attention operator的单变量性能。

Sparse-VGGT本轮仍提示其CUDA RoPE2D不可用，回退到PyTorch实现。该回退是
当前checkout的真实运行状态，但论文正式表仍应统一三个repo的RoPE构建状态。

## 3. 本机matched E2E与显存结果

### 3.1 Clean E2E latency

数值为5次测量的mean ± std：

| 方法 | 32帧 | 64帧 | 96帧 | 128帧 |
|---|---:|---:|---:|---:|
| 原始方法，Sparge INT8-QK/FP16-PV | 2275.54 ± 1.06 | 5391.29 ± 1.53 | 9498.35 ± 21.83 | **OOM** |
| **P0，same mask + Sparge INT8-QK/FP16-PV** | **2256.92 ± 0.29** | **5252.55 ± 2.04** | **9244.46 ± 11.45** | **OOM（后移）** |
| P0 + Sparge reusable buffers，INT8-QK/FP16-PV | 2259.98 ± 0.78 | 5257.53 ± 3.12 | 9245.59 ± 14.68 | -- |
| **P0 + EVG P1，INT8-QK/FP8-PV** | **2183.72 ± 0.26** | **4935.03 ± 2.23** | **8497.07 ± 4.04** | **OOM** |
| **P2 glue + EVG P1，INT8-QK/FP8-PV** | **2152.14 ± 0.46** | **4867.48 ± 4.15** | **8362.45 ± 15.89** | **12396.16 ± 22.85** |
| Sparse-VGGT | **2242.95 ± 1.17** | 5229.52 ± 2.35 | 9095.56 ± 15.53 | 13743.25 ± 25.92 |
| FastVGGT | 2443.34 ± 0.64 | **5200.42 ± 1.76** | **8387.14 ± 2.58** | **12221.01 ± 15.00** |

单位均为ms。EVG行不是等精度正式基线，只用于估计backend/data-path优化方向。

观察：

- P0单独带来的E2E收益为0.82%/2.57%/2.67%；mask收益更大但只占E2E的一部分。
- P2在32/64/96帧相对P1再降低1.45%/1.37%/1.58% E2E；这是一项稳定但幅度
  有限的glue优化，不能包装成kernel加速。
- 相对原始方法，P0+P1+P2在32/64/96帧分别降低5.42%/9.72%/11.96% E2E。
- 最新路径在32/64/96帧均已略快于两个baseline；128帧比Sparse-VGGT快9.80%，
  但比FastVGGT慢1.43%。四个点均未达到1.2×目标。

### 3.2 Peak memory

| 方法 | 32帧 | 64帧 | 96帧 | 128帧 |
|---|---:|---:|---:|---:|
| 原始方法，Sparge | 10.305 GiB | 13.770 GiB | 17.560 GiB | OOM |
| P0，Sparge | 10.304 GiB | 13.769 GiB | 17.557 GiB | OOM（后移） |
| P0 + Sparge reusable buffers | 10.570 GiB | 14.335 GiB | 18.439 GiB | -- |
| P0 + EVG P1 FP8 | 10.515 GiB | 14.191 GiB | 18.188 GiB | OOM |
| **P2 glue + EVG P1 FP8** | 10.509 GiB | 13.443 GiB | 17.364 GiB | **21.237 GiB** |
| Sparse-VGGT | 10.301 GiB | 11.933 GiB | 14.466 GiB | 17.166 GiB |
| FastVGGT | **4.885 GiB** | **7.529 GiB** | **10.175 GiB** | **12.820 GiB** |

原始方法96帧比Sparse-VGGT多3.09 GiB、比FastVGGT多7.39 GiB。OOM证据表明：

- P0不降低full-model最高峰，因为最高峰已转移到backend output/assembly；
- `replay_only` route cache不再把24层fresh-compute route和mask引用全部常驻：
  EVG 32/64帧峰值较旧路径分别降低约0.43/1.68 GiB，96帧从OOM变为可运行；
- P1仍保留一个当前shape的量化workspace，因此峰值高于Sparge P0；P2将
  64/96帧峰值进一步降低0.748/0.824 GiB，并使128帧在21.237 GiB跑通。
- 最新路径峰值仍比Sparse-VGGT/FastVGGT高，说明workspace和full-output heads
  的activation仍需优化；“不再OOM”不等于显存效率已经领先baseline。

## 4. 原始方法96帧E2E拆分（P0/P1前）

96帧clean E2E为9498.35 ms；带CUDA-event hooks的full-model时间为
9557.71 ms，仅高0.64%，因此可用于解释组成。

![96-frame breakdown](ours_96f_component_breakdown.png)

### 4.1 模型级拆分

| 分项 | latency | E2E占比 |
|---|---:|---:|
| Global blocks（24次） | 5552.65 ms | 58.10% |
| └ Global attention | **4965.56 ms** | **51.95%** |
| └ Global MLP | 404.84 ms | 4.24% |
| └ Global block other | 182.25 ms | 1.91% |
| Prediction heads | 1520.35 ms | 15.91% |
| Frame blocks | 1521.90 ms | 15.92% |
| Patch embedding | 948.76 ms | 9.93% |
| Remainder | 14.04 ms | 0.15% |

Prediction heads包含一次完整VGGT forward实际执行的三个输出：camera 7.52 ms、
depth 755.49 ms、point 757.35 ms。Camera-only benchmark若跳过depth/point heads
可以少约1.51 s，但这不能被写成full multi-task E2E优化；两种协议必须分表。

### 4.2 Global attention内部拆分

| 分项 | latency | E2E占比 | Global-attn占比 |
|---|---:|---:|---:|
| Sparse backend total | **3033.51 ms** | **31.74%** | **61.09%** |
| └ Native sparse kernel | 2909.84 ms | 30.44% | 58.60% |
| └ Quantization | 41.91 ms | 0.44% | 0.84% |
| └ Route/LUT | 40.69 ms | 0.43% | 0.82% |
| Mask construction | **725.14 ms** | **7.59%** | **14.60%** |
| Dual selector | 87.45 ms | 0.91% | 1.76% |
| QKV + Q/K norm + output projection | 428.47 ms | 4.48% | 8.63% |
| Global-attention other | **690.98 ms** | **7.23%** | **13.92%** |

`global-attention other`通过层级事件相减得到，主要包括RoPE、special-token
dense SDPA、token slicing、transpose/reshape/cat、输出重组及launch glue；
它不是单独kernel，后续需要NVTX + Nsight Systems继续拆开。

## 5. Scaling诊断

![Component scaling](ours_component_scaling_32_96.png)

| 分项 | 32帧 | 64帧 | 96帧 | 96/32 |
|---|---:|---:|---:|---:|
| Selector | 25.34 ms | 50.81 ms | 87.45 ms | 3.45× |
| Mask | 47.75 ms | 275.63 ms | 725.14 ms | **15.19×** |
| Sparse backend | 348.67 ms | 1342.66 ms | 3033.51 ms | 8.70× |
| Global attention | 764.97 ms | 2364.96 ms | 4965.56 ms | 6.49× |
| Full model | 2276.52 ms | 5392.78 ms | 9557.71 ms | 4.20× |

当帧数为3×时，global token数近似3×，dense block-pair约9×：

- backend 8.70×接近预期二次增长；
- mask 15.19×明显超过二次参考，约为理论9×的1.69倍；
- selector 只需生成pooled draft scores，增长接近线性；真正的问题集中在
  all-head global budget的top-k、boolean scatter、special/row-safe修正以及
  后续route/LUT materialization。

此前32帧`torch.profiler`还显示约10,058次CUDA launch，`aten::copy_`、
`aten::cat`和72次`topk`均占有可见开销。原始表见
[torch_profiler_32f.txt](torch_profiler_32f.txt)。operator与底层kernel行可能
重复归因，不能直接相加。

## 6. 1.2×目标预算

以每个帧数下更快的正式基线作为目标：

| 帧数 | 最快baseline | baseline | 1.2× target | 当前方法 | 必须削减 |
|---|---|---:|---:|---:|---:|
| 32 | Sparse-VGGT | 2242.95 | **1869.12** | 2275.54 | **406.42 ms / 17.86%** |
| 64 | FastVGGT | 5200.42 | **4333.68** | 5391.29 | **1057.61 ms / 19.62%** |
| 96 | FastVGGT | 8387.14 | **6989.28** | 9498.35 | **2509.07 ms / 26.42%** |

96帧时，若其他模块完全不变，global attention必须从4965.56 ms降到
2456.49 ms，即整体加速约**2.02×**。Native kernel即使提速20%，也只节省
约582 ms，对E2E贡献约6.1%；因此只调kernel不能完成目标。

P2完成后的剩余差距为：

| 帧数 | 当前P2 | 1.2× target | 仍需削减 | 还需整体加速 |
|---|---:|---:|---:|---:|
| 32 | 2152.14 | 1869.12 | 283.02 ms / 13.15% | 1.151× |
| 64 | 4867.48 | 4333.68 | 533.80 ms / 10.97% | 1.123× |
| 96 | 8362.45 | 6989.28 | 1373.16 ms / 16.42% | 1.196× |
| 128 | 12396.16 | 10184.17 | 2211.99 ms / 17.84% | 1.217× |

建议把96帧验收预算定为：

| 优化面 | 当前 | 阶段目标 | 预期节省 |
|---|---:|---:|---:|
| Mask construction | 725 ms | ≤200 ms | 约525 ms |
| Backend total | 3034 ms | ≤2100 ms | 约934 ms |
| QKV/norm/proj + global-attn other | 1119 ms | ≤750 ms | 约369 ms |
| Heads + patch + frame | 3991 ms | ≤3310 ms | 约681 ms |
| **合计** | -- | -- | **约2509 ms** |

这是工程验收预算，不是未测量的speedup claim。它明确说明：除了attention，
full-output协议还需要从heads/patch/frame中取得约681 ms；如果论文主表采用
camera-only边界，则必须同时提供full-output结果，避免通过少算任务获得加速。

## 7. P0/P1/P2实施状态

### 7.1 P0：memory-bounded exact mask selection

已完成并默认关闭、可显式启用的实现：

1. `global_topk_impl="threshold_safe"`使用`sorted=False`的Top-K values取得阈值，
   直接生成boolean retained set，不再为每个保留block保存INT64 index。FP16 score
   下retained temporary由每项8 B降为2 B。
2. threshold tie使用稳定的flat-index补齐，保持精确预算；随后force每个
   head/query row最大项，并删除等量最低非强制项，保持`all_heads_global_safe`
   语义。
3. dual fusion不再创建第二份完整INT64 rank map，而是把归一化rank直接scatter
   到score dtype；Avg/Max vote在fused-rank buffer中原位累加。
4. 真实32帧VGGT capture/replay审计：24层mask全部相等、总XOR=0、无空row、
   actual global sparsity=0.5000。证明P0没有通过改变选择策略换速度。

当前P0仍保留最终boolean mask，因为三个稳定backend共用这一契约；“selector
直接输出compact route并与row safeguard/special force融合成单个CUDA kernel”
尚未完成。因此本轮完成的是P0中造成真实瓶颈和OOM的selection/rank部分，不应
写成整个compact-route终态已经落地。

### 7.2 P1：workspace与EVG data path

已完成：

1. Sparge增加opt-in current-shape workspace，复用LUT/count、INT8 Q/K、scale、
   K mean/centered K和output；CUDA测试验证复用前后逐元素一致且data pointer
   稳定。
2. EVG route cache增加`legacy|replay_only|disabled`策略。正式fresh-compute用
   `replay_only`，不再把24层full route和对应mask引用常驻；mask replay仍可缓存。
3. EVG继续使用Q128×K64 contract，并复用一个当前shape的Q/K/V量化workspace；
   96帧从旧版OOM变为可完整测量。
4. EVG FP16路径32帧smoke为2425.52 ms，慢于P0 Sparge的2256.92 ms；已有完整
   CO3Dv2结果AUC@30为88.2544%，接近Sparge INT8-QK/FP16-PV的88.2611%，但它
   不是更快的部署候选。

结论必须分开：Sparge同精度buffer reuse没有性能收益；EVG INT8-QK/FP8-PV有
性能收益，但precision contract不同。EVG当前没有INT8-QK/FP16-PV native
kernel，因此“EVG同precision kernel A/B”尚不能声称完成。论文采用EVG FP8行
前，还需对当前最优sensitivity+dual+all-head配置跑完整multi-task配对精度。

### 7.3 P2：backend dtype/lifetime与output assembly

已完成、默认关闭且可显式启用的实现：

1. mask生成结束后，把`patch_q/complete_k/complete_v`提前转换为backend本来就会
   构造的contiguous FP16 operands；随后在native kernel启动前释放FP32
   RoPE Q/K、QKV view、selector输入和score临时量。
2. backend的输入Q dtype由FP32变为FP16，因此dispatch不再把FP16 kernel output
   恢复成FP32。旧128帧OOM正发生在这一约686 MiB输出转换分配。
3. 特殊token与patch输出先视为`[B,F,T,H,D]`，再沿token维一次`cat`产生
   sequence-major contiguous tensor；避免旧路径先head-major `cat`，再通过
   `transpose(...).reshape(...)`物化第二个完整输出。
4. 新增`attention_glue_prepare`和`attention_glue_assembly`事件。96帧分别仅
   40.98/14.15 ms；它们使原本隐含在backend/other里的数据移动可审计。
5. `optimize_attention_glue=False`仍走原实现；稳定frame-major和实验性
   temporal-ragged valid-mask生命周期均保留。

尚未完成：native kernel register/occupancy优化、output/LSE workspace复用、
CUDA Graph以及performance-counter分析。Q128-K64-D64 specialization仍为
254–255 registers/thread；服务器上的Nsight Compute曾返回
`ERR_NVGPUCTRPERM`，不能把尚未取得的occupancy证据写成结论。

### 7.4 P3：跨attention边界获得剩余收益

1. Camera-only时按任务跳过depth/point heads；full-output仍保留三head计时；
2. 优化depth/point convolution和copy，或采用有精度验证的token compaction；
3. 对patch/frame blocks尝试低精度、frame/token reduction或跨层自动
   precision/sparsity allocation，并建立camera/depth/point Pareto schedule。

## 8. P0/P1/P2分项结果

本机原EVG Python代码已经是P1，但CUDA extension曾是旧P0 ABI，缺少
`mixed_attention.preprocess_v_fp8_out`。本轮在隔离worktree
`/home/pzz/evg-d64-worktree`内重新编译SM89 extension，并在新进程确认operator
注册成功；没有修改SparseVGGT默认backend。

### 8.1 P0：same precision、same mask

| 帧数 | 原始mask | P0 mask | mask变化 | 原始E2E | P0 E2E | E2E变化 |
|---|---:|---:|---:|---:|---:|---:|
| 32 | 47.75 | 37.58 | -21.3% | 2275.54 | 2256.92 | -0.82% |
| 64 | 275.63 | 148.47 | -46.1% | 5391.29 | 5252.55 | -2.57% |
| 96 | 725.14 | 393.98 | **-45.7%** | 9498.35 | 9244.46 | **-2.67%** |

单位为ms。P0没有改变backend native，因而E2E收益小于mask局部收益。96帧P0
节省约254 ms，已实现原计划525 ms mask预算中的331 ms，但离mask ≤200 ms
仍差194 ms。

### 8.2 P1同精度Sparge buffer A/B

| 帧数 | P0 Sparge E2E | + reusable buffers | E2E变化 | peak变化 |
|---|---:|---:|---:|---:|
| 32 | 2256.92 | 2259.98 | +0.14% | 10.304→10.570 GiB |
| 64 | 5252.55 | 5257.53 | +0.09% | 13.769→14.335 GiB |
| 96 | 9244.46 | 9245.59 | +0.01% | 17.557→18.439 GiB |

该结果否定了“PyTorch allocator是当前backend主瓶颈”的假设。workspace只是把
瞬时分配变成常驻分配，native kernel时间没有下降，反而抬高峰值。因此开关
保留作实验和后续fused quant准备，默认仍为`False`，当前最优配置不启用它。

### 8.3 P1 EVG FP8 data path

| 帧数 | P0 Sparge backend | EVG P1 backend | backend变化 | P0 E2E | P0+EVG E2E | 组合对原始E2E |
|---|---:|---:|---:|---:|---:|---:|
| 32 | 347.20 | 275.12 | -20.8% | 2256.92 | 2183.72 | -4.03% |
| 64 | 1336.86 | 1036.56 | -22.5% | 5252.55 | 4935.03 | -8.46% |
| 96 | 3048.73 | 2320.97 | **-23.9%** | 9244.46 | 8497.07 | **-10.54%** |

EVG route本身在96帧仅2.47 ms，Sparge LUT route为40.79 ms；native则由
2924.99降至2224.67 ms。收益随帧数增大，但FP8-PV量化耗时由41.91增至
52.70 ms，且峰值仍比P0 Sparge高0.63 GiB。

所以这组结果只能支持：“P0 mask + bounded EVG adapter + EVG FP8 operator能把
96帧E2E降低10.54%”。它不能支持“仅adapter加速10.54%”或“无损加速”。

### 8.4 P2 attention-glue A/B

P1与P2使用同一输入、同一selector、同一逐层schedule、同一50% block mask、
同一EVG INT8-QK/FP8-PV backend；唯一变化是backend输入dtype/lifetime和输出
assembly。clean E2E结果为：

| 帧数 | P1 E2E | P2 E2E | P2变化 | P1 peak | P2 peak |
|---|---:|---:|---:|---:|---:|
| 32 | 2183.72 | 2152.14 | -1.45% | 10.515 | 10.509 GiB |
| 64 | 4935.03 | 4867.48 | -1.37% | 14.191 | 13.443 GiB |
| 96 | 8497.07 | 8362.45 | **-1.58%** | 18.188 | **17.364 GiB** |
| 128 | OOM | **12396.16** | 首次跑通 | OOM | **21.237 GiB** |

CUDA-event分项进一步说明收益不是native kernel变快：

| 96帧分项 | P1 | P2 | 变化 |
|---|---:|---:|---:|
| Native EVG kernel | 2224.67 | 2219.56 ms | -0.23% |
| Backend total | 2320.97 | 2275.04 ms | -1.98% |
| Global-attention other | 692.02 | 669.70 ms | -3.23% |
| Global attention | 3923.30 | 3833.54 ms | -2.29% |
| Clean E2E | 8497.07 | 8362.45 ms | -1.58% |

P2把原来包含在backend total里的FP32 output restore移除，并把FP16输入转换
显式计入`attention_glue_prepare`。所以不能简单把backend total下降45.93 ms与
prepare的40.98 ms同时记作独立收益。可互斥解释的是：native kernel基本不变，
global attention净省89.77 ms；剩余约44.85 ms来自全模型范围内更低的峰值与
更少的数据物化/allocator压力。

#### 数值等价门禁

同一已加载模型先后运行P1/P2、输入同一10帧tensor：

- 24/24层block mask完全一致，总XOR=0；
- `pose_enc`、depth、point map及confidence等全部tensor输出逐元素相等；
- max absolute error=0，max relative L2=0。

这里只把单次forward用于数值门禁；P1/P2前后次序存在cold/warm状态，因此该
artifact里的单次latency和peak不用于性能表。正式性能只取独立fresh-process、
2次warm-up + 5次clean measurement的sweep。

同精度`P2 glue + Sparge INT8-QK/FP16-PV` runner和CLI已实现，但本轮补跑时
本机GPU device node暂时不可见，尚无正式数字；因此报告不声称P2在Sparge
同精度路径上的收益。该消融仍是下一次GPU恢复后的首个补跑项。

#### P2之后的真实瓶颈

128帧最新profile显示，glue优化之后计算重心更明确地回到native operator：

| 128帧分项 | latency | Clean E2E占比 |
|---|---:|---:|
| Global attention | 6293.33 ms | **50.77%** |
| └ EVG native kernel | 3970.25 ms | **32.03%** |
| └ Mask construction | 651.15 ms | 5.25% |
| Prediction heads | 2079.88 ms | 16.78% |
| Frame blocks | 2022.48 ms | 16.32% |
| Patch embedding | 1206.89 ms | 9.74% |

因此下一轮优先级应是：先取得Q128-K64-D64 native kernel的occupancy/register/
Tensor Core证据并降kernel latency；随后让selector直接产生compact route，减少
boolean mask和route重复遍历；最后在保持full-output协议的前提下优化frame
blocks与depth/point heads。继续微调当前glue最多只能得到小幅收益，无法单独
填平128帧仍缺少的2212 ms。

## 9. 历史243结果与本轮差异

此前报告位于
[baseline_method_comparison_boundary/REPORT.md](../baseline_method_comparison_boundary/REPORT.md)，
并曾在243的shared GPU5完成32/64帧开发profiling。历史96帧数据显示当前方法
11541 ms、Sparse-VGGT 9398 ms、FastVGGT 9945 ms；本机补跑则为9498、9096、
8387 ms。

差异来源包括GPU共享负载、运行时间窗口、动态频率/温度，以及此前243上约
8 GiB外部显存占用。本轮同机连续执行且标准差很低，因此**当前结论以本机
32/64/96数据为准**，历史结果只保留作显存边界和环境漂移证据。

## 10. 产物与复现

### 10.1 结果文件

- 原始方法32/64：[ours_int8_fp16_local4090_32_64.json](ours_int8_fp16_local4090_32_64.json)
- 原始方法96/128边界：[ours_int8_fp16_local4090_96_128.json](ours_int8_fp16_local4090_96_128.json)
- **P0最终32/64/96：**[ours_p0_final_local4090_32_96.json](ours_p0_final_local4090_32_96.json)
- **P0真实24层mask等价性：**[p0_mask_equivalence_32f.json](p0_mask_equivalence_32f.json)
- P0 128帧边界：[p0_128_boundary_failure.json](p0_128_boundary_failure.json)
- **P1同精度Sparge buffer A/B：**[ours_p1_sparge_final_local4090_32_96.json](ours_p1_sparge_final_local4090_32_96.json)
- **P0+EVG P1最终32/64/96：**[ours_evg_p1_final_local4090_32_96.json](ours_evg_p1_final_local4090_32_96.json)
- **P2最终32/64/96/128：**[ours_p2_final_local4090_32_128.json](ours_p2_final_local4090_32_128.json)
- **P2 10帧mask/output bit-exact门禁：**[p2_numerical_equivalence_10f.json](p2_numerical_equivalence_10f.json)
- P2 128帧早期smoke：[ours_p2_128_smoke_local4090.json](ours_p2_128_smoke_local4090.json)
- EVG FP16 32帧smoke：[ours_evg_fp16_p1_smoke_local4090.json](ours_evg_fp16_p1_smoke_local4090.json)
- Sparse-VGGT 32/64：[sparse_vggt_local4090_32_64.json](sparse_vggt_local4090_32_64.json)
- Sparse-VGGT 96/128：[sparse_vggt_local4090_96_128.json](sparse_vggt_local4090_96_128.json)
- FastVGGT 32/64：[fast_vggt_local4090_32_64.json](fast_vggt_local4090_32_64.json)
- FastVGGT 96/128：[fast_vggt_local4090_96_128.json](fast_vggt_local4090_96_128.json)
- Profiling runner：[profile_method_e2e.py](../../benchmarks/profile_method_e2e.py)
- Plot generator：[plot_e2e_1p2x_profile.py](../../benchmarks/plot_e2e_1p2x_profile.py)
- P0/P1/P2趋势图：[p0_p2_e2e_local4090.png](p0_p2_e2e_local4090.png)
- P2分项消融图：[p2_component_ablation_local4090.png](p2_component_ablation_local4090.png)

### 10.2 当前方法复现命令

```bash
cd /home/pzz/sparsevggt
export CUDA_HOME=/usr/local/cuda-12.8
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/extras/CUPTI/lib64:/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}

CUDA_VISIBLE_DEVICES=0 /home/pzz/miniforge3/envs/sparsevggt/bin/python \
  benchmarks/profile_method_e2e.py \
  --method ours_p0 \
  --images-dir /home/pzz/data/CO3Dv2_sample/wineglass/589_88409_176220/images \
  --frames 32,64,96,128 \
  --clean-warmup 2 \
  --clean-runs 5 \
  --profile-runs 2 \
  --output results/e2e_1p2x_profiling/ours_p0_local4090.json
```

方法名含义：

- `ours`：修改前的legacy mask + Sparge INT8-QK/FP16-PV；
- `ours_p0`：bounded exact mask + Sparge INT8-QK/FP16-PV；
- `ours_p1`：P0 + Sparge reusable buffers（负结果，仅供A/B）；
- `ours_evg_fp16_p1`：P0 + EVG FP16；
- `ours_evg_p1`：P0 + bounded EVG route + INT8-QK/FP8-PV。
- `ours_p2_sparge`：P0 + Sparge INT8-QK/FP16-PV + P2 glue；
- `ours_p2`：P0 + bounded EVG INT8-QK/FP8-PV + P2 glue。

运行EVG方法还需设置：

```bash
export SPARSEVGGT_EVG_ROOT=/home/pzz/evg-d64-worktree

CUDA_VISIBLE_DEVICES=0 /home/pzz/miniforge3/envs/sparsevggt/bin/python \
  benchmarks/profile_method_e2e.py \
  --method ours_p2 \
  --images-dir /home/pzz/data/CO3Dv2_sample/wineglass/589_88409_176220/images \
  --frames 32,64,96,128 \
  --clean-warmup 2 \
  --clean-runs 5 \
  --profile-runs 2 \
  --output results/e2e_1p2x_profiling/ours_p2_local4090.json
```

将`--method`改为`sparse_vggt`、`fast_vggt`可运行两个外部方法。三个
方法必须使用独立Python进程，避免vendored `vggt`模块相互污染。当前runner
会在每个成功点后立即落盘，因此后续帧数OOM时，前面的成功结果仍可复现和
审计。

### 10.3 回归验证

```bash
export SPARSEVGGT_EVG_ROOT=/home/pzz/evg-d64-worktree
CUDA_VISIBLE_DEVICES=0 /home/pzz/miniforge3/envs/sparsevggt/bin/python \
  -m unittest discover -s tests -q
```

最新CPU/无GPU回归：`Ran 133 tests, OK (skipped=14)`；新增3项output assembly
layout/dtype测试，并覆盖mask/config、P0 exact budget、row-safe tie、Sparge
workspace和EVG route cache生命周期。当前`/dev/nvidia*`不可见，因此14项CUDA
测试被明确skip，不能写成这一次重新通过了CUDA suite。GPU消失前已完成真实
10帧VGGT的P1/P2 bit-exact门禁，以及32–128帧正式P2 sweep；GPU恢复后应首先
补跑完整CUDA unittest和`ours_p2_sparge`同精度消融。
