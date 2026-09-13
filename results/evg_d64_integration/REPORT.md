# EVG SM89 D64 接入 SparseVGGT：实施与评测报告

更新时间：2026-08-28（Asia/Shanghai）

## 1. 结论先行

本阶段已经完成 EVG `Q128×K64×D64` kernel 的实现、SparseVGGT 可选后端接入、数值验证、完整 CO3Dv2 精度评测，以及 EVG/Sparge 的分层性能对比。

核心结论如下：

1. **功能和精度已闭环。** EVG FP16 后端在 CO3Dv2 完整 41 类、2080 序列上得到 AUC@30 **88.2544%**，原最优 Sparge INT8-QK/FP16-PV 为 **88.2611%**，差值仅 **-0.0067 个百分点**。
2. **当前 EVG D64 没有比 Sparge 更快。** 在相同 mask、相同 INT8-QK/FP8-PV 精度、16K tokens、50% sparsity 下，EVG native 为 **1.4532 ms**，Sparge native 为 **1.4090 ms**；包含适配层后分别为 **1.8832 ms** 和 **1.7138 ms**。
3. **慢不只来自 SparseVGGT adapter。** EVG native 本身约慢 3.1%，EVG adapter 又额外增加约 0.125 ms 的相对开销。MiniMax-H3 风格的完整 wrapper 中，native kernel 也只占约 46.5%，其余 53.5% 来自 prefix attention、QKV packing、DraftMap/routing、量化和输出组装。
4. **P1 的 FP8 数据路径优化已完成。** 新路径直接把 ragged FP16 Q/K 写入带尾部 padding 的 INT8 workspace，并让 V preprocess 写入复用的 FP16/FP8/scale buffer；纯 `evg_d64_int8_fp8_sparse` 不再构造 padded FP16 Q/K/V，也不再逐层分配量化输出。
5. **P1 明确降低了 adapter 成本，但没有优化 native kernel。** 真实 24-layer mask 的三轮 ABBA replay 中，P1 backend median 比 P0 低 **11.1%–13.9%**；单 shape 量化阶段低 **11.4%**。EVG native 仍比 Sparge native 慢约 **3%–4%**，所以 P2 仍需优化 D64 kernel 本体。
6. **功能输出保持不变。** 41 类、每类 1 序列的配对 CO3Dv2 smoke 中，P0/P1 的序列、帧、AUC@3/@5/@15/@30 和 invalid 数量完全一致。
7. **Q64 split 没有带来 native 收益。** 在 `8192 tokens, H=16, sparsity=0.5` 的三轮 matched ABBA 中，Q64 相对 Q128 分别慢 2.18%、1.36%、3.32%；当前继续保持 VGGT 原生的 Q128×K64 mask contract 更合理。

> 性能实验来自 `10.71.106.243` 的 shared server。P1 使用同卡、同输入、交替次序的 ABBA 来抑制时钟漂移，但仍不替代最终独占卡 benchmark。

## 2. 实验对象与边界

### 2.1 隔离开发目录

| 对象 | 路径 | 是否改动 |
|---|---|---:|
| 历史 EVG checkout | `/home/pzz/evg` | 否 |
| 干净 upstream 快照 | `/home/pzz/evg-upstream-20260825`，commit `d77d8f5` | 否 |
| EVG D64 开发分支 | `/home/pzz/evg-d64-worktree`，`feature/sm89-q128-k64-d64` | 是 |
| SparseVGGT 实验仓库 | `/home/pzz/sparsevggt` | 只做加法式接入 |
| 243 机器隔离副本 | `/home/pzz/evg-d64-stage4`、`/home/pzz/sparsevggt-evg-d64-stage4` | 用于远端验证 |

原有 `SPARSE_BACKENDS` 仍只有：

```text
fp16_sparse
int8_fp16_sparse
int8_fp8_sparse
```

EVG 被放在可选实验后端中：

```text
evg_d64_fp16_sparse
evg_d64_int8_fp8_sparse
evg_d64_mixed_sparse
```

不显式选择 `evg_d64_*` 时，不加载 EVG，也不改变原 SparseVGGT 的运行结果。

### 2.2 公平比较原则

- EVG 与 Sparge 使用同一个 `[B,H,Q_blocks,K_blocks]` binary block mask。
- kernel 公平实验固定为相同 Q/K/V、相同 Q128×K64 block、相同 sparsity 和相同精度。
- CO3Dv2 配对实验使用相同 41 类、2080 序列、每序列相同 10 帧、无 BA。
- `evg_d64_mixed_sparse` 目前只是 debug 路径，不用于论文精度结论：它尚未获得 selector 的 calibrated score，FP16 rescue block 只是按 block ID 确定性划分。

## 3. 分阶段实施记录

下面每个 Stage 均明确给出目标、修改、验证和阶段结论。

### Stage 0：建立可回退的实验边界

| 项目 | 内容 |
|---|---|
| 目标 | 避免 D64 开发破坏原 EVG 和 SparseVGGT 默认功能 |
| 修改 | 新建独立 EVG worktree/branch；EVG backend 采用 opt-in 注册 |
| 验证 | 检查原 `SPARSE_BACKENDS` tuple 未变化；未选 EVG 时不 import `anemoi` |
| 结论 | 可以按 backend 开关无损退回原三条 SparseVGGT 路径 |

### Stage 1：补齐 EVG SM89 D64 kernel

| 项目 | 内容 |
|---|---|
| 目标 | 让原本面向 D128 的 EVG SM89 attention 支持 VGGT 的 `head_dim=64` |
| 修改 | 增加 Q64/Q128、K64、D64 的 FP16、INT8-QK/FP8-V 和 mixed 显式实例；补齐 host dispatch、C++ binding 和 Python API |
| 验证 | `.so` 成功编译和加载；三个 native CUDA test 全部通过 |
| 结论 | EVG 已具备 SparseVGGT 所需的 Q128×K64×D64 operator contract |

关键实现：

- [Q128-D64 instances](/home/pzz/evg-d64-worktree/csrc/attention/cuda/sm89/instantiations/inst_q128_k64_d64.cu)
- [Q64-D64 instances](/home/pzz/evg-d64-worktree/csrc/attention/cuda/sm89/instantiations/inst_k64_d64.cu)
- [host dispatch](/home/pzz/evg-d64-worktree/csrc/attention/cuda/sm89/k64_attention_host.cu)
- [PyTorch bindings](/home/pzz/evg-d64-worktree/csrc/attention/cuda/sm89/bindings.cpp)
- [Python backend](/home/pzz/evg-d64-worktree/anemoi/layers/attention/mpa/backends/sm89_k64.py)

三种 phase 的实际数值语义：

| EVG phase | QK | PV |
|---|---|---|
| FP16 | FP16 | FP16 |
| low precision | INT8 | FP8 E4M3 |
| mixed | retained blocks 分为低精度与 FP16 rescue | FP8 或 FP16 |

### Stage 2：接入 SparseVGGT adapter

| 项目 | 内容 |
|---|---|
| 目标 | 不改变现有 selector 和 binary mask 格式，将其送入 EVG |
| 修改 | 新增 [evg_d64.py](/home/pzz/sparsevggt/sparse_vggt/backends/evg_d64.py)；实现 tail padding、valid-K 计数、mask-to-route、operator dispatch 和输出裁剪 |
| 验证 | `Q=256, K=261, D=64` 的 full-mask CUDA test 通过，覆盖 K 尾部仅 5 个有效 token 的情况 |
| 结论 | EVG 可以消费现有 SparseVGGT mask；padding key 不会进入 softmax |

完整数据流：

```text
VGGT Q/K/V [B,H,N,64]
  → 原 selector + exact sparsity budget
  → binary mask [B,H,ceil(Q/128),ceil(K/64)]
  → Q/K/V 尾部 padding
  → binary mask 转 absolute K64 block IDs + retained counts
  → EVG Q128×K64×D64 attention
  → 裁掉 padded Q rows
  → attention output projection
```

当前限制：

- 只支持 sequence tail padding，不支持每帧内部 padding；发现 internal valid mask 会明确报错。
- VGGT special tokens 位于序列尾部，因此没有复用 H3 的 FP16 prefix 语义。
- EVG low precision 是 INT8-QK/FP8-PV，不是论文当前主路径的 INT8-QK/FP16-PV。
- 现有 Sparge 在 K 量化前使用 `key_mean`；EVG 使用自己的量化流程，所以两者不是逐位等价实现。

### Stage 3：建立数值正确性门

| 项目 | 内容 |
|---|---|
| 目标 | 分开验证 native operator、adapter 和任务精度，避免把 full-mask 通过误认为 selector 无损 |
| 修改 | 增加 EVG native D64 测试、SparseVGGT adapter CUDA 测试和同 mask 数值 benchmark |
| 验证 | native 3/3；adapter 1/1；CPU 回归 EVG 57 项、SparseVGGT 114 项通过 |
| 结论 | kernel contract 和 adapter 数值正确；selector 质量另由 CO3Dv2 正式评测验证 |

同一 50% mask、`B=1,H=2,Q=K=512,D=64`：

| Backend | Relative L2 ↓ | Cosine ↑ |
|---|---:|---:|
| SparseVGGT FP16 | 0.000006 | 1.000000 |
| Sparge INT8-QK/FP16-PV | 0.001014 | 1.000000 |
| Sparge INT8-QK/FP8-PV | 0.038807 | 0.999249 |
| EVG D64 FP16 | 0.000571 | 1.000000 |
| EVG D64 INT8-QK/FP8-PV | 0.038912 | 0.999245 |
| EVG D64 mixed debug | 0.034436 | 0.999409 |

原始结果：[smoke_contended_v2_no_sync.json](/home/pzz/sparsevggt/results/evg_d64_integration/smoke_contended_v2_no_sync.json)

### Stage 4：完整 CO3Dv2 精度闭环

| 项目 | 内容 |
|---|---|
| 目标 | 检查 EVG kernel 替换是否保持当前最优 mask selection 的任务精度 |
| 配置 | sensitivity-driven 24-layer ratio + dual pooling + all-head global safe budget；全网实际 sparsity=0.5 |
| 数据 | CO3Dv2 seen，41 类、2080 序列、每序列 10 帧、seed 0、无 BA |
| 验证 | 预测 2080/2080，0 invalid；逐序列 key 和 frame indices 与基线一致 |
| 结论 | EVG FP16 与原最优基线任务精度等价，但这不代表 EVG FP8/mixed 已完成精度闭环 |

| Backend | AUC@3 ↑ | AUC@5 ↑ | AUC@15 ↑ | AUC@30 ↑ |
|---|---:|---:|---:|---:|
| Sparge INT8-QK/FP16-PV | 44.2606 | 59.2363 | **80.7172** | **88.2611** |
| EVG D64 FP16 | **44.3107** | **59.2555** | 80.7160 | 88.2544 |
| EVG − Sparge（百分点） | +0.0501 | +0.0192 | -0.0012 | -0.0067 |

结果文件：

- [EVG 完整评测 JSON](/home/pzz/sparsevggt/results/evg_d64_integration/co3d_seen_evg_fp16_bestmask_full.json)
- [EVG 完整评测日志](/home/pzz/sparsevggt/results/evg_d64_integration/co3d_seen_evg_fp16_bestmask_full.log)
- [Sparge 配对基线](/home/pzz/sparsevggt/results/head_budget_ablation/full_safe/dual_budget_all_heads_global_safe.json)

### Stage 5：分离 native kernel 与 adapter 开销

| 项目 | 内容 |
|---|---|
| 目标 | 判断“EVG 慢”来自 native kernel，还是只来自 SparseVGGT adapter |
| 配置 | 相同 Q/K/V、相同 binary mask、相同 INT8-QK/FP8-PV；warm-up 20、repeat 100，运行 3 次取各次 median 后再取 median |
| 指标 | native operator latency 与 adapter-total latency 分别计时 |
| 结论 | 两部分都有责任：EVG native 未领先，adapter 还增加了额外差距 |

代表结果：

| Tokens | Sparsity | Sparge native | EVG native | Sparge adapter | EVG adapter |
|---:|---:|---:|---:|---:|---:|
| 4K | 50% | 0.0993 ms | 0.1106 ms | 0.5436 ms | 0.5796 ms |
| 8K | 50% | 0.3625 ms | 0.3809 ms | 0.8290 ms | 0.8653 ms |
| 16K | 50% | 1.4090 ms | 1.4532 ms | 1.7138 ms | 1.8832 ms |
| 16K | 75% | 0.7209 ms | 0.7434 ms | 1.0240 ms | 1.1725 ms |
| 16K | 90% | 0.3154 ms | 0.3246 ms | 0.7547 ms | 0.8858 ms |

16K、50% sparsity 下：

- EVG native 比 Sparge native 慢约 **3.1%**。
- EVG adapter 比 Sparge adapter 慢约 **9.9%**。
- EVG adapter − native 为 **0.4300 ms**；Sparge 为 **0.3048 ms**。
- 因而 EVG 多出的 adapter setup 约 **0.1252 ms**，但 native 也多出约 **0.0442 ms**。

原始三次结果：[run1](/home/pzz/sparsevggt/results/evg_d64_integration/native_fair_sm89_gpu0_shared_run1.json)、[run2](/home/pzz/sparsevggt/results/evg_d64_integration/native_fair_sm89_gpu0_shared_run2.json)、[run3](/home/pzz/sparsevggt/results/evg_d64_integration/native_fair_sm89_gpu0_shared_run3.json)。

### Stage 6：真实 VGGT shape 与 MiniMax-H3 路径分析

#### 6.1 真实 VGGT global-attention shape

设置：`Q=13690, K/V=13740, H=16, D=64, sparsity=0.5`。EVG 物理 padding 后为 `Q=13696, K/V=13760`。

| 分项 | 三次结果 median 的 median |
|---|---:|
| EVG Q/K/V tail padding | 0.1946 ms |
| EVG mask → route | 0.0410 ms |
| EVG quantization | 0.3226 ms |
| EVG native | 1.0516 ms |
| Sparge mask → LUT | 0.1126 ms |
| Sparge QK quantization | 0.3087 ms |
| Sparge V quantization | 0.0819 ms |
| Sparge native | 1.0158 ms |

这里最明确的 SparseVGGT 特有问题是：虽然只补 6 个 Q token 和 20 个 K/V token，`F.pad` 仍复制整张 Q/K/V，单层约 **0.195 ms**。此外，EVG native 在真实 shape 下仍约慢 **3.5%**。

原始三次结果：[run1](/home/pzz/sparsevggt/results/evg_d64_integration/vggt_realshape_adapter_breakdown_gpu0_shared_run1.json)、[run2](/home/pzz/sparsevggt/results/evg_d64_integration/vggt_realshape_adapter_breakdown_gpu0_shared_run2.json)、[run3](/home/pzz/sparsevggt/results/evg_d64_integration/vggt_realshape_adapter_breakdown_gpu0_shared_run3.json)。

#### 6.2 EVG MiniMax-H3 风格 wrapper

设置：每 rank `37×24×42=37296` 个 video tokens，加 951 prefix tokens，共 38247 tokens；`H=14,D=128,sparsity=0.88`，retained blocks 中 80% FP8、20% FP16。

| 分项 | Median ms | 占 full wrapper |
|---|---:|---:|
| Dense prefix attention | 2.0532 | 17.2% |
| QKV pack | 0.8909 | 7.5% |
| Draft pooling/probability | 0.4788 | 4.0% |
| Route sort + IDs | 1.1007 | 9.2% |
| Quantization | 1.1150 | 9.4% |
| Native mixed kernel | 5.5455 | **46.5%** |
| Output assembly | 0.3005 | 2.5% |
| Full wrapper | **11.9235** | 100% |

同一 synthetic geometry 下，dense full SDPA 为 77.5004 ms：

- dense / native kernel = **13.98×**；
- dense / full wrapper = **6.50×**。

这说明 H3 路径同样存在显著外围成本，但因为序列更长、稀疏率更高，仍能获得净收益。EVG README 的完整模型结果是 425.52 s → 328.26 s（约 1.30×），进一步说明 kernel 加速最终会受非 attention 模块和外围步骤的 Amdahl 上限制约。

原始结果：[run1](/home/pzz/sparsevggt/results/evg_d64_integration/h3_native_wrapper_overhead_with_dense_gpu0_shared.json)、[run2](/home/pzz/sparsevggt/results/evg_d64_integration/h3_native_wrapper_overhead_with_dense_gpu0_shared_run2.json)、[run3](/home/pzz/sparsevggt/results/evg_d64_integration/h3_native_wrapper_overhead_with_dense_gpu0_shared_run3.json)。

### Stage 7：P0 数据路径优化

| P0 项目 | 实际修改 | 验证结果 |
|---|---|---|
| 统一 profiling | EVG/Sparge 统一输出 `backend_route`、`backend_pad`、`backend_quant`、`backend_native`、`backend_total`；`attention_kernel` 保留为 native alias，兼容旧报告 | EVG 和 Sparge CUDA profiling tests 均通过 |
| 消除 route `argsort` | 新增 Triton row-wise prefix-sum compactor；输出仍是 EVG ABI 要求的 full-capacity route + counts；相同 replay mask 直接复用 runtime cache | route ID、顺序、count 与 binary mask 完全一致；空行保护不变 |
| 优化 tail padding | 三个独立 `F.pad` 改成一个 per-head fused copy/pad kernel；Q/K/V workspace 和 valid-K counts 跨 24 层复用；cache 只保留当前 shape | full-mask、K-tail 和跨 shape bounded-cache tests 通过 |

这里没有侵入性地修改 all-head-safe selector 的返回类型。原因是最终预算可能跨 head 且每行 retained count 不同，现有 selector 的稳定公共产物仍应是 binary mask。P0 在其后使用一次线性 compaction 生成 route，避免了原来的 `O(K log K)` 二次排序；replay 时不再重复生成。

真实 VGGT shape、三次 shared-run 取各次 median 后再取 median：

| 分项 | P0 前 | P0 后 | 变化 |
|---|---:|---:|---:|
| Q/K/V tail preparation | 0.1905 ms | 0.1731 ms | **-9.1%** |
| 新 mask → route | 0.1403 ms | 0.1239 ms | **-11.7%** |
| replay cached route | 0.1403 ms | 0.0020 ms | **-98.5%** |
| EVG native | — | 1.0537 ms | — |
| EVG adapter-total | — | 1.3701 ms | — |
| Sparge native | — | 1.0281 ms | — |
| Sparge adapter-total | — | 1.2692 ms | — |

P0 后 EVG/Sparge adapter-total 比值为 **1.079×**，native 比值为 **1.025×**。这说明 route/padding 已改善，但剩余差距主要转向 native kernel、量化和 residual setup。

41 类×每类 1 序列的 full-model smoke 使用相同序列和帧，结果与 P0 前逐项完全一致：0 invalid、全局 sparsity=0.5、AUC@15=78.3812%、AUC@30=86.5059%。bounded workspace 的 peak-memory 中位数为 7.1498 GiB，比旧 adapter 增加约 0.126 GiB；这是持久 Q/K/V workspace 和 24 层 EVG route cache 的明确空间换时间成本。Stage 8 的 P1 已针对纯 FP8 路径移除这组 padded FP16 Q/K/V workspace。

原始结果：[P0 run1](/home/pzz/sparsevggt/results/evg_d64_integration/vggt_realshape_p0_gpu0_shared_run1.json)、[run2](/home/pzz/sparsevggt/results/evg_d64_integration/vggt_realshape_p0_gpu0_shared_run2.json)、[run3](/home/pzz/sparsevggt/results/evg_d64_integration/vggt_realshape_p0_gpu0_shared_run3.json)、[full-model smoke](/home/pzz/sparsevggt/results/evg_d64_integration/co3d_seen_1seq_evg_fp16_p0_bounded_gpu0_shared.json)。

### Stage 8：P1 融合 ragged padding、量化与 buffer reuse

#### 8.1 修改内容

P0 的低精度路径为：

```text
ragged FP16 Q/K/V
  → 复制为 padded FP16 Q/K/V
  → 分配 INT8 Q/K、permuted FP16 V、FP8 V 和三组 scale
  → 量化/preprocess
  → EVG native attention
```

P1 的纯 FP8 路径为：

```text
ragged FP16 Q/K/V
  → Q/K out-quantizer 直接写入 padded INT8 workspace，尾部显式清零
  → V transpose/pad/preprocess 直接覆盖复用的 FP16/FP8/scale workspace
  → EVG native attention
```

实现边界：

- EVG 新增 caller-owned out API：`quantize_qk_k64_out`、`preprocess_v_fp8_out`、`prepare_k64_fp8_operands_out`。
- `K64FP8Workspace` 保存物理 buffer；每层仍重新计算全部 Q/K/V 和 scale，**复用的是内存，不是上一层数值**。
- SparseVGGT runtime 只保留当前 shape 的一个量化 workspace；shape 改变会清空旧 cache，避免按分辨率无限增长。
- 纯 `int8_fp8` 跳过 P0 padded-FP16 workspace；FP16 和 mixed debug 路径仍保留 P0 padding，因为 native mixed kernel 仍需要原始 FP16 operand。
- 原 allocating API 与三个稳定 SparseVGGT backend 均保留，因而可通过 backend 开关无差距退回。

关键实现：

- [EVG ragged Q/K out quantizer](/home/pzz/evg-d64-worktree/anemoi/layers/attention/mpa/backends/_sm89_qk_quant.py)
- [EVG FP8 workspace API](/home/pzz/evg-d64-worktree/anemoi/layers/attention/mpa/backends/sm89_k64.py)
- [V preprocess out operator](/home/pzz/evg-d64-worktree/csrc/attention/cuda/sm89/value_preprocess.cu)
- [SparseVGGT P1 adapter](/home/pzz/sparsevggt/sparse_vggt/backends/evg_d64.py)
- [bounded runtime cache](/home/pzz/sparsevggt/sparse_vggt/runtime.py)

#### 8.2 正确性与回归门

| 验证 | 结果 |
|---|---:|
| EVG SM89 D64 GPU tests | 11/11 通过，包含 Q64/Q128 的 FP16、FP8、mixed |
| SparseVGGT EVG adapter GPU tests | 14/14 通过 |
| SparseVGGT 本地全量 tests | 123 项通过，13 项因本机无 GPU 跳过 |
| ragged allocating API vs out API | 六个输出逐元素一致 |
| 同 shape 连续调用 | buffer `data_ptr` 不变、数值按新输入重算 |
| shape 改变 | cache 仍只保留一个 workspace |
| FP16/FP8/mixed full-mask gate | 全部通过 |

任务级 gate 使用 CO3Dv2 seen 的 41 类、每类 1 序列、每序列 10 帧、相同 sensitivity schedule + dual pooling + all-head safe budget。P0 与 P1 的 41 个序列和 `frame_indices` 完全一致，结果也完全一致：

| 指标 | P0 | P1 |
|---|---:|---:|
| AUC@3 | 40.0542 | 40.0542 |
| AUC@5 | 55.2304 | 55.2304 |
| AUC@15 | 78.2005 | 78.2005 |
| AUC@30 | 86.4101 | 86.4101 |
| invalid | 0 | 0 |

P1 结果：[co3d_seen_1seq_evg_d64_int8_fp8_sparse_p1_gpu6.json](/home/pzz/sparsevggt/results/evg_d64_integration/p1/co3d_seen_1seq_evg_d64_int8_fp8_sparse_p1_gpu6.json)。该实验用于确认语义，不用于比较 E2E：P0/P1 来自不同 GPU、不同服务器负载，而且 profiler event 边界也发生了扩展。

#### 8.3 单 shape 分项结果

设置：`Q=13690, K=13740, H=16, D=64, sparsity=0.5`，warm-up 30、repeat 200，GPU6 shared-run。

| 分项 | Median | 结论 |
|---|---:|---|
| P0 allocating quant on padded FP16 | 0.3087 ms | 旧量化路径 |
| P1 reused quant from ragged FP16 | 0.2734 ms | **-11.4%，节省 0.0353 ms** |
| P0 reused padded-FP16 copy | 0.2778 ms | P1 pure FP8 完全跳过 |
| EVG native | 1.0905 ms | P1 未改变 |
| Sparge native | 1.0517 ms | EVG 仍慢 3.7% |

这一结果把收益来源限定得很清楚：P1 优化的是数据准备，不是 attention kernel 算法。原始结果：[realshape_p1_gpu6_run1.json](/home/pzz/sparsevggt/results/evg_d64_integration/p1/realshape_p1_gpu6_run1.json)。

#### 8.4 真实 24 层 mask 的 ABBA replay

输入为 CO3Dv2 sample 的 plant 序列 10 帧；预处理分辨率 `294×518`，patch grid `21×37`，因此 `Q=7770`、`K=7820`。从稳定 FP16 selector 捕获全部 24 层真实 mask，单层 shape 为 `[1,16,61,123]`，全局 sparsity 精确为 0.5。

每轮对每层交替执行 P0/P1/Sparge；P0 与 P1 都使用缓存 route，P0 包含 reusable FP16 pad + allocating quant + native，P1 包含 reused ragged quant + native。三次独立运行：

| Run | P0 median | P1 median | Sparge median | P1 vs P0 |
|---|---:|---:|---:|---:|
| 1 | 0.8449 ms | 0.7306 ms | 0.9460 ms | **-13.53%** |
| 2 | 0.9622 ms | 0.8281 ms | 1.0384 ms | **-13.93%** |
| 3 | 0.8599 ms | 0.7640 ms | 0.9587 ms | **-11.15%** |
| median of run medians | 0.8599 ms | **0.7640 ms** | 0.9587 ms | **-11.15%** |

P1 相对 P0 的下降在三轮中方向一致，因此可以确认 buffer reuse + fused ragged preparation 有效。P1 相对当前 Sparge replay 中位数低 20.3%，但不能把它直接写成最终 kernel 加速比：Sparge adapter 每次仍重建 LUT，而 EVG replay 使用缓存 route；native 公平对照中 EVG 仍慢约 3%–4%。

原始结果：[run1](/home/pzz/sparsevggt/results/evg_d64_integration/p1/plant_10f_bestmask_abba_gpu6_corrected_run1.json)、[run2](/home/pzz/sparsevggt/results/evg_d64_integration/p1/plant_10f_bestmask_abba_gpu6_corrected_run2.json)、[run3](/home/pzz/sparsevggt/results/evg_d64_integration/p1/plant_10f_bestmask_abba_gpu6_corrected_run3.json)、[captured masks](/home/pzz/sparsevggt/results/evg_d64_integration/p1/plant_10f_bestmask_bundle.pt)。

#### 8.5 Native profiling 状态

- CUDA 12.8 `ptxas`：Q128-D64 的 mixed/FP8/FP16 specialization 分别使用 255/254/254 registers/thread，均无 spill。高寄存器压力仍是下一阶段重点。
- Nsight Compute 2025 能连接目标进程、目标 kernel 也成功完成，但服务器普通用户无权读取 performance counters，返回 `ERR_NVGPUCTRPERM`；原始日志见 [ncu2025_q128_d64_gpu6.csv](/home/pzz/sparsevggt/results/evg_d64_integration/p1/ncu2025_q128_d64_gpu6.csv)。
- Q64/Q128 matched ABBA 已在 GPU6 shared-run 完成。设置为 `8192 tokens, H=16, D=64, sparsity=0.5`，Q64 的每两个 query rows 复用对应 Q128 row 的同一 retained-K route，因此二者具有相同 token-level sparse pattern；Q/K/V 预量化和 route construction 均在计时区间外。

| Run | Q64 native median | Q128 native median | Q64 / Q128 |
|---|---:|---:|---:|
| 1 | 0.4948 ms | 0.4843 ms | 1.0218× |
| 2 | 0.6340 ms | 0.6255 ms | 1.0136× |
| 3 | 0.6449 ms | 0.6242 ms | 1.0332× |
| median of run medians | 0.6340 ms | **0.6242 ms** | 1.0157× |

三轮都没有观察到 Q64 更快；它把 query-block 数量翻倍，未能通过更小 tile 抵消额外 row/CTA 调度成本。Q64/Q128 输出的三轮 median relative-L2 为 0.00614、cosine 为 0.999981；此外，Q64 的 FP16、FP8、mixed 三条路径均通过 dense reference CUDA test。因此 P2 不应优先修改 SparseVGGT 的 Q128 mask contract，而应直接优化 Q128-D64 的寄存器占用、输出 allocation 和 kernel pipeline。该结果仍是 shared-run 开发证据，最终论文数字需要独占卡复验。

原始结果：[Q64/Q128 run1](/home/pzz/sparsevggt/results/evg_d64_integration/p1/native_q64_q128_abba_t8192_s50_gpu6_shared_run1.json)、[run2](/home/pzz/sparsevggt/results/evg_d64_integration/p1/native_q64_q128_abba_t8192_s50_gpu6_shared_run2.json)、[run3](/home/pzz/sparsevggt/results/evg_d64_integration/p1/native_q64_q128_abba_t8192_s50_gpu6_shared_run3.json)。

GPU1–4 即使显示空闲也会对该 workload 发送外部 `SIGTERM`；用 Q128 单独隔离同样得到 143，因此不是 Q64 kernel crash。Q64/Q128 在 GPU6 的最小功能 launch 均成功。

## 4. 为什么当前 EVG 在 SparseVGGT 中更慢

### 4.1 EVG/H3 共有成本

1. 从 draft probability 或 precision map 生成完整 ID，再做全局/逐行排序。
2. attention 前重新量化 Q/K/V。
3. route、quantized tensor 和输出组装产生额外 allocation、memory traffic 与 kernel launch。
4. H3 还包含 dense prefix attention、QKV pack 和 output assembly。

### 4.2 SparseVGGT 额外成本

1. **路由格式转换仍存在：** P0 已消除 `argsort`，但每个新 mask 仍需一次 binary-mask → route 的线性 compaction；只有 replay 可完全复用。
2. **整张 tensor copy 只在部分模式仍存在：** P1 已让纯 FP8 路径跳过 padded FP16 Q/K/V；FP16 与 mixed debug 仍受 native ABI 约束，需要 P0 的 fused/reused copy。
3. **新 D64 specialization 尚未调优：** Q128-D64 三种 phase 使用 254–255 registers/thread，虽无 spill，但 occupancy 很可能受限。
4. **工作区间不如 H3 有利：** VGGT 实测约 13.7K tokens、50% sparsity；H3 synthetic 为 38.2K tokens、88% sparsity，更容易摊薄固定开销。
5. **模型侧选择开销：** dual selector 和 mask construction 属于 SparseVGGT E2E 成本，但不属于 EVG adapter 本身，分析时必须分开。

P1 后 profiling 边界保持统一。需要注意，细粒度 profiling 会为每层插入多对 CUDA events，因此带 profile 的 E2E latency 会受到测量扰动；论文 E2E 应关闭内部 profiler，分项数字由独立 CUDA-event benchmark 提供。

## 5. 下一步优化顺序

| 优先级 | 修改 | 预期消除的开销 | 验收标准 |
|---|---|---|---|
| 已完成 P1 | ragged pad/quant 融合、route/quant buffer reuse | allocation、padded FP16 copy、memory traffic | 真实 mask ABBA 比 P0 稳定降低 11%–14% |
| 已完成 P1 | 保存真实 24 层 mask 做 ABBA replay | shared-GPU 单向漂移 | 三轮相同输入、相同 mask、交替次序结果方向一致 |
| 已完成 P1 | Q64/Q128 native ABBA | 判断是否值得拆分 Q128 tile | 三轮 Q64 均略慢，保持 Q128 contract |
| P2-a | 获得 performance-counter 权限后跑 Nsight | native 约 3%–4% 劣势 | 明确 occupancy、Tensor Core 和 memory throughput |
| P2-b | output/LSE out-buffer 与 CUDA Graph | 剩余 allocation、host 和 launch overhead | 固定 shape backend-total 进一步下降 |
| P2-c | 为 Sparge 增加同等 LUT replay/fresh-mask 边界 | adapter 对照中的 cache 不对称 | fresh-mask 与 replay 两张公平表 |
| Final | 独占 4090 重跑 latency、E2E 和 peak memory | 竞争态噪声 | 形成论文可引用的均值、标准差和置信区间 |

P1 完成的是 FP8 数据路径工程优化，不代表 `evg_d64_mixed_sparse` 已成为论文最终 mixed-precision 方法。最终版本还必须让 selector 输出经过跨 head 校准的 score/rank，再据此分配 FP16 rescue blocks。

## 6. 复现入口

### 6.1 公平 kernel/adapter sweep

```bash
cd /home/pzz/sparsevggt
export CUDA_HOME=/usr/local/cuda-12.8
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/extras/CUPTI/lib64:/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}

/home/pzz/miniforge3/envs/sparsevggt/bin/python \
  benchmarks/benchmark_evg_d64.py --help
```

脚本：[benchmark_evg_d64.py](/home/pzz/sparsevggt/benchmarks/benchmark_evg_d64.py)

### 6.2 真实 VGGT shape breakdown

脚本：[benchmark_vggt_evg_adapter_breakdown.py](/home/pzz/sparsevggt/benchmarks/benchmark_vggt_evg_adapter_breakdown.py)

### 6.3 MiniMax-H3 wrapper breakdown

脚本：[benchmark_evg_h3_overhead.py](/home/pzz/sparsevggt/benchmarks/benchmark_evg_h3_overhead.py)

### 6.4 P1 真实 mask 与 Q64/Q128 profiling

- 捕获 24 层 mask：[capture_vggt_evg_mask_bundle.py](/home/pzz/sparsevggt/benchmarks/capture_vggt_evg_mask_bundle.py)
- P0/P1/Sparge ABBA：[benchmark_evg_p1_abba.py](/home/pzz/sparsevggt/benchmarks/benchmark_evg_p1_abba.py)
- Q64/Q128 native ABBA：[benchmark_evg_q64_q128_abba.py](/home/pzz/sparsevggt/benchmarks/benchmark_evg_q64_q128_abba.py)
- Nsight 单 launch 入口：[profile_evg_d64_ncu.py](/home/pzz/sparsevggt/benchmarks/profile_evg_d64_ncu.py)

### 6.5 完整 CO3Dv2 配置

正式结果中记录的关键配置为：

```text
attention: sparse
sparse backend: evg_d64_fp16_sparse
sparse ratio: 0.5
pool mode: dual_budget
head budget mode: all_heads_global_safe
layer schedule: sensitivity-driven, 24 layers
dtype: float16
frames per sequence: 10
BA: disabled
```

完整命令和逐类别输出保存在 [评测日志](/home/pzz/sparsevggt/results/evg_d64_integration/co3d_seen_evg_fp16_bestmask_full.log)。

## 7. 注意事项

- P1 CUDA 12.8 编译产物 SHA256：Python 3.10 为 `c8f91cdbe93aa4b0a926cce2e013d09a9cedc30bef77569ec7f3042d7538cc3b`；Python 3.12 为 `92dd18bb4e1e5755e3ac82e94ac947c4c342a2b201d024ac86fcdf322df3b9a1`。
- 243 机器的 CUDA 12.1 构建不能通过 FP8 V preprocessing；CUDA 12.4 构建可通过 preprocessing，但 Q128-D64 FP8 launch 失败；最终远端实验使用已验证的 CUDA 12.8 `.so`。
- Q128-D64 ptxas 显示 mixed 255、INT8/FP8 254、FP16 254 registers/thread，均无 spill；这只是资源报告，不代表性能达标。
- shared-run 完整 CO3D 的绝对 E2E latency 不应与历史不同机器/不同负载结果直接比较。精度可以配对比较，性能必须在独占卡上重测。
- full-mask 数值测试只证明 kernel/adapter contract；完整 CO3Dv2 结果才验证当前 selector 与任务精度的组合表现。
