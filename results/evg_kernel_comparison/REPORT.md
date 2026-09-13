# EVG 与 SparseVGGT/SpargeAttention：kernel 解析、效率实验与接入方案

## 结论先行

EVG 的核心 sparse-attention kernel **不是与 SpargeAttention 无关的另一套算法**，而是从锁定版本的 SpargeAttention SM89 kernel 演化而来。它保留了 INT8 QK、online softmax、E4M3 P/V 和 stage-local FP16 PV accumulator，同时加入了三个对当前 SparseVGGT 很有价值的能力：

1. 一个 kernel 内同时执行低精度块和 FP16 rescue 块；
2. Q64×K64 的绝对 block route，可与 ragged 2D packing 和有效 token 计数配合；
3. FP8 阶段与 FP16 阶段之间在寄存器内完成精度域切换，不需要分别启动两个 attention kernel 再合并 softmax。

但是它目前不能直接替换 VGGT 的 Sparge backend：VGGT 的 head dimension 是 `1024 / 16 = 64`，EVG 发布的 native attention host 入口只实例化并放行 `D=128`。因此推荐顺序是：

> 先补 EVG D64 specialization → 用当前同一 binary mask 做纯 backend A/B → 再引入 block 内 FP8/FP16 precision routing → 最后再评估 EVG 的 ragged 2D layout。

不要一开始同时更换 kernel、Q block size、mask selector 和 token layout，否则精度变化无法归因。

## 1. 两条实现的数据流

### 1.1 当前 SparseVGGT + SpargeAttention

```text
VGGT global-attention input x
  → QKV projection / QK norm / RoPE
  → 分离 special tokens 与 patch tokens
  → pooled-QK draft score
  → binary mask [B,H,ceil(Q/128),ceil(K/64)]
  → bool mask 转 Sparge delta-LUT + valid block count
  → Q/K 按 Q128/K64 做对称 INT8 量化
  → 选择其一：
      INT8-QK + FP16-PV kernel
      INT8-QK + FP8-PV kernel
  → patch output 与 dense special-query output 拼回原 token 顺序
```

当前 integration 在 [`sparse_vggt/integration/attention.py`](../../sparse_vggt/integration/attention.py) 中生成 QKV、selector 与 binary mask，再在 [`sparse_vggt/backends/sparge.py`](../../sparse_vggt/backends/sparge.py) 中完成 LUT、INT8 QK、可选 FP8 V 和 kernel 调用。

几个重要事实：

- 当前 mask 的逻辑 block 是 `Q128×K64`；
- INT8 Q/K scale 分别对应 Q128/K64 block；
- `pv_threshold=1e10`，即当前 SparseVGGT 没有启用 SpargeAttention 的二级 PV block skip；
- `int8_fp16_sparse` 与 `int8_fp8_sparse` 是两个互斥 backend，同一个 attention call 内不能让不同保留块分别走 FP8 和 FP16；
- special query 使用 dense SDPA；special key block 被 mask 逻辑强制保留，但仍采用所选 backend 的统一精度。

### 1.2 EVG native ragged mixed attention

```text
Q/K/V [B,S,H,D]
  → prefix query 用 dense SDPA
  → 每帧 H×W token 建立 stripe-compact ragged 2D layout
  → fused pack：原 token → 连通的物理 K64 blocks
  → slot_valid / counts 标记 block 内真实 token
  → 对 packed Q/K 以真实 counts 做 2D block average pooling
  → pooled QK draft probability（可选 diagonal-Jensen 二阶修正）
  → 每个 batch/head 在全部 block pair 上做 global top-k
  → mandatory spatial anchors 提升为 FP16
  → compact route：每行 [FP8 ids | FP16 ids | unused ids]
  → Q/K: INT8；V: E4M3，同时保留原始 FP16 Q/K/V
  → 单个 Q64×K64 CUDA kernel：
      FP8 blocks → 寄存器内精度域切换 → FP16 prefix/rescue blocks
      全过程共享同一个 online-softmax (m, d, O accumulator)
  → inverse permutation 恢复原 token 顺序
```

对应实现集中在：

- [`native_k64_attention.py`](../../../evg/evg/models/minimax_h3/native_k64_attention.py)：端到端数据流；
- [`ragged_mpa.md`](../../../evg/docs/ragged_mpa.md)：ragged layout、有效计数和 routing contract；
- [`routing.py`](../../../evg/evg/layers/attention/mpa/routing.py)：draft probability、global top-k、anchor 与 FP8/FP16 budget；
- [`sm89_k64.py`](../../../evg/evg/layers/attention/mpa/backends/sm89_k64.py)：Q/K/V 预处理和 native operator；
- [`mixed_attention.cuh`](../../../evg/csrc/attention/cuda/sm89/mixed_attention.cuh)：真正的 SM89 mixed kernel。

### 1.3 kernel 级差异

| 项目 | SparseVGGT 中的 Sparge | EVG native K64 |
|---|---|---|
| 来源 | SpargeAttention compiled extension | 基于 Sparge kernel 的项目内派生实现 |
| Q/K tile | Q128×K64 | Q64×K64 |
| 当前发布 head dim | VGGT 正在使用 D64 | 只实例化 D128 |
| route 编码 | binary mask 转 delta-LUT | 每行 absolute ID compact list |
| 保留块精度 | 一次调用统一为 FP16-PV 或 FP8-PV | 同一次调用内 FP8 blocks + FP16 rescue blocks |
| QK | INT8，Q128/K64 scale；K 减全局 mean | INT8，Q64/K64 scale；当前 K64 path 不做 mean smoothing |
| PV | FP16 或 E4M3 P/V，FP16 accumulation | 低精度阶段 E4M3 P/V；rescue 阶段 FP16 QK/PV |
| softmax | online softmax | FP8/FP16 阶段共享一个 online softmax 状态 |
| 不规则 block | 主要处理整条 sequence 的尾部 | 每个 ragged block 有 `valid_k_counts`，内部无效 K lane 被 mask |
| 空间 layout | 默认 frame-major 1D；可选实验性 hybrid 2D | 每帧 stripe-compact 连通 2D block + inverse mapping |
| special/prefix | special query dense，special K block 强制保留 | prefix query dense；prefix K/V exact FP16；空间 anchor FP16 |

### 1.4 EVG 优化为什么可能有效

1. **混合精度不再是 layer 级选择。** 高置信度普通块可以使用 INT8-QK/FP8-PV，重要块使用完整 FP16 QK/PV，且共同参与同一个 softmax。这比“整个 layer 全部 FP8”更接近精度无损目标。
2. **ragged packing 减少 padding work。** EVG 对任意 `H×W` 每帧只建立 `ceil(HW/64)` 个物理 block，并用真实 token count 做 pooling 和 kernel masking。
3. **精度切换不需要第二个 attention kernel。** FP8 与 FP16 block list 在同一 CTA 内连续消费，保留在线 softmax状态。
4. **Q64 scale 更细。** 相比 Q128 INT8 scale，Q64 的 abs-max 量化范围通常更紧，潜在量化误差更小。

也存在成本：Q64 会使 query CTA/metadata 行数翻倍；mixed kernel 的寄存器压力较大；route 构造、packing 和 Q/K/V 量化可能抵消短序列的 kernel 收益。

## 2. kernel 效率对比实验

### 2.1 公平协议

已新增可复现实验脚本：[`benchmark_evg_vs_sparge.py`](../../benchmarks/benchmark_evg_vs_sparge.py)。它不修改任何生产 backend。

由于 EVG 当前只支持 D128，第一轮是**共同算子合同上的 microbenchmark，不是 VGGT D64 或 E2E 结果**：

- GPU：RTX 4090 / SM89；
- shape：`B=1, H=16, D=128`；
- sequence length：1024、2048、4096、8192；
- sparsity：50%、75%、90%；
- warm-up 20 次、测量 100 次；
- 固定随机种子；
- 数值 gate 使用 N=512 的显式 masked SDPA reference；
- Sparge 每个 Q128 mask row 被复制给 EVG 的两个 Q64 child row，因此两者保留完全相同的 query/key token pair。

测量分三层：

| 层次 | 包含内容 | 用途 |
|---|---|---|
| `kernel_only` | QKV 已量化、route/LUT 已生成，只计 attention operator | 比较 CUDA attention kernel 本身 |
| `metadata_only` | binary mask→Sparge delta-LUT；binary mask→EVG absolute route | 暴露 route 格式转换成本 |
| `backend_total` | 各自 metadata 转换 + Q/K/V 量化 + attention kernel | 判断接入现有 SparseVGGT 后的真实 backend 开销 |

测量的实现包括：

- SparseVGGT FP16 Triton reference；
- Sparge INT8-QK/FP16-PV；
- Sparge INT8-QK/FP8-PV；
- EVG FP16 K64；
- EVG INT8-QK/FP8-PV K64。

当前基准中的 EVG route adapter 是清晰优先的 PyTorch `repeat_interleave + argsort` reference。若证明 native kernel 有收益，生产接入时必须将其替换成 fused CUDA/Triton compaction，避免用低效 adapter 抹掉收益。

### 2.2 已完成验证

| 检查 | 结果 |
|---|---|
| benchmark Python compile | PASS |
| CPU route adapter shape/count/selected-ID invariant | PASS |
| EVG CUDA extension build | PASS |
| extension architecture | `sm_89` |
| mixed D128 kernel registers | 168 registers/thread |
| stack/local spill | 0 / 0 bytes |
| extension SHA-256 | `14ba9b36467ebbce33952f3e8fe3dd35020fd699043def1bdd284c936e92d5c1` |

为兼容本机 GCC 13/CUDA 12.8，EVG build 做了一个局部构建修复：取消全局强制 `-include,cassert`，在实际使用 assertion 的两个 primitive header 中显式包含 `<cassert>`。这不改变 kernel 算法。

### 2.3 新机器实测环境与正式产物

2026-08-21 已迁移到 `10.71.106.243`，并在物理 GPU 2 独占空闲状态下完成正式 v3 sweep。开始测量时该卡为 22 MiB、0% utilization。

| 项目 | 配置 |
|---|---|
| GPU | NVIDIA GeForce RTX 4090 / SM89 |
| Driver | 570.172.08 |
| PyTorch | 2.3.1+cu121 |
| EVG build toolkit | CUDA 12.4 |
| Shape | B=1, H=16, D=128 |
| N | 1024、2048、4096、8192 |
| Target sparsity | 50%、75%、90% |
| Timing | 20 warm-up + 100 measured calls，报告 median |
| EVG mixed precision | 保留块中 80% FP8、20% FP16 |

正式原始结果：[`benchmark_d128_sm89_new_machine_v3.json`](benchmark_d128_sm89_new_machine_v3.json)。v1/v2 是 benchmark 公平性修正前的开发记录，不应用于论文或汇报。

需要注意：JSON 中的 `kernel_only` 更准确地说是 **attention operator-only**。Sparge operator 使用预分配 output，而 EVG registered operator 内部分配 output/LSE；CUDA caching allocator 通常不产生实际 device allocation，但这是当前可调用 API 的差异，不能解释成纯 SASS kernel 时间。

![Operator latency](kernel_operator_latency.png)

![Backend total latency](backend_total_latency.png)

![Speed ratio and operand preparation](speed_ratio_and_prep.png)

### 2.4 数值结果

N=512、50% sparsity，同一个 token-pair mask，以显式 masked FP16 SDPA 为 reference：

| 实现 | Relative L2 ↓ | Cosine ↑ |
|---|---:|---:|
| SparseVGGT FP16 Triton | 0.000139 | 0.99999988 |
| Sparge INT8-QK/FP16-PV | 0.000997 | 0.99999940 |
| Sparge INT8-QK/FP8-PV | 0.035192 | 0.99938107 |
| EVG FP16 | 0.000555 | 0.99999976 |
| EVG all-FP8 | 0.035213 | 0.99938017 |
| EVG 80% FP8 + 20% FP16 | **0.030611** | **0.99953181** |

观察：

- Sparge FP8 与 EVG all-FP8 的误差几乎完全相同，说明公平 mask 和量化合同是对齐的；
- EVG 将 20% retained blocks 提升为 FP16 后，relative L2 相对 all-FP8 降低约 **13.1%**；
- 这里的 FP16 blocks 只是按 compact list 切分，并未使用 VGGT 任务敏感度选择，因此只能证明 mixed kernel 的数值机制有效，不能代表最终 CO3Dv2 收益。

### 2.5 Attention operator latency

以下均为 median ms；90% target 因整数 block budget，实际值随 N 为 87.50%–90.62%。

| N | actual sparsity | Sparge FP8 | EVG all-FP8 | EVG 80/20 | Sparge FP16 |
|---:|---:|---:|---:|---:|---:|
| 1024 | 50.00% | 0.0246 | 0.0347 | 0.0379 | 0.0276 |
| 1024 | 75.00% | 0.0195 | 0.0399 | 0.0399 | 0.0246 |
| 1024 | 87.50% | 0.0236 | 0.0312 | 0.0297 | 0.0317 |
| 2048 | 50.00% | 0.0507 | 0.0871 | 0.1004 | 0.0788 |
| 2048 | 75.00% | 0.0316 | 0.0522 | 0.0594 | 0.0451 |
| 2048 | 90.62% | 0.0247 | 0.0337 | 0.0369 | 0.0414 |
| 4096 | 50.00% | 0.1618 | 0.2232 | 0.2529 | 0.2703 |
| 4096 | 75.00% | 0.0870 | 0.1219 | 0.1402 | 0.1372 |
| 4096 | 90.62% | 0.0430 | 0.0623 | 0.0696 | 0.0685 |
| 8192 | 50.00% | 0.6031 | 0.8008 | 0.9324 | 1.0260 |
| 8192 | 75.00% | 0.3215 | 0.4332 | 0.4900 | 0.5171 |
| 8192 | 89.84% | 0.1587 | 0.2007 | 0.2509 | 0.2422 |

跨 12 个点取 latency ratio 的几何平均：

| 对比 | EVG/Sparge ratio | 结论 |
|---|---:|---|
| EVG all-FP8 / Sparge FP8 | 1.461× | EVG 慢 46.1%，0/12 获胜 |
| EVG 80/20 / Sparge FP8 | 1.624× | EVG mixed 慢 62.4%，0/12 获胜 |

这个结果否定了“直接替换成当前 EVG operator 就能加速”的假设。主要原因包括：

1. EVG Q64 相比 Sparge Q128 将 query CTA/metadata row 数翻倍；
2. EVG all-FP8 仍通过 `<HasFp8=true, HasFp16=true>` mixed specialization，未暴露 `<true,false>` 的纯 FP8 fast path；
3. mixed kernel 使用 168 registers/thread，精度边界和保留的 FP16 operand 增加开销；
4. 本轮使用 CUDA 12.4。EVG source 明确区分 CUDA 12.8 的 FP8-input/FP16-accumulator MMA 与 CUDA 12.4–12.7 的 FP32-accumulator fallback，因此还需要 CUDA 12.8 build 复验后，才能判断硬件路径的最终上限。

### 2.6 Backend-total 与预处理

`backend_total` 包含 binary-mask conversion、Q/K INT8、V FP8（FP16-PV 配置不量化 V）和 attention operator：

| N | actual sparsity | Sparge FP8 | EVG all-FP8 | EVG 80/20 | Sparge FP16 |
|---:|---:|---:|---:|---:|---:|
| 1024 | 50.00% | 0.5893 | 0.5432 | 0.4864 | 0.4285 |
| 1024 | 75.00% | 0.4813 | 0.4864 | 0.4834 | 0.4398 |
| 1024 | 87.50% | 0.4731 | 0.5247 | 0.7178 | 0.4214 |
| 2048 | 50.00% | 0.4740 | 0.5284 | 0.5277 | 0.4644 |
| 2048 | 75.00% | 0.4588 | 0.6057 | 0.6195 | 0.4229 |
| 2048 | 90.62% | 0.4628 | 0.4946 | 0.5657 | 0.4214 |
| 4096 | 50.00% | 0.6569 | 0.6850 | 0.8546 | 0.6482 |
| 4096 | 75.00% | 0.5099 | 0.5796 | 0.6042 | 0.5171 |
| 4096 | 90.62% | 0.4690 | 0.5171 | 0.6511 | 0.5857 |
| 8192 | 50.00% | 1.3389 | 1.4750 | 1.4674 | 1.5416 |
| 8192 | 75.00% | 0.8381 | 0.9538 | 1.0179 | 1.0701 |
| 8192 | 89.84% | 0.6502 | 0.9001 | 0.9256 | 0.6195 |

整体几何平均：EVG all-FP8 backend-total 是 Sparge FP8 的 **1.115×**，EVG 80/20 是 **1.205×**，均只有 1/12 个点更快。小于 1 ms 的 setup 测量比 operator 更易受 clock/allocation 波动影响，因此 backend-total 的单点差异不应过度解读；N=8192 的三个点则一致显示 EVG 当前路径仍慢。

分项解释了为什么 backend gap 小于 operator gap：

- EVG Q64/K64 INT8 + FP8 V operand preparation 的几何平均 latency 是 Sparge 的 **0.665×**，即约快 33.5%；
- 当前 PyTorch reference route adapter 是 Sparge delta-LUT 的 **1.174×**，约慢 17.4%；
- 更快的 EVG operand prep 抵消了一部分 operator 劣势，但尚不足以形成整体加速。

因此当前最值得移植的不是“原样调用 EVG operator”，而是 EVG 的 fused/较轻 operand preparation、valid-count ragged contract 和 block-wise FP8/FP16 precision routing；attention CTA 本身需要先针对 VGGT D64 重新优化。

### 2.7 下一步针对 kernel 的优先级

1. 在 EVG 增加 D64 specialization，并在真实 VGGT Q/K/V shape 上复验；
2. 暴露 `<64, true, false, false>` all-FP8 fast path，隔离 mixed specialization 固有开销；
3. 做 Q64 vs Q128 CTA 消融，判断 finer INT8 scale 的精度收益是否值得双倍 query rows；
4. 在新机器安装/挂载 CUDA 12.8，用同一 JSON 协议复验 native FP8/FP16 accumulator path；
5. 将 current bool mask→compact route 改成 fused Triton/CUDA compaction；
6. 只有上述 D64 operator 优于 Sparge 后，再进入完整 VGGT E2E/CO3Dv2 mixed-precision rescue 实验。

### 2.8 旧机器环境阻塞记录（历史）

smoke 在任何 CUDA tensor 分配之前失败：

```text
CUDA initialization: Error 804: forward compatibility was attempted on non supported HW
```

只读诊断显示：

| 组件 | 版本 |
|---|---|
| 当前已加载 NVIDIA kernel module | 580.159.03 |
| 磁盘 `libcuda.so.1` | 580.173.02 |
| 已安装 NVIDIA package/module file | 580.173.02 |

即系统刚更新过 NVIDIA 用户态与模块文件，但仍运行旧的 kernel module。已有 CUDA 进程可以继续运行，新 Python/CUDA context 无法初始化。这个状态需要在不再影响其他用户任务时重启系统（或由管理员重新加载一致版本的驱动）后再测。当前 GPU 上还存在其他用户的高占用任务，因此本报告不采取终止任务或重载驱动等破坏性操作。

因此，当前不能诚实填写 kernel latency、speedup 或数值误差表。环境恢复后的完整命令为：

```bash
cd /home/pzz/sparsevggt
export CUDA_HOME=/usr/local/cuda-12.8
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/extras/CUPTI/lib64:${LD_LIBRARY_PATH:-}

/home/pzz/miniforge3/envs/sparsevggt/bin/python \
  benchmarks/benchmark_evg_vs_sparge.py \
  --evg-root /home/pzz/evg \
  --lengths 1024 2048 4096 8192 \
  --sparsities 0.5 0.75 0.9 \
  --heads 16 \
  --warmup 20 \
  --repeats 100 \
  --output results/evg_kernel_comparison/benchmark_d128_sm89.json
```

性能结论必须满足：GPU 无其他 compute process、固定 clocks/功耗状态或至少记录状态、每组预热、报告 median/P10/P90，且 kernel-only 与 backend-total 分开。

## 3. 在当前 SparseVGGT 中使用 EVG 优化的实施方案

### Stage 0：D64 native specialization，完全不触碰现有 backend

这是第一优先级，也是当前唯一硬阻塞。

EVG kernel template 本身已有 `static_assert(HeadDim == 64 || HeadDim == 128)`，V preprocess 和 QKV pack 的 binary 中也已经存在 D64 specialization；缺的是 attention 显式实例化和 host dispatch。

需要修改 EVG：

1. 新增 `instantiations/inst_k64_d64.cu`，使用同样的 `MPA_CTA_Q=64`、`MPA_WARP_Q=16`，实例化：
   - `<64, false, true, false>`：纯 FP16 K64；
   - `<64, true, true, false>`：FP8 + FP16 mixed K64。
2. `setup.py` 加入该 source。
3. `k64_attention_host.cu` 将 `D==128` 检查改成 `D==64 || D==128`，按 D dispatch `<64,...>` 或 `<128,...>`。
4. 保持原 operator schema 不变，避免上层 API 分叉。

先只在 EVG 内运行 D64 的 100% route gate：

- FP16 native vs dense SDPA；
- all-FP8 mixed vs dense SDPA；
- 含 1–63 个 invalid tail K lanes；
- route count 为 1、多个、全连接；
- 每个 query row 至少一个 block，输出/LSE 全 finite。

### Stage 1：新增 opt-in `evg_mixed_sparse` backend，复用现有 binary mask

不要改旧 `fp16_sparse`、`int8_fp16_sparse`、`int8_fp8_sparse`。新增一个独立 backend 文件和配置枚举，默认仍使用旧 backend。

第一版 adapter：

```text
current bool mask [B,H,Q128,K64]
  → 每个 Q128 row 复制为两个 Q64 rows
  → 每行 selected absolute K IDs compact
  → all selected blocks 先全部作为 FP8
  → EVG D64 kernel
```

这样 selector、真实 sparse ratio、保留 token pair 都不变，能够单独回答“EVG kernel 是否比当前 Sparge kernel 更快/更准”。

VGGT patch token 长度通常不是 64 的整数倍，因此 adapter 还必须：

- Q/K/V physical length 向上 pad 到 64；
- `valid_k_counts[B,Kblocks]` 对完整 block 写 64，对尾 block 写真实 token 数；
- padded K lane 在 kernel softmax 中强制为 `-inf`；
- padded Q output 在返回前裁掉；
- 保持当前 special-query dense SDPA 路径不变。

当前 `complete_k = patch_k + special_k`，最安全的首版是不重排 K，只把包含 special key 的保留 block 指定为 FP16。等数值 gate 通过后，再考虑把 special K/V pack 到 EVG 的 implicit FP16 prefix 区域。

### Stage 2：启用真正的 block-wise mixed precision

在 binary keep/drop mask 已确定后，对保留块再做 precision routing：

```text
0 = dropped
1 = retained FP8 block
2 = retained FP16 rescue block
```

建议精度预算固定为 retained blocks 的 80% FP8 / 20% FP16，先做以下 P0–P3：

| 实验 | FP16 rescue block |
|---|---|
| P0 | 随机 20%，控制组 |
| P1 | pooled-QK score 最高的 20% |
| P2 | avg/max dual-pooling 分歧或高不确定性 block |
| P3 | special-key block + same-frame anchor + sensitivity-high block，剩余按 score 补足 |

P3 最符合当前项目已有观察：mask selection 对精度的影响远大于 FP8 相对 FP16 的量化误差；因此高价值 block 应优先“保留并提升到 FP16”，普通保留块再使用 FP8。

route tensor每行必须严格排成：

```text
[all FP8 absolute K ids][all FP16 absolute K ids][unused ids]
```

并分别提供 `fp8_counts` 与 `fp16_counts`。不能把两个 list 分配成不同 tensor，因为 EVG host 明确要求它们 alias 同一个 compact route。

### Stage 3：将 route/quantization 开销融合

只有当 Stage 1 的 `kernel_only` 明显获益时才做：

- 把 binary/precision mask → compact IDs/counts 写成 fused Triton/CUDA kernel；
- 将 Q/K quantization 融入 QKV pack；
- 将 V transpose/pad/FP8 quantization 融合或缓存；
- output buffer/LSE 复用，避免每层动态分配；
- 对 24 个 global layers 分别统计 route、quant、attention 与 E2E。

短帧输入下若预处理成本超过 kernel 节省，应保持 dense/旧 Sparge fallback；长帧输入才切 EVG。

### Stage 4：最后再引入 EVG ragged 2D tiling

这一步会同时改变 mask 语义，必须晚于 kernel A/B。

对于 VGGT 默认 `37×37=1369` patches/frame：

- 每帧需要 `ceil(1369/64)=22` 个 ragged block；
- 最后一个 block 只有 25 个真实 token；
- pooling 必须除以真实 count=25，不能除以 64；
- kernel 必须通过 `valid_k_counts` 屏蔽 39 个物理 padding lanes；
- output 只通过 inverse map 写回 1369 个真实 token。

EVG 的 stripe-compact 方法解决的是“每个 block 空间连通、padding 不参与 draft/kernel、任意 H×W 可用”；它并不自动保证 VGGT pose 精度提升。需要用相同 sparse ratio 对比：frame-major 1D、当前 hybrid 2D、EVG ragged 2D，并分别记录 draft recall/oracle mass 与 CO3Dv2 AUC。

## 4. 建议的验收门槛

1. D64 100% route：FP16 native 与 dense reference 数值通过；
2. 同一 mask、同一 sparse ratio：EVG all-FP8 与当前 Sparge FP8 都对 masked FP16 reference 报误差；
3. 任何 route 不允许空 query row；tail padding 不进入 softmax；
4. kernel-only、metadata、quantization、backend-total、VGGT E2E 分开计时；
5. Stage 1 不改变 selector 和 CO3D frame indices；
6. Stage 2 比 all-FP8 提高 AUC，且比当前 INT8-QK/FP16-PV 有明确速度或内存优势；
7. 只有 D64 measured result 通过后，才能在论文中声称对 VGGT 有 kernel speedup。

## 5. 当前产物

- benchmark：[`benchmarks/benchmark_evg_vs_sparge.py`](../../benchmarks/benchmark_evg_vs_sparge.py)
- 本报告：`results/evg_kernel_comparison/REPORT.md`
- EVG extension：`/home/pzz/evg/evg/layers/attention/mpa/_cuda_attention.cpython-310-x86_64-linux-gnu.so`
- 正式 v3 JSON：[`benchmark_d128_sm89_new_machine_v3.json`](benchmark_d128_sm89_new_machine_v3.json)
- operator 图：[`kernel_operator_latency.png`](kernel_operator_latency.png)
- backend-total 图：[`backend_total_latency.png`](backend_total_latency.png)
- speed ratio / operand-prep 图：[`speed_ratio_and_prep.png`](speed_ratio_and_prep.png)
- 新机器复现位置：`pzz@10.71.106.243:/home/pzz/sparsevggt/results/evg_kernel_comparison/`
