# Anemoi Avg/Max draft selector integration

更新日期：2026-08-31

## 结论

Anemoi 最新代码中的 Avg/Max pooling 思路可以复用于 SparseVGGT，但不能直接调用原有 H3 接口：VGGT 的 selector 使用 `D=64`、`Q_BLOCK=128`、`K_BLOCK=64`，而 H3 路径带有自己的 layout、routing 和 shape 约束。本阶段因此在隔离的 Anemoi worktree 中增加了独立、可选的 SparseVGGT operator，并保留 SparseVGGT 原来的默认路径。

- **P0 已完成**：PyTorch 负责 Avg/Max pooling，Anemoi 负责 rectangular draft-QK GEMM 与 softmax。它证明了 Anemoi draft scorer 可以处理 `[Q_rows != K_rows, D=64]`，但因 pooling 仍在 PyTorch 中，收益有限。
- **P1 已完成**：新增一次读取 Q/K、同时产生 Avg/Max descriptor 的 CUDA pooling kernel，再调用 Anemoi scorer。对真实 VGGT selector 的 FP32 Q/K，32–128 帧的 selector 子流程相对 PyTorch dual pooling 加速 **2.04–2.50x**。
- **功能 smoke 通过**：P0 与 P1 在同一个 CO3Dv2 10-frame 序列上得到完全相同的 AUC，均无非法预测，并保持整网实际平均稀疏率 0.5。
- **尚不能声称 E2E 加速**：远程共享 GPU 在 ABBA 测试中出现外部进程和动态负载，P1 对照被污染。当前只能确认 selector kernel 提速，不能把它直接写成 VGGT E2E 提速。
- **尚未做量化复用**：P1 融合的是 selector 的 Avg/Max pooling，不是 sparse-attention backend 的 INT8/FP8 quantization buffer；实际 attention 仍走现有 `int8_fp16_sparse` backend。
- **历史 P2.0（未校准）gate 失败**：24层原始 ragged-2D Dual 在4/10帧分别比稳定1D恶化14.00%/12.76%。该结果后来推动了 2D calibrator；它不能用于否定当前 `anemoi_ragged_2d_calibrated` 方法。本报告第9节开始优化当前已校准路径的 kernel 实现。

## 1. 修改边界与回退方式

### Anemoi 隔离 worktree

位置：`/home/pzz/anemoi-sparsevggt`，分支 `feature/sparsevggt-d64-maxpool`，基于 Anemoi `d5dd507`。

主要修改：

- [`h3_draft_probability.cu`](../../../anemoi-sparsevggt/csrc/attention/cuda/sm120/h3_draft_probability.cu)：将 draft scorer 从方阵推广为独立 `query_rows`/`key_rows`，输出 `[B,H,Q_rows,K_rows]`。
- [`raster_preprocess.cu`](../../../anemoi-sparsevggt/csrc/attention/cuda/sm89/raster_preprocess.cu)：新增独立 `sm89_sparsevggt_pool_qk`；Q/K 分别按 128/64 token pooling，单次读取同时计算 mean/max，尾块按真实 token 数归一化。
- [`sm89_k64.py`](../../../anemoi-sparsevggt/anemoi/layers/attention/mpa/backends/sm89_k64.py)：增加 Python wrapper。
- [`test_sm89_fused_preparation_cuda.py`](../../../anemoi-sparsevggt/tests/test_sm89_fused_preparation_cuda.py)：覆盖 FP16、FP32、尾块和 mean-only。

没有改 Anemoi 的 H3 raster layout、route 或 attention executor。原 `/home/pzz/anemoi` 保持不动。

### SparseVGGT opt-in 接入

- [`anemoi_selector.py`](../../sparse_vggt/anemoi_selector.py)：封装 P0/P1 scorer。
- [`config.py`](../../sparse_vggt/config.py)：新增 `torch | anemoi_sm89 | anemoi_sm89_fused_pool`。
- [`attention.py`](../../sparse_vggt/integration/attention.py)：仅替换 draft score 构造；后续 dual fusion、sensitivity schedule、all-head-safe budget、special-token 规则与 sparse-attention backend 均保持原实现。
- [`model_runner.py`](../../evaluation/model_runner.py)：增加 evaluation CLI 参数。
- [`benchmark_anemoi_selector_p0.py`](../../benchmarks/benchmark_anemoi_selector_p0.py)：selector frame sweep。
- [`profile_method_e2e.py`](../../benchmarks/profile_method_e2e.py)：E2E profiling 入口。

默认 `draft_score_backend="torch"` 未改变。回退只需不传 Anemoi 参数；无需撤销已有 SparseVGGT 代码。

## 2. 数据流

```text
VGGT global attention 的 Q/K（实际为 FP32）
  -> P0: PyTorch Avg/Max pool(Q128/K64)
     P1: Anemoi fused Avg/Max pool(Q128/K64)，输出 FP16 descriptors
  -> Anemoi rectangular D64 draft QK GEMM
  -> row softmax，得到两个 [B,H,Q_blocks,K_blocks] probability maps
  -> SparseVGGT dual_budget / all-head-safe mask selection
  -> 原 int8_fp16_sparse attention backend
```

因此本阶段优化的是 `pooling + draft QK + softmax`，不包含排序/构造 mask、量化、稀疏 attention kernel、MLP 和各任务 head。

## 3. Selector microbenchmark

### 设置

- 机器：远程 NVIDIA RTX 4090，SM89
- PyTorch：2.3.1+cu121；CUDA compiler：12.8
- `B=1, H=16, D=64`
- 每帧 1369 patch tokens；4–128 帧
- `Q_BLOCK=128, K_BLOCK=64`
- warm-up 10 次；每次 30 iterations；5 repeats
- 表中使用 5 个 repeat 的 **median latency**
- timing boundary：Q/K 输入 → pooling → draft-QK GEMM → row softmax
- 不包括：ranking/mask、sparse-attention kernel、VGGT E2E

### 真实模型输入 dtype：FP32

VGGT 的 Q/K 在 q_norm/RoPE 后实际为 FP32，因此该表是主要性能证据。

| 帧数 | Draft shape `[1,16,Qb,Kb]` | PyTorch dual / ms | P0 / ms | P1 fused / ms | P1 speedup |
|---:|---:|---:|---:|---:|---:|
| 4 | `[1,16,43,86]` | 0.2145 | 0.2040 | 0.0688 | 3.12x |
| 8 | `[1,16,86,172]` | 0.3617 | 0.3519 | 0.1303 | 2.78x |
| 16 | `[1,16,172,343]` | 0.5937 | 0.5825 | 0.2674 | 2.22x |
| 32 | `[1,16,343,685]` | 1.1705 | 1.1336 | 0.5736 | 2.04x |
| 64 | `[1,16,685,1369]` | 2.7928 | 2.2397 | 1.2033 | 2.32x |
| 96 | `[1,16,1027,2054]` | 4.7606 | 3.4940 | 1.9007 | 2.50x |
| 128 | `[1,16,1369,2738]` | 7.0559 | 4.9089 | 2.9738 | 2.37x |

P0 只替换 scorer，因此到长序列才出现较稳定收益；P1 消除了 PyTorch 双路 pooling 的重复读取和多个 kernel launch，收益明显更大。

### 数值与 mask 排序一致性

Native pooling 将 FP32 Q/K 累加后输出 FP16 descriptor，随后 scorer 也按 FP16 descriptor 工作。因此它不是 bit-exact 的 FP32 PyTorch 替代：

| 输入 | Avg global top-k agreement | Max global top-k agreement | 解释 |
|---|---:|---:|---|
| FP16 Q/K，4–128 帧 | 99.9995%–100% | 100% | 与原 FP16 路径近似等价 |
| FP32 Q/K，4–128 帧 | 98.80%–99.79% | 99.73%–99.78% | descriptor cast 到 FP16 引入边界排序变化 |

这里的 agreement 是在每个分支分别按 50% global top-k 比较，不等于最终 dual/all-head mask 完全一致。后续应补充最终 binary mask IoU、被替换 block 的 dense-attention mass 和多任务指标。

完整数据：

- [FP32 selector sweep](frame_sweep_p1_fp32_gpu6.json)
- [FP16 selector sweep](frame_sweep_p1_gpu0.json)
- [P0 initial sweep](frame_sweep_gpu0.json)

## 4. CUDA 与回归验证

| 检查项 | 结果 |
|---|---|
| Rectangular scorer：`Q_rows=3, K_rows=7, D=64` 对 PyTorch | 通过 |
| Fused Q128/K64 Avg/Max pooling，FP16/FP32，含尾块 | 通过 |
| Mean-only 空 max 输出 | 通过 |
| SparseVGGT 本地测试 | 138 passed，14 skipped（无本地 CUDA） |
| SparseVGGT 远程测试 | 138 passed，7 skipped |
| Anemoi 新 kernel 编译 | 通过；新 pool kernels 无 register spill 报告 |

首次真实模型接入暴露出 Q/K 是 FP32，而不是模型配置中的 FP16。P1 已因此增加 FP32 input specialization；这是必须保留的回归测试。

## 5. CO3Dv2 功能 smoke

设置：同一个 `wineglass/589_88409_176220` 序列、同一组 10 帧、sensitivity layer schedule、`dual_budget + all_heads_global_safe`、`int8_fp16_sparse`、目标平均稀疏率 0.5。

| Draft backend | AUC@3 | AUC@5 | AUC@15 | AUC@30 | 实际全局稀疏率 | Invalid |
|---|---:|---:|---:|---:|---:|---:|
| P0 `anemoi_sm89` | 40.00 | 48.89 | 57.78 | 60.00 | 0.5000 | 0 |
| P1 `anemoi_sm89_fused_pool` | 40.00 | 48.89 | 57.78 | 60.00 | 0.5000 | 0 |

这只证明 P1 能跑通完整 VGGT/CO3D 数据流，并且该样本没有精度变化；不能替代完整 CO3Dv2 或多任务评测。

- [P0 CO3D smoke](co3d_smoke_anemoi_sm89.json)
- [P1 CO3D smoke](co3d_smoke_anemoi_sm89_fused_pool.json)

## 6. E2E profiling 状态

P0 在 GPU 5 尚未出现外部负载时完成了 5-run reference：

| 帧数 | P0 E2E mean / ms | Peak memory / GiB | Global attention / ms | Selector / ms |
|---:|---:|---:|---:|---:|
| 32 | 2279.46 | 10.30 | 772.86 | 23.60 |
| 64 | 5244.76 | 13.71 | 2248.96 | 46.03 |
| 96 | 9083.73 | 17.43 | 4556.69 | 71.82 |
| 128 | 13777.73 | 21.19 | 7564.85 | 99.64 |

[P0 E2E reference](e2e_p1_abba_p0a_gpu5.json)

随后外部 PID 占用 GPU 5 约 9.8 GiB 并保持高 utilization；P1 的 32-frame latency 上升到 5.15 s，64-frame OOM。GPU 6 的 ABBA 也在运行中出现明显时序漂移：同一个 P0 32-frame 从 2.40 s 变到 3.63 s。相关 JSON 保留用于审计，但**从性能比较中排除**：

- [受污染的 GPU5 P1](e2e_p1_abba_p1b_gpu5.json)
- [GPU6 A1](e2e_p1_abba_p0a_gpu6_32.json)、[B1](e2e_p1_abba_p1b_gpu6_32.json)、[B2](e2e_p1_abba_p1c_gpu6_32.json)、[A2](e2e_p1_abba_p0d_gpu6_32.json)

P1 profile 中 selector 累计时间确实下降，但 mask/backend 和整个 GPU 同时受到争用，不能用该 run 计算可靠的 E2E speedup。

## 7. 下一阶段与验收门槛

### P1 性能闭环（最高优先级）

1. 获得独占 RTX 4090，固定 clocks 或至少确认无其他 compute PID。
2. 对 32/64/96/128 帧执行 `torch -> P1 -> P1 -> torch` ABBA；每点 warm-up 后至少 5 次 clean E2E。
3. 同时记录 selector、mask、backend quant、attention kernel、global attention、E2E、peak memory。
4. 比较最终 binary mask，而不只比较两路 draft top-k：mask IoU、changed blocks、空 query row、all-head safeguard 数量和实际稀疏率必须一致或可解释。
5. 只有在 E2E 与完整 CO3D/multi-task 均通过后，才将 P1 设为推荐 backend；默认仍保持 `torch`。

### P2-layout：frame-aware ragged 2D pooling

Anemoi原生DraftAttention会把视觉token恢复到`[frame,H,W]`空间网格；生产MPA进一步使用exact-cover ragged 2D partition，以空间连续blocks覆盖任意`H×W`，并用`valid_count`处理不满块。当前SparseVGGT P1没有移植该语义，只是在frame-major展平序列上连续执行Q128/K64 1D pooling。

P2.0 已按以下门禁完成，并始终保留P1-1D和默认Torch路径：

1. **已完成离线gate**：从最新Anemoi源码动态加载exact-cover Q128 spatial regions；Q/K在同一region上pooling，每个logical K region lowering为两个physical K64 blocks。旁路捕获dense VGGT Q/K/V，不修改production forward。
2. **已通过正确性项**：4帧和10帧、3类别、24层、16 heads的整数block budget均精确，100% mask dense invariant通过。
3. **全层质量gate失败**：4帧relative-L2为1D `0.23123`、ragged `0.26360`；10帧为`0.21968`、`0.24772`。ragged useful-lane utilization仅约93.0%/94.3%，而1D约99.2%/99.7%。
4. **3-category候选未通过扩样本**：最初只有L12–L15在4/10帧均改善，但48-category、10-frame验证中ragged dual为`0.12581`、1D为`0.11653`，恶化7.96%；L12/L13/L15分别恶化18.75%/10.95%/15.35%，仅L14改善1.73%。
5. **shape是关键混杂项**：`37×37`和`20×37` actual-dual改善2.39%/5.08%，`21×37`恶化33.82%；后者ragged padding为13.28%。因此停止P2.1 execution，先研究Q64/非对称partition、score calibration和预注册shape fallback。

24层 uniform 与 L12–L15 expanded proxy 在当时停止；这一结论仅适用于未校准 selector。后续 `anemoi_ragged_2d_calibrated` 是独立方法线，当前仍保持 opt-in，并按第9节的 native gate 重新验收。

完整P2.0方法、逐层结果、原始JSON和复现命令：[Anemoi ragged 2D P2.0 gate](../anemoi_ragged_2d_p2/REPORT.md)。

### P2-preparation：量化与中间 buffer 复用

当前P1每个global-attention layer先读取FP32 Q/K做selector pooling，之后原backend再次读取Q/K完成INT8量化。完成P2-layout的数值接口后，可以研究统一preparation kernel或复用descriptor/scale，减少重复global-memory traffic和launch。

但Anemoi现有H3 fused preparation不能原样搬来：它服务于H3的D128和自身routed layout，而VGGT是D64、Q128/K64及SparseVGGT mask contract。量化复用必须保持attention backend的数值接口，并先做fixed-mask numerical gate；它不能与ragged-layout首次接入合并成一个不可归因的实验。

### Accuracy gate

- 完整 CO3Dv2 camera pose；
- depth map；
- point map/reconstruction；
- 对比稳定 Torch selector 与 P1，固定输入、schedule、预算和 backend；
- 报告 AUC、depth/point/reconstruction metrics、最终 mask agreement 与 E2E。

## 8. 复现入口

环境变量：

```bash
export SPARSEVGGT_ANEMOI_ROOT=/home/pzz/anemoi-sparsevggt
export CUDA_HOME=/usr/local/cuda-12.8
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/extras/CUPTI/lib64:/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}
```

Selector sweep：

```bash
python benchmarks/benchmark_anemoi_selector_p0.py \
  --frames 4 8 16 32 64 96 128 \
  --input-dtype float32 \
  --warmup 10 --iterations 30 --repeats 5 \
  --output results/anemoi_selector_p0/frame_sweep_p1_fp32.json
```

Evaluation 选择 P1：

```bash
python -m evaluation.evaluate_co3d \
  --attention sparse \
  --draft-score-backend anemoi_sm89_fused_pool \
  --pool-mode dual_budget \
  --global-topk-impl threshold_safe \
  --sparse-backend int8_fp16_sparse \
  --sparse-ratio 0.5 \
  --dtype float16 \
  --output evaluation/outputs/co3d_anemoi_p1.json
```

## 9. 2026-09-07：ragged-2D native pooling 接入

### 本次实际复用

当前最优 `anemoi_ragged_2d_calibrated` 路径此前仍用 PyTorch 完成 ragged pack、Avg/Max reduction、draft QK 和 softmax。本次增加可选的 `draft_score_backend="anemoi_sm89_fused_pool"`，只替换 selector 前半段：

```text
已按 ragged region pack 的 Q/K
  -> Anemoi 单次读取 fused Q128/K64 Avg+Max pooling
     （valid-count 排除每个 region 内部 padding）
  -> 两个 K64 half 合并回一个 calibrated logical K128 region
  -> Anemoi Tensor-Core DraftMap scorer，分别生成 Avg/Max map
  -> 原 DualCalib
  -> 原 sensitivity layer schedule + all-head-safe exact budget
  -> 原 FP16 sparse-attention backend
```

默认 `draft_score_backend="torch"` 不变，因此不传新参数即可无差距回退。没有改 calibrator 参数、mask 定义、逐层 sparsity 或 attention backend，避免把 selector kernel 优化与方法消融混在一起。

实现与测试入口：

- [ragged-2D native bridge](../../sparse_vggt/anemoi_ragged_2d.py)
- [attention dispatch](../../sparse_vggt/integration/attention.py)
- [opt-in config](../../sparse_vggt/config.py)
- [CUDA integration gate](../../tests/test_anemoi_ragged_2d_cuda.py)
- [ragged selector ABBA benchmark](../../evaluation/benchmark_anemoi_ragged_pool.py)
- Anemoi 扩展：[`sm89_k64.py`](../../../anemoi-sparsevggt/anemoi/layers/attention/mpa/backends/sm89_k64.py)、[`raster_preprocess.cu`](../../../anemoi-sparsevggt/csrc/attention/cuda/sm89/raster_preprocess.cu)

### Padding 语义

新增 native operator 接收：

- `query_valid_counts[R]`：每个 logical Q128 region 的真实 token 数；
- `key_valid_counts[2R]`：每个 physical K64 half 的真实 token 数。

Mean 只除以真实 token 数；Max 将无效 slot 排除。`count=0` 的 K half 输出 mean=0、max=`-inf`，随后两个 half 按真实数量加权合并。这保证内部 padding 不参与 draft score，同时保持 production kernel 的 Q128/K64 physical mask contract。

### 验证状态

| Gate | 状态 |
|---|---|
| 本地 Anemoi CUDA 12.8 build | 通过 |
| 243，PyTorch 2.3.1+cu121 / CUDA 12.1 build | 通过 |
| 注册 schema 含 Q/K valid counts | 通过 |
| 243 SM89 valid-count pooling 对 PyTorch | 通过，1 test / 0.392 s |
| SparseVGGT 本地回归 | 176 passed，16 CUDA skipped |
| SparseVGGT native full-mask dense 等价 | **未完成**；GPU 2/3 均被外部 `SIGTERM 143` 清理 |
| 完整 CO3D / 多任务 / E2E | **未运行**，不能据此声称精度或 E2E 加速 |

full-mask gate 没有出现 assertion、CUDA error 或 OOM；但退出码 143 不能算通过，必须在可稳定运行的 GPU 窗口重跑。

### 10-frame selector provisional measurement

设置：243 的共享 RTX 4090 GPU 2，`B=1,H=16,D=64`，10 帧、每帧 `37x37` patch、110 个 logical region，输入 FP32。计时边界包含 ragged Avg/Max pooling 与两次 DraftMap score，不含 calibrator、排序/mask、sparse attention 和 E2E。

| 三个独立短进程 | PyTorch / ms | Anemoi / ms | paired speedup |
|---:|---:|---:|---:|
| 1 | 1.0279 | 0.2909 | 3.53x |
| 2 | 1.2598 | 0.3532 | 3.57x |
| 3 | 1.9543 | 0.2571 | 7.60x |
| median | 1.2598 | 0.2909 | **3.57x**（paired median） |

数值误差范围：Avg relative-L2 `2.42e-4`，Max relative-L2 `8.44e-3`–`8.60e-3`。这说明 native selector 有明确的算子级优化空间，但共享卡方差很大，长 warm-up/repeat ABBA 被 `SIGTERM 143` 终止，所以该表只作 provisional 工程证据。原始记录：[ragged_pool_gpu2_provisional.json](ragged_pool_gpu2_provisional.json)。

### Anemoi 中其余可复用优化

| Anemoi 能力 | 对 SparseVGGT 的价值 | 当前决定 |
|---|---|---|
| `prepare_h3_sm89_int8_operands(..., has_maxpool=True)` | 一次读取完成 ragged pack、Avg/Max pooling、INT8 QK 与 FP8 V preparation | P3 候选；只有 attention backend 也迁到 Anemoi 时才复用，否则会计算并丢弃量化结果 |
| `native_k64_mixed_attention` + `valid_k_counts` | 原生支持内部 ragged padding，可替代当前 FP16 sparse execution | 下一优先级；先做 fixed-mask/full-mask 数值 gate，再测任务精度 |
| `assemble_h3_k64_output` | fused inverse scatter/output assembly，减少 Python gather/cat/copy | 随 native attention 一起接入，单独移植收益有限 |
| native precision routing / `maxpool_weight` blend | 可直接生成 Anemoi 自己的 mixed-precision route | 暂不使用；会改变 DualCalib、sensitivity schedule 和 exact all-head budget 的论文方法 |
| K smoothing、anchor/diagonal/tail 等路由启发式 | 可能改善特定模型 selector | 只作为独立 accuracy ablation，不能当作零风险性能优化 |

下一步最短闭环是：取得不会清理进程的 SM89 GPU，依次通过 native full-mask、固定 mask output、最终 binary-mask agreement，然后才跑同输入的 CO3D smoke 和独占 GPU E2E ABBA。未通过这些 gate 前，新 backend 保持 opt-in。

## 10. 2026-09-07：sparseattn3-4090 干净复测

### 环境

- 主机：`219.147.100.43:7114`，8x NVIDIA GeForce RTX 4090；实验开始时8卡均为0 MiB、0% utilization；
- 隔离源码：`/home/pzz/experiments/anemoi_pool_20260907/{sparsevggt,anemoi}`；关键文件SHA256与本机工作区一致；
- 隔离环境：Python 3.12、PyTorch 2.7.1+cu126、CUDA toolkit 12.6；
- Anemoi SM89扩展重新编译成功；目标pooling kernels无register spill。

### CUDA正确性

| Gate | 结果 |
|---|---|
| D64 Q128/K64 Avg/Max pooling，FP16/FP32与PyTorch对齐 | 通过 |
| ragged `query_valid_counts` / `key_valid_counts` 排除内部padding | 通过 |
| D64 rectangular Avg/Max DraftMap与PyTorch对齐 | 通过 |
| native ragged selector bridge与PyTorch ragged score对齐 | 通过 |
| `0% sparsity` native selector + ragged FP16 sparse execution与dense attention对齐 | **通过** |

此前243上未完成的full-mask gate已经在该机补齐。Anemoi完整测试类中的D128 K-smooth attention在CUDA 12.6/PyTorch 2.7.1发生`unspecified launch failure`；它与本次D64 pooling/DraftMap路径无调用关系。为避免失败后CUDA context污染，以上目标gate均在独立进程重跑并通过。该D128问题不计入SparseVGGT gate，但在以后接入Anemoi完整attention executor前必须单独修复或明确绕开。

### 正式 ragged selector sweep

设置：GPU0，`B=1,H=16,D=64`，每帧`37x37`patch，输入FP32；warm-up 10，30 iterations，5 repeats中位数。计时边界为ragged Avg/Max pooling加两次DraftMap score，不包含calibrator、mask排序、sparse-attention和VGGT E2E。

| 帧数 | logical regions | packed tokens | PyTorch / ms | Anemoi / ms | speedup |
|---:|---:|---:|---:|---:|---:|
| 4 | 44 | 5,632 | 0.4558 | 0.2009 | **2.27x** |
| 10 | 110 | 14,080 | 0.7005 | 0.1977 | **3.54x** |
| 32 | 352 | 45,056 | 3.3368 | 0.4718 | **7.07x** |
| 64 | 704 | 90,112 | 6.7146 | 0.9555 | **7.03x** |
| 96 | 1,056 | 135,168 | 10.4948 | 1.5162 | **6.92x** |
| 128 | 1,408 | 180,224 | 14.3143 | 2.1032 | **6.81x** |

数值误差：Avg relative-L2为`1.45e-4`–`2.42e-4`；Max relative-L2为`8.32e-3`–`8.96e-3`。长序列约7x加速证明此前PyTorch ragged reduction和FP32 DraftMap确实是可优化的selector子阶段；它仍不能直接换算为global-attention或E2E加速。

原始结果：[ragged_pool_fp32_sparseattn3_gpu0.json](ragged_pool_fp32_sparseattn3_gpu0.json)。本节结果取代第9节共享GPU provisional timing，后者只保留作历史审计。

## 11. 真实 VGGT 输入：accuracy、mask 与 E2E 闭环

### 11.1 严格控制变量

2026-09-07 在同一台 `sparseattn3-4090` 上继续验证。输入来自正式
`CO3Dv2_fewview/wineglass` annotation，10帧、`seed=0`、`min_num_images=50`、无BA。
两组都使用当前论文候选配置：

- sensitivity-driven 24层 schedule，ratio范围`0.30–0.70`，平均值严格为`0.50`；
- Dual Avg/Max、`all_heads_global_safe`、`threshold_safe`；
- L12–L15加载`lofo_f10.json` frozen calibrator并执行ragged-2D；其余20层保持稳定1D；
- Q128/K64、FP16 sparse execution、FP16 autocast；
- camera-only forward，关闭depth/point/track heads。

唯一变量是DraftMap前端：`draft_score_backend=torch`对
`anemoi_sm89_fused_pool`。后者没有改变calibrator、layer schedule、最终block预算或
sparse-attention execution kernel。

### 11.2 单序列 smoke 与57序列配对精度

单序列smoke使用同一个`387_46391_92630`及完全相同的frame indices。两组均为有限预测，
实际global sparsity均为`0.504683`；Anemoi没有触发fallback、shape或padding错误。

随后完成wineglass全部57个序列的配对评测：sequence keys与所有frame indices完全一致，
两组均`invalid=0`，每个样本的actual/reference sparsity逐项完全相同。

| DraftMap前端 | AUC@3 | AUC@5 | AUC@15 | AUC@30 |
|---|---:|---:|---:|---:|
| PyTorch | 0.489149 | 0.616140 | 0.805900 | 0.875322 |
| Anemoi fused pooling | 0.490318 | 0.616764 | 0.805848 | 0.875244 |
| Anemoi − PyTorch（百分点） | +0.1170 | +0.0624 | -0.0052 | -0.0078 |

严格阈值略升、宽松阈值几乎不变；单个类别不足以支持精度增益主张，但可以排除明显系统掉点。
该实验是57序列的工程gate，不替代41类/2080序列正式结果。

原始结果：[PyTorch 57序列](wineglass57_torch.json)、
[Anemoi 57序列](wineglass57_anemoi.json)、
[PyTorch smoke](wineglass_torch_smoke.json)、
[Anemoi smoke](wineglass_anemoi_smoke.json)。

### 11.3 最终 binary mask 与输出差异

同一输入对24层production mask直接比较：

| 检查项 | 结果 |
|---|---:|
| binary mask entries | 8,917,440 |
| changed entries | 42,508 |
| mask agreement | 99.5233% |
| selected-block IoU | 99.0422% |
| pose encoding relative-L2 | 5.646e-4 |
| pose encoding max-abs | 1.127e-3 |
| actual global sparsity，Torch / Anemoi | 0.504683 / 0.504683 |

因此native前端是**预算等价但非逐位mask等价**：约0.48%的临界block发生互换。这与第10节
观察到的FP16 DraftMap误差一致，原因是Tensor-Core/FP16 score在全局排序边界附近改变次序；
它不是padding计数或exact-budget错误。原始结果：[mask agreement](wineglass_mask_agreement.json)。

### 11.4 独占GPU E2E ABBA

计时边界为同步camera-only model forward；排除模型加载、图像预处理以及A/B重配置，包含
24层selector、mask construction、FP16 sparse execution、aggregator和camera head。
GPU0上每个backend分别预热后按`A-B-B-A`交替运行。

| Run | 每个backend样本数 | Torch median / ms | Anemoi median / ms | speedup |
|---|---:|---:|---:|---:|
| Run 1 | 10 | 574.91 | 559.22 | 1.0280x |
| Run 2 | 20 | 576.65 | 561.32 | 1.0273x |
| 合并 | 30 | 576.47 | 561.11 | **1.0274x** |

合并p95为`582.13 -> 567.90 ms`。两边各出现一次约1秒的主机/系统离群点，因此未用受离群点
明显影响的单次算术均值作主结论。峰值显存为`7.0610 -> 7.0593 GiB`，没有实质变化。

原始结果：[ABBA run 1](wineglass_e2e_abba.json)、
[ABBA run 2](wineglass_e2e_abba_run2.json)。复现脚本：
[`benchmark_anemoi_ragged_e2e.py`](../../evaluation/benchmark_anemoi_ragged_e2e.py)。

### 11.5 当前结论

Anemoi fused Avg/Max pooling加DraftMap在10帧operator边界是`3.54x`，但放回完整camera-only
VGGT后只有稳定的约`2.7%` E2E latency降低。这是合理的Amdahl结果：本次只优化selector前半段，
calibrator、global Top-K/mask、FP16 sparse attention和其余backbone仍未改变。当前证据支持将
native pooling作为opt-in性能路径继续做41类全量gate；尚不支持宣称完整方法获得3.54x加速，
也不支持宣称任务精度提升。

## 12. CO3Dv2 seen 41类/2080序列完整配对评测

### 12.1 协议与控制变量

2026-09-07在`sparseattn3-4090`的两张RTX 4090上并行运行完整CO3Dv2 seen
camera-pose evaluation：41类、2080序列、每序列10帧、`seed=0`、
`min_num_images=50`、无BA，未使用fast-eval或max-sequences。两组的稀疏方法配置与
第11节完全一致，唯一变量仍是：

- `torch`：PyTorch ragged Avg/Max pooling + DraftMap；
- `anemoi_sm89_fused_pool`：Anemoi native valid-count Avg/Max pooling + Tensor-Core DraftMap。

其余均为 sensitivity-driven 24层schedule（目标均值50%）、Dual Avg/Max、
`all_heads_global_safe`、`threshold_safe`、L12–L15 `lofo_f10` calibrator + ragged-2D、
其余20层1D layout、Q128/K64、FP16 sparse execution。

### 12.2 完整性和配对检查

| Gate | PyTorch | Anemoi |
|---|---:|---:|
| categories | 41 | 41 |
| sequences | 2080 | 2080 |
| skipped | 0 | 0 |
| invalid / non-finite | 0 | 0 |
| 每序列frame count | 10 | 10 |

两份结果的sequence key和2080组`frame_indices`逐项完全一致，因此是真正的
paired comparison。每个样本的`actual_global_sparsity`也逐项完全相同；
reference sparsity均为`0.5`，由于ragged physical-block计数和special-block约束，
actual sparsity均值为`0.510838`，范围`0.500832–0.538609`。

### 12.3 正式精度结果

| DraftMap前端 | AUC@3 | AUC@5 | AUC@15 | AUC@30 |
|---|---:|---:|---:|---:|
| PyTorch | 45.7483 | 60.4581 | **81.3205** | 88.6222 |
| Anemoi fused pooling | 45.7353 | 60.4382 | 81.3092 | **88.6228** |
| Anemoi − PyTorch（百分点） | -0.0130 | -0.0198 | -0.0114 | +0.0007 |

逐类别win/tie/loss（Anemoi相对PyTorch）：AUC@3为`19/0/22`，AUC@5为
`16/2/23`，AUC@15为`16/1/24`，AUC@30为`15/2/24`。所有差异都在
0.02个平均百分点以内，证明native前端在全量数据上没有系统性掉点；但也不应将
AUC@30的`+0.0007 pp`解读为精度改进。

### 12.4 效率数据的证据边界

| 全量评测内记录 | PyTorch / ms | Anemoi / ms | 表观speedup |
|---|---:|---:|---:|
| mean | 485.15 | 461.53 | 1.051x |
| median | 570.65 | 540.07 | 1.057x |
| p95 | 577.38 | 549.57 | 1.051x |

两份全量评测在不同GPU上并行运行，期间主机还有其他评测，因此这里的
`1.057x`只是supplementary throughput evidence，不作为论文的主latency数字。正式效率
结论仍取第11.4节同卡独占ABBA：`576.47 -> 561.11 ms`，即**1.0274x**。
全量评测的median peak memory为`7.0321 -> 7.0303 GiB`，基本不变。

### 12.5 结论与原始产物

全量结果关闭了第11节留下的accuracy gate：Anemoi优化前端在相同样本、相同帧、
相同有效token-pair budget下与PyTorch reference精度等价，并带来可重复但受
Amdahl定律限制的约2.7% E2E改善。下一阶段若要获得更大E2E收益，需优化或融合
calibrator、global ranking/mask construction及attention execution，而不是继续只优化pooling子阶段。

- [PyTorch 41x2080 raw JSON](remote_runs/co3d41x2080_torch.json)
- [Anemoi 41x2080 raw JSON](remote_runs/co3d41x2080_anemoi.json)
- [PyTorch run log](remote_runs/logs/co3d41x2080_torch.log)
- [Anemoi run log](remote_runs/logs/co3d41x2080_anemoi.log)
