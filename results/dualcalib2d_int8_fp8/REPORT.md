# DualCalib-2D 接入 INT8-QK/FP8-PV

## 结论

DualCalib-2D 已通过 opt-in 路径接到 Anemoi SM89 `Q128 x K64 x D64` kernel：

- selector：ragged-2D Avg/Max pooling + Tensor-Core DraftMap；
- mask：frozen L12-L15 Conditional-Dual calibrator + sensitivity-driven layer budget + `all_heads_global_safe`；
- executor：INT8 QK、E4M3 FP8 PV，并按每个物理 K64 block 的真实 token 数屏蔽 ragged padding；
- glue：单次 native indexed Q/K/V pack、量化 workspace 复用、短生命周期 route cache 和 sequence-major output assembly。

100% mask 数值门槛与完整 CO3Dv2 41 类/2080 序列评测均已通过。正式结果为 AUC@3/5/15/30 = **46.57/60.83/81.40/88.66**；相同输入的历史 FP16 DualCalib-2D 为 **45.65/60.39/81.31/88.62**。因此本轮没有观察到 INT8-QK/FP8-PV 带来的任务精度下降。

## 1. 方法配置

论文候选使用与当前 FP16 最优 DualCalib-2D 相同的 mask selection，仅替换执行和低层数据准备：

```text
VGGT Q/K/V after norm + RoPE, D=64
  -> L12-L15: per-frame ragged-2D Q128 regions
  -> native valid-count-aware Avg/Max pooling
  -> two [B,H,R,R] DraftMaps
  -> frozen Conditional-Dual calibration
  -> sensitivity-driven per-layer budget
  -> all-head shared safe exact Top-K
  -> logical K128 region -> two physical K64 blocks
  -> native indexed Q/K/V packing
  -> Q/K INT8 quantization + V E4M3 quantization
  -> Anemoi Q128 x K64 x D64 sparse attention
  -> inverse packing + VGGT output projection
```

固定配置：10 帧、VGGT-1B、FP16 backbone、Q128/K64、平均目标 sparsity 0.5、L12-L15 calibrator profile `stage1_multiframe/lofo_f10.json`。其余 20 个 global layer 保持原来的 1D Dual selector，但同样由 Anemoi INT8/FP8 executor 执行。

## 2. 与 Draft Attention / Anemoi 的关系

Draft Attention 的公开实现把每帧 token 恢复成二维 feature map，以 2D average pooling 构造低分辨率 Q/K，再计算 softmax DraftMap 并据此产生 block mask。DualCalib-2D 保留“frame-aware 2D descriptor -> low-resolution attention -> block routing”这一核心思路，但针对 VGGT 做了三点扩展：

1. 不要求 `H_p/W_p` 整除固定 tile，按帧构造容量为 128 的均衡 ragged region；
2. 同时使用 Avg 和 Max 两张 DraftMap，并由离线 dense teacher calibrator 校准排序；
3. 执行 mask 落到 Anemoi 的 Q128/K64 INT8-QK/FP8-PV kernel，并显式传入每个 K64 block 的 valid count。

代码参考：

- Draft Attention 2D pooling/mask：`/home/pzz/draft-attention/wan/wan/modules/attention.py`
- Anemoi ragged partition：`/home/pzz/evg-d64-worktree/anemoi/layers/attention/mpa/ragged_2d.py`
- Anemoi SM89 backend：`/home/pzz/evg-d64-worktree/anemoi/layers/attention/mpa/backends/sm89_k64.py`

## 3. 实现改动

### SparseVGGT

- `sparse_vggt/config.py`：仅为 `anemoi_ragged_2d_calibrated` 放行 `evg_d64_int8_fp8_sparse`；Sparge 后端仍明确拒绝内部 ragged padding。
- `sparse_vggt/anemoi_ragged_2d_inference.py`：把 ragged patch K64 valid counts 与末尾 special-token blocks 合成完整计数。
- `sparse_vggt/backends/dispatch.py`、`sparse_vggt/backends/evg_d64.py`：将精确 valid counts 传入 Anemoi，继续复用 P1 量化/output workspace。
- `sparse_vggt/integration/attention.py`：只在 ragged-2D + EVG 路径启用单次 native Q/K/V pack；默认 1D、FP16 和已有后端不变。
- `sparse_vggt/anemoi_selector.py`：按指定 Anemoi root 解析 native pooling、DraftMap 和 indexed-pack 算子。

### Anemoi 隔离工作树

- `raster_preprocess.cu`：valid-count-aware D64 Q128/K64 Avg/Max pooling；复用已有 `pack_indexed_k64_qkv_fp16`。
- `h3_draft_probability.cu`：SM89 rectangular Q-block x K-block Tensor-Core GEMM + row softmax，Avg/Max 分支分别计算。
- `bindings.cpp` / `api.h` / `sm89_k64.py`：注册并导出 pooling、DraftMap 和 indexed-pack。

所有新路径都由显式 CLI/config 开关触发，稳定默认配置没有改变。

## 4. 验证结果

### 4.1 回归与数值门槛

| Gate | 结果 |
|---|---:|
| SparseVGGT focused CPU tests | 18/18 pass |
| Anemoi D64 static contract tests | 5/5 pass |
| Anemoi native D64 FP8 numerical test, RTX 4090 | pass |
| DualCalib-2D INT8/FP8 100% mask vs dense attention | pass (`atol=rtol=0.12`) |
| CO3D apple 5-sequence smoke | 5/5 finite, 0 invalid |

100% mask gate覆盖真实 sparse forward，包括 ragged pack、special K/V tail、valid-count masking、INT8/FP8 quantization、native attention 和 inverse unpack。

### 4.2 预热微基准

RTX 4090，FP16 `[B,H,N,D]=[1,16,7400,64]`，10 帧 `20x37` patch grid，100 次重复取 median：

| 操作 | 原 PyTorch | Native | 加速 |
|---|---:|---:|---:|
| 三路 Q/K/V ragged pack | 0.5822 ms | 0.1024 ms | **5.69x** |
| Dual ragged pooling + 两张 DraftMap | 1.6108 ms | 0.3154 ms | **5.11x** |

Native pack 与旧实现三路输出逐元素完全相同。Native DraftMap 相对 FP32 PyTorch reference 的 relative L2 为 Avg `2.64e-4`、Max `8.48e-3`；差异来自 FP16 descriptor/GEMM，而不是 layout 或 padding 错位。

### 4.3 真实输入配对 smoke

CO3Dv2 apple，相同 5 个 sequence、相同 frame indices；排除每个新进程的首个初始化样本，对其余 4 个样本取 median：

| 配置 | warm E2E | 24-layer backend total | native attention kernel | peak memory |
|---|---:|---:|---:|---:|
| DualCalib-2D, native selector, FP16 sparse | 317.40 ms | 25.61 ms | 25.33 ms | 6.46 GiB |
| **DualCalib-2D, native selector, INT8/FP8** | **309.84 ms** | **17.02 ms** | **9.73 ms** | 6.50 GiB |
| 变化 | **1.024x E2E** | **1.505x backend** | **2.604x kernel** | +0.04 GiB |

当前 E2E 的主要剩余 selector-side 开销不是 pooling：24 层 `mask` 合计约 44.84 ms，而 `selector` 合计约 17.00 ms。继续融合 kernel 前，应优先优化/重写 `all_heads_global_safe` mask construction；否则 kernel 的 2.6x 收益只转化为约 2.4% E2E 收益。

5-sequence AUC 仅是连通性检查：FP16 native selector AUC@15/30 为 `90.16/95.07`，INT8/FP8 为 `89.87/94.93`。样本过少，不能作为论文精度结论。

## 5. CUDA 构建边界

- 正式 SM89 产物应使用 CUDA 12.8 构建；历史 D64 kernel 成功验证也使用 CUDA 12.8。
- 本机 CUDA 12.8 source/build 已生成，但本机 NVIDIA driver 当前不可用，无法本机 launch。
- 本轮远端 RTX 4090 只有 CUDA 12.6/13.0 toolkit；CUDA 12.6 build 在该 kernel 上 launch 失败，因此本轮 GPU gate 使用隔离的 CUDA 13.0 build。PyTorch wheel 为 cu126，构建时跳过了 toolkit major-version guard；该产物只用于代码路径与数值验证，不作为最终论文 latency 环境。

## 6. 正式 CO3Dv2 评测

### 6.1 协议和完整性

- CO3Dv2 seen，41 类、2080 序列、每序列 10 帧；seed 0，`min_num_images=50`，无 BA；
- 没有使用 `fast-eval`、`max-sequences` 或 sample 数据；
- `categories=41`，`sequences=2080`，`skipped={}`，0 invalid，frame counts 仅为 `[10]`；
- 与历史 FP16 DualCalib-2D 的 category/sequence keys 和全部 2080 组 `frame_indices` 逐项完全相同。

完整结果：[co3d_seen_dualcalib2d_int8_fp8.json](full_co3d/co3d_seen_dualcalib2d_int8_fp8.json)（SHA256 `26e91223437f39e7ff55ef7e51505186153864891f07b61c7f7a99cce5d8b818`）。

### 6.2 精度

| 配置 | AUC@3 ↑ | AUC@5 ↑ | AUC@15 ↑ | AUC@30 ↑ |
|---|---:|---:|---:|---:|
| DualCalib-2D，FP16 sparse | 45.654 | 60.386 | 81.307 | 88.620 |
| **DualCalib-2D，INT8-QK/FP8-PV** | **46.574** | **60.832** | **81.399** | **88.659** |
| 变化（百分点） | +0.921 | +0.446 | +0.092 | +0.039 |

FP8 结果在四个阈值上均未下降。正向小差异不能解释为 FP8 提升精度：除了 PV/QK 执行精度外，本轮还把 PyTorch DraftMap 换成了数值近似但更快的 native FP16 pooling/GEMM；合理结论仅是**完整任务评测未检测到 mixed-precision 精度损失**。

### 6.3 效率和稀疏率

| 配置 | Mean E2E | Median E2E | P95 E2E | Mean / max peak memory |
|---|---:|---:|---:|---:|
| 历史 FP16 full-eval | 507.28 ms | 579.88 ms | 618.48 ms | 6.734 / 6.892 GiB |
| **INT8/FP8 full-eval** | **446.77 ms** | **515.04 ms** | **519.15 ms** | 6.791 / 6.965 GiB |
| 比值 | 1.135x | 1.126x | 1.191x | FP8 高约 0.06 GiB |

两次任务评测都记录为 RTX 4090、相同输入和相同 timing boundary，但不是同进程 ABBA，因此这张表只能作为端到端趋势，不能替代专用 latency benchmark。前述 apple 配对 smoke 给出的更保守结果是：native kernel 2.604x、backend 1.505x、E2E 1.024x。

INT8/FP8 全量结果的 actual global sparsity 为：mean **51.084%**、median **50.468%**、min **50.083%**、max **53.861%**；数值与配对 FP16 逐样本完全相同。它高于 nominal 50% 是 ragged physical blocks 与原始有效 token-pair budget 的定义差异，不是 FP8 路径额外删块。

排除唯一的首次 CUDA/extension 初始化样本后，24 层 profile 的 median 为：

| 分项 | Median latency |
|---|---:|
| mask construction | **44.18 ms** |
| sparse backend total | 32.42 ms |
| 其中 native attention kernel | 26.14 ms |
| selector（pooling + DraftMap + calibrator） | 17.52 ms |
| glue prepare / assembly | 7.07 / 0.82 ms |
| quantization / route / padding | 4.70 / 1.04 / 0.05 ms |

这说明 native INT8/FP8 kernel 已不再是最大 sparse-side 单项；下一阶段最值得优化的是 `all_heads_global_safe` 的 PyTorch mask construction。

## 7. 下一步（按收益排序）

1. 在 CUDA 12.8 + RTX 4090/5090 的正式环境重跑同进程 ABBA latency，避免 CUDA 13 混合工具链和首次初始化污染。
2. 优化 `all_heads_global_safe` mask construction；全量结果中其 median 为 44.18 ms/24 layers，是最大的 sparse-side 单项。
3. 用当前冻结配置扩展 7Scenes/NRGBD/DTU；不要用 selector proxy 替代 task evaluation。
4. 只有 profiling 证明 quantization 仍是瓶颈时，再做 pack+pool+quantize 的更大融合；当前已有 fused pack/pool 和 workspace reuse，继续盲目融合不划算。
