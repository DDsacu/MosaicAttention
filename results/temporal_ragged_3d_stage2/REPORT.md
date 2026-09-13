# Temporal-paired ragged 3-D：Stage 2

## 当前结论

Stage 2 的 opt-in 代码路径已经实现并通过 selector、预算、FP16 kernel 和
24-layer 小模型集成测试。默认 `frame_major_1d` 路径没有改变；只有显式指定
`token_layout=temporal_ragged_3d_stage2` 才会启用本实验。

真实 VGGT/CO3Dv2 matched fast evaluation 已在 `10.71.106.243` 的独占 GPU 7
完成：41 类、399 个序列、每序列 10 帧、0 invalid prediction。Temporal Stage 2
在严格相同的 50% reference block-pair budget 下，AUC@15 比 stable 1D control
低 0.32 个百分点，AUC@30 低 0.28 个百分点。因此当前实现已经证明**系统路径可行**，
但没有证明精度收益，暂时不应继续做 full evaluation 或优化 kernel；下一步应先定位
Stage-0 oracle 的微小收益为何没有转化为真实 avg/max selector 的收益。

## 实现的数据流

```text
QKV projection -> Q/K norm -> RoPE
       |
       +-- L00-L10, L17-L23: stable frame-major 1D dual selector
       |
       +-- L11-L16:
             raster-order patch Q/K
             -> valid-aware avg/max 2D region pooling
             -> temporal draft attention [B,H,Q3D,K3D]
             -> exact all-head-safe block-pair budget
             -> Q2F/K1F ragged pack
             -> FP16 sparse attention with q_valid/k_valid
             -> inverse Q unpack
```

- `K64(f,r)`：单帧 `f` 的一个连通空间区域 `r`；
- `Q128(p,r)`：相邻两帧 pair `p=(2t,2t+1)` 的同一空间区域；
- 奇数尾帧只占 Q block 的有效半区，另一半由 `q_valid` 屏蔽；
- 每帧空间区域不足 64 的内部槽位由 `k_valid` 屏蔽，logit 设为 `-inf`；
- special-token K blocks 始终强制保留。

## 公平预算

Temporal packing 改变了物理 Q/K block 数，因此不能把 `keep_count` 简单四舍五入到
每一行。Stage 2 先在 stable frame-major 1D 几何上计算每层整数 removal budget：

```text
target_total_pairs(layer)
  = heads * production_Q_blocks
          * (production_K_blocks - removal_blocks[layer])
```

再扣除 temporal layout 的 forced special pairs，把剩余 exact total 交给
`all_heads_global_safe`。因此它保证：

1. 每个 head/query row 至少保留一个 patch K block；
2. 每个 batch 的最终 selected block-pair 数与对应 stable 1D layer 完全一致；
3. 24 层的 reference sparsity 严格为 50%。

报告中需要区分：

- `actual_global_sparsity`：temporal 物理 mask shape 下的稀疏率；
- `reference_global_sparsity`：换算到 stable 1D block-pair 单位后的公平稀疏率。

两者数值可以不同；公平比较计算预算时以后者为准。

以实际 VGGT 常用的 10 帧、37×37 patch grid、16 heads 为例，CPU budget
dry-run 得到：stable 1D 为 `Q=107, K=215` blocks；temporal layout 为
`Q=110, K=221` blocks（含 special block），Q/K 内部 padding ratio 均为
2.77%。L11 的 selected pairs 为 183,184，L12--L16 各为 184,896；这些数值与
对应 stable-1D reference target 逐层完全相等。由于 temporal 物理 block grid
更大，其物理 sparsity 约为 52.46%--52.90%，不能误读成计算预算增加或减少。

## 回归验证

| 验证项 | 结果 |
|---|---:|
| Ruff 静态检查 | PASS |
| CPU mask/config/layout tests | 28/28 PASS |
| 全仓最终回归（GPU 可见） | 104/104 PASS，0 skip |
| FP16 internal valid-mask 对 dense logical attention | PASS，relative L2 < 0.002 |
| 原 FP16/INT8-QK-FP16/INT8-QK-FP8 full-mask gate | 4/4 PASS |
| 24-layer stable+temporal 小模型 forward | PASS，无 NaN，reference sparsity=0.5000 |
| 远端 PyTorch 2.3.1+cu121 全仓回归 | 99/99 PASS，0 skip |

## Matched evaluation

### 实验设置

- 机器：`10.71.106.243`，NVIDIA RTX 4090 GPU 7；
- 环境：PyTorch 2.3.1+cu121，FP16 sparse reference kernel；
- 数据：CO3Dv2 seen 41 类，fast protocol，每类最多 10 序列；
- 实际序列数：399，每序列 10 帧，seed 0，无 BA；
- 输入：VGGT balanced preprocessing，分辨率随图像宽高比变化；
- selector：avg/max dual-budget；
- selection scope：`all_heads_global_safe`；
- 24 层 reference sparsity：严格 0.5000；
- 唯一算法变量：L11--L16 是否使用 temporal Q2F/K1F layout。

两组的 category/sequence keys 和每个序列的 `frame_indices` 已逐项核对，完全一致。

### 精度结果

| 配置 | AUC@3 ↑ | AUC@5 ↑ | AUC@15 ↑ | AUC@30 ↑ |
|---|---:|---:|---:|---:|
| Stable 1D exact-50 control | **33.900** | **51.942** | **78.416** | **87.231** |
| Temporal L11--L16 exact-50 | 33.793 | 51.691 | 78.092 | 86.953 |
| Temporal - Stable（百分点） | -0.107 | -0.250 | -0.324 | -0.278 |

逐类别 win/tie/loss：

| 指标 | Win | Tie | Loss |
|---|---:|---:|---:|
| AUC@3 | 20 | 0 | 21 |
| AUC@5 | 19 | 1 | 21 |
| AUC@15 | 18 | 0 | 23 |
| AUC@30 | 19 | 0 | 22 |

这不是少数类别灾难性失败造成的：四个阈值的类别胜负接近，但 loss 略多且平均为负。
说明当前 temporal tiling 没有稳定保留比 1D selector 更有价值的 block。单序列 smoke
曾显示正收益（AUC@15 +1.93、AUC@30 +0.52 点），但 fast 结果证明该现象不能泛化。

### Latency 与显存

| 指标 | Stable 1D | Temporal Stage 2 | 变化 |
|---|---:|---:|---:|
| E2E mean | 635.98 ms | 727.69 ms | +14.42% |
| E2E median | 632.56 ms | 705.53 ms | +11.54% |
| E2E p90 | 812.20 ms | 936.61 ms | +15.32% |
| peak memory mean | 6.8481 GiB | 6.8507 GiB | +0.0025 GiB |
| peak memory max | 7.0300 GiB | 7.0335 GiB | +0.0035 GiB |
| physical mask sparsity mean | 50.00% | 50.98% | 不直接可比 |
| reference sparsity min/max | 50% / 50% | 50% / 50% | 完全一致 |

每序列 24 层 profile 的中位数：

| 部分 | Stable 1D | Temporal Stage 2 | 变化 |
|---|---:|---:|---:|
| selector | 13.63 ms | 43.74 ms | +30.11 ms |
| mask construction | 42.55 ms | 47.75 ms | +5.20 ms |
| sparse attention kernels | 85.26 ms | 87.04 ms | +1.78 ms |

主要新增开销不是 sparse attention kernel，而是当前 Python/PyTorch reference 的
ragged pack、valid-aware avg/max pooling、draft attention 和 inverse unpack。首个普通
shape 和首个 valid-aware shape 还各有一次 Triton JIT 编译，造成约 1--3 秒的最大值
outlier；因此性能判断采用 399 序列 median，不使用单序列 smoke latency。

### 复现入口

本机环境：

```bash
cd /home/pzz/sparsevggt
export CUDA_HOME=/usr/local/cuda-12.8
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/extras/CUPTI/lib64:/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}

/home/pzz/miniforge3/envs/sparsevggt/bin/python \
  -m evaluation.run_temporal_ragged_3d_stage2 --scope fast
```

远端使用 `/usr/local/cuda-12.1`，并固定 `CUDA_VISIBLE_DEVICES=7`。

实验只改变 token layout：

| 配置 | L00-L10 | L11-L16 | L17-L23 | reference budget |
|---|---|---|---|---:|
| Stable control | frame-major 1D | frame-major 1D | frame-major 1D | 50% |
| Temporal Stage 2 | frame-major 1D | temporal Q2F/K1F | frame-major 1D | 50% |

完整结果：

- [Stable 1D fast 完整 JSON](/home/pzz/sparsevggt/results/temporal_ragged_3d_stage2/fast_stable_1d_exact50.json)
- [Temporal Stage 2 fast 完整 JSON](/home/pzz/sparsevggt/results/temporal_ragged_3d_stage2/fast_temporal_l11_l16_exact50.json)
- [Fast 汇总 JSON](/home/pzz/sparsevggt/results/temporal_ragged_3d_stage2/fast_SUMMARY.json)
- [Stable 1D smoke JSON](/home/pzz/sparsevggt/results/temporal_ragged_3d_stage2/smoke_stable_1d_exact50.json)
- [Temporal smoke JSON](/home/pzz/sparsevggt/results/temporal_ragged_3d_stage2/smoke_temporal_l11_l16_exact50.json)

## 代码位置

- Temporal layout：`sparse_vggt/ragged_3d_layout.py`
- Temporal avg/max draft selector：`sparse_vggt/ragged_3d_selector.py`
- Exact cross-layout mask budget：`sparse_vggt/temporal_stage2.py`
- Valid-aware FP16 Triton kernel：`sparse_vggt/kernels/fp16_block_sparse.py`
- VGGT forward integration：`sparse_vggt/integration/attention.py`
- Evaluation driver：`evaluation/run_temporal_ragged_3d_stage2.py`

## 尚未完成

1. 对 L11--L16 比较真实 selector mask 与 Stage-0 oracle mask 的 recall/attention-mass；
2. 消融 temporal layer 子集，而不是直接固定全部 L11--L16；
3. 分离 layout 本身与 selector：用 oracle/production scores 驱动相同 temporal kernel；
4. 只有精度路径转正后，再实现 fused ragged pooling/packing 与 Stage 3 optimized kernel；
5. 暂不跑 full evaluation：fast 已给出负向结论，先解决 mask selection 更有价值。
