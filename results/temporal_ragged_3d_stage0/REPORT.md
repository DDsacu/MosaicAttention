# Temporal-paired ragged 3D：Stage-0 compute-matched oracle

## 结论

本轮实现并验证了以下布局：

```text
K64(f,r) = 单帧 f 的 ragged spatial region r
Q128(p,r) = K64(2p,r) || K64(2p+1,r)
```

其中 Q128 的前后两个64-lane half来自相邻两帧的同一空间区域。实现、精确预算和
full-mask数值检查全部通过。与上一版“单帧内独立Q128 ragged 2D”相比，temporal
pairing在4帧和10帧的全网oracle上都有改善，但幅度较小；24层统一应用时仍差于
production frame-major 1D。因此暂不接入production sparse kernel。

更积极的信号是：只在稳定收益的L11–L16使用temporal 3D、其余层保留1D的固定
layer-aware hybrid，在4帧和10帧上都优于纯1D oracle。

## 隔离实现

- `sparse_vggt/ragged_3d_layout.py`
  - K64：每帧22个连通ragged空间区域；
  - Q128：相邻两帧相同region各占64 lanes；
  - 奇数帧：最后一帧位于前64 lanes，后64 lanes标为invalid；
  - exact cover、inverse、pack/unpack、frame-pair和region metadata。
- `sparse_vggt/ragged_3d_selector.py`
  - Q按temporal-paired block做valid-count avg/max pooling；
  - K按单帧ragged region做avg/max pooling；
  - 输出`[B,H,Q_blocks,K_blocks]` dual draft maps。
- `evaluation/analyze_temporal_ragged_3d_oracle.py`
  - 同一次dense Q/K/V capture比较1D、ragged 2D和temporal 3D；
  - 使用production special-token边界；
  - 使用exact `all_heads_global_safe` physical block-pair budget。

上述文件均为opt-in；没有修改默认config、attention forward、mask builder或kernel。

## 实验设置

| 项目 | 设置 |
|---|---|
| 模型 | `facebook/VGGT-1B`，dense FP16 Q/K/V capture |
| 数据 | CO3Dv2 sample：ball、apple、hydrant |
| 输入 | 4帧和10帧，模型输入518×518 |
| patch grid | 每帧37×37=1369 tokens |
| layers | 全部24个global-attention layers |
| heads | 全部16 heads |
| requested sparsity | 0.5 |
| kernel contract | Q128×K64 |
| score | dense `oracle_mass`、dense `oracle_pv` |
| budget | 与production 1D逐层物理block-pair数精确相等 |

## Layout

偶数帧输入下，ragged 2D和temporal 3D具有相同Q/K block数、padding和理论tile
工作量，区别只在Q128分组：

```text
Ragged 2D Q128:
  单帧内一个较大的128-token空间region

Temporal 3D Q128:
  frame 2p 的K64 region r + frame 2p+1的同一K64 region r
```

10帧37×37：

| 项目 | 数值 |
|---|---:|
| frame pairs | 5 |
| spatial regions/frame | 22 |
| Q blocks | 110 |
| patch K blocks | 220 |
| K blocks including special | 221 |
| Q real counts/block | 122–128 |
| K real counts/block | 61–64 |
| Q/K patch lane padding | 2.77% |

## 全网结果

### 4帧，3 categories × 24 layers

| Layout | Mass retained ↑ | Mass L2 ↓ | PV retained ↑ | PV L2 ↓ | Lane util. ↑ |
|---|---:|---:|---:|---:|---:|
| Production 1D | 0.73990 | **0.26777** | 0.71463 | **0.19794** | **99.20%** |
| Ragged 2D | 0.74633 | 0.29885 | **0.72478** | 0.23084 | 92.92% |
| Temporal ragged 3D | **0.74637** | 0.29855 | 0.72467 | 0.23019 | 92.91% |

Temporal 3D相对ragged 2D：Mass L2 `−0.10%`，PV L2 `−0.28%`；相对production
1D仍分别恶化`+11.50%`和`+16.29%`。

### 10帧，3 categories × 24 layers

| Layout | Mass retained ↑ | Mass L2 ↓ | PV retained ↑ | PV L2 ↓ | Lane util. ↑ |
|---|---:|---:|---:|---:|---:|
| Production 1D | 0.74327 | **0.26036** | 0.71751 | **0.19060** | **99.67%** |
| Ragged 2D | 0.75291 | 0.28934 | 0.73124 | 0.22582 | 94.25% |
| Temporal ragged 3D | **0.75461** | 0.28903 | **0.73299** | 0.22478 | 94.24% |

Temporal 3D相对ragged 2D：Mass L2 `−0.10%`，PV L2 `−0.46%`；相对production
1D仍分别恶化`+11.01%`和`+17.93%`。

```text
10F PV-oracle L2（越低越好）

Production 1D   0.1906  ██████████
Temporal 3D     0.2248  ███████████
Ragged 2D       0.2258  ███████████
```

## 逐层现象

相对ragged 2D，temporal 3D在4帧中有10/24层的Mass/PV同时改善；10帧增加到
16/24层，说明时间配对在更多视图下更有意义，但全网改善被少数受损层抵消。

10帧下，相对ragged 2D改善最明显的中层：

| Layer | Mass L2变化 | PV L2变化 |
|---:|---:|---:|
| L10 | −1.31% | −1.19% |
| L11 | −3.99% | −3.62% |
| L12 | −2.32% | −2.29% |
| L13 | −2.63% | −2.01% |
| L14 | **−6.68%** | **−5.41%** |

相对production 1D，在4帧和10帧、Mass/PV四项中都稳定收益的仍是L11–L16。
这说明temporal pairing改善了Q block语义，但没有改变“空间layout主要适合中层”的
总体结构。

## Layer-aware hybrid oracle

固定策略：

```text
L11–L16: temporal-paired ragged 3D
其他层: production frame-major 1D
```

| 输入 | 配置 | Mass L2 ↓ | PV L2 ↓ |
|---|---|---:|---:|
| 4F | Production 1D全层 | 0.26777 | 0.19794 |
| 4F | Layer-aware hybrid | **0.26561** | **0.19519** |
| 10F | Production 1D全层 | 0.26036 | 0.19060 |
| 10F | Layer-aware hybrid | **0.25795** | **0.18765** |

相对纯1D，hybrid在4帧的Mass/PV L2下降约`0.80%/1.39%`，10帧下降约
`0.93%/1.55%`。这是oracle输出级结果，不等于CO3Dv2 AUC，但说明下一阶段应测试
layer-aware layout，而不是24层统一3D。

## 为什么整体收益仍然很小

1. Temporal 3D只改变Q128分组，K64 partition和padding完全没有改变，因此无法修复
   ragged layout约5–6个百分点的lane-utilization损失。
2. 两个相邻帧的同一区域共享一组K-block mask；当两个视图内容或遮挡不同，共享预算
   仍可能产生冲突。
3. CO3D实验帧由固定seed抽样后按frame index排序，“相邻输入帧”不保证是重叠度最高
   的视图对。固定`(0,1),(2,3)`只是第一版时间配对。
4. Oracle已经使用dense attention信息；全网只改善约0.1–0.5%，实际draft pooling能否
   保留这部分收益仍需单独验证。

## Gate与下一步

| Gate | 结果 |
|---|---|
| Temporal Q/K exact cover与奇数帧处理 | PASS |
| Pack/unpack与padding-safe pooling | PASS |
| Exact physical budget | PASS |
| Full-mask dense invariant，最大relative L2 < 7.2e-7 | PASS |
| Temporal 3D优于ragged 2D | PASS（小幅） |
| 24层全用时不差于production 1D | **FAIL** |

建议下一步仍不修改production kernel，先做两个隔离实验：

1. 实现固定`L11–L16`的layer-aware temporal layout，并用真实avg/max draft selector
   测试mask质量；
2. 将固定相邻帧配对替换为overlap-aware pairing，例如根据低成本frame descriptor或
   draft cross-view affinity选择配对，再做同预算oracle。

只有layer-aware真实selector在CO3D快速评测中保持收益，才值得实现valid-aware FP16
sparse kernel。

## 产物与复现

- 4帧完整结果：`results/temporal_ragged_3d_stage0/oracle_3cat_4f_24layer_allheads.json`
- 10帧完整结果：`results/temporal_ragged_3d_stage0/oracle_3cat_10f_24layer_allheads.json`
- GPU smoke：`results/temporal_ragged_3d_stage0/smoke_ball_4f_l0_l12_l14.json`

```bash
export CUDA_HOME=/usr/local/cuda-12.8
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/extras/CUPTI/lib64:/usr/local/cuda-12.8/lib64:${LD_LIBRARY_PATH:-}

/home/pzz/miniforge3/envs/sparsevggt/bin/python \
  -m evaluation.analyze_temporal_ragged_3d_oracle \
  --categories ball,apple,hydrant \
  --num-frames 4 \
  --heads all \
  --sparse-ratio 0.5 \
  --output results/temporal_ragged_3d_stage0/oracle_3cat_4f_24layer_allheads.json

/home/pzz/miniforge3/envs/sparsevggt/bin/python \
  -m evaluation.analyze_temporal_ragged_3d_oracle \
  --categories ball,apple,hydrant \
  --num-frames 10 \
  --heads all \
  --sparse-ratio 0.5 \
  --output results/temporal_ragged_3d_stage0/oracle_3cat_10f_24layer_allheads.json
```

## 回归验证

`ruff`通过；`python -m unittest discover -s tests -q`共97项测试通过，3项既有CUDA
测试因普通沙箱不可见GPU而跳过。GPU oracle已在本机RTX 4090上完成。
