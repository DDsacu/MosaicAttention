# Frame-aware Hybrid 2D tiling：Head-global selection Stage 2

## 结论

Hybrid 2D Avg 相对1D Avg的 AUC@3/@5/@15/@30 变化为 +1.48/+3.11/+3.70/+1.93 个百分点。
Hybrid 2D Dual 相对当前最佳1D Dual的 AUC@3/@5/@15/@30 变化为 -3.70/-1.78/-0.59/-0.81 个百分点。
Head-global Avg 相对Hybrid Avg row的 AUC@3/@5/@15/@30 变化为 -1.48/-3.11/-1.33/-0.59 个百分点。
Head-global Dual 相对Hybrid Dual row的 AUC@3/@5/@15/@30 变化为 +2.96/+1.78/+0.59/+0.30 个百分点。

## 设置与实现

- CO3Dv2 official-style fast evaluation，41类，每序列10帧。
- backend：`int8_fp16_sparse`；平均物理block sparsity严格为50%。
- 六组使用相同sequence keys、frame indices和concentration-driven 24层schedule。
- Hybrid布局将每帧完整8×8区域重排为tile-major K blocks；非整除边界紧凑排列，不插入padding。
- Q/K/V同步重排，RoPE在重排前执行，attention输出通过inverse permutation恢复。
- `row`为旧的逐query-row等预算；`head_global`在每个batch/head内保持相同总预算、保证每行至少1块，再按全局score分配其余块。
- 两种scope使用相同128×64 kernel、逐层schedule和实际block总数。
- 输入完全一致：**True**。

## 精度、稀疏率与开销

| 配置 | AUC@3 | AUC@5 | AUC@15 | AUC@30 | sparsity | E2E ms | selector ms | mask ms | kernel ms | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1D Avg · row | 4.44 | 5.33 | 8.00 | 11.04 | 50.00% | 761.01 | 7.63 | 18.03 | 8.63 | 6.423 |
| 1D Dual · row | 7.41 | 8.00 | 11.56 | 13.11 | 50.00% | 773.95 | 12.44 | 21.54 | 8.62 | 6.423 |
| Hybrid 2D Avg · row | 5.93 | 8.44 | 11.70 | 12.96 | 50.00% | 774.97 | 7.85 | 12.02 | 8.61 | 6.424 |
| Hybrid 2D Dual · row | 3.70 | 6.22 | 10.96 | 12.30 | 50.00% | 783.15 | 12.22 | 15.04 | 8.62 | 6.425 |
| Hybrid 2D Avg · head-global | 4.44 | 5.33 | 10.37 | 12.37 | 50.00% | 792.93 | 8.09 | 27.44 | 9.12 | 6.424 |
| Hybrid 2D Dual · head-global | 6.67 | 8.00 | 11.56 | 12.59 | 50.00% | 798.79 | 12.57 | 26.38 | 8.78 | 6.425 |

## Hybrid布局统计

- 平均/最小完整二维tile token比例：81.40% / 81.40%。
- 每样本平均 mixed-frame Q/K blocks：9.00 / 9.00。
- compact-boundary保持原token长度，因此和1D配置具有相同Q/K block shape；没有padding FLOP膨胀。

## 结果分析

1. **负面结果来自稀疏mask，而不是token重排错误。** Hybrid FP16 100% mask与旧1D FP16在同一真实VGGT样本上的四项AUC逐项相同；三种backend的attention级full-mask数值gate也通过。
2. **二维局部性本身没有自动改善当前逐row top-k selector。** Hybrid Avg在严格阈值下降最大，Dual Avg+Max能补回一部分，但仍低于1D Dual。
3. **DraftAttention与当前实现的关键差异是预算作用域。** 参考实现对每个head的完整低分辨率QK图做全局percentile，允许不同query tiles保留不同数量的K blocks；SparseVGGT当前为每个query block分配相同keep_count。空间query的attention扩散程度不同，强制逐row等预算可能过度裁剪diffuse rows。
4. **compact boundary是第二个潜在影响。** 本数据平均只有72.06%的tokens属于完整8×8 tiles，剩余边界被紧凑排列；平均约9个Q/K blocks混合多个frame。它避免了padding FLOP，但不是纯二维布局。
5. **当前layer schedule来自1D calibration。** 本轮故意复用同一schedule以隔离layout变量；如果后续head-global selector通过，应在独立calibration split重新统计Hybrid concentration profile。

## 下一步优先级

1. 实现`selection_scope=row|head_global`，默认保持旧`row`；head-global在每个head内维持完全相同总block预算，并保证每个Q row至少一个K block。
2. 只重跑Hybrid Avg/Dual的head-global fast gate；若不能显著补回AUC@3/@5，停止当前Hybrid路线。
3. 若head-global有效，再比较compact boundary与full-2D valid-count FP16 reference；此时按executed block数量做compute-matched对照。
4. 最后才重新calibrate concentration schedule并移植INT8/FP8内部padding支持。

## 验证

- 所有结果输入签名完全一致。
- 每组实际global sparsity的mean/min/max均严格等于目标值。
- 100% mask已在FP16、INT8-QK/FP16-PV、INT8-QK/FP8-PV三个backend通过数值与真实VGGT smoke gate。
- 旧`frame_major_1d`仍是默认配置，可无差异回退。

## 复现

```bash
cd /home/pzz/sparsevggt
/home/pzz/miniforge3/envs/sparsevggt/bin/python -m evaluation.run_hybrid_2d_experiment --stage smoke
```
