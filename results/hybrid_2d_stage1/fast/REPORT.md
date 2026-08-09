# Frame-aware Hybrid 2D tiling：Head-global selection Stage 2

## 结论

Hybrid 2D Avg 相对1D Avg的 AUC@3/@5/@15/@30 变化为 -9.06/-7.80/-2.36/-1.05 个百分点。
Hybrid 2D Dual 相对当前最佳1D Dual的 AUC@3/@5/@15/@30 变化为 -5.70/-4.04/-1.05/-0.42 个百分点。
Head-global Avg 相对Hybrid Avg row的 AUC@3/@5/@15/@30 变化为 -0.71/-0.59/-0.24/-0.10 个百分点。
Head-global Dual 相对Hybrid Dual row的 AUC@3/@5/@15/@30 变化为 -0.87/-0.78/-0.37/-0.19 个百分点。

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
| 1D Avg · row | 32.30 | 50.39 | 77.59 | 86.73 | 50.00% | 388.78 | 3.67 | 2.20 | 25.76 | 6.846 |
| 1D Dual · row | 33.87 | 51.66 | 78.15 | 87.03 | 50.00% | 399.42 | 9.37 | 7.31 | 25.73 | 6.848 |
| Hybrid 2D Avg · row | 23.23 | 42.58 | 75.24 | 85.68 | 50.00% | 398.79 | 3.66 | 2.09 | 25.74 | 6.847 |
| Hybrid 2D Dual · row | 28.17 | 47.61 | 77.10 | 86.61 | 50.00% | 409.59 | 9.38 | 7.28 | 25.72 | 6.848 |
| Hybrid 2D Avg · head-global | 22.52 | 41.99 | 74.99 | 85.58 | 50.00% | 401.42 | 3.67 | 4.20 | 26.43 | 6.847 |
| Hybrid 2D Dual · head-global | 27.30 | 46.84 | 76.73 | 86.42 | 50.00% | 415.30 | 9.37 | 13.11 | 25.85 | 6.848 |

## Head-global逐类别结果（对对应Hybrid row）

| 配置 | 指标 | Win | Tie | Loss |
|---|---|---:|---:|---:|
| Avg | AUC@3 | 8 | 2 | 31 |
| Avg | AUC@5 | 9 | 1 | 31 |
| Avg | AUC@15 | 8 | 0 | 33 |
| Avg | AUC@30 | 14 | 0 | 27 |
| Dual | AUC@3 | 7 | 4 | 30 |
| Dual | AUC@5 | 7 | 0 | 34 |
| Dual | AUC@15 | 6 | 0 | 35 |
| Dual | AUC@30 | 9 | 0 | 32 |

## Hybrid布局统计

- 平均/最小完整二维tile token比例：72.06% / 65.89%。
- 每样本平均 mixed-frame Q/K blocks：8.99 / 8.99。
- compact-boundary保持原token长度，因此和1D配置具有相同Q/K block shape；没有padding FLOP膨胀。

## 结果分析

1. **负面结果来自稀疏mask，而不是token重排错误。** Hybrid FP16 100% mask与旧1D FP16在同一真实VGGT样本上的四项AUC逐项相同；三种backend的attention级full-mask数值gate也通过。
2. **二维局部性没有改善当前selector。** Hybrid Avg在严格阈值下降最大；Dual Avg+Max能补回一部分，但仍低于1D Dual。
3. **预算作用域假设被fast gate否定。** head-global严格保持相同总block预算并允许不同query rows获得不同数量的K blocks，但Avg和Dual四项AUC均继续下降；说明row-wise固定预算不是Hybrid退化的主要原因。
4. **head-global还增加mask开销。** Avg mask latency从约2.09 ms升至4.20 ms，Dual从7.28 ms升至13.11 ms；kernel latency和peak memory基本不变。
5. **compact boundary仍是潜在变量，但不值得立刻修改kernel。** 平均仅72.06% tokens属于完整8×8 tile；不过在head-global也失败后，直接投入内部padding和valid-token kernel的风险过高。

## 下一步优先级

1. **停止当前Hybrid compact-2D优化路线。** 保留实现作为可选实验路径，但不继续full-2D padding和INT8/FP8 kernel移植。
2. 主线回到`frame_major_1d + dual_budget + concentration-driven schedule`，它仍是当前相同50%预算下的最佳配置。
3. 下一轮优先优化1D selector质量，例如layer-specific pooling/fusion或基于任务的same-frame/cross-frame预算，而不是改变token layout。
4. 只有离线attention-retention/oracle-mask分析证明2D tile存在明确上界优势时，才重新开启full-2D valid-count reference。

## 验证

- 所有结果输入签名完全一致。
- 每组实际global sparsity的mean/min/max均严格等于目标值。
- 100% mask已在FP16、INT8-QK/FP16-PV、INT8-QK/FP8-PV三个backend通过数值与真实VGGT smoke gate。
- 30项单元/CUDA回归测试全部通过。
- 旧`frame_major_1d`和`selection_scope=row`仍是默认配置，可无差异回退。

## 复现

```bash
cd /home/pzz/sparsevggt
/home/pzz/miniforge3/envs/sparsevggt/bin/python -m evaluation.run_hybrid_2d_experiment --stage fast
```
