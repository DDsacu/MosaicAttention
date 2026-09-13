# Dual disagreement-block fill：Stage-0 oracle report

## 口径

所有策略先无条件保留 Avg/Max intersection，再从 XOR disagreement 中补到完全相同的 row-local K。`oracle_union_pv`/`oracle_union_mass` 只在同一个 Avg/Max union 内选补充块，属于诊断上界。

主指标 `PV fill efficiency` 是策略补充块的 exact dense block-PV score 相对 union 内 oracle 的比例。它比 attention mass 更接近输出贡献，但仍不是最终3D任务精度。

## Sparsity 50%

| Strategy | PV fill效率 | PV union-oracle效率 | Mass fill效率 | Avg补块占比 | Oracle Avg占比 | 配额MAE |
|---|---:|---:|---:|---:|---:|---:|
| oracle_union_pv | 1.0000 | 1.0000 | 0.9692 | 0.652 | 0.652 | 0.000 |
| oracle_union_mass | 0.9103 | 0.9786 | 1.0000 | 0.767 | 0.652 | 0.217 |
| avg_fill | 0.8645 | 0.9710 | 0.9320 | 0.984 | 0.652 | 0.332 |
| current_fused_rank | 0.8294 | 0.9603 | 0.9317 | 0.485 | 0.652 | 0.269 |
| balanced_quota | 0.8210 | 0.9605 | 0.9171 | 0.455 | 0.652 | 0.282 |
| margin_quota | 0.8096 | 0.9579 | 0.9036 | 0.577 | 0.652 | 0.344 |
| margin_weighted_rank | 0.8058 | 0.9563 | 0.9060 | 0.574 | 0.652 | 0.357 |
| topmass_quota | 0.8016 | 0.9556 | 0.9049 | 0.361 | 0.652 | 0.351 |
| topmass_weighted_rank | 0.7951 | 0.9516 | 0.9064 | 0.351 | 0.652 | 0.363 |
| entropy_quota | 0.7662 | 0.9449 | 0.8745 | 0.262 | 0.652 | 0.436 |
| entropy_weighted_rank | 0.7514 | 0.9373 | 0.8663 | 0.248 | 0.652 | 0.450 |
| max_fill | 0.6646 | 0.9171 | 0.7810 | 0.000 | 0.652 | 0.652 |

## Sparsity 80%

| Strategy | PV fill效率 | PV union-oracle效率 | Mass fill效率 | Avg补块占比 | Oracle Avg占比 | 配额MAE |
|---|---:|---:|---:|---:|---:|---:|
| oracle_union_pv | 1.0000 | 1.0000 | 0.9709 | 0.689 | 0.689 | 0.000 |
| oracle_union_mass | 0.9258 | 0.9672 | 1.0000 | 0.816 | 0.689 | 0.176 |
| avg_fill | 0.8901 | 0.9499 | 0.9541 | 1.000 | 0.689 | 0.311 |
| current_fused_rank | 0.8161 | 0.9115 | 0.9182 | 0.506 | 0.689 | 0.260 |
| balanced_quota | 0.8108 | 0.9140 | 0.8977 | 0.474 | 0.689 | 0.265 |
| margin_quota | 0.8086 | 0.9154 | 0.8943 | 0.536 | 0.689 | 0.329 |
| margin_weighted_rank | 0.8033 | 0.9112 | 0.8988 | 0.540 | 0.689 | 0.347 |
| topmass_quota | 0.7824 | 0.8990 | 0.8731 | 0.367 | 0.689 | 0.352 |
| topmass_weighted_rank | 0.7618 | 0.8821 | 0.8702 | 0.352 | 0.689 | 0.379 |
| entropy_quota | 0.7468 | 0.8812 | 0.8436 | 0.275 | 0.689 | 0.438 |
| entropy_weighted_rank | 0.7229 | 0.8628 | 0.8336 | 0.258 | 0.689 | 0.466 |
| max_fill | 0.6287 | 0.8267 | 0.7368 | 0.000 | 0.689 | 0.689 |

## Sparsity 90%

| Strategy | PV fill效率 | PV union-oracle效率 | Mass fill效率 | Avg补块占比 | Oracle Avg占比 | 配额MAE |
|---|---:|---:|---:|---:|---:|---:|
| oracle_union_pv | 1.0000 | 1.0000 | 0.9727 | 0.724 | 0.724 | 0.000 |
| oracle_union_mass | 0.9383 | 0.9647 | 1.0000 | 0.840 | 0.724 | 0.164 |
| avg_fill | 0.9079 | 0.9442 | 0.9628 | 0.998 | 0.724 | 0.274 |
| margin_quota | 0.8105 | 0.8903 | 0.8866 | 0.534 | 0.724 | 0.335 |
| margin_weighted_rank | 0.8090 | 0.8870 | 0.8959 | 0.538 | 0.724 | 0.346 |
| current_fused_rank | 0.8086 | 0.8849 | 0.9055 | 0.497 | 0.724 | 0.296 |
| balanced_quota | 0.7959 | 0.8853 | 0.8800 | 0.452 | 0.724 | 0.316 |
| topmass_quota | 0.7642 | 0.8625 | 0.8517 | 0.351 | 0.724 | 0.401 |
| topmass_weighted_rank | 0.7509 | 0.8457 | 0.8527 | 0.346 | 0.724 | 0.420 |
| entropy_quota | 0.7319 | 0.8433 | 0.8259 | 0.266 | 0.724 | 0.482 |
| entropy_weighted_rank | 0.7183 | 0.8278 | 0.8226 | 0.262 | 0.724 | 0.498 |
| max_fill | 0.6214 | 0.7789 | 0.7261 | 0.000 | 0.724 | 0.724 |

## 判定规则

- 动态策略只有同时优于 `current_fused_rank` 的 PV fill efficiency，且不明显损害 mass，才进入 CO3D fast task gate。
- Stage-0 使用 Dense teacher，同最终部署不可等同；完整 task evaluation 才能形成论文精度结论。
- `avg_fill`/`max_fill` 是边界基线；`balanced_quota` 检验显式 50/50 是否优于当前隐式融合。
- entropy/margin/topmass 均为无训练、逐 row、可解释的 reliability；quota 是显式配额，weighted-rank 让配额隐式产生。
