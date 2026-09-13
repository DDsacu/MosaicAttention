# DualCalib-2D: Spatial Partition, Dual Draft Maps, and Calibrated Proxy

## Scope

This document describes the **implemented SparseVGGT data path** that converts
frame-major patch tokens into a spatially structured ragged-2D layout, derives
Avg- and Max-pooled draft-attention maps, and fuses them into one calibrated
block-selection proxy. It distinguishes three objects that must not be
conflated:

1. a logical spatial region with capacity 128 tokens;
2. a physical sparse-attention block of shape Q128 x K64;
3. the final Boolean mask consumed by the sparse kernel.

The implementation calls the layout a *ragged-2D tiling*. More precisely, it
is a per-frame exact-cover partition into spatially connected, capacity-bounded
regions. The regions need not be axis-aligned rectangles.

## 1. End-to-end data flow

```text
global-attention input X
  -> QKV projection, Q/K normalization, and RoPE
  -> split special tokens from frame-major patch tokens
  -> build/cache a per-frame connected ragged-2D partition
  -> construct packing index, validity mask, and inverse index
  -> pool patch Q/K over logical Q128 regions
       |-> masked average descriptors -> Avg DraftMap
       `-> masked channel-wise maxima -> Max DraftMap
  -> lower each logical K128 score to two physical K64 columns
  -> compute rank, agreement, area, and input/head-context features
  -> frozen per-layer Conditional-Dual ridge scorer
  -> calibrated scalar proxy for every H x Q128 x K64 candidate
  -> exact all-head shared-budget selection with row-safety constraints
  -> append forced special-key columns
  -> sparse Q128 x K64 attention kernel
  -> inverse permutation back to frame-major patch order
  -> restore the original VGGT output-token order
```

The principal runtime call chain is:

```text
sparse_global_attention_forward()
  -> SparseAttentionRuntime.resolve_anemoi_ragged_2d_layout()
  -> predict_[native_]anemoi_ragged_dual_probabilities()
  -> expand_region_scores_to_k64()
  -> predict_calibrated_dual_scores()
       -> dual_rank_features()
       -> dual_sample_context()
       -> ConditionalDualCalibrator.predict()
  -> resolve_anemoi_ragged_2d_mask()
       -> build_patch_block_mask_with_total_keep()
  -> run_sparse_backend()
  -> AnemoiRagged2DLayout.unpack()
```

## 2. Notation and tensor shapes

Let:

- \(B\): batch size;
- \(F\): number of input frames;
- \(H_a\): number of attention heads;
- \(H_p,W_p\): patch-grid height and width of one frame;
- \(N_f=H_pW_p\): real patch tokens per frame;
- \(D\): attention head dimension;
- \(C_Q=128\): logical query-region capacity;
- \(C_K=64\): physical key-block capacity;
- \(R_f=\lceil N_f/C_Q\rceil\): logical regions per frame;
- \(R=F R_f\): logical regions over all frames;
- \(S\): number of physical K64 blocks containing special tokens.

The relevant shapes are:

| Object | Shape |
|---|---|
| Raster-order patch Q/K/V | \([B,H_a,FH_pW_p,D]\) |
| Packed patch Q/K/V | \([B,H_a,128R,D]\) |
| Avg/Max pooled Q or K descriptors | \([B,H_a,R,D]\) |
| Logical Avg/Max DraftMap | \([B,H_a,R,R]\) |
| Expanded physical patch score map | \([B,H_a,R,2R]\) |
| Calibrated patch proxy | \([B,H_a,R,2R]\) |
| Final kernel mask | \([B,H_a,R,2R+S]\) |

For example, a \(37\times37\) patch grid has \(N_f=1369\) and
\(R_f=\lceil1369/128\rceil=11\). With ten frames, \(R=110\), so each
logical DraftMap has shape \([B,H_a,110,110]\), while its physical patch
score map has shape \([B,H_a,110,220]\).

## 3. Spatially structured ragged-2D partition

### 3.1 Exact-cover constraints

For each frame \(f\), the Anemoi partitioner constructs regions
\(\{I_{f,r}\}_{r=1}^{R_f}\) over the raster patch indices
\(\Omega_f=\{0,\ldots,H_pW_p-1\}\), subject to

\[
\bigcup_{r=1}^{R_f} I_{f,r}=\Omega_f,
\qquad
I_{f,r}\cap I_{f,r'}=\varnothing\quad(r\ne r'),
\]

\[
1\le |I_{f,r}|\le128,
\qquad
R_f=\left\lceil\frac{H_pW_p}{128}\right\rceil.
\]

The construction balances region cardinalities, so the largest and smallest
regions differ by at most one token. Candidate partitions are built from
connected serpentine/band or compact regions and selected using a deterministic
shape objective involving perimeter, bounding-box waste, spatial moments, and
aspect distortion. The final implementation validates full coverage, absence
of duplicate assignments, nonempty regions, and the capacity bound.

Each frame is partitioned independently. Consequently, a region never crosses
a frame boundary. The same per-frame partition is offset by \(fH_pW_p\) and
reused for every frame because all frames entering one VGGT batch share the
post-preprocessing patch grid.

Implementation:

- `anemoi/layers/attention/mpa/ragged_2d.py::make_ragged_2d_partition`
  in the configured Anemoi checkout;
- `sparse_vggt/anemoi_ragged_2d.py::build_anemoi_ragged_2d_layout`.

### 3.2 Packing and inverse mapping

The adapter materializes a fixed-capacity index table

\[
P\in\{-1,0,\ldots,FH_pW_p-1\}^{R\times128}
\]

and a validity mask

\[
M^{valid}_{r\ell}=\mathbb{1}[P_{r\ell}\ge0].
\]

Real tokens occupy the first \(|I_r|\) slots of each row; unused slots are
padding. `packed_to_original` is the flattened \(P\), `slot_valid` is the
flattened \(M^{valid}\), and `original_to_packed` is obtained by scattering the
valid physical positions back to their original token indices.

For a tensor \(X\), packing is therefore

\[
X^{pack}_{r\ell}=
\begin{cases}
X_{P_{r\ell}}, & M^{valid}_{r\ell}=1,\\
0, & M^{valid}_{r\ell}=0,
\end{cases}
\]

and unpacking gathers `X_pack` with `original_to_packed`. The zero values in
invalid physical slots are storage placeholders; validity metadata prevents
them from participating in pooling or sparse attention.

The layout is cached by layout name, \(F,H_p,W_p\), and device in
`SparseAttentionRuntime`, so the host-side partition is not rebuilt at every
global-attention layer.

## 4. Avg/Max pooling and logical DraftMaps

Let \(I_i\) and \(J_j\) denote logical query and key regions. Both have
capacity 128 and follow the same spatial partition.

### 4.1 Average branch

The masked mean descriptors are

\[
\bar q_{hi}=\frac{1}{|I_i|}\sum_{t\in I_i}q_{ht},
\qquad
\bar k_{hj}=\frac{1}{|J_j|}\sum_{s\in J_j}k_{hs}.
\]

The denominator is the number of **real** tokens, not 128. The logical Avg
DraftMap is

\[
A^{avg}_{hij}=
\operatorname{softmax}_{j}
\left(\frac{\bar q_{hi}^{\mathsf T}\bar k_{hj}}{\sqrt D}\right).
\]

This branch summarizes the region's average descriptor and tends to emphasize
distributed, region-level agreement.

### 4.2 Max branch

The Max branch performs an elementwise maximum over tokens independently for
each feature channel:

\[
q^{max}_{hi,d}=\max_{t\in I_i}q_{ht,d},
\qquad
k^{max}_{hj,d}=\max_{s\in J_j}k_{hs,d}.
\]

Invalid slots are set to \(-\infty\) before reduction. The logical Max
DraftMap is

\[
A^{max}_{hij}=
\operatorname{softmax}_{j}
\left(\frac{(q^{max}_{hi})^{\mathsf T}k^{max}_{hj}}{\sqrt D}\right).
\]

The Max descriptor can retain sparse channel-wise activations that averaging
would attenuate. It is **not** the maximum dense QK logit in a block and is not
an upper bound on dense attention mass.

Both maps are computed in FP32 on the PyTorch reference path. The native
Anemoi path fuses packing-aware Q128/K64 Avg/Max pooling. Because the native
primitive first returns two K64 halves for each logical K128 region, the code
reconstructs the logical key descriptor by

\[
\bar k_j=
\frac{n_{j,0}\bar k_{j,0}+n_{j,1}\bar k_{j,1}}
     {n_{j,0}+n_{j,1}},
\qquad
k^{max}_j=\max(k^{max}_{j,0},k^{max}_{j,1}),
\]

where \(n_{j,0}\) and \(n_{j,1}\) are valid-token counts. It then evaluates
the two region-level DraftMaps with the native score kernel.

Implementation:

- PyTorch path: `_pool_regions()` and
  `predict_anemoi_ragged_dual_probabilities()`;
- native path: `predict_native_anemoi_ragged_dual_probabilities()` in
  `sparse_vggt/anemoi_ragged_2d.py`.

## 5. Lowering from logical K128 regions to physical K64 blocks

The sparse kernel consumes Q128 x K64 blocks, whereas the draft maps compare
Q128 regions with logical K128 regions. The implemented lowering repeats each
logical key-region score into its two adjacent physical K64 columns:

\[
\widetilde A^{b}_{hi,2j}
=\widetilde A^{b}_{hi,2j+1}
=A^{b}_{hij},
\qquad b\in\{avg,max\}.
\]

Thus

\[
A^b\in\mathbb{R}^{B\times H_a\times R\times R}
\longrightarrow
\widetilde A^b\in\mathbb{R}^{B\times H_a\times R\times2R}.
\]

This operation is implemented by `expand_region_scores_to_k64()` using
`repeat_interleave(2, dim=-1)`. The two halves initially receive identical
Avg/Max scores, but they have separate valid-token counts and become separate
candidates in the calibrated physical-block ranking.

No special-key score is predicted here. Special-key blocks are appended and
forced on later by the mask resolver.

### 5.1 Normalization after score duplication

The logical DraftMaps are row-normalized **before** lowering:

\[
\sum_{j=1}^{R}A^b_{hij}=1.
\]

`expand_region_scores_to_k64()` performs only score duplication. It does not
divide the copied scores by two and does not apply another softmax. If every
logical region has two nonempty K64 halves, then

\[
\sum_{j'=1}^{2R}\widetilde A^b_{hij'}=2.
\]

Therefore \(\widetilde A^b\) is a physical **score map derived from a
probability map**, not itself a normalized probability distribution. This
distinction affects entropy and top-mass statistics as described below.

### 5.2 Empty physical halves

A second K64 half is empty when its parent logical region contains at most 64
real tokens. The score is still duplicated into that column, but
`physical_k64_counts` assigns it a valid count of zero.

The current code handles such a column at three different stages:

1. `dual_rank_features()` still includes its finite duplicated score in the
   row/head ordinal ranks and supplies `area=0` as a separate feature;
2. `dual_sample_context()` excludes it from entropy, top-mass, and the final
   disagreement average through `selectable_k = key_valid_counts > 0`;
3. `resolve_anemoi_ragged_2d_mask()` replaces its calibrated proxy with
   \(-\infty\), so the production mask cannot select it.

Thus empty halves do not consume sparse-kernel budget, but they currently can
affect the block-feature rank coordinates of valid halves. This is an
implementation caveat rather than a desired mathematical property.

### 5.3 Why the current logical K partition is 128 rather than 64

The current adapter builds exactly one spatial partition with capacity 128:

```python
partition = builder(grid_height, grid_width, 128, include_adjacency=False)
```

Q and K are pooled over the same regions, producing a square logical DraftMap
\([B,H_a,R,R]\). The physical K64 layout is obtained only afterward by
splitting each packed 128-slot region into its first and second 64-slot halves.
This choice preserved three inherited contracts during the initial
integration:

1. one shared Q/K/V packing and one inverse permutation;
2. a square Anemoi region-level DraftMap;
3. the Q128 x K64 sparse-kernel interface without introducing separate Q and
   K spatial layouts.

It is therefore an implementation-compatibility choice, not evidence that a
K128 logical descriptor is intrinsically better for selection.

Anemoi's generic layout materializer accepts `logical_block=64` or 128, but
one invocation applies that choice to the complete visual layout. Simply
changing 128 to 64 would produce Q64/K64 regions. Retaining the current Q128
kernel rows while directly partitioning K into spatial K64 regions requires
two layouts:

\[
R_Q=F\left\lceil\frac{H_pW_p}{128}\right\rceil,
\qquad
R_K=F\left\lceil\frac{H_pW_p}{64}\right\rceil,
\]

and a rectangular DraftMap \([B,H_a,R_Q,R_K]\). It also requires separate Q
and K/V packing indices, validity counts, native packing support, and a newly
fitted calibrator.

Direct spatial K64 partitioning is nevertheless a well-motivated next
ablation. It would:

- produce an independently measured score for each physical K64 block;
- remove score duplication and the associated ordinal-rank tie bias;
- optimize the spatial compactness of each actual kernel block rather than
  splitting a larger region by packed position;
- avoid up to one surplus physical K64 block per frame because
  \(2\lceil N_f/128\rceil\ge\lceil N_f/64\rceil\).

The cost is approximately twice as many key descriptors and twice the
region-level draft QK GEMM work compared with the current \(R_Q\times R_Q\)
logical map. The downstream feature/proxy map is already
\(R_Q\times2R_Q\), so the main extra selector cost is in K pooling and draft
score generation, not necessarily in the calibrated feature tensor.

For the common \(37\times37\) grid, both layouts materialize 22 physical K64
blocks per frame:

\[
2\left\lceil\frac{1369}{128}\right\rceil
=\left\lceil\frac{1369}{64}\right\rceil=22.
\]

Consequently, direct K64 tiling would not reduce physical block count or total
padding for this shape. Its potential benefit would be better K-block spatial
semantics and nonduplicated proxy scores, which must be tested against its
higher draft-computation cost under the same effective token-pair budget.

## 6. Dual fusion: from two draft maps to one proxy

DualCalib does not independently select top-k blocks in the Avg and Max
branches and then take a set intersection or union. It preserves both
continuous draft maps until it constructs the calibrated proxy.

### 6.1 Seven block features

For every physical candidate \((h,i,j)\), the code forms the features **after
K128-to-K64 expansion**, on tensors of shape \([B,H_a,R,2R]\):

\[
f_{hij}=\left[
r^{avg,row}_{hij},
r^{max,row}_{hij},
r^{avg,head}_{hij},
r^{max,head}_{hij},
1-\left|r^{avg,row}_{hij}-r^{max,row}_{hij}\right|,
r^{avg,row}_{hij}r^{max,row}_{hij},
a_j
\right].
\]

Here:

- \(r^{b,row}\) is the percentile rank along K within one
  sample/head/query row;
- \(r^{b,head}\) is the empirical-CDF rank over all Q x K entries of one
  sample/head;
- \(1-|r^{avg,row}-r^{max,row}|\) encodes continuous branch agreement;
- \(r^{avg,row}r^{max,row}\) is large only when both branches rank a block
  highly;
- \(a_j=n_j/\max_k n_k\) is the physical K64 block's valid-area ratio.

All ranks lie in \([0,1]\), with larger values denoting higher relative draft
scores. Rank features reduce direct sensitivity to head-specific score scale
and softmax sharpness. They do not, by themselves, prove perfect calibration
across heads. The rank functions do not apply a new score softmax.

The precise rank rule is deterministic ordinal ranking. For a dimension of
length \(L>1\), ascending stable `argsort` assigns ordinals
\(0,\ldots,L-1\), followed by division by \(L-1\). Equal scores do **not**
receive an averaged ECDF rank. Stable sorting preserves their original tensor
order, so the earlier member of a tie receives the smaller rank. In
particular, two K64 columns copied from the same K128 region receive distinct
ordinal ranks even when their scores and valid areas are otherwise identical.

### 6.2 Eleven input/head-context features

The context vector for a sample and attention head is

\[
c_h=[F',H',W',A',q_{fill},k_{fill},
E_{avg},E_{max},D_{rank},T_{avg},T_{max}],
\]

with the exact implementation-level definitions

\[
F'=\frac{\log(1+F)}{\log129},\quad
H'=\min(H_p/64,1),\quad
W'=\min(W_p/64,1),\quad
A'=\tanh\!\left(\log\frac{W_p}{H_p}\right).
\]

`q_fill` is the mean valid-token count of active Q regions divided by 128;
`k_fill` is the mean valid-token count of selectable K blocks divided by 64.
\(E_{avg}\) and \(E_{max}\) are computed on the **expanded physical map**.
For entropy only, empty columns are zeroed and every row is explicitly
renormalized over nonempty K64 columns before evaluating

\[
E_b=-\frac{1}{\log K_{valid}}
\sum_{j\in\mathcal K_{valid}}p^b_j\log p^b_j,
\qquad
p^b_j=\frac{\widetilde A^b_j}
{\sum_{k\in\mathcal K_{valid}}\widetilde A^b_k}.
\]

\(D_{rank}\) is also computed on the expanded physical map: empty columns are
first set to \(-\infty\), Avg/Max row ordinal ranks are computed, and the mean
absolute rank difference is accumulated only over valid candidates.

\(T_{avg}\) and \(T_{max}\) use the top
\(\max(1,\lceil0.1K_{valid}\rceil)\) nonempty K64 columns per row. The current
implementation sums their duplicated scores **without** renormalizing the
expanded row. Consequently these features are top-score sums, not strict
probability masses, and can exceed 1. Their current names
`avg_top10_mass`/`max_top10_mass` are historical.

Padding and forced special-key columns are excluded from these distribution
statistics.

### 6.3 Conditional ridge scorer

Each calibrated layer loads one frozen `ConditionalDualCalibrator` and
predicts

\[
\hat y_{hij}
=w_f^{\mathsf T}f_{hij}
+w_c^{\mathsf T}c_h
+f_{hij}^{\mathsf T}Wc_h^{dyn}
+\beta_h+b,
\]

where

\[
c_h^{dyn}=[E_{avg},E_{max},D_{rank},T_{avg},T_{max}].
\]

The four terms respectively represent a base block-feature model, a
sample/head context offset, block-by-distribution interactions, and a learned
head identity bias; \(b\) is the layer-level intercept. With 7 block features,
11 context features, 5 interacting context features, and 16 heads, the VGGT
design has \(7+11+7\times5+16=69\) coefficients plus the intercept.

The context-only term is constant across blocks within one head and therefore
cannot change within-head order. The five distribution statistics vary by
head and can shift one head relative to another. In contrast, the first six
static values are shared by every head in a sample, so their additive terms
shift **all** candidates equally and cancel even in all-head global ranking.
They can affect the mask only through a block/head interaction.

The implementation now also accepts an opt-in all-context interaction
\(f_{hij}^{\mathsf T}Wc_h\), giving
\(7+11+7\times11+16=111\) coefficients. This preserves backward compatibility:
profiles without explicit interaction metadata still use the 69-dimensional
dynamic-only design. Clean held-out ablation found only a 0.085% macro
relative-L2 improvement from the 111-dimensional form, with opposite trends
across frame counts and grids; it is therefore an experimental extension, not
the frozen paper method. Section 13 records the resulting formal-method
recommendation.

The returned \(\hat y\) is a **selection priority (proxy utility)**. It is not
an attention probability, is not row-normalized, and need not lie in
\([0,1]\). The inference implementation evaluates the four terms separately
instead of materializing a \([B,H_a,Q,K,69]\) design tensor.

## 7. Offline teacher calibration

The frozen scorer is fitted offline. VGGT and its prediction heads remain
frozen. For a physical K64 block \(J_j\), the dense-PV teacher utility is

\[
u_{hij}=
\frac{1}{|I_i|}
\sum_{t\in I_i}
\left\|
\sum_{s\in J_j}A^{dense}_{hts}V_{hs}
\right\|_2,
\]

where

\[
A^{dense}_{hts}=
\operatorname{softmax}_{s}
\left(\frac{q_{ht}^{\mathsf T}k_{hs}}{\sqrt D}\right).
\]

The dense softmax denominator includes all valid keys in the captured global
attention. The teacher therefore measures the norm of a block's actual
contribution to the dense attention output, rather than attention mass alone.

All eligible head x query-region x physical-key-block utilities in a sample
are converted jointly to global percentile ranks:

\[
y_{hij}=\operatorname{GlobalRank}(u_{hij}).
\]

The conditional model is fitted by ridge regression:

\[
\theta^*=\arg\min_{\theta}
\sum_n\left(g_{\theta}(f_n,c_n,h_n)-y_n\right)^2
+\lambda\|\theta\|_2^2.
\]

Only the frozen coefficients and context-normalization statistics are
serialized. Dense Q/K/V and teacher utilities are not required at inference.

Relevant fitting code:

- teacher utility: `evaluation/analyze_ragged_2d_layout_oracle.py::_score_blocks`;
- global target rank and ridge fit:
  `sparse_vggt/dynamic_dual_calibration.py`;
- experiment driver: `evaluation/analyze_dynamic_dual_selector.py`.

## 8. Proxy-to-mask conversion

`resolve_anemoi_ragged_2d_mask()` converts the calibrated proxy into the
kernel mask under the following constraints:

1. obtain the selected/total pair budget corresponding to the stable
   frame-major Q128/K64 layout for the same layer;
2. mask physically empty K64 halves with \(-\infty\);
3. reserve all special-key blocks for every active patch-query row;
4. reserve at least one selectable patch-key block per head/query row;
5. rank all remaining valid candidates jointly over head x query x key and
   retain the exact remaining budget;
6. validate the Boolean mask shape and record reference and realized budgets.

For `selection_scope="all_heads_global_safe"`, the exact total budget is
shared across heads, but row safety prevents any head/query row from losing all
patch keys. The result retains shape \([B,H_a,R,2R+S]\), as required by the
Q128/K64 backend.

Special queries are not processed by this sparse mask: they use dense scaled
dot-product attention. Patch queries use sparse attention over packed patch
keys plus forced special keys. After the sparse kernel, patch outputs are
unpacked and reassembled with the special-query outputs in the original VGGT
token order.

## 9. Code map

| Responsibility | Current implementation |
|---|---|
| Load Anemoi partitioner and build layout | `sparse_vggt/anemoi_ragged_2d.py` |
| Partition algorithm | `${SPARSEVGGT_ANEMOI_ROOT}/anemoi/layers/attention/mpa/ragged_2d.py` |
| Pack, valid mask, inverse permutation | `AnemoiRagged2DLayout.pack/unpack` |
| Masked Avg/Max pooling and draft maps | `predict_anemoi_ragged_dual_probabilities` |
| Native fused pooling/draft scoring | `predict_native_anemoi_ragged_dual_probabilities` |
| K128-to-K64 score lowering | `sparse_vggt/anemoi_ragged_2d_inference.py::expand_region_scores_to_k64` |
| Seven block features | `sparse_vggt/dual_oracle_calibration.py::dual_rank_features` |
| Eleven context features | `sparse_vggt/dynamic_dual_calibration.py::dual_sample_context` |
| Frozen conditional scorer | `ConditionalDualCalibrator.predict` |
| Exact physical mask resolution | `resolve_anemoi_ragged_2d_mask` |
| Safe cross-head exact Top-K | `sparse_vggt/mask.py::_build_all_heads_global_mask*` |
| Runtime integration | `sparse_vggt/integration/attention.py::sparse_global_attention_forward` |
| Layout cache | `sparse_vggt/runtime.py::resolve_anemoi_ragged_2d_layout` |
| Profile loading and layer patching | `sparse_vggt/integration/vggt.py::enable_sparse_global_attention` |

## 10. Scientific boundaries and current implementation caveats

- **Opt-in execution.** The path is entered only when
  `token_layout="anemoi_ragged_2d_calibrated"` and the current layer has a
  calibrator in the loaded profile. A profile containing L12--L15 therefore
  applies ragged-2D DualCalib only to those four layers; an All-24 profile is
  required to apply it to all 24 global-attention layers.

- **Draft maps are approximations.** Avg/Max descriptor attention is not an
  algebraic aggregation of dense token-level attention. Its utility is an
  empirically calibrated proxy.

- **Cross-head comparability is learned, not guaranteed.** Row/head ranks,
  head identity, and a sample-global teacher target are designed to make the
  proxy suitable for shared-budget ranking. They do not constitute a proof
  that all residual cross-head calibration error is removed.

- **Logical and physical sparsity differ.** Padding, unequal K64 valid counts,
  forced special blocks, and the one-block-per-row safety rule mean that a
  nominal or Boolean physical sparsity should not be interpreted as an exact
  real-token-pair reduction. Reference effective budget and realized physical
  occupancy must both be reported.

- **Duplicated-half rank ties.** K128-to-K64 lowering duplicates the initial
  draft score for the two halves. Current percentile ranks use deterministic
  ordinal tie handling rather than a tie-averaged rank. The first physical
  half therefore receives a smaller rank than the second under an exact tie.
  The K64 valid-area feature can legitimately distinguish unequal halves, but
  tensor order should not distinguish otherwise identical halves. A strict
  calibration ablation should replace this with tie-averaged ranks or compute
  logical ranks before expansion and copy those ranks.

- **Offline-driver compatibility.** The current inference scorer receives
  patch K64 columns only; forced special columns are appended after scoring.
  Some historical calibration diagnostics appended `-inf` sentinel columns
  for special blocks before rank-feature construction. Because ranks depend on
  the candidate set, a frozen profile should be paired with the exact feature
  construction protocol used to fit it, or refitted with production-identical
  patch-only features before making a final methodological claim.

- **Backend precision is orthogonal to selection.** The same calibrated
  Boolean mask can be dispatched to a supported FP16 or INT8-QK/FP8-PV sparse
  backend. The selector equations above describe mask construction, not the
  numerical precision used by the sparse attention kernel.

## 11. Compact mathematical summary

The implemented method can be summarized as

\[
\{Q_f,K_f\}_{f=1}^{F}
\xrightarrow{\text{connected ragged-2D partition}}
\{\bar Q,\bar K,Q^{max},K^{max}\}
\xrightarrow{\text{scaled dot product + row softmax}}
\{A^{avg},A^{max}\}
\]

\[
\xrightarrow{K128\rightarrow2\times K64}
\{\widetilde A^{avg},\widetilde A^{max}\}
\xrightarrow{\text{rank/area/context features}}
\hat Y
\xrightarrow{\text{safe exact all-head budget}}
M^{binary}.
\]

The methodological role of DualCalib is therefore not to modify attention
values directly. It learns an inference-visible, input-conditioned ranking
function that maps two low-resolution spatial draft maps to the fixed-budget
physical block mask used by sparse global attention.

## 12. Method provenance and MosaicAttention novelty boundary

This section separates **upstream mechanisms reused from DraftAttention or
Anemoi** from **project-specific MosaicAttention contributions**. It is a code
provenance and method-design boundary, not a claim that the latter components
are globally novel with respect to all published literature. A complete paper
claim still requires a dedicated related-work search.

### 12.1 Directly inherited or adapted upstream mechanisms

| Mechanism in the current pipeline | Provenance | Appropriate paper treatment |
|---|---|---|
| Low-resolution Q/K attention used to guide full-resolution sparse attention | DraftAttention | Cite as the draft-guidance principle; do not claim it as MosaicAttention novelty. |
| Per-frame spatial reasoning before sparse attention | DraftAttention and Anemoi | Cite upstream; MosaicAttention applies it to multi-view 3D tokens. |
| Connected ragged-2D exact-cover partition | Anemoi `make_ragged_2d_partition()` | Explicitly state that the partition algorithm is adopted from Anemoi. |
| Packing indices, valid-token metadata, inverse permutation, and cached device layout | Anemoi runtime design, with a SparseVGGT adapter | Treat as adapted layout infrastructure. |
| Mean-pooled DraftMap | DraftAttention/Anemoi | Not a standalone MosaicAttention contribution. |
| Max-pooled Q/K descriptors and native Mean/MaxPool DraftMap scoring | Anemoi MaxPool routing | Cite Anemoi; the existence of the Max branch is not the novelty. |
| Q128/K64 compact route representation and mixed-precision sparse mainloop | Anemoi | Treat as the execution substrate. |
| INT8 Q/K preparation, FP8 V path, compact block lists, valid-count masking, and native output assembly | Anemoi CUDA backend | Report as an adopted backend unless discussing separately authored kernel extensions. |
| Generic block Top-K, ridge regression, percentile rank, and ECDF operations | standard techniques | These primitives are not individually novel. |

DraftAttention introduced the general idea of reshaping visual tokens into
frame-wise feature maps, spatially downsampling Q/K, and using the resulting
low-resolution attention to guide structured full-resolution sparse
attention. Anemoi operationalized this family of ideas with compact ragged-2D
partitions, native Mean/MaxPool routing, mixed-precision route construction,
and optimized GPU execution. The current SparseVGGT code loads Anemoi's
partition implementation directly and calls its native pooling, packing, and
attention operators through adapters.

References:

- [DraftAttention paper](https://arxiv.org/abs/2505.14708)
- [DraftAttention reference implementation](https://github.com/shawnricecake/draft-attention)
- [Anemoi repository](https://github.com/evg-project/evg)

### 12.2 Project-specific MosaicAttention method design

The defensible MosaicAttention contribution is not “2D pooling” itself. It is
the task-aware, calibrated resource-allocation layer built **on top of** the
spatial draft representation and sparse executor:

1. **Downstream-task sensitivity allocation across layers.** Each global
   layer is perturbed while the other layers remain dense, and the resulting
   degradation in a frozen 3D prediction target is used to allocate a fixed
   network-wide sparsity budget. Anemoi accepts layer sparsity overrides, but
   it does not provide this VGGT downstream-sensitivity estimator or the
   resulting constrained nonuniform schedule.

2. **Dual-map calibration rather than a fixed Mean/Max blend.** Anemoi exposes
   a scalar `maxpool_weight` for Mean/MaxPool routing. MosaicAttention retains
   the Avg and Max DraftMaps separately, converts them into row/head rank,
   agreement, joint-rank, and valid-area features, and learns their conditional
   fusion. Therefore the proposed component is **DualCalib**, not MaxPool.

3. **Dense-PV utility supervision.** The calibration target measures each
   physical K64 block's contribution to the dense attention output and ranks
   eligible candidates jointly. This target is closer to output preservation
   than raw pooled-QK probability or attention mass alone.

4. **Input- and head-conditioned proxy.** The frozen per-layer scorer combines
   block features with head-varying DraftMap entropy, Avg/Max rank disagreement,
   top-score statistics, their interactions, and head identity. Frame/grid/fill
   metadata are present in the serialized context but their additive terms are
   ranking-invariant; all-static interactions remain an evaluated extension,
   not a confirmed component of the formal method. The established dynamic
   terms make fusion conditional on the observed attention distribution rather
   than a single global Avg/Max coefficient.

5. **Cross-head shared budget with a safety constraint.** Anemoi's generic
   `route_probability()` sorts candidates separately inside each head.
   MosaicAttention ranks calibrated candidates jointly across heads and query
   rows, while reserving at least one selectable patch block for every active
   head/query row. This permits compute to move between heads without creating
   empty attention rows.

6. **Reference-budget-preserving ragged lowering.** MosaicAttention maps the
   logical K128 DraftMap to physical K64 candidates, excludes invalid halves,
   forces special-token blocks, and matches the stable layout's exact budget.
   This is the compatibility layer that makes layout comparisons meaningful
   for VGGT rather than silently changing the amount of retained work.

7. **Multi-view 3D integration.** The method preserves VGGT's special-token
   semantics, frame-major output contract, frozen backbone, and camera/depth/
   point prediction interfaces while sparsifying global attention. This is an
   application and systems contribution when supported by matched multi-task
   evidence; it should not be presented as a new sparse CUDA primitive.

### 12.3 Engineering contributions that should be separated from method novelty

The SM89 Q128 x K64 D64 specialization (`57ace0b`) was added to the Anemoi
kernel family for VGGT's head dimension. SparseVGGT also adds adapter-level
packing, lifetime management, route conversion, profiling, and numerical
gates. These are valid **system implementation contributions**, but most reuse
Anemoi's kernel architecture and mixed-precision arithmetic. They should be
described separately from the DualCalib selector contribution.

Likewise, using INT8-QK/FP8-PV or future FP4 execution is not, by itself, a
MosaicAttention algorithmic novelty because the precision cells and native
execution strategy come from Anemoi. The project-specific point is that the
MosaicAttention mask and allocation policy can drive those executors while
preserving the intended task budget.

### 12.4 Claims that the paper should avoid

The current evidence does not support the following statements:

- “MosaicAttention introduces 2D Draft Attention.”
- “MosaicAttention introduces Avg/Max pooling for sparse attention.”
- “MosaicAttention introduces the INT8/FP8 sparse-attention kernel.”
- “DualCalib is training-free.” It freezes the backbone and requires no
  end-to-end fine-tuning, but it does fit a post-training ridge calibrator using
  dense-teacher samples.
- “All-head scores are mathematically calibrated.” Cross-head comparability is
  an empirical objective encouraged by global-rank supervision, rank features,
  and head conditioning; it is not a formal guarantee.
- “Layer sparsity is dynamically allocated at inference.” The main evaluated
  sensitivity schedule is frozen unless the separately implemented dynamic
  layer-budget path is explicitly enabled and evaluated.

### 12.5 Recommended paper-level formulation

A scientifically defensible one-sentence description is:

> MosaicAttention builds on spatial Draft Attention and Anemoi's ragged
> mixed-precision executor, and contributes a downstream-task-aware calibrated
> allocation framework that distributes a fixed sparse-attention budget across
> layers, heads, and physical blocks in multi-view 3D transformers.

In compact form, the division of responsibility is

\[
\underbrace{(A^{avg},A^{max},\text{ragged layout},\text{CUDA executor})}
_{\text{DraftAttention/Anemoi substrate}}
\xrightarrow{\text{MosaicAttention}}
\underbrace{(\hat Y,\;b_{layer},\;M^{safe})}
_{\text{task-calibrated layer/head/block allocation}}.
\]

This framing keeps the strongest project contribution clear: MosaicAttention
does not claim ownership of the spatial draft or kernel substrate; it learns
which interactions deserve a limited compute budget for downstream 3D tasks
and lowers that decision into the inherited high-performance executor.

## 13. Method-overview visual language for block and context features

The method overview should visually distinguish **local candidate evidence**
from **global input/head conditioning**. This follows a recurring convention in
strong architecture figures: DraftAttention represents sparse decisions with
low-resolution attention maps, DynamicViT separates local token evidence from
aggregated global evidence, Squeeze-and-Excitation depicts global statistics as
a compressed descriptor, and FiLM injects context through a side branch that
modulates the main feature stream.

References for visual grammar:

- [DraftAttention](https://arxiv.org/abs/2505.14708): low-resolution attention
  maps as sparse-attention guidance;
- [DynamicViT](https://arxiv.org/abs/2106.02034): local/global evidence for
  dynamic selection;
- [Squeeze-and-Excitation Networks](https://openaccess.thecvf.com/content_cvpr_2018/html/Hu_Squeeze-and-Excitation_Networks_CVPR_2018_paper.html):
  whole-map squeeze into a compact descriptor;
- [FiLM](https://arxiv.org/abs/1709.07871): a context branch entering a main
  computation block as conditioning.

### 13.1 Recommended block-feature icon

Use a **small attention heatmap with one query-key cell highlighted and
magnified**. Place a cyan Avg map and a magenta Max map behind or beside it,
then point both to a short seven-segment feature bar.

```text
 Avg map      Max map          highlighted (h,i,j)       7-D bar
 [heatmap]    [heatmap]   ->       [■]              ->  [|||||||]
```

This icon is semantically accurate because \(f_{hij}\) describes one
head/query-block/key-block **interaction**, not one image patch. A crop icon by
itself would incorrectly suggest that the feature belongs only to a spatial
region.

Recommended text:

```text
Local Block Evidence
Avg/Max ranks · agreement · valid area
f_hij in R^7
```

For a compact figure, use only:

```text
Block Evidence
ranks · agreement · area
```

### 13.2 Recommended context-feature icon

Use one composite icon containing a **stack of input frames** and a **small
distribution curve or histogram over the complete DraftMap**, with a head
badge `h`. The frame stack denotes \(F,H_p,W_p\) and fill ratios; the
histogram denotes entropy, branch disagreement, and top-score concentration.

```text
 [stacked frames] + [distribution curve] + h  ->  [11-D context bar]
```

Recommended text:

```text
Input–Head Context
geometry & occupancy · entropy · disagreement · top-mass
c_h in R^11
```

For a compact figure, use:

```text
Global Context
geometry · fill · DraftMap statistics
```

`Input–Head Context` is more precise than `Global Feature`: the first six
dimensions are sample geometry/occupancy metadata, whereas the last five are
head-specific distribution statistics. A globe icon should be avoided because
it can be confused with VGGT global attention rather than statistical context.

### 13.3 Recommended fusion graphic

Arrange block evidence on the main horizontal path and inject context from
above or below into a rounded `Conditional Calibration` box, following the
conditioning grammar used by FiLM:

```text
Avg/Max DraftMaps -> Local Block Evidence -------> [Conditional Calibration]
                                                        |
Input + full-map stats -> Input–Head Context -----------+
                                                        |
                                                        v
                                               Utility Proxy y_hat_hij
```

The fusion box should contain either

\[
\hat y_{hij}=g_{\theta}(f_{hij},c_h,h)
\]

or the shorter label

```text
Context-conditioned ridge scorer
```

The output icon should be a single calibrated proxy heatmap, not another
softmax symbol, because \(\hat y\) is an unnormalized ranking score.

### 13.4 Suggested color and shape system

| Semantic object | Suggested encoding |
|---|---|
| Avg branch | cyan/blue, smooth heatmap |
| Max branch | magenta/coral, sparse high-intensity cells |
| Local block evidence | violet outline and magnifier |
| Input/head context | amber side branch and summary bars |
| Calibrated proxy | teal heatmap |
| Binary selected blocks | dark teal squares; omitted blocks light gray |

Use the same shape for the Avg and Max maps so color indicates branch identity
rather than a change in tensor type. Use a different rounded container for
context to indicate conditioning rather than concatenation in the visual
layout. Avoid neural-network, brain, light-bulb, gear, or generic AI icons;
they do not encode any variable in the method.

### 13.5 Recommended camera-ready wording

The cleanest labels for the overview figure are:

```text
Spatial Dual DraftMaps
        |
        +--> Local Block Evidence
        |    Avg/Max ranks · agreement · valid area
        |
        `--> Input–Head Context
             geometry & occupancy · distribution statistics
                         |
                         v
                Conditional Dual Calibration
                         |
                         v
                Calibrated Block Utility Proxy
```

This wording is preferable to `Block Features + Context Features -> MLP`
because it states the scientific role of each object and does not incorrectly
describe the implemented ridge scorer as a neural network.

## 14. Formal-method recommendation after clean feature ablation

This section supersedes feature-selection recommendations inferred from the
older overlapping development split. The new evidence uses a calibration pool
with zero sequence overlap with the formal CO3Dv2 seen test: 18 fit sequences
and 10 held-out validation sequences, each evaluated at F4/F8/F10/F16 on
L12--L15. Every variant is retrained and matched to the same per-sample
effective token-pair budget.

### 14.1 Frozen method corresponding to current paper results

The task results already reported for CO3Dv2 and Re10K use the backward-
compatible 69-dimensional scorer:

\[
\hat y_{hij}=w_f^{\mathsf T}f_{hij}
+w_c^{\mathsf T}c_h
+f_{hij}^{\mathsf T}Wc_h^{dyn}
+\beta_h+b,
\]

\[
c_h^{dyn}=[E_{avg},E_{max},D_{rank},T_{avg},T_{max}].
\]

This profile should remain the formal configuration for those existing task
numbers. Enabling all-static interactions would define a different method and
requires a newly frozen profile and task evaluation.

### 14.2 Components supported by the clean ablation

The following components have the strongest evidence and should remain in the
formal method description:

- both Avg and Max DraftMaps: Avg-only and Max-only increase macro relative-L2
  by 11.65% and 201.43%, respectively;
- learned head identity/calibration: removing it increases relative-L2 by
  7.46% and degrades all four layers;
- `avg_row_rank`, `max_row_rank`, `rank_product`, and `valid_area`: their LOFO
  changes are consistently nonnegative across L12--L15;
- dynamic distribution context as a group: removing it increases relative-L2
  by 3.86%, while removing only its interactions increases it by 0.78%;
- `rank_disagreement`: the most consistent individual dynamic-context signal;
- head ECDF features: important for global rank/IoU and particular layers,
  although their relative-L2 contribution is layer-dependent.

The appropriate claim is therefore that DualCalib learns a head-conditioned,
distribution-conditioned fusion of complementary Avg/Max ranks. The evidence
does not show that every scalar feature contributes independently.

### 14.3 Candidate simplifications, not yet frozen changes

- `agreement = 1-|r^{avg,row}-r^{max,row}|` is deterministically derived from
  the two row ranks, and deleting it improves macro relative-L2 by 0.12%. It is
  the first feature to test for removal in an independent meta/task gate.
- Individual entropy and top-score statistics have small, mixed LOFO effects,
  but the full dynamic-context group is useful. They must be pruned as a
  preregistered group or with a separate meta split, not from isolated LOFO
  signs.
- Head ECDF utility varies strongly by layer. A per-layer feature set is a
  plausible later compression, but the current shared feature definition
  should not be changed from proxy evidence alone.

The older suggestions to remove `max_head_ecdf` or all interactions are no
longer supported: on the clean split those removals increase macro relative-L2
by 0.58% and 0.90%, respectively.

### 14.4 Static context is not yet part of the formal contribution

Let

\[
c_h^{static}=[F',H',W',A',q_{fill},k_{fill}].
\]

Allowing \(f_{hij}^{\mathsf T}W_{static}c_h^{static}\) changes the effective
design from 69 to 111 columns. Against the strict dynamic-only control, its
overall macro relative-L2 improves by only 0.085%:

| Validation subset | All-context L2 | Dynamic-only L2 | Dynamic-only vs. all |
|---|---:|---:|---:|
| All | **0.085642** | 0.085715 | +0.085% |
| F4 | **0.10841** | 0.11019 | +1.65% |
| F8 | **0.08950** | 0.08982 | +0.35% |
| F10 | 0.08161 | **0.08143** | -0.22% |
| F16 | 0.07916 | **0.07862** | -0.68% |
| 21x37 | **0.08851** | 0.08948 | +1.09% |
| 37x37 | 0.08484 | **0.08465** | -0.22% |

The apparent gain is concentrated in short or non-square inputs and reverses
on longer or square inputs. Moreover, held-out `grid_width` is always 37, and
`query_fill`/`key_fill` are nearly collinear in the current ragged layout.
Their individual zero LOFO effects therefore mean **not identifiable under the
current data**, not proven useless.

Consequently, the paper should not claim that frame/grid/aspect/fill features
are individually validated components. Before promoting static conditioning,
calibration data must add test-disjoint portrait and varying-width grids such
as 37x20 and 20x37, use an independent meta split to freeze the choice, and
only then run the formal task test once.

Full tables, per-layer/per-frame/per-grid summaries, raw JSON files, logs, and
the reproduction script are in
[`results/dual_calibrator_feature_ablation/REPORT.md`](dual_calibrator_feature_ablation/REPORT.md).
