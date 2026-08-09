# Architecture

Sparse-VGGT keeps the upstream `vggt/` package intact and adds the research
implementation in `sparse_vggt/`. The integration layer only replaces the
forward methods of VGGT global-attention modules; the upstream aggregator,
heads, checkpoint keys, and cached-layer behavior remain unchanged.

```text
VGGT global attention
        |
        v
sparse_vggt.integration.attention
        |-- selector.py       pooled Q/K block scores
        |-- mask.py           binary mask + special-token policy
        |-- runtime.py        capture/replay, backend switch, profiling
        `-- backends/
             |-- fp16.py      Triton reference backend
             `-- sparge.py    INT8/FP16 and INT8/FP8 CUDA backends
```

## Stable boundaries

- `SparseAttentionConfig` contains experiment parameters and is immutable.
- `SparseAttentionRuntime` contains mutable per-model state. A runtime owns the
  24 layer-specific masks and is shared by every global-attention layer.
- `resolve_block_mask` is precision-independent. All numerical backends receive
  the same validated boolean tensor.
- Backends implement only numerical execution. They do not select blocks.
- `enable_sparse_global_attention` and `disable_sparse_global_attention` are the
  only supported model-mutation entry points.

## Token and mask layout

Patch queries are split into 128-token blocks. Patch and special keys are laid
out as `[all patch keys, all special keys]` and split into 64-token blocks.
Special-token key blocks are forced on. Special-token queries continue to use
dense PyTorch SDPA.

The mask shape is:

```text
[batch, heads, ceil(num_patch_queries / 128),
               ceil((num_patch_keys + num_special_keys) / 64)]
```

## Adding a backend

1. Add a module under `sparse_vggt/backends/`.
2. Give it the common `(query, key, value, block_mask, scale) -> output` API.
3. Register its name in `runtime.SPARSE_BACKENDS` and `backends.dispatch`.
4. Add a 100%-mask numerical test and a fixed-mask replay test.
5. Report kernel-only and backend-total latency separately.
