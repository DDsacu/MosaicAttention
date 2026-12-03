from __future__ import annotations

from typing import Any

import torch

from mosaicattn.backends import fp16, sparge
from mosaicattn.runtime import SparseAttentionRuntime, SparseBackend


def run_sparse_backend(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_mask: torch.Tensor,
    *,
    backend: SparseBackend,
    layer_id: int,
    runtime: SparseAttentionRuntime,
    compute_dtype: torch.dtype = torch.float16,
    query_valid_mask: torch.Tensor | None = None,
    key_valid_mask: torch.Tensor | None = None,
    key_valid_counts: torch.Tensor | None = None,
    precision_scores: torch.Tensor | None = None,
    forced_k_blocks: torch.Tensor | None = None,
    backend_prepared: Any | None = None,
) -> torch.Tensor:
    """Execute one backend without changing or interpreting the binary mask."""
    backend_start = runtime.start_event()
    output_dtype = query.dtype
    if backend == "anemoi_sm120_nvfp4_int8_fp8_sparse":
        if precision_scores is None or forced_k_blocks is None or backend_prepared is None:
            raise ValueError(
                "native SM120 mixed backend requires prepared operands, scores, and forced blocks"
            )
        from mosaicattn.backends import anemoi_sm120

        output = anemoi_sm120.run(
            block_mask,
            precision_scores=precision_scores,
            forced_k_blocks=forced_k_blocks,
            fp8_fraction=runtime.mixed_fp8_fraction,
            policy=runtime.mixed_precision_policy,
            seed=runtime.mixed_precision_seed + layer_id,
            layer_id=layer_id,
            runtime=runtime,
            prepared=backend_prepared,
        )
        runtime.end_event(layer_id, "backend_total", backend_start)
        return output.to(output_dtype)
    query = query.contiguous().to(compute_dtype)
    key = key.contiguous().to(compute_dtype)
    value = value.contiguous().to(compute_dtype)
    scale = query.shape[-1] ** -0.5

    if backend == "fp16_sparse":
        kernel_start = runtime.start_event()
        output = fp16.run(
            query,
            key,
            value,
            block_mask,
            scale=scale,
            query_valid_mask=query_valid_mask,
            key_valid_mask=key_valid_mask,
        )
        runtime.end_event(
            layer_id, "backend_native", kernel_start, aliases=("attention_kernel",)
        )
    elif backend == "int8_fp16_sparse":
        if query_valid_mask is not None or key_valid_mask is not None:
            raise ValueError("INT8 sparse backends do not yet support internal valid-token masks")
        output = sparge.run(
            query,
            key,
            value,
            block_mask,
            scale=scale,
            fp8_value=False,
            layer_id=layer_id,
            runtime=runtime,
        )
    elif backend == "int8_fp8_sparse":
        if query_valid_mask is not None or key_valid_mask is not None:
            raise ValueError("INT8 sparse backends do not yet support internal valid-token masks")
        output = sparge.run(
            query,
            key,
            value,
            block_mask,
            scale=scale,
            fp8_value=True,
            layer_id=layer_id,
            runtime=runtime,
        )
    elif backend in (
        "evg_d64_fp16_sparse",
        "evg_d64_int8_fp8_sparse",
        "evg_d64_mixed_sparse",
    ):
        supports_ragged_counts = (
            backend == "evg_d64_int8_fp8_sparse" and key_valid_counts is not None
        )
        if (query_valid_mask is not None or key_valid_mask is not None) and not supports_ragged_counts:
            raise ValueError(
                "The first EVG D64 adapter supports tail padding only, not "
                "internal valid-token masks"
            )
        # Lazy import keeps all stable MosaicAttention backends independent of the
        # external EVG worktree and its compiled extension.
        from mosaicattn.backends import evg_d64

        mode = {
            "evg_d64_fp16_sparse": "fp16",
            "evg_d64_int8_fp8_sparse": "int8_fp8",
            "evg_d64_mixed_sparse": "mixed",
        }[backend]
        output = evg_d64.run(
            query,
            key,
            value,
            block_mask,
            mode=mode,
            layer_id=layer_id,
            runtime=runtime,
            valid_k_counts=key_valid_counts,
        )
    elif backend == "fake_fp8_fp4_sparse":
        if precision_scores is None or forced_k_blocks is None:
            raise ValueError("fake FP8/FP4 backend requires importance and forced-block metadata")
        from mosaicattn.backends import fake_fp8_fp4

        output, stats = fake_fp8_fp4.run(
            query,
            key,
            value,
            block_mask,
            precision_scores=precision_scores,
            forced_k_blocks=forced_k_blocks,
            fp8_fraction=runtime.fake_fp8_fraction,
            policy=runtime.fake_precision_policy,
            seed=runtime.fake_precision_seed + layer_id,
            scale=scale,
            query_valid_mask=query_valid_mask,
            key_valid_mask=key_valid_mask,
        )
        runtime.precision_route_stats[layer_id] = stats
    else:
        raise ValueError(f"Unknown sparse backend: {backend}")

    runtime.end_event(layer_id, "backend_total", backend_start)
    return output.to(output_dtype)
