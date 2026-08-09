from __future__ import annotations

import torch

from sparse_vggt.backends import fp16, sparge
from sparse_vggt.runtime import SparseAttentionRuntime, SparseBackend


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
) -> torch.Tensor:
    """Execute one backend without changing or interpreting the binary mask."""
    output_dtype = query.dtype
    query = query.contiguous().to(compute_dtype)
    key = key.contiguous().to(compute_dtype)
    value = value.contiguous().to(compute_dtype)
    scale = query.shape[-1] ** -0.5
    backend_start = runtime.start_event()

    if backend == "fp16_sparse":
        kernel_start = runtime.start_event()
        output = fp16.run(query, key, value, block_mask, scale=scale)
        runtime.end_event(layer_id, "attention_kernel", kernel_start)
    elif backend == "int8_fp16_sparse":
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
    else:
        raise ValueError(f"Unknown sparse backend: {backend}")

    runtime.end_event(layer_id, "backend_total", backend_start)
    return output.to(output_dtype)
