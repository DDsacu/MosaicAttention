"""FP16 block-sparse attention reference kernel.

The Triton implementation uses online softmax and consumes an explicit boolean
mask, allowing the exact mask to be shared with quantized CUDA backends.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

Q_BLOCK_SIZE = 128
K_BLOCK_SIZE = 64


@triton.jit
def _forward(
    query,
    key,
    value,
    block_mask,
    output,
    query_valid,
    key_valid,
    stride_qb,
    stride_qh,
    stride_qt,
    stride_kb,
    stride_kh,
    stride_kt,
    stride_vb,
    stride_vh,
    stride_vt,
    stride_mb,
    stride_mh,
    stride_mq,
    stride_mk,
    stride_ob,
    stride_oh,
    stride_ot,
    query_len,
    key_len,
    softmax_scale,
    HEAD_DIM: tl.constexpr,
    Q_BLOCK: tl.constexpr,
    K_BLOCK: tl.constexpr,
    HAS_QUERY_VALID: tl.constexpr,
    HAS_KEY_VALID: tl.constexpr,
):
    query_block = tl.program_id(0)
    head = tl.program_id(1).to(tl.int64)
    batch = tl.program_id(2).to(tl.int64)
    query_offsets = query_block * Q_BLOCK + tl.arange(0, Q_BLOCK)
    key_offsets = tl.arange(0, K_BLOCK)
    dim_offsets = tl.arange(0, HEAD_DIM)

    query_ptrs = (
        query
        + batch * stride_qb
        + head * stride_qh
        + query_offsets[:, None] * stride_qt
        + dim_offsets[None, :]
    )
    valid_queries = query_offsets < query_len
    if HAS_QUERY_VALID:
        valid_queries = valid_queries & tl.load(
            query_valid + query_offsets,
            mask=query_offsets < query_len,
            other=False,
        ).to(tl.int1)
    query_tile = tl.load(query_ptrs, mask=valid_queries[:, None], other=0.0)
    running_max = tl.full([Q_BLOCK], -float("inf"), dtype=tl.float32)
    running_sum = tl.zeros([Q_BLOCK], dtype=tl.float32)
    accumulator = tl.zeros([Q_BLOCK, HEAD_DIM], dtype=tl.float32)
    log2_scale = softmax_scale * 1.4426950408889634

    for key_start in range(0, key_len, K_BLOCK):
        key_block = key_start // K_BLOCK
        selected = tl.load(
            block_mask
            + batch * stride_mb
            + head * stride_mh
            + query_block * stride_mq
            + key_block * stride_mk
        )
        if selected:
            current_key_offsets = key_start + key_offsets
            valid_keys = current_key_offsets < key_len
            if HAS_KEY_VALID:
                valid_keys = valid_keys & tl.load(
                    key_valid + current_key_offsets,
                    mask=current_key_offsets < key_len,
                    other=False,
                ).to(tl.int1)
            key_ptrs = (
                key
                + batch * stride_kb
                + head * stride_kh
                + current_key_offsets[None, :] * stride_kt
                + dim_offsets[:, None]
            )
            key_tile = tl.load(key_ptrs, mask=valid_keys[None, :], other=0.0)
            logits = tl.dot(query_tile, key_tile).to(tl.float32) * log2_scale
            logits = tl.where(valid_keys[None, :], logits, -float("inf"))

            block_max = tl.max(logits, axis=1)
            new_max = tl.maximum(running_max, block_max)
            probabilities = tl.math.exp2(logits - new_max[:, None])
            correction = tl.math.exp2(running_max - new_max)
            running_sum = running_sum * correction + tl.sum(probabilities, axis=1)
            accumulator *= correction[:, None]

            value_ptrs = (
                value
                + batch * stride_vb
                + head * stride_vh
                + current_key_offsets[:, None] * stride_vt
                + dim_offsets[None, :]
            )
            value_tile = tl.load(value_ptrs, mask=valid_keys[:, None], other=0.0)
            accumulator += tl.dot(probabilities.to(tl.float16), value_tile)
            running_max = new_max

    safe_sum = tl.where(running_sum > 0.0, running_sum, 1.0)
    result = accumulator / safe_sum[:, None]
    result = tl.where((running_sum > 0.0)[:, None], result, 0.0)
    result = tl.where(valid_queries[:, None], result, 0.0)
    output_ptrs = (
        output
        + batch * stride_ob
        + head * stride_oh
        + query_offsets[:, None] * stride_ot
        + dim_offsets[None, :]
    )
    tl.store(output_ptrs, result, mask=query_offsets[:, None] < query_len)


@torch.compiler.disable
def fp16_block_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_mask: torch.Tensor,
    *,
    scale: float | None = None,
    query_valid_mask: torch.Tensor | None = None,
    key_valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run non-causal FP16 attention over selected 128x64 blocks.

    ``query_valid_mask`` and ``key_valid_mask`` describe internal physical
    packing slots.  They are optional so the stable frame-major path compiles
    and executes exactly as before.
    """
    if not (query.is_cuda and key.is_cuda and value.is_cuda and block_mask.is_cuda):
        raise ValueError("The FP16 sparse backend requires CUDA tensors")
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("Q, K, and V must have shape (B, H, T, D)")
    if query.shape[:2] != key.shape[:2] or key.shape != value.shape:
        raise ValueError(f"Incompatible Q/K/V shapes: {query.shape}, {key.shape}, {value.shape}")
    if query.shape[-1] not in (64, 128):
        raise ValueError(f"Only head dimensions 64 and 128 are supported, got {query.shape[-1]}")
    if any(tensor.dtype != torch.float16 for tensor in (query, key, value)):
        raise ValueError("The FP16 sparse backend requires FP16 Q, K, and V")

    batch, heads, query_len, head_dim = query.shape
    key_len = key.shape[-2]
    expected_mask = (
        batch,
        heads,
        triton.cdiv(query_len, Q_BLOCK_SIZE),
        triton.cdiv(key_len, K_BLOCK_SIZE),
    )
    if tuple(block_mask.shape) != expected_mask:
        raise ValueError(f"Expected mask {expected_mask}, got {tuple(block_mask.shape)}")

    def _validate_valid_mask(
        valid_mask: torch.Tensor | None,
        *,
        expected_length: int,
        name: str,
    ) -> torch.Tensor | None:
        if valid_mask is None:
            return None
        if not valid_mask.is_cuda or valid_mask.device != query.device:
            raise ValueError(f"{name} must be a CUDA tensor on {query.device}")
        if valid_mask.dtype != torch.bool or valid_mask.ndim != 1:
            raise ValueError(f"{name} must be a 1-D boolean tensor")
        if valid_mask.numel() != expected_length:
            raise ValueError(
                f"{name} must contain {expected_length} entries, got {valid_mask.numel()}"
            )
        return valid_mask.contiguous()

    query_valid_mask = _validate_valid_mask(
        query_valid_mask,
        expected_length=query_len,
        name="query_valid_mask",
    )
    key_valid_mask = _validate_valid_mask(
        key_valid_mask,
        expected_length=key_len,
        name="key_valid_mask",
    )

    query = query.contiguous()
    key = key.contiguous()
    value = value.contiguous()
    block_mask = block_mask.contiguous()
    # Triton still requires a pointer argument for constexpr-disabled paths;
    # the boolean block mask is a safe dummy pointer and is never dereferenced.
    query_valid_pointer = block_mask if query_valid_mask is None else query_valid_mask
    key_valid_pointer = block_mask if key_valid_mask is None else key_valid_mask
    output = torch.empty_like(query)
    grid = (triton.cdiv(query_len, Q_BLOCK_SIZE), heads, batch)
    _forward[grid](
        query,
        key,
        value,
        block_mask,
        output,
        query_valid_pointer,
        key_valid_pointer,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        key.stride(0),
        key.stride(1),
        key.stride(2),
        value.stride(0),
        value.stride(1),
        value.stride(2),
        block_mask.stride(0),
        block_mask.stride(1),
        block_mask.stride(2),
        block_mask.stride(3),
        output.stride(0),
        output.stride(1),
        output.stride(2),
        query_len,
        key_len,
        scale if scale is not None else head_dim**-0.5,
        HEAD_DIM=head_dim,
        Q_BLOCK=Q_BLOCK_SIZE,
        K_BLOCK=K_BLOCK_SIZE,
        HAS_QUERY_VALID=query_valid_mask is not None,
        HAS_KEY_VALID=key_valid_mask is not None,
        num_warps=4 if head_dim == 64 else 8,
        num_stages=4,
    )
    return output
