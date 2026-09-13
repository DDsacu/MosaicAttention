"""Small CUDA preparation kernels for the opt-in EVG D64 backend.

These kernels deliberately live in SparseVGGT rather than the external EVG
worktree.  They translate SparseVGGT's stable binary-mask/QKV contract into
EVG inputs without changing either project's public interface.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _compact_block_mask_kernel(
    mask_ptr,
    route_ptr,
    counts_ptr,
    key_blocks: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK)
    valid = offsets < key_blocks
    selected = tl.load(
        mask_ptr + row * key_blocks + offsets,
        mask=valid,
        other=0,
    ).to(tl.int32)
    # Inclusive prefix sum gives every retained block a unique compact slot.
    positions = tl.cumsum(selected, axis=0) - 1
    tl.store(
        route_ptr + row * key_blocks + positions,
        offsets,
        mask=valid & (selected != 0),
    )
    count = tl.sum(selected, axis=0)
    tl.store(counts_ptr + row, count)


def compact_block_mask_cuda(
    block_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compact selected K-block IDs in ascending order without ``argsort``."""

    if not block_mask.is_cuda:
        raise ValueError("compact_block_mask_cuda requires a CUDA mask")
    if block_mask.ndim != 4 or block_mask.dtype != torch.bool:
        raise TypeError("block_mask must be bool [B,H,Q_blocks,K_blocks]")
    key_blocks = block_mask.shape[-1]
    if key_blocks <= 0:
        raise ValueError("block_mask must contain at least one K block")
    if key_blocks > 65536:
        raise ValueError("EVG route compaction supports at most 65536 K blocks")
    source = block_mask.contiguous()
    route = torch.empty(source.shape, dtype=torch.int32, device=source.device)
    counts = torch.empty(source.shape[:-1], dtype=torch.int32, device=source.device)
    rows = source.numel() // key_blocks
    block = triton.next_power_of_2(key_blocks)
    _compact_block_mask_kernel[(rows,)](
        source,
        route,
        counts,
        key_blocks=key_blocks,
        BLOCK=block,
        num_warps=4 if block >= 128 else 1,
    )
    return route, counts


@triton.jit
def _copy_pad_qkv_kernel(
    query_ptr,
    key_ptr,
    value_ptr,
    padded_query_ptr,
    padded_key_ptr,
    padded_value_ptr,
    query_row_elements,
    key_row_elements,
    padded_query_row_elements,
    padded_key_row_elements,
    query_rows,
    key_rows,
    BLOCK: tl.constexpr,
):
    offsets = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    row = tl.program_id(1)

    q_output_valid = (row < query_rows) & (offsets < padded_query_row_elements)
    q = tl.load(
        query_ptr + row * query_row_elements + offsets,
        mask=(row < query_rows) & (offsets < query_row_elements),
        other=0.0,
    )
    tl.store(
        padded_query_ptr + row * padded_query_row_elements + offsets,
        q,
        mask=q_output_valid,
    )

    kv_output_valid = (row < key_rows) & (offsets < padded_key_row_elements)
    k = tl.load(
        key_ptr + row * key_row_elements + offsets,
        mask=(row < key_rows) & (offsets < key_row_elements),
        other=0.0,
    )
    v = tl.load(
        value_ptr + row * key_row_elements + offsets,
        mask=(row < key_rows) & (offsets < key_row_elements),
        other=0.0,
    )
    tl.store(
        padded_key_ptr + row * padded_key_row_elements + offsets,
        k,
        mask=kv_output_valid,
    )
    tl.store(
        padded_value_ptr + row * padded_key_row_elements + offsets,
        v,
        mask=kv_output_valid,
    )


def copy_pad_qkv_cuda(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    padded_query: torch.Tensor,
    padded_key: torch.Tensor,
    padded_value: torch.Tensor,
) -> None:
    """Copy and zero-pad Q/K/V into reusable buffers in one CUDA launch."""

    tensors = (query, key, value, padded_query, padded_key, padded_value)
    if any(not tensor.is_cuda for tensor in tensors):
        raise ValueError("copy_pad_qkv_cuda requires CUDA tensors")
    if any(not tensor.is_contiguous() for tensor in tensors):
        raise ValueError("copy_pad_qkv_cuda requires contiguous tensors")
    if query.dtype != padded_query.dtype or key.dtype != padded_key.dtype:
        raise TypeError("source and padded Q/K dtypes must match")
    if value.dtype != padded_value.dtype or key.dtype != value.dtype:
        raise TypeError("K/V dtypes must match")
    query_rows = query.shape[0] * query.shape[1]
    key_rows = key.shape[0] * key.shape[1]
    query_row_elements = query.shape[2] * query.shape[3]
    key_row_elements = key.shape[2] * key.shape[3]
    padded_query_row_elements = padded_query.shape[2] * padded_query.shape[3]
    padded_key_row_elements = padded_key.shape[2] * padded_key.shape[3]
    maximum = max(padded_query_row_elements, padded_key_row_elements)
    block = 256
    _copy_pad_qkv_kernel[
        (triton.cdiv(maximum, block), max(query_rows, key_rows))
    ](
        query,
        key,
        value,
        padded_query,
        padded_key,
        padded_value,
        query_row_elements,
        key_row_elements,
        padded_query_row_elements,
        padded_key_row_elements,
        query_rows,
        key_rows,
        BLOCK=block,
    )


__all__ = ["compact_block_mask_cuda", "copy_pad_qkv_cuda"]
