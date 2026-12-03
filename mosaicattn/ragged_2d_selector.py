"""Opt-in draft-attention selector for ragged per-frame 2-D blocks.

This module is intentionally not imported by the stable MosaicAttention attention
path.  It pools the exact-cover Q128 and K64 regions described by
``ragged_2d_layout`` while excluding synthetic physical lanes from both mean
and maximum pooling.
"""

from __future__ import annotations

import math

import torch

from mosaicattn.ragged_2d_layout import Ragged2DAxisLayout, Ragged2DLayout


def ragged_block_pool(
    tensor: torch.Tensor,
    axis: Ragged2DAxisLayout,
    *,
    mode: str,
) -> torch.Tensor:
    """Pool ``[..., frame*H*W, D]`` into exact-cover physical blocks.

    Invalid physical lanes are zero only as a storage convention.  Average
    pooling divides by each block's real-token count, and maximum pooling masks
    invalid lanes with ``-inf`` before reduction, so neither operation treats
    padding as an image token.
    """

    if mode not in ("avg", "max"):
        raise ValueError("mode must be 'avg' or 'max'")
    packed = axis.pack(tensor)
    blocked = packed.view(
        *packed.shape[:-2], axis.total_blocks, axis.capacity, packed.shape[-1]
    )
    valid = axis.slot_valid.view(axis.total_blocks, axis.capacity)
    broadcast_shape = (1,) * (blocked.ndim - 3) + valid.shape + (1,)
    valid = valid.view(broadcast_shape)
    if mode == "avg":
        denominator = axis.counts.to(
            device=tensor.device, dtype=torch.float32
        ).view((1,) * (blocked.ndim - 3) + (axis.total_blocks, 1))
        return (blocked.float() * valid).sum(dim=-2).div(denominator).to(tensor.dtype)

    pooled = blocked.float().masked_fill(~valid, -torch.inf).amax(dim=-2)
    if not bool(torch.isfinite(pooled).all()):
        raise RuntimeError("ragged layout unexpectedly produced an empty block")
    return pooled.to(tensor.dtype)


def _draft_probability(query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    logits = torch.matmul(query.float(), key.float().transpose(-1, -2))
    logits.mul_(1.0 / math.sqrt(query.shape[-1]))
    return torch.softmax(logits, dim=-1).to(query.dtype)


def predict_ragged_2d_dual_probabilities(
    query: torch.Tensor,
    key: torch.Tensor,
    *,
    layout: Ragged2DLayout,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Return avg/max draft maps aligned to ragged Q128 x K64 blocks.

    Args:
        query, key: Patch-only tensors of shape ``(B, heads, F*H*W, D)`` in
            the original frame-major raster order.
        layout: Separate per-frame exact-cover Q and KV physical layouts.

    Returns:
        average_probability and maximum_probability with shape
        ``(B, heads, Q_blocks, K_blocks)``, plus count/validity metadata.
    """

    if query.ndim != 4 or key.ndim != 4:
        raise ValueError("query and key must have shape (B, heads, tokens, D)")
    if query.shape != key.shape:
        raise ValueError("ragged dual pooling requires equal query/key shapes")
    if query.shape[-2] != layout.original_tokens:
        raise ValueError(
            f"layout expects {layout.original_tokens} patch tokens, "
            f"got {query.shape[-2]}"
        )

    average_q = ragged_block_pool(query, layout.q, mode="avg")
    average_k = ragged_block_pool(key, layout.kv, mode="avg")
    maximum_q = ragged_block_pool(query, layout.q, mode="max")
    maximum_k = ragged_block_pool(key, layout.kv, mode="max")
    primary = _draft_probability(average_q, average_k)
    secondary = _draft_probability(maximum_q, maximum_k)
    metadata = {
        "q_block_counts": layout.q_counts,
        "k_block_counts": layout.kv_counts,
        "q_block_valid": layout.q_counts > 0,
        "k_block_valid": layout.kv_counts > 0,
    }
    return primary, secondary, metadata


__all__ = ["predict_ragged_2d_dual_probabilities", "ragged_block_pool"]
