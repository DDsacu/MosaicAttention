"""Valid-aware draft selector for temporal-paired ragged 3-D blocks."""

from __future__ import annotations

import math

import torch

from sparse_vggt.ragged_2d_selector import ragged_block_pool
from sparse_vggt.ragged_3d_layout import TemporalPairedRagged3DLayout


def _pool_temporal_query(
    tensor: torch.Tensor,
    layout: TemporalPairedRagged3DLayout,
    *,
    mode: str,
) -> torch.Tensor:
    if mode not in ("avg", "max"):
        raise ValueError("mode must be 'avg' or 'max'")
    packed = layout.pack_q(tensor)
    blocked = packed.view(
        *packed.shape[:-2], layout.q_total_blocks, 128, packed.shape[-1]
    )
    valid = layout.q_slot_valid.view(layout.q_total_blocks, 128)
    valid = valid.view((1,) * (blocked.ndim - 3) + valid.shape + (1,))
    if mode == "avg":
        counts = layout.q_counts.to(device=tensor.device, dtype=torch.float32)
        counts = counts.view((1,) * (blocked.ndim - 3) + (-1, 1))
        return (blocked.float() * valid).sum(dim=-2).div(counts).to(tensor.dtype)
    pooled = blocked.float().masked_fill(~valid, -torch.inf).amax(dim=-2)
    if not bool(torch.isfinite(pooled).all()):
        raise RuntimeError("temporal-paired layout unexpectedly produced an empty Q block")
    return pooled.to(tensor.dtype)


def _draft_probability(query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
    logits = torch.matmul(query.float(), key.float().transpose(-1, -2))
    logits.mul_(1.0 / math.sqrt(query.shape[-1]))
    return torch.softmax(logits, dim=-1).to(query.dtype)


def predict_temporal_paired_ragged_3d_dual_probabilities(
    query: torch.Tensor,
    key: torch.Tensor,
    *,
    layout: TemporalPairedRagged3DLayout,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Return avg/max draft maps for Q=(2 frames, region), K=(1 frame, region)."""

    if query.ndim != 4 or key.ndim != 4 or query.shape != key.shape:
        raise ValueError("query/key must share shape (B, heads, tokens, D)")
    if query.shape[-2] != layout.original_tokens:
        raise ValueError(
            f"layout expects {layout.original_tokens} patch tokens, got {query.shape[-2]}"
        )
    average_q = _pool_temporal_query(query, layout, mode="avg")
    maximum_q = _pool_temporal_query(query, layout, mode="max")
    average_k = ragged_block_pool(key, layout.kv, mode="avg")
    maximum_k = ragged_block_pool(key, layout.kv, mode="max")
    primary = _draft_probability(average_q, average_k)
    secondary = _draft_probability(maximum_q, maximum_k)
    metadata = {
        "q_block_counts": layout.q_counts,
        "k_block_counts": layout.kv_counts,
        "q_frame_pairs": layout.q_frame_pairs,
        "q_region_ids": layout.q_region_ids,
    }
    return primary, secondary, metadata


__all__ = ["predict_temporal_paired_ragged_3d_dual_probabilities"]
