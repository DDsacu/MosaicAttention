from __future__ import annotations

import math

import torch
import torch.nn.functional as F

HIERARCHICAL_POOL_MODES = ("max_avg", "avg_max")


def hierarchical_pool1d(
    channels_first: torch.Tensor,
    *,
    final_block_size: int,
    mode: str,
    subblocks: int = 8,
) -> torch.Tensor:
    """Reduce micro-blocks twice while preserving kernel-aligned output shape."""
    if channels_first.ndim != 3:
        raise ValueError("Expected a (batch, channels, tokens) tensor")
    if mode not in HIERARCHICAL_POOL_MODES:
        raise ValueError(f"Unsupported hierarchical pool mode: {mode}")
    if subblocks <= 0 or final_block_size % subblocks:
        raise ValueError("subblocks must be a positive divisor of final_block_size")
    micro_block_size = final_block_size // subblocks
    if mode == "max_avg":
        pooled = F.max_pool1d(
            channels_first,
            kernel_size=micro_block_size,
            stride=micro_block_size,
            ceil_mode=True,
        )
        return F.avg_pool1d(
            pooled,
            kernel_size=subblocks,
            stride=subblocks,
            ceil_mode=True,
            count_include_pad=False,
        )
    pooled = F.avg_pool1d(
        channels_first,
        kernel_size=micro_block_size,
        stride=micro_block_size,
        ceil_mode=True,
        count_include_pad=False,
    )
    return F.max_pool1d(
        pooled,
        kernel_size=subblocks,
        stride=subblocks,
        ceil_mode=True,
    )


def predict_block_probabilities(
    query: torch.Tensor,
    key: torch.Tensor,
    *,
    q_block_size: int = 128,
    k_block_size: int = 64,
    pool_mode: str = "avg",
) -> torch.Tensor:
    """Approximate block importance with pooled patch Q/K vectors."""
    if query.ndim != 4 or key.ndim != 4:
        raise ValueError("Q and K must have shape (B, H, T, D)")
    if query.shape[:2] != key.shape[:2] or query.shape[-1] != key.shape[-1]:
        raise ValueError(f"Incompatible Q/K shapes: {query.shape}, {key.shape}")
    if pool_mode not in ("avg", "max", *HIERARCHICAL_POOL_MODES):
        raise ValueError(f"Unsupported pool mode: {pool_mode}")

    batch, heads, _, head_dim = query.shape
    query_channels_first = query.reshape(batch * heads, query.shape[-2], head_dim).transpose(1, 2)
    key_channels_first = key.reshape(batch * heads, key.shape[-2], head_dim).transpose(1, 2)
    if pool_mode in HIERARCHICAL_POOL_MODES:
        pooled_query = hierarchical_pool1d(
            query_channels_first, final_block_size=q_block_size, mode=pool_mode
        )
        pooled_key = hierarchical_pool1d(
            key_channels_first, final_block_size=k_block_size, mode=pool_mode
        )
    else:
        pool = F.avg_pool1d if pool_mode == "avg" else F.max_pool1d
        pooled_query = pool(query_channels_first, kernel_size=q_block_size, ceil_mode=True)
        pooled_key = pool(key_channels_first, kernel_size=k_block_size, ceil_mode=True)
    pooled_query = pooled_query.transpose(1, 2).reshape(batch, heads, -1, head_dim)
    pooled_key = pooled_key.transpose(1, 2).reshape(batch, heads, -1, head_dim)
    logits = torch.matmul(pooled_query, pooled_key.transpose(-1, -2)) / math.sqrt(head_dim)
    return torch.softmax(logits, dim=-1)


def predict_dual_block_probabilities(
    query: torch.Tensor,
    key: torch.Tensor,
    *,
    q_block_size: int = 128,
    k_block_size: int = 64,
    secondary_pool_mode: str = "max",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return average and auxiliary pooled selector maps.

    Keeping the maps separate lets mask construction use agreement as a
    confidence signal without assuming equal probability calibration.
    """
    average = predict_block_probabilities(
        query, key, q_block_size=q_block_size, k_block_size=k_block_size, pool_mode="avg"
    )
    maximum = predict_block_probabilities(
        query,
        key,
        q_block_size=q_block_size,
        k_block_size=k_block_size,
        pool_mode=secondary_pool_mode,
    )
    return average, maximum
