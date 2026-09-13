"""Experimental masked 2D pooling for the ST3D-A token layout.

This module is not imported by the production sparse-attention path.  It keeps
the view axis explicit, pools only the two spatial dimensions, computes a
per-view draft map, and only then fuses the two micro-query rows that share one
physical Q128 block.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def masked_spatial_pool2d(
    tensor: torch.Tensor,
    *,
    frames: int,
    grid_height: int,
    grid_width: int,
    tile_height: int = 8,
    tile_width: int = 8,
    mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pool frame-local tiles without counting synthetic boundary padding.

    Args:
        tensor: ``(B, H, F*Y*X, D)`` patch tokens in original frame-major order.

    Returns:
        pooled: ``(B, H, F, ceil(Y/Th), ceil(X/Tw), D)``.
        counts: number of real patch tokens in every spatial tile.
    """
    if mode not in ("avg", "max"):
        raise ValueError("mode must be 'avg' or 'max'")
    if tensor.ndim != 4:
        raise ValueError("Expected patch tokens with shape (B, H, T, D)")
    expected = frames * grid_height * grid_width
    if tensor.shape[-2] != expected:
        raise ValueError(f"Expected {expected} patch tokens, got {tensor.shape[-2]}")
    if min(frames, grid_height, grid_width, tile_height, tile_width) <= 0:
        raise ValueError("Frame/grid/tile dimensions must be positive")

    batch, heads, _, channels = tensor.shape
    channels_first = (
        tensor.view(batch, heads, frames, grid_height, grid_width, channels)
        .permute(0, 1, 2, 5, 3, 4)
        .reshape(batch * heads * frames, channels, grid_height, grid_width)
        .float()
    )
    padded_height = math.ceil(grid_height / tile_height) * tile_height
    padded_width = math.ceil(grid_width / tile_width) * tile_width
    pad = (0, padded_width - grid_width, 0, padded_height - grid_height)
    valid = torch.ones(
        (batch * heads * frames, 1, grid_height, grid_width),
        dtype=torch.float32,
        device=tensor.device,
    )
    valid = F.pad(valid, pad)
    counts = F.avg_pool2d(
        valid,
        kernel_size=(tile_height, tile_width),
        stride=(tile_height, tile_width),
    ) * (tile_height * tile_width)

    if mode == "avg":
        padded = F.pad(channels_first, pad)
        pooled = F.avg_pool2d(
            padded,
            kernel_size=(tile_height, tile_width),
            stride=(tile_height, tile_width),
        ) * (tile_height * tile_width)
        pooled = pooled / counts.clamp_min(1.0)
    else:
        padded = F.pad(channels_first, pad, value=-torch.inf)
        pooled = F.max_pool2d(
            padded,
            kernel_size=(tile_height, tile_width),
            stride=(tile_height, tile_width),
        )

    tile_rows, tile_columns = pooled.shape[-2:]
    pooled = (
        pooled.view(batch, heads, frames, channels, tile_rows, tile_columns)
        .permute(0, 1, 2, 4, 5, 3)
        .to(tensor.dtype)
    )
    counts = counts.view(batch, heads, frames, tile_rows, tile_columns)
    return pooled, counts


def _st3d_a_microtile_order(
    pooled: torch.Tensor,
    counts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Order tiles as (frame-pair, tile-y, tile-x, local-frame)."""
    batch, heads, frames, tile_rows, tile_columns, channels = pooled.shape
    padded_frames = math.ceil(frames / 2) * 2
    if padded_frames != frames:
        pooled = torch.cat(
            (
                pooled,
                pooled.new_zeros(
                    batch,
                    heads,
                    padded_frames - frames,
                    tile_rows,
                    tile_columns,
                    channels,
                ),
            ),
            dim=2,
        )
        counts = torch.cat(
            (
                counts,
                counts.new_zeros(
                    batch,
                    heads,
                    padded_frames - frames,
                    tile_rows,
                    tile_columns,
                ),
            ),
            dim=2,
        )
    ordered = (
        pooled.view(batch, heads, padded_frames // 2, 2, tile_rows, tile_columns, channels)
        .permute(0, 1, 2, 4, 5, 3, 6)
        .reshape(batch, heads, -1, channels)
    )
    ordered_counts = (
        counts.view(batch, heads, padded_frames // 2, 2, tile_rows, tile_columns)
        .permute(0, 1, 2, 4, 5, 3)
        .reshape(batch, heads, -1)
    )
    return ordered, ordered_counts


def _draft_probability(
    query: torch.Tensor,
    key: torch.Tensor,
    *,
    key_valid: torch.Tensor,
) -> torch.Tensor:
    logits = torch.matmul(query.float(), key.float().transpose(-1, -2)) / math.sqrt(query.shape[-1])
    logits = logits.masked_fill(~key_valid.unsqueeze(-2), -torch.inf)
    return torch.softmax(logits, dim=-1).to(query.dtype)


def predict_st3d_a_dual_probabilities(
    query: torch.Tensor,
    key: torch.Tensor,
    *,
    frames: int,
    grid_height: int,
    grid_width: int,
    tile_height: int = 8,
    tile_width: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Return mean/maximum draft maps aligned with ST3D-A Q128/K64 blocks.

    Spatial average and maximum pooling are performed independently per view.
    Draft attention is also computed per view-tile.  Only after that do we
    reduce the two consecutive view rows that share one physical query block.
    """
    if query.shape != key.shape:
        raise ValueError("ST3D-A selector requires equal patch Q/K shapes")
    if tile_height * tile_width != 64:
        raise ValueError("ST3D-A requires one 8x8-equivalent K64 spatial tile")

    average_q, counts = masked_spatial_pool2d(
        query,
        frames=frames,
        grid_height=grid_height,
        grid_width=grid_width,
        tile_height=tile_height,
        tile_width=tile_width,
        mode="avg",
    )
    average_k, spatial_key_counts = masked_spatial_pool2d(
        key,
        frames=frames,
        grid_height=grid_height,
        grid_width=grid_width,
        tile_height=tile_height,
        tile_width=tile_width,
        mode="avg",
    )
    maximum_q, _ = masked_spatial_pool2d(
        query,
        frames=frames,
        grid_height=grid_height,
        grid_width=grid_width,
        tile_height=tile_height,
        tile_width=tile_width,
        mode="max",
    )
    maximum_k, _ = masked_spatial_pool2d(
        key,
        frames=frames,
        grid_height=grid_height,
        grid_width=grid_width,
        tile_height=tile_height,
        tile_width=tile_width,
        mode="max",
    )
    average_q, q_counts = _st3d_a_microtile_order(average_q, counts)
    average_k, key_counts = _st3d_a_microtile_order(average_k, spatial_key_counts)
    maximum_q, _ = _st3d_a_microtile_order(maximum_q, counts)
    maximum_k, _ = _st3d_a_microtile_order(maximum_k, spatial_key_counts)
    q_valid = q_counts > 0
    k_valid = key_counts > 0
    average_probability = _draft_probability(average_q, average_k, key_valid=k_valid)
    maximum_probability = _draft_probability(maximum_q, maximum_k, key_valid=k_valid)

    key_blocks = average_probability.shape[-1]
    average_probability = average_probability.view(
        *average_probability.shape[:2], -1, 2, key_blocks
    )
    maximum_probability = maximum_probability.view(
        *maximum_probability.shape[:2], -1, 2, key_blocks
    )
    q_pair_valid = q_valid.view(*q_valid.shape[:2], -1, 2)
    denominator = q_pair_valid.sum(dim=-1, keepdim=True).clamp_min(1)
    primary = (average_probability * q_pair_valid.unsqueeze(-1)).sum(dim=-2) / denominator
    secondary = (
        maximum_probability.masked_fill(~q_pair_valid.unsqueeze(-1), -torch.inf).max(dim=-2).values
    )
    active_q = q_pair_valid.any(dim=-1)
    secondary = torch.where(active_q.unsqueeze(-1), secondary, torch.zeros_like(secondary))
    metadata = {
        "q_block_valid": active_q,
        "k_block_valid": k_valid,
        "q_microtile_counts": q_counts,
        "k_tile_counts": key_counts,
    }
    return primary, secondary, metadata
