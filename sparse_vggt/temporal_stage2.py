"""Stage-2 temporal-ragged mask resolution with a production-1D budget.

This module is intentionally isolated from ``mask.resolve_block_mask``.  The
stable path budgets an integer number of K blocks per original Q128 row,
whereas temporal Q2F packing changes the number of physical query rows.  Stage
2 therefore transfers the exact total H x Q x K block-pair count, not a rounded
per-row keep count.
"""

from __future__ import annotations

import math

import torch

from sparse_vggt.mask import (
    build_dual_patch_block_mask_with_total_keep,
    validate_block_mask,
)
from sparse_vggt.runtime import SparseAttentionRuntime


def reference_1d_pair_budget(
    *,
    heads: int,
    layer_id: int,
    runtime: SparseAttentionRuntime,
    original_patch_tokens: int,
    special_tokens: int,
    q_block_size: int,
    k_block_size: int,
) -> tuple[int, int]:
    """Return stable-1D (total, selected) block pairs for one batch item."""
    production_query_blocks = math.ceil(original_patch_tokens / q_block_size)
    production_total_key_blocks = math.ceil(
        (original_patch_tokens + special_tokens) / k_block_size
    )
    production_first_forced = (
        original_patch_tokens // k_block_size
        if special_tokens
        else production_total_key_blocks
    )
    production_forced_blocks = production_total_key_blocks - production_first_forced
    removals = runtime.resolve_layer_removal_budget(
        total_blocks=production_total_key_blocks,
        forced_blocks=production_forced_blocks,
    )
    if layer_id >= len(removals):
        raise ValueError(f"No layer-wise removal budget for layer {layer_id}")
    selected_per_row = production_total_key_blocks - removals[layer_id]
    return (
        heads * production_query_blocks * production_total_key_blocks,
        heads * production_query_blocks * selected_per_row,
    )


def resolve_temporal_stage2_block_mask(
    query: torch.Tensor,
    key: torch.Tensor,
    average_probabilities: torch.Tensor | None,
    maximum_probabilities: torch.Tensor | None,
    *,
    layer_id: int,
    runtime: SparseAttentionRuntime,
    original_patch_tokens: int,
    packed_patch_tokens: int,
    selection_scope: str,
    q_block_size: int = 128,
    k_block_size: int = 64,
) -> torch.Tensor:
    """Resolve a temporal mask with the stable 1-D layer's exact pair budget."""
    batch, heads = query.shape[:2]
    special_tokens = key.shape[-2] - packed_patch_tokens
    if special_tokens < 0:
        raise ValueError("packed_patch_tokens exceeds the complete key length")
    reference_total_pairs, target_total_pairs = reference_1d_pair_budget(
        heads=heads,
        layer_id=layer_id,
        runtime=runtime,
        original_patch_tokens=original_patch_tokens,
        special_tokens=special_tokens,
        q_block_size=q_block_size,
        k_block_size=k_block_size,
    )
    runtime.layer_reference_total_blocks[layer_id] = batch * reference_total_pairs
    runtime.layer_reference_selected_blocks[layer_id] = batch * target_total_pairs

    if runtime.mask_mode == "replay":
        if layer_id not in runtime.block_masks:
            raise KeyError(f"No captured block mask for global-attention layer {layer_id}")
        replayed = validate_block_mask(
            query,
            key,
            runtime.block_masks[layer_id],
            q_block_size=q_block_size,
            k_block_size=k_block_size,
        )
        forced_blocks = math.ceil(key.shape[-2] / k_block_size) - (
            packed_patch_tokens // k_block_size
        )
        runtime.record_layer_mask(
            layer_id,
            replayed,
            forced_blocks_per_row=forced_blocks,
        )
        return replayed
    if average_probabilities is None or maximum_probabilities is None:
        raise ValueError("Temporal Stage 2 requires both avg and max draft maps")
    if packed_patch_tokens % k_block_size:
        raise ValueError("Temporal K/V packing must end on a complete K block")

    draft_batch, draft_heads, temporal_query_blocks, patch_key_blocks = (
        average_probabilities.shape
    )
    if maximum_probabilities.shape != average_probabilities.shape:
        raise ValueError("Temporal avg/max draft maps must have identical shapes")
    if (draft_batch, draft_heads) != (batch, heads):
        raise ValueError("Temporal draft map batch/head dimensions do not match query")
    if temporal_query_blocks != math.ceil(query.shape[-2] / q_block_size):
        raise ValueError("Temporal draft map does not cover every packed query block")
    if patch_key_blocks != packed_patch_tokens // k_block_size:
        raise ValueError("Temporal draft map does not cover every packed patch K block")

    temporal_total_key_blocks = math.ceil(key.shape[-2] / k_block_size)
    temporal_forced_blocks = temporal_total_key_blocks - patch_key_blocks
    forced_pairs = heads * temporal_query_blocks * temporal_forced_blocks
    target_patch_pairs = target_total_pairs - forced_pairs
    minimum_safe_pairs = heads * temporal_query_blocks
    patch_capacity = heads * temporal_query_blocks * patch_key_blocks
    if not minimum_safe_pairs <= target_patch_pairs <= patch_capacity:
        raise ValueError(
            "The production 1-D pair budget is infeasible for temporal packing: "
            f"target_patch_pairs={target_patch_pairs}, safe_min={minimum_safe_pairs}, "
            f"capacity={patch_capacity}"
        )

    patch_mask = build_dual_patch_block_mask_with_total_keep(
        average_probabilities,
        maximum_probabilities,
        total_keep=target_patch_pairs,
        selection_scope=selection_scope,
    )
    if temporal_forced_blocks:
        forced_mask = torch.ones(
            (*patch_mask.shape[:-1], temporal_forced_blocks),
            dtype=torch.bool,
            device=patch_mask.device,
        )
        patch_mask = torch.cat((patch_mask, forced_mask), dim=-1)
    final_mask = validate_block_mask(
        query,
        key,
        patch_mask,
        q_block_size=q_block_size,
        k_block_size=k_block_size,
    )
    selected_per_batch = final_mask.sum(dim=(-3, -2, -1))
    if not bool((selected_per_batch == target_total_pairs).all()):
        raise RuntimeError("Temporal Stage-2 selector did not preserve the exact pair budget")

    if runtime.mask_mode == "capture":
        runtime.block_masks[layer_id] = final_mask.detach().clone()
    runtime.record_layer_mask(
        layer_id,
        final_mask,
        forced_blocks_per_row=temporal_forced_blocks,
    )
    return final_mask


__all__ = ["reference_1d_pair_budget", "resolve_temporal_stage2_block_mask"]
