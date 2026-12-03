"""Opt-in mask lowering for matched ragged-2D calibration and inference."""

from __future__ import annotations

import math

import torch

from sparse_vggt.anemoi_ragged_2d import AnemoiRagged2DLayout
from sparse_vggt.mask import build_patch_block_mask_with_total_keep, validate_block_mask
from sparse_vggt.runtime import SparseAttentionRuntime
from sparse_vggt.temporal_stage2 import reference_1d_pair_budget


def expand_region_scores_to_k64(
    scores: torch.Tensor,
    layout: AnemoiRagged2DLayout,
) -> torch.Tensor:
    """Lower each logical K128 region score to its two physical K64 blocks."""
    expected = (layout.total_regions, layout.total_regions)
    if scores.ndim != 4 or tuple(scores.shape[-2:]) != expected:
        raise ValueError(f"Expected ragged region scores ending in {expected}, got {scores.shape}")
    return scores.repeat_interleave(2, dim=-1)


def build_complete_k64_valid_counts(
    layout: AnemoiRagged2DLayout,
    *,
    special_tokens: int,
    batch: int,
) -> torch.Tensor:
    """Return exact valid-token counts for packed patch and appended special K64 blocks."""
    if special_tokens < 0 or batch <= 0:
        raise ValueError("special_tokens must be non-negative and batch must be positive")
    counts = layout.physical_k64_counts
    if special_tokens:
        special = torch.clamp(
            special_tokens
            - torch.arange(
                math.ceil(special_tokens / 64), device=counts.device, dtype=torch.int32
            )
            * 64,
            min=0,
            max=64,
        )
        counts = torch.cat((counts, special))
    return counts.view(1, -1).expand(batch, -1).contiguous()


def resolve_anemoi_ragged_2d_mask(
    query: torch.Tensor,
    key: torch.Tensor,
    calibrated_scores: torch.Tensor | None,
    *,
    layout: AnemoiRagged2DLayout,
    layer_id: int,
    runtime: SparseAttentionRuntime,
    selection_scope: str,
    global_topk_impl: str,
    special_tokens: int | None = None,
    q_block_size: int = 128,
    k_block_size: int = 64,
) -> torch.Tensor:
    """Select a 2-D physical mask with the stable 1-D block-pair budget."""
    batch, heads = query.shape[:2]
    if q_block_size != layout.region_capacity or k_block_size != 64:
        raise ValueError("Anemoi ragged-2D inference requires Q128/K64 blocks")
    if query.shape[-2] != layout.packed_tokens:
        raise ValueError("Packed query length does not match the ragged layout")
    padded_special_tokens = key.shape[-2] - layout.packed_tokens
    if special_tokens is None:
        special_tokens = padded_special_tokens
    if special_tokens < 0:
        raise ValueError("Packed patch tokens exceed complete key length")
    if math.ceil(special_tokens / k_block_size) != math.ceil(
        padded_special_tokens / k_block_size
    ):
        raise ValueError("special token override must preserve the physical K-block count")

    reference_total, reference_selected = reference_1d_pair_budget(
        heads=heads,
        layer_id=layer_id,
        runtime=runtime,
        original_patch_tokens=layout.original_tokens,
        special_tokens=special_tokens,
        q_block_size=q_block_size,
        k_block_size=k_block_size,
    )
    runtime.layer_reference_total_blocks[layer_id] = batch * reference_total
    runtime.layer_reference_selected_blocks[layer_id] = batch * reference_selected

    total_key_blocks = math.ceil(key.shape[-2] / k_block_size)
    patch_key_blocks = layout.physical_k64_blocks
    forced_blocks = total_key_blocks - patch_key_blocks
    if forced_blocks < 0:
        raise RuntimeError("Ragged patch blocks exceed the complete key layout")

    if runtime.mask_mode == "replay":
        if layer_id not in runtime.block_masks:
            raise KeyError(f"No captured block mask for global-attention layer {layer_id}")
        final = validate_block_mask(
            query,
            key,
            runtime.block_masks[layer_id],
            q_block_size=q_block_size,
            k_block_size=k_block_size,
        )
        runtime.record_layer_mask(layer_id, final, forced_blocks_per_row=forced_blocks)
        return final
    if calibrated_scores is None:
        raise ValueError("Ragged-2D calibrated scores are required outside replay mode")
    expected = (batch, heads, layout.total_regions, patch_key_blocks)
    if tuple(calibrated_scores.shape) != expected:
        raise ValueError(f"Expected calibrated scores {expected}, got {calibrated_scores.shape}")

    valid_k = layout.physical_k64_counts > 0
    scores = calibrated_scores.masked_fill(~valid_k.view(1, 1, 1, -1), -torch.inf)
    forced_pairs = heads * layout.total_regions * forced_blocks
    if reference_selected == reference_total:
        # A zero-sparsity numerical gate must retain every valid 2-D block.
        target_patch_pairs = heads * layout.total_regions * int(valid_k.sum())
    else:
        target_patch_pairs = reference_selected - forced_pairs
    minimum_safe = heads * layout.total_regions
    capacity = heads * layout.total_regions * int(valid_k.sum())
    if not minimum_safe <= target_patch_pairs <= capacity:
        raise ValueError(
            "Stable 1-D budget is infeasible for ragged-2D packing: "
            f"target={target_patch_pairs}, safe_min={minimum_safe}, capacity={capacity}"
        )

    patch_mask = build_patch_block_mask_with_total_keep(
        scores,
        total_keep=target_patch_pairs,
        selection_scope=selection_scope,
        global_topk_impl=global_topk_impl,
    )
    if forced_blocks:
        patch_mask = torch.cat(
            (
                patch_mask,
                torch.ones(
                    (*patch_mask.shape[:-1], forced_blocks),
                    dtype=torch.bool,
                    device=patch_mask.device,
                ),
            ),
            dim=-1,
        )
    final = validate_block_mask(
        query,
        key,
        patch_mask,
        q_block_size=q_block_size,
        k_block_size=k_block_size,
    )
    if runtime.mask_mode == "capture":
        runtime.block_masks[layer_id] = final.detach().clone()
    runtime.record_layer_mask(layer_id, final, forced_blocks_per_row=forced_blocks)
    return final


__all__ = [
    "build_complete_k64_valid_counts",
    "expand_region_scores_to_k64",
    "resolve_anemoi_ragged_2d_mask",
]
