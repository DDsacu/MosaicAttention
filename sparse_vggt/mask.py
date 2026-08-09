from __future__ import annotations

import math

import torch

from sparse_vggt.runtime import SparseAttentionRuntime


def _selection_counts(
    sorted_probabilities: torch.Tensor,
    *,
    sparse_ratio: float | None,
    cdf_threshold: float | None,
) -> torch.Tensor:
    key_blocks = sorted_probabilities.shape[-1]
    counts: torch.Tensor | None = None

    if cdf_threshold is not None:
        if not 0.0 <= cdf_threshold <= 1.0:
            raise ValueError("cdf_threshold must be in [0, 1]")
        if cdf_threshold == 0.0:
            counts = torch.zeros(
                sorted_probabilities.shape[:-1], device=sorted_probabilities.device
            )
        else:
            cdf = sorted_probabilities.cumsum(dim=-1).contiguous()
            threshold = torch.full(
                (*cdf.shape[:-1], 1),
                cdf_threshold,
                dtype=cdf.dtype,
                device=cdf.device,
            )
            counts = torch.searchsorted(cdf, threshold, right=False).squeeze(-1) + 1
            counts.clamp_(max=key_blocks)

    if sparse_ratio is not None:
        if not 0.0 <= sparse_ratio <= 1.0:
            raise ValueError("sparse_ratio must be in [0, 1]")
        fixed_count = int(key_blocks * (1.0 - sparse_ratio))
        fixed_counts = torch.full(
            sorted_probabilities.shape[:-1],
            fixed_count,
            dtype=torch.long,
            device=sorted_probabilities.device,
        )
        counts = fixed_counts if counts is None else torch.maximum(counts, fixed_counts)

    if counts is None:
        raise ValueError("Set sparse_ratio, cdf_threshold, or both")
    return counts.to(torch.long)


def build_patch_block_mask(
    pooled_probabilities: torch.Tensor,
    *,
    sparse_ratio: float | None,
    cdf_threshold: float | None,
    selection_scope: str = "row",
) -> torch.Tensor:
    """Select key blocks with either row-local or per-head global budgets."""
    if selection_scope == "head_global":
        if cdf_threshold is not None or sparse_ratio is None:
            raise ValueError("head_global selection requires sparse_ratio without CDF")
        keep_count = int(pooled_probabilities.shape[-1] * (1.0 - sparse_ratio))
        return build_patch_block_mask_with_keep_count(
            pooled_probabilities,
            keep_count=keep_count,
            selection_scope=selection_scope,
        )
    if selection_scope != "row":
        raise ValueError(f"Unsupported selection_scope: {selection_scope}")
    if pooled_probabilities.ndim != 4:
        raise ValueError("Block probabilities must have shape (B, H, Q_blocks, K_blocks)")
    sorted_probabilities, sorted_indices = torch.sort(pooled_probabilities, dim=-1, descending=True)
    counts = _selection_counts(
        sorted_probabilities,
        sparse_ratio=sparse_ratio,
        cdf_threshold=cdf_threshold,
    )
    ranks = torch.arange(pooled_probabilities.shape[-1], device=pooled_probabilities.device).view(
        1, 1, 1, -1
    )
    selected_by_rank = ranks < counts.unsqueeze(-1)
    mask = torch.zeros_like(pooled_probabilities, dtype=torch.bool)
    return mask.scatter_(-1, sorted_indices, selected_by_rank)


def _build_head_global_mask(
    scores: torch.Tensor,
    *,
    total_keep: int,
    ensure_one_per_row: bool = True,
) -> torch.Tensor:
    """Select an exact total per (B, H), permitting non-uniform row budgets."""
    if scores.ndim != 4:
        raise ValueError("Block scores must have shape (B, H, Q_blocks, K_blocks)")
    query_blocks, key_blocks = scores.shape[-2:]
    capacity = query_blocks * key_blocks
    if not 0 <= total_keep <= capacity:
        raise ValueError(f"total_keep must be in [0, {capacity}], got {total_keep}")
    if ensure_one_per_row and 0 < total_keep < query_blocks:
        raise ValueError(
            "The global budget is too small to retain one key block per query row"
        )

    mask = torch.zeros_like(scores, dtype=torch.bool)
    selected = 0
    if ensure_one_per_row and total_keep:
        best_per_row = scores.argmax(dim=-1, keepdim=True)
        mask.scatter_(-1, best_per_row, True)
        selected = query_blocks

    remaining = total_keep - selected
    if remaining:
        candidates = scores.masked_fill(mask, -torch.inf).flatten(start_dim=-2)
        selected_indices = candidates.topk(remaining, dim=-1).indices
        flat_mask = mask.flatten(start_dim=-2)
        flat_mask.scatter_(-1, selected_indices, True)
    return mask


def build_patch_block_mask_with_keep_count(
    pooled_probabilities: torch.Tensor,
    *,
    keep_count: int,
    selection_scope: str = "row",
) -> torch.Tensor:
    """Select the row-equivalent exact budget under the requested scope."""
    if pooled_probabilities.ndim != 4:
        raise ValueError("Block probabilities must have shape (B, H, Q_blocks, K_blocks)")
    key_blocks = pooled_probabilities.shape[-1]
    if not 0 <= keep_count <= key_blocks:
        raise ValueError(f"keep_count must be in [0, {key_blocks}], got {keep_count}")
    if selection_scope == "head_global":
        return _build_head_global_mask(
            pooled_probabilities,
            total_keep=pooled_probabilities.shape[-2] * keep_count,
        )
    if selection_scope != "row":
        raise ValueError(f"Unsupported selection_scope: {selection_scope}")
    _, sorted_indices = torch.sort(pooled_probabilities, dim=-1, descending=True)
    ranks = torch.arange(key_blocks, device=pooled_probabilities.device).view(1, 1, 1, -1)
    selected_by_rank = (ranks < keep_count).expand_as(pooled_probabilities)
    mask = torch.zeros_like(pooled_probabilities, dtype=torch.bool)
    return mask.scatter_(-1, sorted_indices, selected_by_rank)


def _descending_rank_score(values: torch.Tensor) -> torch.Tensor:
    """Map every row to [0, 1] descending ranks for scale-free fusion."""
    key_blocks = values.shape[-1]
    order = torch.argsort(values, dim=-1, descending=True)
    ranks = torch.empty_like(order)
    source = torch.arange(key_blocks, device=values.device).view(1, 1, 1, -1)
    ranks.scatter_(-1, order, source.expand_as(order))
    if key_blocks == 1:
        return torch.ones_like(values)
    return 1.0 - ranks.to(values.dtype) / float(key_blocks - 1)


def build_same_frame_relation(
    *,
    query_blocks: int,
    key_blocks: int,
    frames: int,
    patches_per_frame: int,
    q_block_size: int,
    k_block_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Classify current 1D blocks by midpoint frame without remapping tokens."""
    if frames <= 0 or patches_per_frame <= 0:
        raise ValueError("frames and patches_per_frame must be positive")
    patch_tokens = frames * patches_per_frame
    q_midpoint = torch.arange(query_blocks, device=device) * q_block_size + q_block_size // 2
    k_midpoint = torch.arange(key_blocks, device=device) * k_block_size + k_block_size // 2
    q_frame = q_midpoint.clamp(max=patch_tokens - 1) // patches_per_frame
    k_frame = k_midpoint.clamp(max=patch_tokens - 1) // patches_per_frame
    return (q_frame[:, None] == k_frame[None, :]).view(1, 1, query_blocks, key_blocks)


def build_dual_patch_block_mask(
    average_probabilities: torch.Tensor,
    maximum_probabilities: torch.Tensor,
    *,
    mode: str,
    keep_count: int,
    same_frame: torch.Tensor | None = None,
    task_policy: str = "none",
    selection_scope: str = "row",
) -> torch.Tensor:
    """Fuse avg/max selections by intersection, union, or exact-budget priority."""
    if average_probabilities.shape != maximum_probabilities.shape:
        raise ValueError("Average and maximum selector maps must have identical shapes")
    if mode not in ("dual_intersection", "dual_union", "dual_budget"):
        raise ValueError(f"Unsupported dual-pooling mode: {mode}")
    if task_policy not in ("none", "camera", "point"):
        raise ValueError(f"Unsupported task policy: {task_policy}")
    average_mask = build_patch_block_mask_with_keep_count(
        average_probabilities, keep_count=keep_count, selection_scope=selection_scope
    )
    maximum_mask = build_patch_block_mask_with_keep_count(
        maximum_probabilities, keep_count=keep_count, selection_scope=selection_scope
    )
    if mode == "dual_intersection":
        return average_mask & maximum_mask
    if mode == "dual_union":
        return average_mask | maximum_mask

    votes = average_mask.to(average_probabilities.dtype) + maximum_mask.to(
        average_probabilities.dtype
    )
    fused_rank = (
        _descending_rank_score(average_probabilities)
        + _descending_rank_score(maximum_probabilities)
    ) * 0.5
    # The gap makes consensus groups dominate task and rank tie-breakers.
    priority = votes * 10.0 + fused_rank
    if task_policy != "none":
        if same_frame is None:
            raise ValueError("A frame relation is required for a task-aware mask")
        if tuple(same_frame.shape[-2:]) != tuple(priority.shape[-2:]):
            raise ValueError("Frame relation does not match selector map shape")
        disagreement = average_mask ^ maximum_mask
        preferred = same_frame if task_policy == "point" else ~same_frame
        priority = priority + (disagreement & preferred).to(priority.dtype) * 2.0
    return build_patch_block_mask_with_keep_count(
        priority, keep_count=keep_count, selection_scope=selection_scope
    )


def expected_mask_shape(
    query: torch.Tensor,
    key: torch.Tensor,
    *,
    q_block_size: int,
    k_block_size: int,
) -> tuple[int, int, int, int]:
    return (
        query.shape[0],
        query.shape[1],
        math.ceil(query.shape[-2] / q_block_size),
        math.ceil(key.shape[-2] / k_block_size),
    )


def validate_block_mask(
    query: torch.Tensor,
    key: torch.Tensor,
    block_mask: torch.Tensor,
    *,
    q_block_size: int = 128,
    k_block_size: int = 64,
) -> torch.Tensor:
    expected = expected_mask_shape(query, key, q_block_size=q_block_size, k_block_size=k_block_size)
    if tuple(block_mask.shape) != expected:
        raise ValueError(f"Expected block mask shape {expected}, got {tuple(block_mask.shape)}")
    return block_mask.to(device=query.device, dtype=torch.bool).contiguous()


def resolve_block_mask(
    query: torch.Tensor,
    key: torch.Tensor,
    pooled_probabilities: torch.Tensor | None,
    *,
    layer_id: int,
    runtime: SparseAttentionRuntime,
    sparse_ratio: float | None,
    cdf_threshold: float | None,
    patch_key_len: int,
    keep_special_blocks: bool = True,
    q_block_size: int = 128,
    k_block_size: int = 64,
    block_mask: torch.Tensor | None = None,
    exact_layer_budget: bool = False,
    secondary_probabilities: torch.Tensor | None = None,
    pool_mode: str = "avg",
    task_policy: str = "none",
    selection_scope: str = "row",
    frames: int | None = None,
    patches_per_frame: int | None = None,
    block_same_frame: torch.Tensor | None = None,
) -> torch.Tensor:
    """Resolve explicit, replayed, or newly selected masks in that priority order."""
    if block_mask is not None:
        return validate_block_mask(
            query,
            key,
            block_mask,
            q_block_size=q_block_size,
            k_block_size=k_block_size,
        )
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
        runtime.record_layer_mask(layer_id, replayed)
        return replayed
    if pooled_probabilities is None:
        raise ValueError("Block probabilities are required unless a mask is explicit or replayed")

    if exact_layer_budget:
        if cdf_threshold is not None:
            raise ValueError("Exact layer-wise block budgets cannot be combined with cdf_threshold")
        if not keep_special_blocks:
            raise ValueError("Exact layer-wise block budgets require keep_special_blocks=True")
        total_key_blocks = math.ceil(key.shape[-2] / k_block_size)
        has_special_tokens = patch_key_len < key.shape[-2]
        first_forced_block = (
            patch_key_len // k_block_size if has_special_tokens else total_key_blocks
        )
        forced_blocks = total_key_blocks - first_forced_block
        if pooled_probabilities.shape[-1] < first_forced_block:
            raise ValueError("Block probabilities do not cover all selectable patch blocks")
        removals = runtime.resolve_layer_removal_budget(
            total_blocks=total_key_blocks,
            forced_blocks=forced_blocks,
        )
        if layer_id >= len(removals):
            raise ValueError(f"No layer-wise removal budget for layer {layer_id}")
        remove_count = removals[layer_id]
        keep_count = first_forced_block - remove_count
        candidate_probabilities = pooled_probabilities[..., :first_forced_block]
        if pool_mode.startswith("dual_"):
            if secondary_probabilities is None:
                raise ValueError("Dual pooling requires the maximum-pooled selector map")
            same_frame = block_same_frame
            if task_policy != "none":
                if same_frame is None and (frames is None or patches_per_frame is None):
                    raise ValueError("Task-aware dual pooling requires frame metadata")
                if same_frame is None:
                    same_frame = build_same_frame_relation(
                        query_blocks=candidate_probabilities.shape[-2],
                        key_blocks=candidate_probabilities.shape[-1],
                        frames=frames,
                        patches_per_frame=patches_per_frame,
                        q_block_size=q_block_size,
                        k_block_size=k_block_size,
                        device=candidate_probabilities.device,
                    )
            dual_mode = (
                pool_mode
                if pool_mode in ("dual_intersection", "dual_union", "dual_budget")
                else "dual_budget"
            )
            candidate_mask = build_dual_patch_block_mask(
                candidate_probabilities,
                secondary_probabilities[..., :first_forced_block],
                mode=dual_mode,
                keep_count=keep_count,
                same_frame=same_frame,
                task_policy=task_policy,
                selection_scope=selection_scope,
            )
        else:
            candidate_mask = build_patch_block_mask_with_keep_count(
                candidate_probabilities,
                keep_count=keep_count,
                selection_scope=selection_scope,
            )
        if forced_blocks:
            forced_mask = torch.ones(
                (*candidate_mask.shape[:-1], forced_blocks),
                dtype=torch.bool,
                device=candidate_mask.device,
            )
            candidate_mask = torch.cat((candidate_mask, forced_mask), dim=-1)
        final_mask = validate_block_mask(
            query,
            key,
            candidate_mask,
            q_block_size=q_block_size,
            k_block_size=k_block_size,
        )
        if runtime.mask_mode == "capture":
            runtime.block_masks[layer_id] = final_mask.detach().clone()
        runtime.record_layer_mask(
            layer_id,
            final_mask,
            forced_blocks_per_row=forced_blocks,
        )
        return final_mask

    if pool_mode.startswith("dual_"):
        if secondary_probabilities is None:
            raise ValueError("Dual pooling requires the maximum-pooled selector map")
        if sparse_ratio is None:
            raise ValueError("Dual pooling requires sparse_ratio")
        keep_count = int(pooled_probabilities.shape[-1] * (1.0 - sparse_ratio))
        same_frame = block_same_frame
        if task_policy != "none":
            if same_frame is None and (frames is None or patches_per_frame is None):
                raise ValueError("Task-aware dual pooling requires frame metadata")
            if same_frame is None:
                same_frame = build_same_frame_relation(
                    query_blocks=pooled_probabilities.shape[-2],
                    key_blocks=pooled_probabilities.shape[-1],
                    frames=frames,
                    patches_per_frame=patches_per_frame,
                    q_block_size=q_block_size,
                    k_block_size=k_block_size,
                    device=pooled_probabilities.device,
                )
        dual_mode = (
            pool_mode
            if pool_mode in ("dual_intersection", "dual_union", "dual_budget")
            else "dual_budget"
        )
        patch_mask = build_dual_patch_block_mask(
            pooled_probabilities,
            secondary_probabilities,
            mode=dual_mode,
            keep_count=keep_count,
            same_frame=same_frame,
            task_policy=task_policy,
            selection_scope=selection_scope,
        )
    else:
        patch_mask = build_patch_block_mask(
            pooled_probabilities,
            sparse_ratio=sparse_ratio,
            cdf_threshold=cdf_threshold,
            selection_scope=selection_scope,
        )
    total_key_blocks = math.ceil(key.shape[-2] / k_block_size)
    missing_blocks = total_key_blocks - patch_mask.shape[-1]
    if missing_blocks < 0:
        raise ValueError("Patch mask contains more key blocks than the complete key tensor")
    if missing_blocks:
        padding = torch.zeros(
            (*patch_mask.shape[:-1], missing_blocks),
            dtype=torch.bool,
            device=patch_mask.device,
        )
        patch_mask = torch.cat((patch_mask, padding), dim=-1)

    if keep_special_blocks and patch_key_len < key.shape[-2]:
        first_special_block = patch_key_len // k_block_size
        patch_mask[..., first_special_block:] = True
    final_mask = validate_block_mask(
        query,
        key,
        patch_mask,
        q_block_size=q_block_size,
        k_block_size=k_block_size,
    )
    if runtime.mask_mode == "capture":
        runtime.block_masks[layer_id] = final_mask.detach().clone()
    runtime.record_layer_mask(
        layer_id,
        final_mask,
        forced_blocks_per_row=(
            math.ceil(key.shape[-2] / k_block_size) - patch_key_len // k_block_size
            if keep_special_blocks and patch_key_len < key.shape[-2]
            else 0
        ),
    )
    return final_mask
