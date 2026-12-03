from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from sparse_vggt.anemoi_selector import (
    predict_anemoi_block_probabilities,
    predict_anemoi_dual_block_probabilities,
)
from sparse_vggt.anemoi_ragged_2d import (
    predict_anemoi_ragged_dual_probabilities,
    predict_native_anemoi_ragged_dual_probabilities,
)
from sparse_vggt.anemoi_ragged_2d_inference import (
    build_complete_k64_valid_counts,
    expand_region_scores_to_k64,
    resolve_anemoi_ragged_2d_mask,
)
from sparse_vggt.backends import run_sparse_backend
from sparse_vggt.config import SparseAttentionConfig
from sparse_vggt.mask import _descending_rank_score, resolve_block_mask
from sparse_vggt.mask_selection import (
    predict_oracle_block_scores,
    predict_special_key_scores,
    predict_value_block_scores,
)
from sparse_vggt.quantization import fake_quant_int4
from sparse_vggt.dynamic_dual_calibration import predict_calibrated_dual_scores
from sparse_vggt.ragged_3d_selector import (
    predict_temporal_paired_ragged_3d_dual_probabilities,
)
from sparse_vggt.runtime import SparseAttentionRuntime
from sparse_vggt.selector import predict_block_probabilities, predict_dual_block_probabilities
from sparse_vggt.temporal_stage2 import resolve_temporal_stage2_block_mask
from sparse_vggt.tokens import get_patch_tokens, get_special_tokens


def assemble_sequence_major_attention_output(
    patch_output: torch.Tensor,
    special_output: torch.Tensor | None,
    *,
    batch: int,
    heads: int,
    frames: int,
    patches_per_frame: int,
    special_tokens_per_frame: int,
    head_dim: int,
) -> torch.Tensor:
    """Assemble one contiguous [B,T,H*D] tensor without a second transpose copy.

    The legacy path concatenates in head-major order and then materializes a
    second full tensor when flattening the transposed H/D dimensions. P2 first
    presents both inputs as [B,F,T,H,D], so ``torch.cat`` itself produces the
    sequence-major contiguous allocation consumed by the output projection.
    """

    patch_sequence = patch_output.view(
        batch, heads, frames, patches_per_frame, head_dim
    ).permute(0, 2, 3, 1, 4)
    if special_output is None:
        output = patch_sequence.contiguous()
    else:
        special_sequence = special_output.to(patch_output.dtype).view(
            batch,
            heads,
            frames,
            special_tokens_per_frame,
            head_dim,
        ).permute(0, 2, 3, 1, 4)
        output = torch.cat((special_sequence, patch_sequence), dim=2)
    return output.view(batch, -1, heads * head_dim)


def sparse_global_attention_forward(
    self,
    x: torch.Tensor,
    pos: torch.Tensor | None = None,
    xpos: torch.Tensor | None = None,
    attn_mask: torch.Tensor | None = None,
    *,
    layer_id: int,
    layer_sparse_ratio: float | None,
    config: SparseAttentionConfig,
    runtime: SparseAttentionRuntime,
) -> torch.Tensor:
    """Drop-in forward for one VGGT global-attention module."""
    if self.training:
        raise NotImplementedError("Sparse-VGGT currently supports eval/inference mode only")
    if pos is None:
        pos = xpos
    if attn_mask is not None:
        raise NotImplementedError("Sparse attention does not support an external attn_mask")
    if pos is None:
        raise ValueError("Sparse global attention requires VGGT 2D positions to infer frames")

    batch, total_tokens, hidden_dim = x.shape
    heads = self.num_heads
    head_dim = hidden_dim // heads
    if runtime.input_grid is None:
        height = int(pos[..., 0].max())
        width = int(pos[..., 1].max())
    else:
        height, width = runtime.input_grid
    tokens_per_frame = height * width + config.num_special_tokens
    if total_tokens % tokens_per_frame:
        raise ValueError(
            f"Cannot split {total_tokens} tokens into frames of {tokens_per_frame} tokens"
        )
    frames = total_tokens // tokens_per_frame

    qkv = self.qkv(x).reshape(batch, total_tokens, 3, heads, head_dim)
    q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
    q, k = self.q_norm(q), self.k_norm(k)
    if self.rope is not None:
        q = self.rope(q, pos)
        k = self.rope(k, pos)
    if getattr(self, "attention_observer", None) is not None:
        self.attention_observer(q=q.detach(), k=k.detach(), scale=self.scale)
    selector_q, selector_k = q, k
    quant_stats = None
    if config.qk_quant_mode == "fake_int4" and config.qk_quant_selector:
        selector_q, q_stats = fake_quant_int4(q, group_size=config.qk_quant_group_size)
        selector_k, k_stats = fake_quant_int4(k, group_size=config.qk_quant_group_size)
        quant_stats = {"q": q_stats, "k": k_stats}
    if config.qk_quant_mode == "fake_int4" and config.qk_quant_selector:
        runtime.record_quant_stats(layer_id, quant_stats)

    special_q = get_special_tokens(q, frames, tokens_per_frame, config.num_special_tokens)
    special_k = get_special_tokens(k, frames, tokens_per_frame, config.num_special_tokens)
    special_v = get_special_tokens(v, frames, tokens_per_frame, config.num_special_tokens)
    patch_q = get_patch_tokens(selector_q, frames, tokens_per_frame, config.num_special_tokens)
    patch_k = get_patch_tokens(selector_k, frames, tokens_per_frame, config.num_special_tokens)
    patch_v = get_patch_tokens(v, frames, tokens_per_frame, config.num_special_tokens)
    if config.qk_quant_mode == "fake_int4" and not config.qk_quant_selector:
        patch_q, q_stats = fake_quant_int4(patch_q, group_size=config.qk_quant_group_size)
        patch_k, k_stats = fake_quant_int4(patch_k, group_size=config.qk_quant_group_size)
        runtime.record_quant_stats(layer_id, {"q": q_stats, "k": k_stats})

    original_patch_tokens = patch_q.shape[-2]
    spatial_layout = None
    anemoi_ragged_layout = None
    temporal_layout = None
    anemoi_draft_q = None
    anemoi_draft_k = None
    anemoi_sm120_prepared = None
    anemoi_sm120_linear = False
    temporal_draft_q = None
    temporal_draft_k = None
    block_same_frame = None
    if config.token_layout == "hybrid_2d":
        spatial_layout = runtime.resolve_hybrid_spatial_layout(
            frames=frames,
            grid_height=height,
            grid_width=width,
            tile_height=config.spatial_tile_height,
            tile_width=config.spatial_tile_width,
            q_block_size=config.q_block_size,
            k_block_size=config.k_block_size,
            device=patch_q.device,
        )
        patch_q = spatial_layout.pack(patch_q)
        patch_k = spatial_layout.pack(patch_k)
        patch_v = spatial_layout.pack(patch_v)
        block_same_frame = spatial_layout.same_frame_relation()
    elif (
        config.token_layout == "anemoi_ragged_2d_calibrated"
        and layer_id in runtime.dynamic_calibrators
    ):
        anemoi_ragged_layout = runtime.resolve_anemoi_ragged_2d_layout(
            frames=frames,
            grid_height=height,
            grid_width=width,
            device=patch_q.device,
        )
        # Calibration was fitted on the logical Anemoi Q128 regions. Draft
        # pooling therefore reads raster-order tokens, while sparse execution
        # consumes the matching padded physical order.
        anemoi_draft_q, anemoi_draft_k = patch_q, patch_k
        if config.backend == "anemoi_sm120_nvfp4_int8_fp8_sparse":
            from sparse_vggt.backends.anemoi_sm120 import prepare_dualcalib_inputs

            anemoi_sm120_prepared = prepare_dualcalib_inputs(
                patch_q,
                patch_k,
                patch_v,
                special_q,
                special_k,
                special_v,
                packed_to_original=anemoi_ragged_layout.packed_to_original,
                slot_valid=anemoi_ragged_layout.slot_valid,
                valid_counts=anemoi_ragged_layout.valid_counts,
                nvfp4_scales=runtime.nvfp4_layer_scales.get(
                    layer_id, config.nvfp4_scales
                ),
            )
            patch_q = anemoi_sm120_prepared.query_fp16
            patch_k = anemoi_sm120_prepared.patch_key_fp16
            patch_v = anemoi_sm120_prepared.patch_value_fp16
        elif (
            config.backend.startswith("evg_d64")
            and config.qk_quant_mode == "none"
        ):
            from sparse_vggt.anemoi_selector import _load_anemoi_pack

            patch_q, patch_k, patch_v = _load_anemoi_pack()(
                patch_q.to(torch.float16),
                patch_k.to(torch.float16),
                patch_v.to(torch.float16),
                anemoi_ragged_layout.packed_to_original,
                anemoi_ragged_layout.slot_valid,
            )
        else:
            patch_q = anemoi_ragged_layout.pack(patch_q)
            patch_k = anemoi_ragged_layout.pack(patch_k)
            patch_v = anemoi_ragged_layout.pack(patch_v)
    elif (
        config.token_layout == "temporal_ragged_3d_stage2"
        and layer_id in config.temporal_ragged_layer_ids
    ):
        temporal_layout = runtime.resolve_temporal_paired_ragged_3d_layout(
            frames=frames,
            grid_height=height,
            grid_width=width,
            device=patch_q.device,
        )
        # Draft pooling consumes logical raster-order patches; only the full
        # sparse kernel consumes the physical temporal-ragged packing.
        temporal_draft_q = patch_q
        temporal_draft_k = patch_k
        patch_q = temporal_layout.pack_q(patch_q)
        patch_k = temporal_layout.pack_kv(patch_k)
        patch_v = temporal_layout.pack_kv(patch_v)

    if (
        config.backend == "anemoi_sm120_nvfp4_int8_fp8_sparse"
        and anemoi_sm120_prepared is None
    ):
        from sparse_vggt.backends.anemoi_sm120 import (
            linear_pack_metadata,
            prepare_dualcalib_inputs,
        )

        metadata_key = (
            "anemoi_sm120_linear_q128",
            original_patch_tokens,
            patch_q.device.type,
            patch_q.device.index,
        )
        metadata = runtime.spatial_layout_cache.get(metadata_key)
        if metadata is None:
            metadata = linear_pack_metadata(original_patch_tokens, patch_q.device)
            runtime.spatial_layout_cache[metadata_key] = metadata
        anemoi_sm120_prepared = prepare_dualcalib_inputs(
            patch_q,
            patch_k,
            patch_v,
            special_q,
            special_k,
            special_v,
            packed_to_original=metadata[0],
            slot_valid=metadata[1],
            valid_counts=metadata[2],
            nvfp4_scales=runtime.nvfp4_layer_scales.get(
                layer_id, config.nvfp4_scales
            ),
        )
        anemoi_sm120_linear = True

    special_output = (
        F.scaled_dot_product_attention(special_q, k, v) if special_q is not None else None
    )
    if anemoi_sm120_prepared is not None and not anemoi_sm120_linear:
        complete_k = anemoi_sm120_prepared.key_fp16
        complete_v = anemoi_sm120_prepared.value_fp16
    elif special_k is None:
        complete_k, complete_v = patch_k, patch_v
    else:
        complete_k = torch.cat((patch_k, special_k), dim=-2)
        complete_v = torch.cat((patch_v, special_v), dim=-2)

    skip_selector = runtime.mask_mode == "replay" and not runtime.run_selector_on_replay
    probabilities = None
    secondary_probabilities = None
    calibrator = None
    value_scores = None
    special_scores = None
    if not skip_selector:
        selector_start = runtime.start_event()
        if anemoi_ragged_layout is not None:
            if anemoi_sm120_prepared is not None:
                from sparse_vggt.backends.anemoi_sm120 import dual_probabilities

                probabilities, secondary_probabilities = dual_probabilities(
                    anemoi_sm120_prepared
                )
            elif config.draft_score_backend == "anemoi_sm89_fused_pool":
                probabilities, secondary_probabilities = (
                    predict_native_anemoi_ragged_dual_probabilities(
                        patch_q,
                        patch_k,
                        layout=anemoi_ragged_layout,
                    )
                )
            else:
                probabilities, secondary_probabilities = (
                    predict_anemoi_ragged_dual_probabilities(
                        anemoi_draft_q,
                        anemoi_draft_k,
                        layout=anemoi_ragged_layout,
                    )
                )
            probabilities = expand_region_scores_to_k64(
                probabilities, anemoi_ragged_layout
            )
            secondary_probabilities = expand_region_scores_to_k64(
                secondary_probabilities, anemoi_ragged_layout
            )
        elif temporal_layout is not None:
            probabilities, secondary_probabilities, _ = (
                predict_temporal_paired_ragged_3d_dual_probabilities(
                    temporal_draft_q,
                    temporal_draft_k,
                    layout=temporal_layout,
                )
            )
        elif config.mask_score_mode in ("oracle_mass", "oracle_pv"):
            probabilities = predict_oracle_block_scores(
                patch_q,
                complete_k,
                complete_v,
                patch_key_len=patch_k.shape[-2],
                q_block_size=config.q_block_size,
                k_block_size=config.k_block_size,
                mode=config.mask_score_mode,
            )
        elif config.pool_mode.startswith("dual_"):
            if config.draft_score_backend.startswith("anemoi_sm89"):
                probabilities, secondary_probabilities = (
                    predict_anemoi_dual_block_probabilities(
                        patch_q,
                        patch_k,
                        q_block_size=config.q_block_size,
                        k_block_size=config.k_block_size,
                        fused_pool=(
                            config.draft_score_backend == "anemoi_sm89_fused_pool"
                        ),
                    )
                )
            else:
                secondary_pool_mode = {
                    "dual_avg_max_avg": "max_avg",
                    "dual_avg_avg_max": "avg_max",
                }.get(config.pool_mode, "max")
                probabilities, secondary_probabilities = predict_dual_block_probabilities(
                    patch_q,
                    patch_k,
                    q_block_size=config.q_block_size,
                    k_block_size=config.k_block_size,
                    secondary_pool_mode=secondary_pool_mode,
                )
        elif config.draft_score_backend.startswith("anemoi_sm89"):
            probabilities = predict_anemoi_block_probabilities(
                patch_q,
                patch_k,
                q_block_size=config.q_block_size,
                k_block_size=config.k_block_size,
                mode=config.pool_mode,
                maxpool_weight=config.anemoi_maxpool_weight,
                fused_pool=(
                    config.draft_score_backend == "anemoi_sm89_fused_pool"
                ),
            )
        else:
            probabilities = predict_block_probabilities(
                patch_q,
                patch_k,
                q_block_size=config.q_block_size,
                k_block_size=config.k_block_size,
                pool_mode=config.pool_mode,
            )
        calibrator = runtime.dynamic_calibrators.get(layer_id)
        if calibrator is not None:
            if probabilities is None or secondary_probabilities is None:
                raise RuntimeError(
                    "dynamic selector profile requires Avg/Max dual selector scores"
                )
            if anemoi_ragged_layout is not None:
                query_valid_counts = anemoi_ragged_layout.valid_counts
                key_valid_counts = anemoi_ragged_layout.physical_k64_counts
            else:
                query_valid_counts = torch.clamp(
                    patch_q.shape[-2]
                    - torch.arange(
                        probabilities.shape[-2], device=patch_q.device
                    )
                    * config.q_block_size,
                    min=0,
                    max=config.q_block_size,
                )
                key_valid_counts = torch.clamp(
                    patch_k.shape[-2]
                    - torch.arange(
                        probabilities.shape[-1], device=patch_k.device
                    )
                    * config.k_block_size,
                    min=0,
                    max=config.k_block_size,
                )
            probabilities = predict_calibrated_dual_scores(
                probabilities,
                secondary_probabilities,
                calibrator=calibrator,
                query_valid_counts=query_valid_counts,
                key_valid_counts=key_valid_counts,
                frames=frames,
                grid_height=height,
                grid_width=width,
                q_block_size=config.q_block_size,
                k_block_size=config.k_block_size,
            )
            secondary_probabilities = None
        if config.mask_score_mode in ("value", "value_special"):
            value_scores = predict_value_block_scores(patch_v, k_block_size=config.k_block_size)
        if config.mask_score_mode in ("special", "value_special"):
            if special_q is None:
                raise ValueError("Special-token saliency requires special query tokens")
            saliency_query = special_q
            if config.special_score_tokens == "camera":
                saliency_query = special_q.reshape(
                    batch, heads, frames, config.num_special_tokens, head_dim
                )[..., 0, :]
            special_scores = predict_special_key_scores(
                saliency_query,
                complete_k,
                patch_key_len=patch_k.shape[-2],
                k_block_size=config.k_block_size,
            )
        runtime.end_event(layer_id, "selector", selector_start)
        if runtime.concentration_accumulator is not None:
            runtime.concentration_accumulator.update(layer_id, probabilities)
    mask_start = runtime.start_event()
    if anemoi_ragged_layout is not None:
        block_mask = resolve_anemoi_ragged_2d_mask(
            patch_q,
            complete_k,
            probabilities,
            layout=anemoi_ragged_layout,
            layer_id=layer_id,
            runtime=runtime,
            selection_scope=config.selection_scope,
            global_topk_impl=config.global_topk_impl,
            special_tokens=0 if special_k is None else special_k.shape[-2],
            q_block_size=config.q_block_size,
            k_block_size=config.k_block_size,
        )
    elif temporal_layout is not None:
        block_mask = resolve_temporal_stage2_block_mask(
            patch_q,
            complete_k,
            probabilities,
            secondary_probabilities,
            layer_id=layer_id,
            runtime=runtime,
            original_patch_tokens=original_patch_tokens,
            packed_patch_tokens=patch_k.shape[-2],
            selection_scope=config.selection_scope,
            q_block_size=config.q_block_size,
            k_block_size=config.k_block_size,
        )
    else:
        block_mask = resolve_block_mask(
            patch_q,
            complete_k,
            probabilities,
            layer_id=layer_id,
            runtime=runtime,
            sparse_ratio=config.sparse_ratio if layer_sparse_ratio is None else layer_sparse_ratio,
            cdf_threshold=config.cdf_threshold,
            patch_key_len=patch_k.shape[-2],
            keep_special_blocks=config.keep_special_blocks,
            q_block_size=config.q_block_size,
            k_block_size=config.k_block_size,
            exact_layer_budget=layer_sparse_ratio is not None,
            secondary_probabilities=secondary_probabilities,
            pool_mode=("avg" if calibrator is not None else config.pool_mode),
            task_policy=config.task_policy,
            selection_scope=config.selection_scope,
            frames=frames,
            patches_per_frame=height * width,
            block_same_frame=block_same_frame,
            value_scores=value_scores,
            special_scores=special_scores,
            value_score_weight=config.value_score_weight,
            special_score_weight=config.special_score_weight,
            dual_fill_mode=config.dual_fill_mode,
            global_topk_impl=config.global_topk_impl,
        )
    if anemoi_sm120_linear:
        from sparse_vggt.backends.anemoi_sm120 import insert_linear_k_padding

        block_mask = insert_linear_k_padding(
            block_mask,
            logical_patch_blocks=math.ceil(original_patch_tokens / config.k_block_size),
            physical_patch_blocks=anemoi_sm120_prepared.patch_key_blocks,
            prefix_blocks=anemoi_sm120_prepared.prefix_blocks,
        )
    runtime.end_event(layer_id, "mask", mask_start)
    precision_scores = None
    forced_precision_blocks = None
    if runtime.backend in (
        "fake_fp8_fp4_sparse",
        "anemoi_sm120_nvfp4_int8_fp8_sparse",
    ):
        if probabilities is None:
            raise RuntimeError("dynamic mixed-precision execution requires selector scores")
        precision_scores = probabilities
        if secondary_probabilities is not None:
            precision_scores = (
                _descending_rank_score(probabilities, compact=True)
                + _descending_rank_score(secondary_probabilities, compact=True)
            ) * 0.5
        missing = block_mask.shape[-1] - precision_scores.shape[-1]
        if missing < 0:
            raise RuntimeError("precision scores exceed the production mask")
        if missing:
            precision_scores = F.pad(precision_scores, (0, missing), value=-torch.inf)
        first_forced = (
            anemoi_sm120_prepared.patch_key_blocks
            if anemoi_sm120_prepared is not None
            else patch_k.shape[-2] // config.k_block_size
        ) if special_k is not None else block_mask.shape[-1]
        forced_precision_blocks = (
            torch.arange(block_mask.shape[-1], device=block_mask.device) >= first_forced
        )
    # Build layout-validity metadata before P2 releases the original token
    # views.  The stable frame-major path leaves both masks as ``None``; this
    # ordering only matters when the opt-in temporal-ragged layout and the
    # opt-in glue optimization are enabled together.
    query_valid_mask = None
    key_valid_mask = None
    key_valid_counts = None
    if anemoi_ragged_layout is not None:
        query_valid_mask = anemoi_ragged_layout.slot_valid
        key_valid_mask = anemoi_ragged_layout.slot_valid
        if special_k is not None:
            key_valid_mask = torch.cat(
                (
                    key_valid_mask,
                    torch.ones(
                        special_k.shape[-2],
                        dtype=torch.bool,
                        device=key_valid_mask.device,
                    ),
                )
            )
        if runtime.backend in (
            "evg_d64_int8_fp8_sparse",
            "anemoi_sm120_nvfp4_int8_fp8_sparse",
        ):
            key_valid_counts = build_complete_k64_valid_counts(
                anemoi_ragged_layout,
                special_tokens=0 if special_k is None else special_k.shape[-2],
                batch=batch,
            )
    elif temporal_layout is not None:
        query_valid_mask = temporal_layout.q_slot_valid
        key_valid_mask = temporal_layout.kv.slot_valid
        if special_k is not None:
            key_valid_mask = torch.cat(
                (
                    key_valid_mask,
                    torch.ones(
                        special_k.shape[-2],
                        dtype=torch.bool,
                        device=key_valid_mask.device,
                    ),
                )
            )
    # For the ordinary frame-major layout, account for the *real* token-pair
    # work rather than just boolean block occupancy.  This is metadata only:
    # it is used to match SparseVGGT-style masks against FastVGGT token merging
    # and does not participate in selection or kernel dispatch.  Ragged paths
    # already expose their own reference/physical budgets and are intentionally
    # left untouched here.
    if anemoi_sm120_linear:
        q_counts = metadata[2].to(torch.int64)
        prefix = anemoi_sm120_prepared.prefix_blocks
        native_k = anemoi_sm120_prepared.native_valid_k_counts.to(torch.int64)
        k_counts = torch.cat((native_k[:, prefix:], native_k[:, :prefix]), dim=-1)
        pair_cost = q_counts.view(1, 1, -1, 1) * k_counts.view(batch, 1, 1, -1)
        patch_pairs = int((block_mask.to(torch.int64) * pair_cost).sum().item())
        special_queries = 0 if special_q is None else special_q.shape[-2]
        runtime.record_effective_pairs(
            layer_id,
            selected=patch_pairs + batch * heads * special_queries * total_tokens,
            dense=batch * heads * total_tokens * total_tokens,
        )
    elif spatial_layout is None and anemoi_ragged_layout is None and temporal_layout is None:
        q_counts = torch.clamp(
            patch_q.shape[-2]
            - torch.arange(block_mask.shape[-2], device=patch_q.device)
            * config.q_block_size,
            min=0,
            max=config.q_block_size,
        ).to(torch.int64)
        k_counts = torch.clamp(
            complete_k.shape[-2]
            - torch.arange(block_mask.shape[-1], device=patch_q.device)
            * config.k_block_size,
            min=0,
            max=config.k_block_size,
        ).to(torch.int64)
        pair_cost = q_counts.view(1, 1, -1, 1) * k_counts.view(1, 1, 1, -1)
        patch_pairs = int((block_mask.to(torch.int64) * pair_cost).sum().item())
        special_queries = 0 if special_q is None else special_q.shape[-2]
        special_pairs = batch * heads * special_queries * complete_k.shape[-2]
        runtime.record_effective_pairs(
            layer_id,
            selected=patch_pairs + special_pairs,
            dense=batch * heads * total_tokens * total_tokens,
        )
    if anemoi_sm120_prepared is not None:
        # Dispatch consumes the already packed/quantized single-load buffers;
        # do not re-copy the logical selector tensors in the glue path.
        patch_q = anemoi_sm120_prepared.query_fp16
        complete_k = anemoi_sm120_prepared.key_fp16
        complete_v = anemoi_sm120_prepared.value_fp16
    if config.optimize_attention_glue:
        prepare_start = runtime.start_event()
        # These are exactly the contiguous FP16 operands that dispatch would
        # create. Moving the conversion to the caller lets us release the
        # FP32 RoPE/selector copies before the sparse kernel and makes the
        # backend return FP16 directly instead of restoring the FP32 Q dtype.
        patch_q = patch_q.contiguous().to(torch.float16)
        complete_k = complete_k.contiguous().to(torch.float16)
        complete_v = complete_v.contiguous().to(torch.float16)
        del (
            q,
            k,
            v,
            qkv,
            selector_q,
            selector_k,
            special_q,
            special_k,
            special_v,
            patch_k,
            patch_v,
            probabilities,
            secondary_probabilities,
            value_scores,
            special_scores,
            anemoi_draft_q,
            anemoi_draft_k,
            temporal_draft_q,
            temporal_draft_k,
        )
        runtime.end_event(layer_id, "attention_glue_prepare", prepare_start)
    patch_output = run_sparse_backend(
        patch_q,
        complete_k,
        complete_v,
        block_mask,
        backend=runtime.backend,
        layer_id=layer_id,
        runtime=runtime,
        query_valid_mask=query_valid_mask,
        key_valid_mask=key_valid_mask,
        key_valid_counts=key_valid_counts,
        precision_scores=precision_scores,
        forced_k_blocks=forced_precision_blocks,
        backend_prepared=anemoi_sm120_prepared,
    )
    if config.optimize_attention_glue:
        # Neither compute-mode backend nor the assembly path needs these large
        # tensors after the kernel. Capture/replay owns its detached mask copy.
        del patch_q, complete_k, complete_v, block_mask, precision_scores
    if anemoi_ragged_layout is not None:
        patch_output = anemoi_ragged_layout.unpack(patch_output)
    elif anemoi_sm120_linear:
        patch_output = patch_output[..., :original_patch_tokens, :]
    elif spatial_layout is not None:
        patch_output = spatial_layout.unpack(patch_output)
    elif temporal_layout is not None:
        patch_output = temporal_layout.unpack_q(patch_output)

    if config.optimize_attention_glue:
        assembly_start = runtime.start_event()
        output = assemble_sequence_major_attention_output(
            patch_output,
            special_output,
            batch=batch,
            heads=heads,
            frames=frames,
            patches_per_frame=height * width,
            special_tokens_per_frame=config.num_special_tokens,
            head_dim=head_dim,
        )
        runtime.end_event(layer_id, "attention_glue_assembly", assembly_start)
    else:
        patch_output = patch_output.view(batch, heads, frames, height * width, head_dim)
        if special_output is not None:
            special_output = special_output.view(
                batch, heads, frames, config.num_special_tokens, head_dim
            )
            output = torch.cat((special_output, patch_output), dim=-2)
        else:
            output = patch_output
        output = output.reshape(batch, heads, total_tokens, head_dim)
        output = output.transpose(1, 2).reshape(batch, total_tokens, hidden_dim)
    return self.proj_drop(self.proj(output))
