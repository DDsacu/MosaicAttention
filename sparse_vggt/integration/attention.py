from __future__ import annotations

import torch
import torch.nn.functional as F

from sparse_vggt.backends import run_sparse_backend
from sparse_vggt.config import SparseAttentionConfig
from sparse_vggt.mask import resolve_block_mask
from sparse_vggt.runtime import SparseAttentionRuntime
from sparse_vggt.selector import predict_block_probabilities, predict_dual_block_probabilities
from sparse_vggt.tokens import get_patch_tokens, get_special_tokens


def sparse_global_attention_forward(
    self,
    x: torch.Tensor,
    pos: torch.Tensor | None = None,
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
        raise ValueError("Sparse global attention requires VGGT 2D positions to infer frames")

    batch, total_tokens, hidden_dim = x.shape
    heads = self.num_heads
    head_dim = hidden_dim // heads
    height = int(pos[..., 0].max())
    width = int(pos[..., 1].max())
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

    special_q = get_special_tokens(q, frames, tokens_per_frame, config.num_special_tokens)
    special_k = get_special_tokens(k, frames, tokens_per_frame, config.num_special_tokens)
    special_v = get_special_tokens(v, frames, tokens_per_frame, config.num_special_tokens)
    patch_q = get_patch_tokens(q, frames, tokens_per_frame, config.num_special_tokens)
    patch_k = get_patch_tokens(k, frames, tokens_per_frame, config.num_special_tokens)
    patch_v = get_patch_tokens(v, frames, tokens_per_frame, config.num_special_tokens)

    spatial_layout = None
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

    special_output = (
        F.scaled_dot_product_attention(special_q, k, v) if special_q is not None else None
    )
    if special_k is None:
        complete_k, complete_v = patch_k, patch_v
    else:
        complete_k = torch.cat((patch_k, special_k), dim=-2)
        complete_v = torch.cat((patch_v, special_v), dim=-2)

    skip_selector = runtime.mask_mode == "replay" and not runtime.run_selector_on_replay
    probabilities = None
    secondary_probabilities = None
    if not skip_selector:
        selector_start = runtime.start_event()
        if config.pool_mode.startswith("dual_"):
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
        else:
            probabilities = predict_block_probabilities(
                patch_q,
                patch_k,
                q_block_size=config.q_block_size,
                k_block_size=config.k_block_size,
                pool_mode=config.pool_mode,
            )
        runtime.end_event(layer_id, "selector", selector_start)
        if runtime.concentration_accumulator is not None:
            runtime.concentration_accumulator.update(layer_id, probabilities)
    mask_start = runtime.start_event()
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
        pool_mode=config.pool_mode,
        task_policy=config.task_policy,
        selection_scope=config.selection_scope,
        frames=frames,
        patches_per_frame=height * width,
        block_same_frame=block_same_frame,
    )
    runtime.end_event(layer_id, "mask", mask_start)
    patch_output = run_sparse_backend(
        patch_q,
        complete_k,
        complete_v,
        block_mask,
        backend=runtime.backend,
        layer_id=layer_id,
        runtime=runtime,
    )
    if spatial_layout is not None:
        patch_output = spatial_layout.unpack(patch_output)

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
