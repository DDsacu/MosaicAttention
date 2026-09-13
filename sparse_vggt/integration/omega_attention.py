from __future__ import annotations

import torch
import torch.nn.functional as F

from sparse_vggt.backends import run_sparse_backend
from sparse_vggt.config import SparseAttentionConfig
from sparse_vggt.mask import resolve_block_mask
from sparse_vggt.quantization import fake_quant_int4
from sparse_vggt.runtime import SparseAttentionRuntime
from sparse_vggt.selector import predict_block_probabilities, predict_dual_block_probabilities
from sparse_vggt.tokens import get_patch_tokens, get_special_tokens


def sparse_omega_compute_attention(
    self,
    qkv: torch.Tensor,
    attn_bias=None,
    rope=None,
    *,
    layer_id: int,
    layer_sparse_ratio: float | None,
    config: SparseAttentionConfig,
    runtime: SparseAttentionRuntime,
) -> torch.Tensor:
    """VGGT-Omega inter-frame global attention using Sparse-VGGT backends."""
    if attn_bias is not None or rope is not None:
        raise ValueError("Omega sparse global attention expects no bias and no RoPE")
    frames = int(self._sparse_omega_frames)
    tokens_per_frame = int(self._sparse_omega_tokens_per_frame)
    special_tokens = int(self._sparse_omega_special_tokens)
    batch, total_tokens, _ = qkv.shape
    if total_tokens != frames * tokens_per_frame:
        raise ValueError(
            f"Omega sparse context mismatch: {total_tokens} != {frames}*{tokens_per_frame}"
        )
    hidden_dim = self.qkv.in_features
    heads = self.num_heads
    head_dim = hidden_dim // heads
    qkv = qkv.reshape(batch, total_tokens, 3, heads, head_dim)
    q, k, v = torch.unbind(qkv, 2)
    q, k, v = [tensor.transpose(1, 2) for tensor in (q, k, v)]
    if self.use_qk_norm:
        q, k = self.q_norm(q), self.k_norm(k)

    selector_q, selector_k = q, k
    if config.qk_quant_mode == "fake_int4" and config.qk_quant_selector:
        selector_q, q_stats = fake_quant_int4(q, group_size=config.qk_quant_group_size)
        selector_k, k_stats = fake_quant_int4(k, group_size=config.qk_quant_group_size)
        runtime.record_quant_stats(layer_id, {"q": q_stats, "k": k_stats})

    special_q = get_special_tokens(q, frames, tokens_per_frame, special_tokens)
    special_k = get_special_tokens(k, frames, tokens_per_frame, special_tokens)
    special_v = get_special_tokens(v, frames, tokens_per_frame, special_tokens)
    patch_q = get_patch_tokens(selector_q, frames, tokens_per_frame, special_tokens)
    patch_k = get_patch_tokens(selector_k, frames, tokens_per_frame, special_tokens)
    patch_v = get_patch_tokens(v, frames, tokens_per_frame, special_tokens)
    if config.qk_quant_mode == "fake_int4" and not config.qk_quant_selector:
        patch_q, q_stats = fake_quant_int4(patch_q, group_size=config.qk_quant_group_size)
        patch_k, k_stats = fake_quant_int4(patch_k, group_size=config.qk_quant_group_size)
        runtime.record_quant_stats(layer_id, {"q": q_stats, "k": k_stats})

    special_output = F.scaled_dot_product_attention(special_q, k, v)
    complete_k = torch.cat((patch_k, special_k), dim=-2)
    complete_v = torch.cat((patch_v, special_v), dim=-2)

    probabilities = None
    secondary_probabilities = None
    if runtime.mask_mode != "replay" or runtime.run_selector_on_replay:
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
    if probabilities is not None and runtime.concentration_accumulator is not None:
        runtime.concentration_accumulator.update(layer_id, probabilities)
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
        selection_scope=config.selection_scope,
        task_policy=config.task_policy,
        frames=frames,
        patches_per_frame=tokens_per_frame - special_tokens,
    )
    patch_output = run_sparse_backend(
        patch_q,
        complete_k,
        complete_v,
        block_mask,
        backend=runtime.backend,
        layer_id=layer_id,
        runtime=runtime,
    )
    patch_output = patch_output.view(batch, heads, frames, -1, head_dim)
    special_output = special_output.view(batch, heads, frames, special_tokens, head_dim)
    output = torch.cat((special_output, patch_output), dim=-2)
    output = output.reshape(batch, heads, total_tokens, head_dim)
    return output.transpose(1, 2).reshape(batch, total_tokens, hidden_dim)
