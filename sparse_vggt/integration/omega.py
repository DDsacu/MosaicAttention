from __future__ import annotations

from functools import partial
from types import MethodType
from typing import Any

from sparse_vggt.config import SparseAttentionConfig
from sparse_vggt.integration.omega_attention import sparse_omega_compute_attention
from sparse_vggt.runtime import SparseAttentionRuntime


def enable_sparse_omega_attention(
    model: Any,
    config: SparseAttentionConfig,
) -> SparseAttentionRuntime:
    aggregator = model.aggregator
    global_indices = [
        index
        for index, attention_type in enumerate(aggregator.inter_frame_attention_types)
        if attention_type == "global"
    ]
    runtime = SparseAttentionRuntime(
        backend=config.backend,
        profile=config.profile,
        evg_fp16_fraction=config.evg_fp16_fraction,
    )
    layer_ratios = config.layer_sparse_ratios
    if layer_ratios is not None and len(layer_ratios) != len(global_indices):
        raise ValueError(f"Expected {len(global_indices)} Omega layer ratios, got {len(layer_ratios)}")
    runtime.set_layer_sparse_ratios(layer_ratios)
    for sparse_layer_id, block_index in enumerate(global_indices):
        attention = aggregator.inter_frame_blocks[block_index].attn
        if not hasattr(attention, "_sparse_omega_original_compute_attention"):
            attention._sparse_omega_original_compute_attention = attention.compute_attention
        function = partial(
            sparse_omega_compute_attention,
            layer_id=sparse_layer_id,
            layer_sparse_ratio=None if layer_ratios is None else layer_ratios[sparse_layer_id],
            config=config,
            runtime=runtime,
        )
        attention.compute_attention = MethodType(function, attention)

    original = aggregator._run_inter_frame_attention_block
    if not hasattr(aggregator, "_sparse_omega_original_inter_frame"):
        aggregator._sparse_omega_original_inter_frame = original

    def wrapped(self, tokens, batch_size, num_frames, num_tokens, embed_dim, block_idx, attention_type):
        if attention_type == "global":
            attention = self.inter_frame_blocks[block_idx].attn
            attention._sparse_omega_frames = num_frames
            attention._sparse_omega_tokens_per_frame = num_tokens
            attention._sparse_omega_special_tokens = self.patch_token_start
        return self._sparse_omega_original_inter_frame(
            tokens, batch_size, num_frames, num_tokens, embed_dim, block_idx, attention_type
        )

    aggregator._run_inter_frame_attention_block = MethodType(wrapped, aggregator)
    aggregator.sparse_attention_config = config
    aggregator.sparse_attention_runtime = runtime
    return runtime
