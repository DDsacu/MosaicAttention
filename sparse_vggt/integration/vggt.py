from __future__ import annotations

from functools import partial
from types import MethodType
from typing import Any

from sparse_vggt.config import SparseAttentionConfig
from sparse_vggt.integration.attention import sparse_global_attention_forward
from sparse_vggt.runtime import SparseAttentionRuntime


def _get_aggregator(model_or_aggregator: Any):
    aggregator = getattr(model_or_aggregator, "aggregator", model_or_aggregator)
    if not hasattr(aggregator, "global_blocks"):
        raise TypeError("Expected a VGGT model or Aggregator with global_blocks")
    return aggregator


def enable_sparse_global_attention(
    model_or_aggregator: Any,
    config: SparseAttentionConfig | None = None,
    *,
    runtime: SparseAttentionRuntime | None = None,
) -> SparseAttentionRuntime:
    """Enable sparse attention without replacing the upstream aggregator forward."""
    config = config or SparseAttentionConfig()
    runtime = runtime or SparseAttentionRuntime(
        backend=config.backend,
        mask_mode=config.mask_mode,
        profile=config.profile,
        run_selector_on_replay=config.run_selector_on_replay,
    )
    runtime.set_backend(config.backend)
    runtime.set_mask_mode(config.mask_mode)
    runtime.profile = config.profile
    runtime.run_selector_on_replay = config.run_selector_on_replay

    aggregator = _get_aggregator(model_or_aggregator)
    num_layers = len(aggregator.global_blocks)
    layer_ratios = config.layer_sparse_ratios
    if layer_ratios is not None and len(layer_ratios) != num_layers:
        raise ValueError(
            f"Expected {num_layers} layer sparsity ratios, got {len(layer_ratios)}"
        )
    runtime.set_layer_sparse_ratios(layer_ratios)
    for layer_id, block in enumerate(aggregator.global_blocks):
        attention = block.attn
        if not hasattr(attention, "_sparse_vggt_original_forward"):
            attention._sparse_vggt_original_forward = attention.forward
        forward = partial(
            sparse_global_attention_forward,
            layer_id=layer_id,
            layer_sparse_ratio=None if layer_ratios is None else layer_ratios[layer_id],
            config=config,
            runtime=runtime,
        )
        attention.forward = MethodType(forward, attention)

    aggregator.sparse_attention_config = config
    aggregator.sparse_attention_runtime = runtime
    return runtime


def disable_sparse_global_attention(model_or_aggregator: Any) -> None:
    """Restore every original dense global-attention forward method."""
    aggregator = _get_aggregator(model_or_aggregator)
    for block in aggregator.global_blocks:
        attention = block.attn
        original = getattr(attention, "_sparse_vggt_original_forward", None)
        if original is not None:
            attention.forward = original
            del attention._sparse_vggt_original_forward
    for name in ("sparse_attention_config", "sparse_attention_runtime"):
        if hasattr(aggregator, name):
            delattr(aggregator, name)
