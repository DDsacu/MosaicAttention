from __future__ import annotations

from functools import partial
import json
import math
from pathlib import Path
from types import MethodType
from typing import Any

from sparse_vggt.config import SparseAttentionConfig
from sparse_vggt.integration.attention import sparse_global_attention_forward
from sparse_vggt.runtime import SparseAttentionRuntime


def _load_nvfp4_scale_profile(path: str) -> dict[int, tuple[float, float, float]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if "layer_scales" in payload:
        result = {
            int(layer): tuple(map(float, scales))
            for layer, scales in payload["layer_scales"].items()
        }
    else:
        scales = payload.get("scales", payload)
        q = scales.get("q_tensor_scale")
        k = scales.get("k_tensor_scale")
        v = scales.get("v_tensor_scale")
        if not all(isinstance(values, list) for values in (q, k, v)):
            raise ValueError("NVFP4 profile must contain layer_scales or Anemoi Q/K/V arrays")
        if len(q) != len(k) or len(q) != len(v):
            raise ValueError("NVFP4 Q/K/V scale arrays must have equal length")
        result = {index: tuple(map(float, values)) for index, values in enumerate(zip(q, k, v))}
    if not result or any(
        len(values) != 3
        or any(not math.isfinite(value) or value <= 0.0 for value in values)
        for values in result.values()
    ):
        raise ValueError("Every NVFP4 layer scale must contain three positive finite values")
    return result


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
        evg_fp16_fraction=config.evg_fp16_fraction,
        fake_fp8_fraction=config.fake_fp8_fraction,
        fake_precision_policy=config.fake_precision_policy,
        fake_precision_seed=config.fake_precision_seed,
        mixed_fp8_fraction=config.mixed_fp8_fraction,
        mixed_precision_policy=config.mixed_precision_policy,
        mixed_precision_seed=config.mixed_precision_seed,
        nvfp4_scales=config.nvfp4_scales,
        reuse_backend_workspaces=config.reuse_backend_workspaces,
        evg_route_cache_mode=config.evg_route_cache_mode,
    )
    runtime.set_backend(config.backend)
    runtime.set_mask_mode(config.mask_mode)
    runtime.profile = config.profile
    runtime.run_selector_on_replay = config.run_selector_on_replay
    runtime.evg_fp16_fraction = config.evg_fp16_fraction
    runtime.fake_fp8_fraction = config.fake_fp8_fraction
    runtime.fake_precision_policy = config.fake_precision_policy
    runtime.fake_precision_seed = config.fake_precision_seed
    runtime.mixed_fp8_fraction = config.mixed_fp8_fraction
    runtime.mixed_precision_policy = config.mixed_precision_policy
    runtime.mixed_precision_seed = config.mixed_precision_seed
    runtime.nvfp4_scales = config.nvfp4_scales
    runtime.reuse_backend_workspaces = config.reuse_backend_workspaces
    runtime.evg_route_cache_mode = config.evg_route_cache_mode

    if config.dynamic_selector_profile is not None:
        from sparse_vggt.dynamic_dual_calibration import ConditionalDualCalibrator

        profile = json.loads(Path(config.dynamic_selector_profile).read_text(encoding="utf-8"))
        metadata = profile.get("conditional_calibrators")
        if not isinstance(metadata, dict) or not metadata:
            raise ValueError("dynamic selector profile has no conditional_calibrators")
        runtime.dynamic_calibrators = {
            int(layer_id): ConditionalDualCalibrator.from_metadata(model_metadata)
            for layer_id, model_metadata in metadata.items()
        }
    runtime.nvfp4_layer_scales = (
        _load_nvfp4_scale_profile(config.nvfp4_scale_profile)
        if config.nvfp4_scale_profile is not None
        else {}
    )

    aggregator = _get_aggregator(model_or_aggregator)
    num_layers = len(aggregator.global_blocks)
    if runtime.nvfp4_layer_scales and set(runtime.nvfp4_layer_scales) != set(
        range(num_layers)
    ):
        raise ValueError(f"NVFP4 scale profile must define exactly layers 0..{num_layers - 1}")
    layer_ratios = config.layer_sparse_ratios
    if config.token_layout in (
        "temporal_ragged_3d_stage2",
        "anemoi_ragged_2d_calibrated",
    ) and layer_ratios is None:
        if config.sparse_ratio is None:
            raise ValueError("Ragged layouts require a scalar or per-layer sparsity schedule")
        # The opt-in Stage-2 experiment uses the same integer network-budget
        # allocator as explicit layer-wise schedules.  This prevents temporal
        # Q-row rounding from silently changing the requested amount of work.
        layer_ratios = (config.sparse_ratio,) * num_layers
    if layer_ratios is not None and len(layer_ratios) != num_layers:
        raise ValueError(
            f"Expected {num_layers} layer sparsity ratios, got {len(layer_ratios)}"
        )
    runtime.set_layer_sparse_ratios(layer_ratios)
    enabled_layers = None if config.sparse_layer_ids is None else set(config.sparse_layer_ids)
    if enabled_layers is not None and any(layer_id >= num_layers for layer_id in enabled_layers):
        raise ValueError(f"sparse_layer_ids must be smaller than {num_layers}")
    if config.token_layout == "temporal_ragged_3d_stage2" and any(
        layer_id >= num_layers for layer_id in config.temporal_ragged_layer_ids
    ):
        raise ValueError(f"temporal_ragged_layer_ids must be smaller than {num_layers}")
    if config.token_layout == "anemoi_ragged_2d_calibrated" and any(
        layer_id >= num_layers for layer_id in runtime.dynamic_calibrators
    ):
        raise ValueError(f"dynamic calibrator layer ids must be smaller than {num_layers}")
    for layer_id, block in enumerate(aggregator.global_blocks):
        attention = block.attn
        if not hasattr(attention, "_sparse_vggt_original_forward"):
            attention._sparse_vggt_original_forward = attention.forward
        if enabled_layers is not None and layer_id not in enabled_layers:
            # Repeated calibration calls may select a different single layer.
            # Restore non-selected layers instead of leaving an old sparse
            # forward installed from the previous sensitivity trial.
            attention.forward = attention._sparse_vggt_original_forward
            continue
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
