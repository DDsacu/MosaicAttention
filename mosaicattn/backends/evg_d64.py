"""Opt-in adapter from MosaicAttention Q128xK64 masks to EVG SM89 D64 kernels.

This module is deliberately lazy and external-repo based. Importing
``mosaicattn`` does not import EVG, and the stable backends do not depend on
EVG being installed or built. Set ``MOSAICATTN_EVG_ROOT`` only when selecting
one of the experimental ``evg_d64_*`` backends.
"""

from __future__ import annotations

import os
from functools import lru_cache
import math
from pathlib import Path
import sys
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from mosaicattn.runtime import SparseAttentionRuntime


_Q_BLOCK = 128
_K_BLOCK = 64


def block_mask_to_absolute_route(
    block_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compact selected K64 IDs to the front of each Q128 route row.

    The returned route retains EVG's full physical ``K_blocks`` capacity, but
    the kernel reads only the leading ``counts`` entries. This conversion does
    not change the MosaicAttention selector or its binary mask.
    """

    if block_mask.ndim != 4 or block_mask.dtype != torch.bool:
        raise TypeError("block_mask must be bool [B,H,Q_blocks,K_blocks]")
    if block_mask.shape[-1] == 0:
        raise ValueError("block_mask must contain at least one K block")
    if block_mask.is_cuda:
        from mosaicattn.kernels.evg_adapter import compact_block_mask_cuda

        route, counts = compact_block_mask_cuda(block_mask)
    else:
        counts = block_mask.sum(dim=-1, dtype=torch.int32).contiguous()
        # CPU is only a correctness/debug fallback; production CUDA avoids the
        # O(K log K) argsort with a row-wise prefix-sum compaction kernel.
        route = (~block_mask).to(torch.uint8).argsort(dim=-1).to(torch.int32)
    # Avoid a host-device synchronization in every global-attention layer.
    # MosaicAttention's mask builder already guarantees a non-empty row; enable the
    # explicit CUDA audit only while debugging a new selector.
    validate_cuda = os.environ.get("MOSAICATTN_EVG_VALIDATE_ROUTES") == "1"
    if (not counts.is_cuda or validate_cuda) and bool((counts == 0).any()):
        raise ValueError("EVG routes require at least one selected K block per row")
    return route.contiguous(), counts.contiguous()


def resolve_absolute_route(
    block_mask: torch.Tensor,
    *,
    layer_id: int,
    runtime: SparseAttentionRuntime,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resolve one route under the configured bounded cache policy."""

    cache_mode = runtime.evg_route_cache_mode
    if cache_mode not in ("legacy", "replay_only", "disabled"):
        raise ValueError(f"Unsupported EVG route cache mode: {cache_mode}")
    cache_allowed = cache_mode == "legacy" or (
        cache_mode == "replay_only" and runtime.mask_mode == "replay"
    )
    if cache_allowed:
        cached = runtime.evg_routes.get(layer_id)
        if cached is not None and cached[2] is block_mask:
            return cached[0], cached[1]
    route, counts = block_mask_to_absolute_route(block_mask)
    if cache_allowed:
        runtime.evg_routes[layer_id] = (route, counts, block_mask)
    return route, counts


def pad_qkv_for_evg(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    runtime: SparseAttentionRuntime | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Tail-pad Q/K/V, optionally using one reusable fused CUDA workspace."""

    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError("query/key/value must have shape [B,H,T,D]")
    if key.shape != value.shape:
        raise ValueError("key/value shapes must match")
    if query.shape[-2] <= 0 or key.shape[-2] <= 0:
        raise ValueError("query/key token dimensions must be positive")
    if query.shape[0] != key.shape[0] or query.shape[1] % key.shape[1]:
        raise ValueError("query/key batch or head grouping mismatch")
    if query.shape[-1] != 64 or key.shape[-1] != 64:
        raise ValueError("the MosaicAttention EVG adapter requires head_dim=64")

    original_query_tokens = query.shape[-2]
    padded_query_tokens = ((original_query_tokens + _Q_BLOCK - 1) // _Q_BLOCK) * _Q_BLOCK
    original_key_tokens = key.shape[-2]
    padded_key_tokens = ((original_key_tokens + _K_BLOCK - 1) // _K_BLOCK) * _K_BLOCK

    query_pad = padded_query_tokens - original_query_tokens
    key_pad = padded_key_tokens - original_key_tokens
    if runtime is not None and query.is_cuda and (query_pad or key_pad):
        workspace_key = (
            query.device.type,
            query.device.index,
            query.dtype,
            query.shape[0],
            query.shape[1],
            key.shape[1],
            padded_query_tokens,
            padded_key_tokens,
            query.shape[-1],
        )
        workspace = runtime.evg_padded_workspaces.get(workspace_key)
        if workspace is None:
            # Bound persistent memory: VGGT evaluation can alternate several
            # aspect-ratio-derived token lengths. One workspace is enough for
            # the sequential 24-layer execution; retaining every historical
            # shape only inflates model-level peak memory.
            runtime.evg_padded_workspaces.clear()
            runtime.evg_valid_k_counts.clear()
            padded_query = torch.empty(
                (*query.shape[:-2], padded_query_tokens, query.shape[-1]),
                dtype=query.dtype,
                device=query.device,
            )
            padded_key = torch.empty(
                (*key.shape[:-2], padded_key_tokens, key.shape[-1]),
                dtype=key.dtype,
                device=key.device,
            )
            padded_value = torch.empty_like(padded_key)
            workspace = (padded_query, padded_key, padded_value)
            runtime.evg_padded_workspaces[workspace_key] = workspace
        from mosaicattn.kernels.evg_adapter import copy_pad_qkv_cuda

        copy_pad_qkv_cuda(query, key, value, *workspace)
        query, key, value = workspace
    else:
        # CPU tests and already-aligned inputs retain the simple reference path.
        query = F.pad(query, (0, 0, 0, query_pad))
        key = F.pad(key, (0, 0, 0, key_pad))
        value = F.pad(value, (0, 0, 0, key_pad))
    key_blocks = padded_key_tokens // _K_BLOCK
    valid_key = (
        query.device.type,
        query.device.index,
        query.shape[0],
        key_blocks,
        original_key_tokens,
    )
    valid_k_counts = (
        None if runtime is None else runtime.evg_valid_k_counts.get(valid_key)
    )
    if valid_k_counts is None:
        valid_k_counts = torch.full(
            (query.shape[0], key_blocks),
            _K_BLOCK,
            device=query.device,
            dtype=torch.int32,
        )
        tail = original_key_tokens - (key_blocks - 1) * _K_BLOCK
        valid_k_counts[:, -1] = tail
        if runtime is not None:
            runtime.evg_valid_k_counts[valid_key] = valid_k_counts
    return (
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        valid_k_counts.contiguous(),
        original_query_tokens,
    )


@lru_cache(maxsize=1)
def _load_evg_api() -> SimpleNamespace:
    root_value = os.environ.get("MOSAICATTN_EVG_ROOT")
    if not root_value:
        raise RuntimeError(
            "Set MOSAICATTN_EVG_ROOT to the isolated EVG D64 worktree and "
            "build its SM89 extension before selecting an evg_d64_* backend"
        )
    root = Path(root_value).expanduser().resolve()
    if not (root / "anemoi").is_dir():
        raise RuntimeError(f"EVG Anemoi package not found under {root}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from anemoi.layers.attention.mpa.backends import sm89_k64

    module_path = Path(sm89_k64.__file__).resolve()
    if root not in module_path.parents:
        raise RuntimeError(
            f"anemoi resolved to {module_path}, not MOSAICATTN_EVG_ROOT={root}"
        )
    native = sm89_k64._load_k64_ops()
    ops = SimpleNamespace(
        fp16_attention_q128=getattr(native, "fp16_attention_q128", None)
        or getattr(native, "q128_fp16_attention"),
        fp8_attention_q128=getattr(native, "fp8_attention_q128", None)
        or getattr(native, "q128_int8_attention"),
        mixed_attention_q128=getattr(native, "mixed_attention_q128", None)
        or getattr(native, "q128_mixed_attention"),
    )
    return SimpleNamespace(
        ops=ops,
        prepare_fp8=sm89_k64.prepare_k64_fp8_operands,
        allocate_fp8_workspace=getattr(sm89_k64, "allocate_k64_fp8_workspace", None),
        prepare_fp8_out=getattr(sm89_k64, "prepare_k64_fp8_operands_out", None),
    )


def resolve_evg_fp8_operands(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    runtime: SparseAttentionRuntime,
    api: SimpleNamespace | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Recompute FP8 operands into one bounded, reusable allocation.

    The input may have ragged logical Q/K tails.  EVG's out-quantizers write
    explicit zero padding into Q128/K64 physical storage and overwrite every
    scale.  Reuse is safe for VGGT's sequential current-stream execution; the
    next layer cannot overwrite the buffers before the previous attention
    launch has consumed them.
    """

    if api is None:
        api = _load_evg_api()
    padded_query_tokens = ((query.size(2) + _Q_BLOCK - 1) // _Q_BLOCK) * _Q_BLOCK
    padded_key_tokens = ((key.size(2) + _K_BLOCK - 1) // _K_BLOCK) * _K_BLOCK
    if (
        not runtime.reuse_backend_workspaces
        or api.allocate_fp8_workspace is None
        or api.prepare_fp8_out is None
    ):
        query = F.pad(query, (0, 0, 0, padded_query_tokens - query.size(2)))
        key_pad = padded_key_tokens - key.size(2)
        key = F.pad(key, (0, 0, 0, key_pad))
        value = F.pad(value, (0, 0, 0, key_pad))
        return api.prepare_fp8(query, key, value, query_block=_Q_BLOCK)
    workspace_key = (
        query.device.type,
        query.device.index,
        query.dtype,
        query.shape[0],
        query.shape[1],
        key.shape[1],
        padded_query_tokens,
        padded_key_tokens,
        query.shape[-1],
    )
    workspace = runtime.evg_quant_workspaces.get(workspace_key)
    if workspace is None:
        # Do not retain one large Q/K/V quantization workspace per aspect ratio.
        runtime.evg_quant_workspaces.clear()
        workspace = api.allocate_fp8_workspace(
            query, key, value, query_block=_Q_BLOCK
        )
        runtime.evg_quant_workspaces[workspace_key] = workspace
    return api.prepare_fp8_out(
        query,
        key,
        value,
        workspace,
        query_block=_Q_BLOCK,
    )


def run(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_mask: torch.Tensor,
    *,
    mode: str,
    layer_id: int,
    runtime: SparseAttentionRuntime,
    valid_k_counts: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute one EVG D64 mode while preserving the MosaicAttention binary mask."""

    if mode not in ("fp16", "int8_fp8", "mixed"):
        raise ValueError(f"Unsupported EVG D64 mode: {mode}")
    original_query, original_key, original_value = query, key, value
    padded_query_tokens = ((query.size(2) + _Q_BLOCK - 1) // _Q_BLOCK) * _Q_BLOCK
    padded_key_tokens = ((key.size(2) + _K_BLOCK - 1) // _K_BLOCK) * _K_BLOCK
    pad_start = runtime.start_event()
    supplied_valid_k_counts = valid_k_counts
    if mode in ("fp16", "mixed"):
        query, key, value, tail_valid_k_counts, original_query_tokens = pad_qkv_for_evg(
            query, key, value, runtime=runtime
        )
        valid_k_counts = tail_valid_k_counts
    else:
        # The P1 FP8 path fuses Q/K padding into quantization and V padding into
        # EVG's transpose/preprocess kernel, so no padded FP16 copies are needed.
        key_blocks = padded_key_tokens // _K_BLOCK
        valid_key = (
            query.device.type,
            query.device.index,
            query.shape[0],
            key_blocks,
            key.shape[2],
        )
        valid_k_counts = runtime.evg_valid_k_counts.get(valid_key)
        if valid_k_counts is None:
            valid_k_counts = torch.full(
                (query.shape[0], key_blocks),
                _K_BLOCK,
                device=query.device,
                dtype=torch.int32,
            )
            tail = key.shape[2] - (key_blocks - 1) * _K_BLOCK
            valid_k_counts[:, -1] = tail
            runtime.evg_valid_k_counts[valid_key] = valid_k_counts
        original_query_tokens = query.shape[2]
    if supplied_valid_k_counts is not None:
        expected_counts_shape = (query.shape[0], padded_key_tokens // _K_BLOCK)
        if (
            supplied_valid_k_counts.shape != expected_counts_shape
            or supplied_valid_k_counts.dtype != torch.int32
            or supplied_valid_k_counts.device != query.device
            or not supplied_valid_k_counts.is_contiguous()
        ):
            raise ValueError(
                "valid_k_counts must be contiguous CUDA/CPU int32 with shape "
                f"{expected_counts_shape} on the K/V device"
            )
        valid_k_counts = supplied_valid_k_counts
    runtime.end_event(layer_id, "backend_pad", pad_start)
    expected_shape = (
        original_query.shape[0],
        original_query.shape[1],
        padded_query_tokens // _Q_BLOCK,
        padded_key_tokens // _K_BLOCK,
    )
    if block_mask.shape != expected_shape:
        raise ValueError(
            f"block_mask shape {tuple(block_mask.shape)} does not match padded EVG "
            f"contract {expected_shape}"
        )
    route_start = runtime.start_event()
    route, retained_counts = resolve_absolute_route(
        block_mask, layer_id=layer_id, runtime=runtime
    )
    if mode == "mixed":
        high_counts = torch.round(
            retained_counts.float() * runtime.evg_fp16_fraction
        ).to(torch.int32)
        high_counts = torch.minimum(high_counts, retained_counts).contiguous()
        low_counts = (retained_counts - high_counts).contiguous()
    runtime.end_event(layer_id, "backend_route", route_start)
    api = _load_evg_api()
    scale = 1.0 / math.sqrt(original_query.size(-1))

    if mode == "fp16":
        native_start = runtime.start_event()
        output, _ = api.ops.fp16_attention_q128(
            query,
            key,
            value,
            route,
            retained_counts,
            valid_k_counts,
            scale,
        )
        runtime.end_event(
            layer_id, "backend_native", native_start, aliases=("attention_kernel",)
        )
    elif mode == "int8_fp8":
        quant_start = runtime.start_event()
        q8, k8, v8, q_scale, k_scale, v_scale = resolve_evg_fp8_operands(
            original_query,
            original_key,
            original_value,
            runtime=runtime,
            api=api,
        )
        runtime.end_event(layer_id, "backend_quant", quant_start)
        native_start = runtime.start_event()
        output, _ = api.ops.fp8_attention_q128(
            q8,
            k8,
            v8,
            route,
            retained_counts,
            q_scale,
            k_scale,
            v_scale,
            valid_k_counts,
            scale,
        )
        runtime.end_event(
            layer_id, "backend_native", native_start, aliases=("attention_kernel",)
        )
    else:
        # Debug split only: retained IDs are deterministic block-id order, so
        # the last fraction is rescued in FP16. A final quality-oriented mixed
        # policy must pass calibrated selector scores across this boundary.
        quant_start = runtime.start_event()
        q8, k8, v8, q_scale, k_scale, v_scale = resolve_evg_fp8_operands(
            original_query,
            original_key,
            original_value,
            runtime=runtime,
            api=api,
        )
        runtime.end_event(layer_id, "backend_quant", quant_start)
        native_start = runtime.start_event()
        output, _ = api.ops.mixed_attention_q128(
            q8,
            k8,
            v8,
            query,
            key,
            value,
            route,
            low_counts,
            route,
            high_counts,
            q_scale,
            k_scale,
            v_scale,
            valid_k_counts,
            0,
            scale,
        )
        runtime.end_event(
            layer_id, "backend_native", native_start, aliases=("attention_kernel",)
        )
    return output[..., :original_query_tokens, :]


__all__ = [
    "block_mask_to_absolute_route",
    "pad_qkv_for_evg",
    "resolve_evg_fp8_operands",
    "resolve_absolute_route",
    "run",
]
