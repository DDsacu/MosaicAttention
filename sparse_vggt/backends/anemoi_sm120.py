"""DualCalib-owned routing over Anemoi's native SM120 D64 NVFP4/INT8 phases."""

from __future__ import annotations

import math
import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace

import torch

from sparse_vggt.precision_routing import split_fp8_fp4_routes
from sparse_vggt.runtime import SparseAttentionRuntime


@dataclass(frozen=True)
class SM120Prepared:
    q_pool: torch.Tensor
    k_pool: torch.Tensor
    query_fp16: torch.Tensor
    key_fp16: torch.Tensor
    value_fp16: torch.Tensor
    nvfp4_operands: tuple[torch.Tensor, ...]
    int8_fp8_operands: tuple[torch.Tensor, ...]
    q_max_pool: torch.Tensor
    k_max_pool: torch.Tensor
    global_scales: tuple[torch.Tensor, torch.Tensor, torch.Tensor]
    prefix_blocks: int
    patch_key_blocks: int
    native_valid_k_counts: torch.Tensor

    @property
    def patch_key_fp16(self) -> torch.Tensor:
        return self.key_fp16[..., self.prefix_blocks * 64 :, :]

    @property
    def patch_value_fp16(self) -> torch.Tensor:
        return self.value_fp16[..., self.prefix_blocks * 64 :, :]


@lru_cache(maxsize=1)
def _load_api() -> SimpleNamespace:
    root_value = os.environ.get("SPARSEVGGT_ANEMOI_ROOT")
    if not root_value:
        raise RuntimeError(
            "Set SPARSEVGGT_ANEMOI_ROOT to Anemoi commit 1765573 or newer "
            "before selecting the native SM120 mixed backend"
        )
    root = Path(root_value).expanduser().resolve()
    if not (root / "anemoi").is_dir():
        raise RuntimeError(f"Anemoi package not found under {root}")
    existing = sys.modules.get("anemoi")
    if existing is not None:
        module_file = getattr(existing, "__file__", None)
        if module_file is None or root not in Path(module_file).resolve().parents:
            raise RuntimeError(
                "A different Anemoi checkout is already imported; start a fresh "
                f"process with SPARSEVGGT_ANEMOI_ROOT={root}"
            )
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from anemoi.layers.attention.mpa import executor
    from anemoi.layers.attention.mpa.backends import sm120_q64

    for name in ("_run_sm120_phases", "_nvfp4_global_scales"):
        if not hasattr(executor, name):
            raise RuntimeError(f"Anemoi checkout lacks required D64 API {name}")
    return SimpleNamespace(
        prepare=sm120_q64.prepare_h3_sm120_operands,
        draft=sm120_q64.sm120_h3_draft_probability,
        run_phases=executor._run_sm120_phases,
        global_scales=executor._nvfp4_global_scales,
    )


def _require_sm120(tensor: torch.Tensor) -> None:
    if not tensor.is_cuda:
        raise ValueError("native NVFP4/INT8-FP8 attention requires CUDA tensors")
    if torch.cuda.get_device_capability(tensor.device) != (12, 0):
        raise RuntimeError("native NVFP4 attention requires SM120 (RTX 5090 class GPU)")


def prepare_dualcalib_inputs(
    patch_q: torch.Tensor,
    patch_k: torch.Tensor,
    patch_v: torch.Tensor,
    special_q: torch.Tensor | None,
    special_k: torch.Tensor | None,
    special_v: torch.Tensor | None,
    *,
    packed_to_original: torch.Tensor,
    slot_valid: torch.Tensor,
    valid_counts: torch.Tensor,
    nvfp4_scales: tuple[float, float, float],
) -> SM120Prepared:
    """Single-load ragged pack, Dual pooling, NVFP4 and INT8/FP8 preparation."""

    _require_sm120(patch_q)
    if patch_q.shape != patch_k.shape or patch_q.shape != patch_v.shape:
        raise ValueError("raster patch Q/K/V must share shape")
    specials = (special_q, special_k, special_v)
    if any(item is None for item in specials) and any(item is not None for item in specials):
        raise ValueError("special Q/K/V must be all present or all absent")
    prefix_tokens = 0 if special_q is None else special_q.shape[-2]
    qkv = (patch_q, patch_k, patch_v)
    if prefix_tokens:
        assert special_q is not None and special_k is not None and special_v is not None
        qkv = tuple(torch.cat((special, patch), dim=-2) for special, patch in zip(specials, qkv))
    api = _load_api()
    scales = api.global_scales(patch_q.device, tuple(map(float, nvfp4_scales)))
    prepared = api.prepare(
        *(tensor.to(torch.float16) for tensor in qkv),
        packed_to_original.clamp_min(0),
        slot_valid,
        valid_counts,
        prefix_tokens=prefix_tokens,
        query_block_size=128,
        has_nvfp4=True,
        has_int8=True,
        has_mxfp8=False,
        has_fp16=False,
        has_prefix_query_int8=False,
        has_maxpool=True,
        global_scales=scales,
    )
    prefix_blocks = math.ceil(prefix_tokens / 64)
    prefix_counts = torch.clamp(
        prefix_tokens
        - torch.arange(prefix_blocks, device=patch_q.device, dtype=torch.int32) * 64,
        min=0,
        max=64,
    )
    patch_counts = torch.stack(
        (valid_counts.clamp_max(64), (valid_counts - 64).clamp_min(0)), dim=-1
    ).flatten()
    native_valid_k_counts = torch.cat((prefix_counts, patch_counts)).view(1, -1)
    native_valid_k_counts = native_valid_k_counts.expand(patch_q.shape[0], -1).contiguous()
    return SM120Prepared(
        q_pool=prepared[0],
        k_pool=prepared[1],
        query_fp16=prepared[2],
        key_fp16=prepared[3],
        value_fp16=prepared[4],
        nvfp4_operands=tuple(prepared[5:11]),
        int8_fp8_operands=tuple(prepared[17:23]),
        q_max_pool=prepared[25],
        k_max_pool=prepared[26],
        global_scales=scales,
        prefix_blocks=prefix_blocks,
        patch_key_blocks=slot_valid.numel() // 64,
        native_valid_k_counts=native_valid_k_counts,
    )


def linear_pack_metadata(
    tokens: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Describe the existing frame-major sequence as contiguous Q128 regions."""

    if tokens <= 0:
        raise ValueError("tokens must be positive")
    packed = math.ceil(tokens / 128) * 128
    indices = torch.arange(packed, device=device)
    valid = indices < tokens
    counts = torch.clamp(
        tokens - torch.arange(packed // 128, device=device, dtype=torch.int32) * 128,
        min=0,
        max=128,
    )
    return indices.masked_fill(~valid, -1), valid, counts


def insert_linear_k_padding(
    block_mask: torch.Tensor,
    *,
    logical_patch_blocks: int,
    physical_patch_blocks: int,
    prefix_blocks: int,
) -> torch.Tensor:
    """Lower patch-first/mixed-tail K blocks to patch blocks plus a prefix."""

    extra = physical_patch_blocks - logical_patch_blocks
    if extra < 0 or extra > 1:
        raise ValueError("Q128 packing may add at most one physical K64 block")
    if prefix_blocks < 0:
        raise ValueError("prefix_blocks must be non-negative")
    empty = torch.zeros(
        (*block_mask.shape[:-1], extra), dtype=torch.bool, device=block_mask.device
    )
    prefix = torch.ones(
        (*block_mask.shape[:-1], prefix_blocks),
        dtype=torch.bool,
        device=block_mask.device,
    )
    return torch.cat(
        (
            block_mask[..., :logical_patch_blocks],
            empty,
            prefix,
        ),
        dim=-1,
    )


def dual_probabilities(prepared: SM120Prepared) -> tuple[torch.Tensor, torch.Tensor]:
    """Return separate logical Avg and Max DraftMaps from prepared descriptors."""

    api = _load_api()
    average = api.draft(prepared.q_pool, prepared.k_pool)
    maximum = api.draft(
        prepared.q_pool,
        prepared.k_pool,
        prepared.q_max_pool,
        prepared.k_max_pool,
        maxpool_weight=1.0,
    )
    return average, maximum


def _compact_routes(
    fp4: torch.Tensor,
    fp8: torch.Tensor,
    *,
    patch_key_blocks: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if fp4.is_cuda:
        from sparse_vggt.kernels.evg_adapter import compact_precision_routes_cuda

        return compact_precision_routes_cuda(
            fp4, fp8, patch_key_blocks=patch_key_blocks
        )
    if bool((fp4 & fp8).any()):
        raise ValueError("precision routes must be disjoint")
    key_blocks = fp4.shape[-1]
    native_ids = torch.cat(
        (
            torch.arange(patch_key_blocks) + key_blocks - patch_key_blocks,
            torch.arange(key_blocks - patch_key_blocks),
        )
    ).to(device=fp4.device, dtype=torch.int32)
    priority = torch.where(fp4, 0, torch.where(fp8, 1, 2))
    order = torch.argsort(priority, dim=-1, stable=True)
    route = native_ids[order]
    return route.contiguous(), fp4.sum(-1, dtype=torch.int32), fp8.sum(-1, dtype=torch.int32)


def run(
    block_mask: torch.Tensor,
    *,
    precision_scores: torch.Tensor,
    forced_k_blocks: torch.Tensor,
    fp8_fraction: float,
    policy: str,
    seed: int,
    layer_id: int,
    runtime: SparseAttentionRuntime,
    prepared: SM120Prepared,
) -> torch.Tensor:
    """Execute score-routed NVFP4 plus INT8-QK/FP8-PV with one softmax."""

    _require_sm120(prepared.query_fp16)
    fp8, fp4, stats = split_fp8_fp4_routes(
        block_mask,
        precision_scores,
        forced_k_blocks=forced_k_blocks,
        fp8_fraction=fp8_fraction,
        policy=policy,
        seed=seed,
    )
    route, fp4_counts, fp8_counts = _compact_routes(
        fp4, fp8, patch_key_blocks=prepared.patch_key_blocks
    )
    empty = torch.empty(0, dtype=torch.int32, device=block_mask.device)
    api = _load_api()
    output, _ = api.run_phases(
        query_block_size=128,
        ratios=(1.0 - fp8_fraction, fp8_fraction, 0.0, 0.0),
        query_fp16=prepared.query_fp16,
        key_fp16=prepared.key_fp16,
        value_fp16=prepared.value_fp16,
        block_ids=route,
        nvfp4_counts=fp4_counts,
        middle_counts=fp8_counts,
        fp16_counts=empty,
        valid_k_counts=prepared.native_valid_k_counts,
        layer=layer_id,
        fp16_prefix_blocks=0,
        prepared_nv_operands=prepared.nvfp4_operands,
        prepared_int8_operands=prepared.int8_fp8_operands,
        prepared_global_scales=prepared.global_scales,
    )
    runtime.precision_route_stats[layer_id] = {
        **stats,
        "backend": "anemoi_sm120_nvfp4_int8_fp8",
        "nvfp4_scales": list(
            runtime.nvfp4_layer_scales.get(layer_id, runtime.nvfp4_scales)
        ),
    }
    return output


__all__ = [
    "SM120Prepared",
    "dual_probabilities",
    "insert_linear_k_padding",
    "linear_pack_metadata",
    "prepare_dualcalib_inputs",
    "run",
]
