"""Opt-in Anemoi DraftMap scoring for the stable MosaicAttention selector.

This module deliberately owns only descriptor pooling and probability scoring.
MosaicAttention continues to own mask construction, layer-wise budgets, special-token
handling, and sparse-attention execution.  Keeping the boundary narrow makes
``draft_score_backend="torch"`` a zero-diff rollback path.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from functools import lru_cache
from pathlib import Path

import torch
import torch.nn.functional as F


def _pool_descriptors(
    query: torch.Tensor,
    key: torch.Tensor,
    *,
    q_block_size: int,
    k_block_size: int,
    mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Match the stable 1-D selector's Avg/Max pooling exactly."""

    if query.ndim != 4 or key.ndim != 4:
        raise ValueError("Q and K must have shape (B, H, T, D)")
    if query.shape[:2] != key.shape[:2] or query.shape[-1] != key.shape[-1]:
        raise ValueError(f"Incompatible Q/K shapes: {query.shape}, {key.shape}")
    if mode not in ("avg", "max"):
        raise ValueError(f"Anemoi descriptor mode must be avg or max, got {mode!r}")
    if query.shape[-1] not in (64, 128):
        raise ValueError("Anemoi native DraftMap requires head_dim 64 or 128")

    batch, heads, _, head_dim = query.shape
    query_channels = query.reshape(batch * heads, query.shape[-2], head_dim).transpose(1, 2)
    key_channels = key.reshape(batch * heads, key.shape[-2], head_dim).transpose(1, 2)
    pool = F.avg_pool1d if mode == "avg" else F.max_pool1d
    pooled_query = pool(query_channels, kernel_size=q_block_size, ceil_mode=True)
    pooled_key = pool(key_channels, kernel_size=k_block_size, ceil_mode=True)
    # The native GEMM contract is contiguous FP16 BHSD.  The established VGGT
    # evaluation uses FP16 autocast; the explicit conversion also makes BF16
    # behavior deterministic and visible in profiling.
    pooled_query = (
        pooled_query.transpose(1, 2)
        .reshape(batch, heads, -1, head_dim)
        .to(torch.float16)
        .contiguous()
    )
    pooled_key = (
        pooled_key.transpose(1, 2)
        .reshape(batch, heads, -1, head_dim)
        .to(torch.float16)
        .contiguous()
    )
    return pooled_query, pooled_key


@lru_cache(maxsize=1)
def _load_anemoi_probability() -> Callable[..., torch.Tensor]:
    root_value = os.environ.get("MOSAICATTN_ANEMOI_ROOT")
    if not root_value:
        raise RuntimeError(
            "Set MOSAICATTN_ANEMOI_ROOT to the isolated Anemoi integration "
            "worktree before selecting draft_score_backend='anemoi_sm89'"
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
                f"process with MOSAICATTN_ANEMOI_ROOT={root}"
            )
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from anemoi.layers.attention.mpa.backends.sm89_k64 import (
        sm89_h3_draft_probability,
    )

    module_path = Path(sys.modules[sm89_h3_draft_probability.__module__].__file__).resolve()
    if root not in module_path.parents:
        raise RuntimeError(
            f"Anemoi DraftMap resolved to {module_path}, not requested root {root}"
        )
    return sm89_h3_draft_probability


@lru_cache(maxsize=1)
def _load_anemoi_pool() -> Callable[..., tuple[torch.Tensor, ...]]:
    """Resolve P1 pooling from the same checkout validated for scoring."""

    _load_anemoi_probability()
    from anemoi.layers.attention.mpa.backends.sm89_k64 import pool_sparsevggt_qk

    return pool_sparsevggt_qk


@lru_cache(maxsize=1)
def _load_anemoi_pack() -> Callable[..., tuple[torch.Tensor, ...]]:
    """Resolve the one-launch indexed Q/K/V pack from the validated checkout."""

    _load_anemoi_probability()
    from anemoi.layers.attention.mpa.backends.sm89_k64 import (
        pack_indexed_k64_qkv_fp16,
    )

    return pack_indexed_k64_qkv_fp16


def predict_anemoi_block_probabilities(
    query: torch.Tensor,
    key: torch.Tensor,
    *,
    q_block_size: int = 128,
    k_block_size: int = 64,
    mode: str = "avg",
    maxpool_weight: float = 0.5,
    operation: Callable[..., torch.Tensor] | None = None,
    fused_pool: bool = False,
    pool_operation: Callable[..., tuple[torch.Tensor, ...]] | None = None,
) -> torch.Tensor:
    """Return a rectangular Q-block x K-block native DraftMap."""

    native = operation or _load_anemoi_probability()
    native_pool = (pool_operation or _load_anemoi_pool()) if fused_pool else None
    if mode == "avg":
        if native_pool is not None:
            q_mean, k_mean, _, _ = native_pool(query, key, has_maxpool=False)
        else:
            q_mean, k_mean = _pool_descriptors(
                query,
                key,
                q_block_size=q_block_size,
                k_block_size=k_block_size,
                mode="avg",
            )
        return native(q_mean, k_mean)
    if mode == "max":
        if native_pool is not None:
            _, _, q_max, k_max = native_pool(query, key, has_maxpool=True)
        else:
            q_max, k_max = _pool_descriptors(
                query,
                key,
                q_block_size=q_block_size,
                k_block_size=k_block_size,
                mode="max",
            )
        return native(q_max, k_max, q_max, k_max, maxpool_weight=1.0)
    if mode != "anemoi_blend":
        raise ValueError(f"Unsupported Anemoi score mode: {mode}")
    if not 0.0 <= maxpool_weight <= 1.0:
        raise ValueError("maxpool_weight must be in [0, 1]")
    if native_pool is not None:
        q_mean, k_mean, q_max, k_max = native_pool(
            query, key, has_maxpool=True
        )
    else:
        q_mean, k_mean = _pool_descriptors(
            query,
            key,
            q_block_size=q_block_size,
            k_block_size=k_block_size,
            mode="avg",
        )
        q_max, k_max = _pool_descriptors(
            query,
            key,
            q_block_size=q_block_size,
            k_block_size=k_block_size,
            mode="max",
        )
    return native(
        q_mean,
        k_mean,
        q_max,
        k_max,
        maxpool_weight=maxpool_weight,
    )


def predict_anemoi_dual_block_probabilities(
    query: torch.Tensor,
    key: torch.Tensor,
    *,
    q_block_size: int = 128,
    k_block_size: int = 64,
    operation: Callable[..., torch.Tensor] | None = None,
    fused_pool: bool = False,
    pool_operation: Callable[..., tuple[torch.Tensor, ...]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return separate native Avg and Max maps for MosaicAttention dual_budget."""

    native = operation or _load_anemoi_probability()
    if fused_pool:
        pool = pool_operation or _load_anemoi_pool()
        q_mean, k_mean, q_max, k_max = pool(query, key, has_maxpool=True)
    else:
        q_mean, k_mean = _pool_descriptors(
            query,
            key,
            q_block_size=q_block_size,
            k_block_size=k_block_size,
            mode="avg",
        )
        q_max, k_max = _pool_descriptors(
            query,
            key,
            q_block_size=q_block_size,
            k_block_size=k_block_size,
            mode="max",
        )
    average = native(q_mean, k_mean)
    maximum = native(q_max, k_max, q_max, k_max, maxpool_weight=1.0)
    return average, maximum


__all__ = [
    "predict_anemoi_block_probabilities",
    "predict_anemoi_dual_block_probabilities",
]
