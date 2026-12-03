"""Opt-in adapter for Anemoi's native ragged-2D DraftMap layout.

Unlike :mod:`mosaicattn.ragged_2d_layout`, which independently partitions
Q128 and K64, Anemoi builds one spatial Q128 region layout.  Draft Q and K are
both pooled over those regions; every selected logical K region is later
materialized as two physical K64 stages.  This module preserves that contract
for the P2 diagnostic without changing MosaicAttention's production attention path.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import torch


@lru_cache(maxsize=8)
def _load_partition_module(root_text: str) -> tuple[Callable[..., Any], str]:
    root = Path(root_text).expanduser().resolve()
    source = root / "anemoi/layers/attention/mpa/ragged_2d.py"
    if not source.is_file():
        raise RuntimeError(f"Anemoi ragged-2D source not found: {source}")
    digest = hashlib.sha256(source.read_bytes()).hexdigest()
    module_name = f"_mosaicattn_anemoi_ragged_{digest[:16]}"
    module = sys.modules.get(module_name)
    if module is None:
        spec = importlib.util.spec_from_file_location(module_name, source)
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Cannot load Anemoi ragged-2D module: {source}")
        module = importlib.util.module_from_spec(spec)
        # dataclasses resolves postponed annotations through sys.modules.
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
    return module.make_ragged_2d_partition, digest


def _resolve_root(root: str | Path | None) -> Path:
    value = root if root is not None else os.environ.get("MOSAICATTN_ANEMOI_ROOT")
    if not value:
        raise RuntimeError(
            "Set MOSAICATTN_ANEMOI_ROOT or pass anemoi_root to use the opt-in "
            "ragged-2D P2 diagnostic"
        )
    return Path(value).expanduser().resolve()


@dataclass(frozen=True)
class AnemoiRagged2DLayout:
    frames: int
    grid_height: int
    grid_width: int
    region_capacity: int
    regions_per_frame: int
    packed_to_original: torch.Tensor
    slot_valid: torch.Tensor
    valid_counts: torch.Tensor
    original_to_packed: torch.Tensor
    source_root: str
    source_sha256: str

    @property
    def original_tokens(self) -> int:
        return self.frames * self.grid_height * self.grid_width

    @property
    def total_regions(self) -> int:
        return self.frames * self.regions_per_frame

    @property
    def packed_tokens(self) -> int:
        return self.total_regions * self.region_capacity

    @property
    def physical_k64_blocks(self) -> int:
        return self.total_regions * (self.region_capacity // 64)

    @property
    def physical_k64_counts(self) -> torch.Tensor:
        return self.slot_valid.view(self.total_regions, 2, 64).sum(dim=-1).reshape(-1).int()

    def pack(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim < 2 or tensor.shape[-2] != self.original_tokens:
            raise ValueError(
                f"Expected {self.original_tokens} tokens on axis -2, got {tensor.shape}"
            )
        if tensor.device != self.packed_to_original.device:
            raise ValueError("Layout and tensor must be on the same device")
        output = tensor.new_zeros(
            (*tensor.shape[:-2], self.packed_tokens, tensor.shape[-1])
        )
        output[..., self.slot_valid, :] = tensor.index_select(
            -2, self.packed_to_original[self.slot_valid]
        )
        return output.contiguous()

    def unpack(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim < 2 or tensor.shape[-2] != self.packed_tokens:
            raise ValueError(
                f"Expected {self.packed_tokens} packed tokens on axis -2, got {tensor.shape}"
            )
        return tensor.index_select(-2, self.original_to_packed)

    def metadata(self) -> dict[str, object]:
        return {
            "name": "anemoi_ragged_2d_q128_region_k64x2",
            "frames": self.frames,
            "grid": [self.grid_height, self.grid_width],
            "region_capacity": self.region_capacity,
            "regions_per_frame": self.regions_per_frame,
            "total_regions": self.total_regions,
            "physical_k64_blocks": self.physical_k64_blocks,
            "original_tokens": self.original_tokens,
            "packed_tokens": self.packed_tokens,
            "padding_tokens": self.packed_tokens - self.original_tokens,
            "padding_ratio": (self.packed_tokens - self.original_tokens)
            / self.packed_tokens,
            "source_root": self.source_root,
            "source_sha256": self.source_sha256,
        }


def build_anemoi_ragged_2d_layout(
    *,
    frames: int,
    grid_height: int,
    grid_width: int,
    device: torch.device | str = "cpu",
    anemoi_root: str | Path | None = None,
) -> AnemoiRagged2DLayout:
    if any(type(value) is not int or value <= 0 for value in (frames, grid_height, grid_width)):
        raise ValueError("frames and grid dimensions must be positive integers")
    root = _resolve_root(anemoi_root)
    builder, digest = _load_partition_module(str(root))
    partition = builder(grid_height, grid_width, 128, include_adjacency=False)
    regions_per_frame = partition.block_count
    device = torch.device(device)
    packed = torch.full(
        (frames, regions_per_frame, 128), -1, dtype=torch.long, device=device
    )
    valid = torch.zeros_like(packed, dtype=torch.bool)
    counts = torch.tensor(partition.counts, dtype=torch.int32, device=device).repeat(frames)
    frame_tokens = grid_height * grid_width
    for frame in range(frames):
        offset = frame * frame_tokens
        for region, block in enumerate(partition.blocks):
            count = len(block)
            packed[frame, region, :count] = torch.tensor(
                block, dtype=torch.long, device=device
            ) + offset
            valid[frame, region, :count] = True
    flat_packed = packed.reshape(-1).contiguous()
    flat_valid = valid.reshape(-1).contiguous()
    inverse = torch.empty(frames * frame_tokens, dtype=torch.long, device=device)
    physical = torch.arange(flat_packed.numel(), dtype=torch.long, device=device)
    inverse.scatter_(0, flat_packed[flat_valid], physical[flat_valid])
    return AnemoiRagged2DLayout(
        frames=frames,
        grid_height=grid_height,
        grid_width=grid_width,
        region_capacity=128,
        regions_per_frame=regions_per_frame,
        packed_to_original=flat_packed,
        slot_valid=flat_valid,
        valid_counts=counts.contiguous(),
        original_to_packed=inverse.contiguous(),
        source_root=str(root),
        source_sha256=digest,
    )


def _pool_regions(
    tensor: torch.Tensor,
    layout: AnemoiRagged2DLayout,
    *,
    maximum: bool,
) -> torch.Tensor:
    packed = layout.pack(tensor)
    blocked = packed.view(
        *packed.shape[:-2], layout.total_regions, 128, packed.shape[-1]
    )
    valid = layout.slot_valid.view(layout.total_regions, 128)
    valid = valid.view((1,) * (blocked.ndim - 3) + valid.shape + (1,))
    if maximum:
        result = blocked.float().masked_fill(~valid, -torch.inf).amax(dim=-2)
    else:
        denominator = layout.valid_counts.to(torch.float32).view(
            (1,) * (blocked.ndim - 3) + (layout.total_regions, 1)
        )
        result = (blocked.float() * valid).sum(dim=-2).div_(denominator)
    if not bool(torch.isfinite(result).all()):
        raise RuntimeError("Anemoi ragged pooling produced a non-finite descriptor")
    return result


def predict_anemoi_ragged_dual_probabilities(
    query: torch.Tensor,
    key: torch.Tensor,
    *,
    layout: AnemoiRagged2DLayout,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return Anemoi region-level Avg and Max DraftMaps in FP32."""

    if query.ndim != 4 or key.ndim != 4 or query.shape != key.shape:
        raise ValueError("Q/K must share shape [B,H,frame*H*W,D]")
    if query.shape[-2] != layout.original_tokens:
        raise ValueError("Q/K token count does not match the ragged layout")
    scale = query.shape[-1] ** -0.5
    q_mean = _pool_regions(query, layout, maximum=False)
    k_mean = _pool_regions(key, layout, maximum=False)
    q_max = _pool_regions(query, layout, maximum=True)
    k_max = _pool_regions(key, layout, maximum=True)
    average = torch.softmax(
        torch.matmul(q_mean, k_mean.transpose(-1, -2)) * scale, dim=-1
    )
    maximum = torch.softmax(
        torch.matmul(q_max, k_max.transpose(-1, -2)) * scale, dim=-1
    )
    return average, maximum


def predict_native_anemoi_ragged_dual_probabilities(
    query: torch.Tensor,
    key: torch.Tensor,
    *,
    layout: AnemoiRagged2DLayout,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Use Anemoi's fused Q128/K64 pool and Tensor-Core DraftMap scorer."""

    if query.shape != key.shape or query.shape[-2] != layout.packed_tokens:
        raise ValueError("Packed ragged Q/K must share [B,H,packed_tokens,D]")
    if query.shape[-1] != 64:
        raise ValueError("Native Anemoi ragged pooling requires head_dim=64")
    from mosaicattn.anemoi_selector import (
        _load_anemoi_pool,
        _load_anemoi_probability,
    )

    q_mean, k_half_mean, q_max, k_half_max = _load_anemoi_pool()(
        query,
        key,
        has_maxpool=True,
        query_valid_counts=layout.valid_counts,
        key_valid_counts=layout.physical_k64_counts,
    )
    batch, heads, regions, head_dim = q_mean.shape
    half_counts = layout.physical_k64_counts.view(regions, 2)
    weights = half_counts.to(torch.float32).view(1, 1, regions, 2, 1)
    denominator = layout.valid_counts.to(torch.float32).view(1, 1, regions, 1)
    k_mean = (
        k_half_mean.view(batch, heads, regions, 2, head_dim)
        .float()
        .mul_(weights)
        .sum(dim=3)
        .div_(denominator)
        .half()
        .contiguous()
    )
    k_max = (
        k_half_max.view(batch, heads, regions, 2, head_dim)
        .amax(dim=3)
        .contiguous()
    )
    score = _load_anemoi_probability()
    average = score(q_mean, k_mean)
    maximum = score(q_max, k_max, q_max, k_max, maxpool_weight=1.0)
    return average, maximum


__all__ = [
    "AnemoiRagged2DLayout",
    "build_anemoi_ragged_2d_layout",
    "predict_anemoi_ragged_dual_probabilities",
    "predict_native_anemoi_ragged_dual_probabilities",
]
