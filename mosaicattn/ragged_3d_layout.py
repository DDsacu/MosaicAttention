"""Opt-in temporal-paired ragged 3-D layout for Q128 x K64 attention.

K64 blocks are connected spatial regions within one frame.  Each Q128 block
concatenates the same spatial region from two adjacent frames, preserving an
explicit temporal correspondence instead of pairing unrelated 1-D chunks.
This module is independent from the stable MosaicAttention attention path.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from mosaicattn.ragged_2d_layout import Ragged2DAxisLayout, build_ragged_2d_layout

Q_CAPACITY = 128
K_CAPACITY = 64


@dataclass(frozen=True)
class TemporalPairedRagged3DLayout:
    """Q=(two adjacent frames, one region), K=(one frame, one region)."""

    frames: int
    grid_height: int
    grid_width: int
    spatial_regions_per_frame: int
    q_packed_to_original: torch.Tensor
    q_slot_valid: torch.Tensor
    q_counts: torch.Tensor
    q_original_to_packed: torch.Tensor
    q_frame_pairs: torch.Tensor
    q_region_ids: torch.Tensor
    kv: Ragged2DAxisLayout

    @property
    def original_tokens(self) -> int:
        return self.frames * self.grid_height * self.grid_width

    @property
    def frame_pairs(self) -> int:
        return math.ceil(self.frames / 2)

    @property
    def q_total_blocks(self) -> int:
        return self.frame_pairs * self.spatial_regions_per_frame

    @property
    def q_packed_tokens(self) -> int:
        return self.q_total_blocks * Q_CAPACITY

    @property
    def kv_packed_to_original(self) -> torch.Tensor:
        return self.kv.packed_to_original

    @property
    def kv_counts(self) -> torch.Tensor:
        return self.kv.counts

    def pack_q(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim < 2 or tensor.shape[-2] != self.original_tokens:
            actual = tensor.shape[-2] if tensor.ndim >= 2 else "missing"
            raise ValueError(
                f"layout expects {self.original_tokens} tokens on axis -2, got {actual}"
            )
        if tensor.device != self.q_packed_to_original.device:
            raise ValueError(
                f"layout is on {self.q_packed_to_original.device}, tensor is on {tensor.device}"
            )
        output = tensor.new_zeros(
            (*tensor.shape[:-2], self.q_packed_tokens, tensor.shape[-1])
        )
        output[..., self.q_slot_valid, :] = tensor.index_select(
            -2, self.q_packed_to_original[self.q_slot_valid]
        )
        return output.contiguous()

    def unpack_q(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.ndim < 2 or tensor.shape[-2] != self.q_packed_tokens:
            actual = tensor.shape[-2] if tensor.ndim >= 2 else "missing"
            raise ValueError(
                f"layout expects {self.q_packed_tokens} packed tokens on axis -2, got {actual}"
            )
        if tensor.device != self.q_original_to_packed.device:
            raise ValueError(
                f"layout is on {self.q_original_to_packed.device}, tensor is on {tensor.device}"
            )
        return tensor.index_select(-2, self.q_original_to_packed).contiguous()

    def pack_kv(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.kv.pack(tensor)

    def metadata(self) -> dict[str, object]:
        q_padding = self.q_packed_tokens - self.original_tokens
        return {
            "name": "temporal_paired_ragged_3d_q2f_k1f",
            "frames": self.frames,
            "frame_pairs": self.frame_pairs,
            "grid_height": self.grid_height,
            "grid_width": self.grid_width,
            "spatial_regions_per_frame": self.spatial_regions_per_frame,
            "original_tokens": self.original_tokens,
            "query": {
                "capacity": Q_CAPACITY,
                "total_blocks": self.q_total_blocks,
                "packed_tokens": self.q_packed_tokens,
                "padding_tokens": q_padding,
                "padding_ratio": q_padding / self.q_packed_tokens,
                "minimum_count": int(self.q_counts.min()),
                "maximum_count": int(self.q_counts.max()),
                "partial_blocks": int((self.q_counts < Q_CAPACITY).sum()),
            },
            "key_value": self.kv.metadata(),
            "odd_tail_frame": self.frames % 2 == 1,
        }


def build_temporal_paired_ragged_3d_layout(
    *,
    frames: int,
    grid_height: int,
    grid_width: int,
    device: torch.device | str = "cpu",
) -> TemporalPairedRagged3DLayout:
    """Build K64 spatial regions and pair identical regions across Q frames."""

    if any(
        type(value) is not int or value <= 0
        for value in (frames, grid_height, grid_width)
    ):
        raise ValueError("frames and grid dimensions must be positive integers")
    resolved_device = torch.device(device)
    spatial = build_ragged_2d_layout(
        frames=frames,
        grid_height=grid_height,
        grid_width=grid_width,
        q_capacity=Q_CAPACITY,
        kv_capacity=K_CAPACITY,
        device=resolved_device,
    )
    kv = spatial.kv
    regions = kv.blocks_per_frame
    k_slots = kv.packed_to_original.view(frames, regions, K_CAPACITY)
    invalid_half = torch.full(
        (K_CAPACITY,), -1, dtype=torch.long, device=resolved_device
    )
    q_blocks: list[torch.Tensor] = []
    frame_pairs: list[tuple[int, int]] = []
    region_ids: list[int] = []
    for first_frame in range(0, frames, 2):
        second_frame = first_frame + 1
        for region in range(regions):
            second_half = (
                k_slots[second_frame, region]
                if second_frame < frames
                else invalid_half
            )
            q_blocks.append(
                torch.cat((k_slots[first_frame, region], second_half), dim=0)
            )
            frame_pairs.append(
                (first_frame, second_frame if second_frame < frames else -1)
            )
            region_ids.append(region)

    q_packed_to_original = torch.stack(q_blocks).reshape(-1)
    q_slot_valid = q_packed_to_original >= 0
    q_original_to_packed = torch.empty(
        frames * grid_height * grid_width,
        dtype=torch.long,
        device=resolved_device,
    )
    physical_slots = torch.arange(
        q_packed_to_original.numel(), dtype=torch.long, device=resolved_device
    )
    q_original_to_packed.scatter_(
        0,
        q_packed_to_original[q_slot_valid],
        physical_slots[q_slot_valid],
    )
    layout = TemporalPairedRagged3DLayout(
        frames=frames,
        grid_height=grid_height,
        grid_width=grid_width,
        spatial_regions_per_frame=regions,
        q_packed_to_original=q_packed_to_original,
        q_slot_valid=q_slot_valid,
        q_counts=q_slot_valid.view(-1, Q_CAPACITY).sum(dim=-1).to(torch.int32),
        q_original_to_packed=q_original_to_packed,
        q_frame_pairs=torch.tensor(frame_pairs, dtype=torch.int32, device=resolved_device),
        q_region_ids=torch.tensor(region_ids, dtype=torch.int32, device=resolved_device),
        kv=kv,
    )
    if int(layout.q_counts.sum()) != layout.original_tokens:
        raise RuntimeError("temporal-paired Q layout does not exactly cover all tokens")
    return layout


__all__ = [
    "TemporalPairedRagged3DLayout",
    "build_temporal_paired_ragged_3d_layout",
]
