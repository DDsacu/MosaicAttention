"""Opt-in spatio-temporal token layouts for sparse-attention experiments.

The existing ``frame_major_1d`` and ``hybrid_2d`` layouts are intentionally
untouched.  This module represents synthetic tile padding with ``-1`` gather
indices, so padding is introduced only after patch embedding and RoPE and can
never be confused with a real VGGT patch token.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

Q_BLOCK_SIZE = 128
K_BLOCK_SIZE = 64


@dataclass(frozen=True)
class SpatioTemporalLayout:
    """A reversible padded patch-token permutation.

    ``packed_to_original`` contains ``-1`` for synthetic tile-padding tokens.
    Every non-negative original index occurs exactly once.  The packed length
    is a multiple of 128, hence it is aligned for both Q128 and K64 blocks.
    """

    name: str
    frames: int
    grid_height: int
    grid_width: int
    padded_frames: int
    padded_height: int
    padded_width: int
    packed_to_original: torch.Tensor
    original_to_packed: torch.Tensor

    @property
    def original_tokens(self) -> int:
        return self.frames * self.grid_height * self.grid_width

    @property
    def packed_tokens(self) -> int:
        return int(self.packed_to_original.numel())

    @property
    def valid_mask(self) -> torch.Tensor:
        return self.packed_to_original >= 0

    @property
    def q_valid_counts(self) -> torch.Tensor:
        return self.valid_mask.view(-1, Q_BLOCK_SIZE).sum(dim=-1).to(torch.int32)

    @property
    def k_valid_counts(self) -> torch.Tensor:
        return self.valid_mask.view(-1, K_BLOCK_SIZE).sum(dim=-1).to(torch.int32)

    @property
    def padding_ratio(self) -> float:
        return 1.0 - self.original_tokens / self.packed_tokens

    def pack(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.shape[-2] != self.original_tokens:
            raise ValueError(
                f"{self.name} expects {self.original_tokens} patch tokens, got {tensor.shape[-2]}"
            )
        output = tensor.new_zeros((*tensor.shape[:-2], self.packed_tokens, tensor.shape[-1]))
        valid = self.valid_mask
        output[..., valid, :] = tensor.index_select(-2, self.packed_to_original[valid])
        return output.contiguous()

    def unpack(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.shape[-2] != self.packed_tokens:
            raise ValueError(
                f"{self.name} expects {self.packed_tokens} packed tokens, got {tensor.shape[-2]}"
            )
        return tensor.index_select(-2, self.original_to_packed).contiguous()

    def metadata(self) -> dict[str, int | float | str]:
        return {
            "name": self.name,
            "frames": self.frames,
            "grid_height": self.grid_height,
            "grid_width": self.grid_width,
            "padded_frames": self.padded_frames,
            "padded_height": self.padded_height,
            "padded_width": self.padded_width,
            "original_tokens": self.original_tokens,
            "packed_tokens": self.packed_tokens,
            "padding_ratio": self.padding_ratio,
            "query_blocks": self.packed_tokens // Q_BLOCK_SIZE,
            "key_blocks": self.packed_tokens // K_BLOCK_SIZE,
            "partial_query_blocks": int(
                ((self.q_valid_counts > 0) & (self.q_valid_counts < Q_BLOCK_SIZE)).sum()
            ),
            "partial_key_blocks": int(
                ((self.k_valid_counts > 0) & (self.k_valid_counts < K_BLOCK_SIZE)).sum()
            ),
            "empty_query_blocks": int((self.q_valid_counts == 0).sum()),
            "empty_key_blocks": int((self.k_valid_counts == 0).sum()),
        }


def _finish_layout(
    *,
    name: str,
    frames: int,
    grid_height: int,
    grid_width: int,
    padded_frames: int,
    padded_height: int,
    padded_width: int,
    permutation: list[int],
    device: torch.device | str,
) -> SpatioTemporalLayout:
    original_tokens = frames * grid_height * grid_width
    real = [index for index in permutation if index >= 0]
    if len(real) != original_tokens or len(set(real)) != original_tokens:
        raise RuntimeError(f"{name} must contain every original patch exactly once")
    if len(permutation) % Q_BLOCK_SIZE:
        permutation.extend([-1] * (-len(permutation) % Q_BLOCK_SIZE))
    restore = [-1] * original_tokens
    for packed_index, original_index in enumerate(permutation):
        if original_index >= 0:
            restore[original_index] = packed_index
    if any(index < 0 for index in restore):
        raise RuntimeError(f"{name} inverse permutation is incomplete")
    tensor_device = torch.device(device)
    return SpatioTemporalLayout(
        name=name,
        frames=frames,
        grid_height=grid_height,
        grid_width=grid_width,
        padded_frames=padded_frames,
        padded_height=padded_height,
        padded_width=padded_width,
        packed_to_original=torch.tensor(permutation, dtype=torch.long, device=tensor_device),
        original_to_packed=torch.tensor(restore, dtype=torch.long, device=tensor_device),
    )


def _original_index(
    frame: int,
    y: int,
    x: int,
    *,
    frames: int,
    height: int,
    width: int,
) -> int:
    if frame >= frames or y >= height or x >= width:
        return -1
    return frame * height * width + y * width + x


def build_frame_major_padded_layout(
    *, frames: int, grid_height: int, grid_width: int, device: torch.device | str
) -> SpatioTemporalLayout:
    permutation = list(range(frames * grid_height * grid_width))
    return _finish_layout(
        name="frame_major_1d",
        frames=frames,
        grid_height=grid_height,
        grid_width=grid_width,
        padded_frames=frames,
        padded_height=grid_height,
        padded_width=grid_width,
        permutation=permutation,
        device=device,
    )


def build_padded_2d_layout(
    *,
    frames: int,
    grid_height: int,
    grid_width: int,
    tile_height: int = 8,
    tile_width: int = 8,
    device: torch.device | str,
) -> SpatioTemporalLayout:
    """Single-frame 8x8 K tiles; consecutive spatial tiles form Q blocks."""
    if tile_height * tile_width != K_BLOCK_SIZE:
        raise ValueError("padded_2d requires tile_height * tile_width == 64")
    padded_height = math.ceil(grid_height / tile_height) * tile_height
    padded_width = math.ceil(grid_width / tile_width) * tile_width
    permutation: list[int] = []
    for frame in range(frames):
        for tile_y in range(0, padded_height, tile_height):
            for tile_x in range(0, padded_width, tile_width):
                for local_y in range(tile_height):
                    for local_x in range(tile_width):
                        permutation.append(
                            _original_index(
                                frame,
                                tile_y + local_y,
                                tile_x + local_x,
                                frames=frames,
                                height=grid_height,
                                width=grid_width,
                            )
                        )
    return _finish_layout(
        name="padded_2d",
        frames=frames,
        grid_height=grid_height,
        grid_width=grid_width,
        padded_frames=frames,
        padded_height=padded_height,
        padded_width=padded_width,
        permutation=permutation,
        device=device,
    )


def build_compact_2d_layout(
    *,
    frames: int,
    grid_height: int,
    grid_width: int,
    tile_height: int = 8,
    tile_width: int = 8,
    device: torch.device | str,
) -> SpatioTemporalLayout:
    """Reproduce the historical Hybrid-2D interior/compact-boundary order."""
    if tile_height * tile_width != K_BLOCK_SIZE:
        raise ValueError("compact_2d requires tile_height * tile_width == 64")
    interior_height = grid_height // tile_height * tile_height
    interior_width = grid_width // tile_width * tile_width
    permutation: list[int] = []
    for frame in range(frames):
        frame_offset = frame * grid_height * grid_width
        for tile_y in range(0, interior_height, tile_height):
            for tile_x in range(0, interior_width, tile_width):
                for local_y in range(tile_height):
                    row = frame_offset + (tile_y + local_y) * grid_width
                    permutation.extend(range(row + tile_x, row + tile_x + tile_width))
    for frame in range(frames):
        frame_offset = frame * grid_height * grid_width
        for y in range(grid_height):
            for x in range(grid_width):
                if y < interior_height and x < interior_width:
                    continue
                permutation.append(frame_offset + y * grid_width + x)
    return _finish_layout(
        name="compact_2d_historical",
        frames=frames,
        grid_height=grid_height,
        grid_width=grid_width,
        padded_frames=frames,
        padded_height=grid_height,
        padded_width=grid_width,
        permutation=permutation,
        device=device,
    )


def build_st3d_a_layout(
    *,
    frames: int,
    grid_height: int,
    grid_width: int,
    tile_height: int = 8,
    tile_width: int = 8,
    tile_frames: int = 2,
    device: torch.device | str,
) -> SpatioTemporalLayout:
    """K=(1,8,8), Q=(2,8,8): pair the same spatial tile across views."""
    if tile_frames != 2 or tile_height * tile_width != K_BLOCK_SIZE:
        raise ValueError("st3d_a currently requires 2-frame Q and 8x8 K tiles")
    padded_frames = math.ceil(frames / tile_frames) * tile_frames
    padded_height = math.ceil(grid_height / tile_height) * tile_height
    padded_width = math.ceil(grid_width / tile_width) * tile_width
    permutation: list[int] = []
    for frame_start in range(0, padded_frames, tile_frames):
        for tile_y in range(0, padded_height, tile_height):
            for tile_x in range(0, padded_width, tile_width):
                for local_frame in range(tile_frames):
                    frame = frame_start + local_frame
                    for local_y in range(tile_height):
                        for local_x in range(tile_width):
                            permutation.append(
                                _original_index(
                                    frame,
                                    tile_y + local_y,
                                    tile_x + local_x,
                                    frames=frames,
                                    height=grid_height,
                                    width=grid_width,
                                )
                            )
    return _finish_layout(
        name="st3d_a_k1x8x8_q2x8x8",
        frames=frames,
        grid_height=grid_height,
        grid_width=grid_width,
        padded_frames=padded_frames,
        padded_height=padded_height,
        padded_width=padded_width,
        permutation=permutation,
        device=device,
    )


def build_st3d_b_layout(
    *,
    frames: int,
    grid_height: int,
    grid_width: int,
    tile_frames: int = 2,
    tile_height: int = 8,
    half_tile_width: int = 4,
    device: torch.device | str,
) -> SpatioTemporalLayout:
    """K=(2,8,4), Q=(2,8,8): both physical block types span views."""
    if tile_frames * tile_height * half_tile_width != K_BLOCK_SIZE:
        raise ValueError("st3d_b K tile must contain exactly 64 tokens")
    q_tile_width = half_tile_width * 2
    padded_frames = math.ceil(frames / tile_frames) * tile_frames
    padded_height = math.ceil(grid_height / tile_height) * tile_height
    padded_width = math.ceil(grid_width / q_tile_width) * q_tile_width
    permutation: list[int] = []
    for frame_start in range(0, padded_frames, tile_frames):
        for tile_y in range(0, padded_height, tile_height):
            for tile_x in range(0, padded_width, q_tile_width):
                for half in range(2):
                    for local_frame in range(tile_frames):
                        frame = frame_start + local_frame
                        for local_y in range(tile_height):
                            for local_x in range(half_tile_width):
                                permutation.append(
                                    _original_index(
                                        frame,
                                        tile_y + local_y,
                                        tile_x + half * half_tile_width + local_x,
                                        frames=frames,
                                        height=grid_height,
                                        width=grid_width,
                                    )
                                )
    return _finish_layout(
        name="st3d_b_k2x8x4_q2x8x8",
        frames=frames,
        grid_height=grid_height,
        grid_width=grid_width,
        padded_frames=padded_frames,
        padded_height=padded_height,
        padded_width=padded_width,
        permutation=permutation,
        device=device,
    )


def build_candidate_layouts(
    *, frames: int, grid_height: int, grid_width: int, device: torch.device | str
) -> dict[str, SpatioTemporalLayout]:
    layouts = (
        build_frame_major_padded_layout(
            frames=frames, grid_height=grid_height, grid_width=grid_width, device=device
        ),
        build_compact_2d_layout(
            frames=frames, grid_height=grid_height, grid_width=grid_width, device=device
        ),
        build_padded_2d_layout(
            frames=frames, grid_height=grid_height, grid_width=grid_width, device=device
        ),
        build_st3d_a_layout(
            frames=frames, grid_height=grid_height, grid_width=grid_width, device=device
        ),
        build_st3d_b_layout(
            frames=frames, grid_height=grid_height, grid_width=grid_width, device=device
        ),
    )
    return {layout.name: layout for layout in layouts}
