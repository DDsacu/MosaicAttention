"""Frame-aware spatial token layouts for block-sparse global attention."""

from __future__ import annotations

from dataclasses import dataclass

import torch


def _block_frame_ids(frame_ids: list[int], block_size: int) -> list[int]:
    result = []
    for start in range(0, len(frame_ids), block_size):
        values = set(frame_ids[start : start + block_size])
        result.append(next(iter(values)) if len(values) == 1 else -1)
    return result


@dataclass(frozen=True)
class HybridSpatialLayout:
    """A no-padding layout with spatial interior tiles and compact boundaries.

    Complete ``tile_height x tile_width`` tiles from every frame are placed
    first, so each one maps to one physical K block.  Tokens outside the
    complete tiled rectangle are then appended compactly.  Every patch token
    appears exactly once, preserving sequence length and backend block counts.
    """

    frames: int
    grid_height: int
    grid_width: int
    tile_height: int
    tile_width: int
    q_block_size: int
    k_block_size: int
    packed_to_original: torch.Tensor
    original_to_packed: torch.Tensor
    q_block_frame_ids: torch.Tensor
    k_block_frame_ids: torch.Tensor
    interior_tokens: int

    @property
    def patch_tokens(self) -> int:
        return self.frames * self.grid_height * self.grid_width

    @property
    def boundary_tokens(self) -> int:
        return self.patch_tokens - self.interior_tokens

    @property
    def signature(self) -> str:
        return (
            f"hybrid2d:f{self.frames}:h{self.grid_height}:w{self.grid_width}:"
            f"tile{self.tile_height}x{self.tile_width}:"
            f"block{self.q_block_size}x{self.k_block_size}"
        )

    def pack(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.shape[-2] != self.patch_tokens:
            raise ValueError(
                f"Layout expects {self.patch_tokens} patch tokens, got {tensor.shape[-2]}"
            )
        return tensor.index_select(-2, self.packed_to_original).contiguous()

    def unpack(self, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.shape[-2] != self.patch_tokens:
            raise ValueError(
                f"Layout expects {self.patch_tokens} packed tokens, got {tensor.shape[-2]}"
            )
        return tensor.index_select(-2, self.original_to_packed).contiguous()

    def same_frame_relation(self) -> torch.Tensor:
        q_frame = self.q_block_frame_ids
        k_frame = self.k_block_frame_ids
        return (
            (q_frame[:, None] >= 0)
            & (k_frame[None, :] >= 0)
            & (q_frame[:, None] == k_frame[None, :])
        ).view(1, 1, q_frame.numel(), k_frame.numel())

    def metadata(self) -> dict[str, int | float | str]:
        return {
            "mode": "hybrid_2d",
            "signature": self.signature,
            "frames": self.frames,
            "grid_height": self.grid_height,
            "grid_width": self.grid_width,
            "tile_height": self.tile_height,
            "tile_width": self.tile_width,
            "patch_tokens": self.patch_tokens,
            "interior_tokens": self.interior_tokens,
            "boundary_tokens": self.boundary_tokens,
            "interior_token_ratio": self.interior_tokens / self.patch_tokens,
            "query_blocks": self.q_block_frame_ids.numel(),
            "key_blocks": self.k_block_frame_ids.numel(),
            "mixed_query_blocks": int((self.q_block_frame_ids < 0).sum().item()),
            "mixed_key_blocks": int((self.k_block_frame_ids < 0).sum().item()),
        }


def build_hybrid_spatial_layout(
    *,
    frames: int,
    grid_height: int,
    grid_width: int,
    tile_height: int = 8,
    tile_width: int = 8,
    q_block_size: int = 128,
    k_block_size: int = 64,
    device: torch.device | str,
) -> HybridSpatialLayout:
    """Build the DraftAttention-style reorg plus a compact boundary extension."""
    if frames <= 0 or grid_height <= 0 or grid_width <= 0:
        raise ValueError("frames and patch-grid dimensions must be positive")
    if tile_height <= 0 or tile_width <= 0:
        raise ValueError("spatial tile dimensions must be positive")
    if tile_height * tile_width != k_block_size:
        raise ValueError("The first hybrid layout requires one spatial tile per K block")

    frame_tokens = grid_height * grid_width
    interior_height = grid_height // tile_height * tile_height
    interior_width = grid_width // tile_width * tile_width
    permutation: list[int] = []
    packed_frame_ids: list[int] = []

    # Match DraftAttention's principle: each complete 2D tile is contiguous in
    # physical token order.  Frame boundaries stay aligned because every
    # interior tile contains exactly one K block.
    for frame in range(frames):
        frame_offset = frame * frame_tokens
        for tile_y in range(0, interior_height, tile_height):
            for tile_x in range(0, interior_width, tile_width):
                for local_y in range(tile_height):
                    row = frame_offset + (tile_y + local_y) * grid_width
                    permutation.extend(range(row + tile_x, row + tile_x + tile_width))
                    packed_frame_ids.extend([frame] * tile_width)

    interior_tokens = len(permutation)
    # Unlike DraftAttention, arbitrary VGGT grids are supported without
    # inserting internal padding: right/bottom boundary patches are compacted.
    for frame in range(frames):
        frame_offset = frame * frame_tokens
        for y in range(grid_height):
            for x in range(grid_width):
                if y < interior_height and x < interior_width:
                    continue
                permutation.append(frame_offset + y * grid_width + x)
                packed_frame_ids.append(frame)

    patch_tokens = frames * frame_tokens
    if len(permutation) != patch_tokens or len(set(permutation)) != patch_tokens:
        raise RuntimeError("Hybrid spatial permutation must contain every patch exactly once")
    restore = [0] * patch_tokens
    for packed_index, original_index in enumerate(permutation):
        restore[original_index] = packed_index

    q_frame_ids = _block_frame_ids(packed_frame_ids, q_block_size)
    k_frame_ids = _block_frame_ids(packed_frame_ids, k_block_size)
    tensor_device = torch.device(device)
    return HybridSpatialLayout(
        frames=frames,
        grid_height=grid_height,
        grid_width=grid_width,
        tile_height=tile_height,
        tile_width=tile_width,
        q_block_size=q_block_size,
        k_block_size=k_block_size,
        packed_to_original=torch.tensor(permutation, dtype=torch.long, device=tensor_device),
        original_to_packed=torch.tensor(restore, dtype=torch.long, device=tensor_device),
        q_block_frame_ids=torch.tensor(q_frame_ids, dtype=torch.long, device=tensor_device),
        k_block_frame_ids=torch.tensor(k_frame_ids, dtype=torch.long, device=tensor_device),
        interior_tokens=interior_tokens,
    )
