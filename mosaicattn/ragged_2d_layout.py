"""Opt-in ragged 2-D layouts for future sparse-attention experiments.

This module is deliberately independent from the stable MosaicAttention attention
path.  It creates separate query and key/value physical layouts because the
current kernels use Q128 x K64 blocks.  Each frame is partitioned on its own,
so no logical block crosses a frame boundary.

The stripe-compact partitioning method is adapted from EVG's ``ragged_2d``
layout (https://github.com/evg-project/evg), licensed under Apache-2.0.
Portions Copyright the EVG contributors.  MosaicAttention-specific changes include
asymmetric Q/KV capacities, explicit ``-1`` physical padding, device-neutral
metadata, and batch/head-generic pack/unpack helpers.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache

import torch


@dataclass(frozen=True)
class _RaggedPartition:
    """Host-side exact cover of one ``height x width`` frame."""

    height: int
    width: int
    capacity: int
    blocks: tuple[tuple[int, ...], ...]

    @property
    def block_count(self) -> int:
        return len(self.blocks)

    @property
    def counts(self) -> tuple[int, ...]:
        return tuple(len(block) for block in self.blocks)


_Cost = tuple[float, float, float, float, int]


def _balanced_segment_sizes(tokens: int, blocks: int) -> tuple[int, ...]:
    """Split ``tokens`` as evenly as possible among non-empty blocks."""

    base, larger = divmod(tokens, blocks)
    return (base + 1,) * larger + (base,) * (blocks - larger)


def _serpentine_band_blocks(
    height: int,
    width: int,
    block_count: int,
) -> tuple[tuple[int, ...], ...]:
    """Split a row band along a connected column-serpentine path."""

    path = tuple(
        row * width + column
        for column in range(width)
        for row in (range(height) if column % 2 == 0 else range(height - 1, -1, -1))
    )
    result: list[tuple[int, ...]] = []
    offset = 0
    for size in _balanced_segment_sizes(height * width, block_count):
        result.append(path[offset : offset + size])
        offset += size
    return tuple(result)


def _shape_terms(block: tuple[int, ...], width: int) -> tuple[int, int, float, float]:
    cells = {divmod(token, width) for token in block}
    rows = [row for row, _ in cells]
    columns = [column for _, column in cells]
    box_height = max(rows) - min(rows) + 1
    box_width = max(columns) - min(columns) + 1
    perimeter = sum(
        neighbor not in cells
        for row, column in cells
        for neighbor in (
            (row - 1, column),
            (row + 1, column),
            (row, column - 1),
            (row, column + 1),
        )
    )
    center_row = sum(rows) / len(rows)
    center_column = sum(columns) / len(columns)
    moment = sum(
        (row - center_row) ** 2 + (column - center_column) ** 2
        for row, column in cells
    )
    aspect_error = abs(math.log(box_width / box_height))
    return perimeter, box_height * box_width - len(block), moment, aspect_error


def _partition_cost(blocks: tuple[tuple[int, ...], ...], width: int) -> _Cost:
    terms = [_shape_terms(block, width) for block in blocks]
    return (
        float(sum(term[0] for term in terms)),
        float(sum(term[1] for term in terms)),
        sum(term[2] for term in terms),
        sum(term[3] for term in terms),
        1,
    )


def _add_cost(left: _Cost, right: _Cost) -> _Cost:
    return tuple(a + b for a, b in zip(left, right, strict=True))  # type: ignore[return-value]


def _best_horizontal_stripes(
    height: int,
    width: int,
    capacity: int,
    target_blocks: int,
) -> tuple[tuple[tuple[int, ...], ...], _Cost]:
    """Dynamic program over complete row bands with an exact block budget."""

    zero: _Cost = (0.0, 0.0, 0.0, 0.0, 0)
    states: dict[tuple[int, int], tuple[_Cost, tuple[tuple[int, int], ...]]] = {
        (0, 0): (zero, ())
    }
    band_cache: dict[
        tuple[int, int], tuple[tuple[tuple[int, ...], ...], _Cost]
    ] = {}

    for row_offset in range(height):
        for blocks_used in range(target_blocks + 1):
            state = states.get((row_offset, blocks_used))
            if state is None:
                continue
            previous_cost, previous_bands = state
            for band_height in range(1, height - row_offset + 1):
                band_tokens = band_height * width
                minimum_band_blocks = math.ceil(band_tokens / capacity)
                remaining_rows = height - row_offset - band_height
                minimum_remaining = math.ceil(remaining_rows * width / capacity)
                maximum_band_blocks = min(
                    band_tokens,
                    target_blocks - blocks_used - minimum_remaining,
                )
                for band_blocks in range(minimum_band_blocks, maximum_band_blocks + 1):
                    key = (band_height, band_blocks)
                    cached = band_cache.get(key)
                    if cached is None:
                        local_blocks = _serpentine_band_blocks(
                            band_height, width, band_blocks
                        )
                        cached = local_blocks, _partition_cost(local_blocks, width)
                        band_cache[key] = cached
                    candidate = (
                        _add_cost(previous_cost, cached[1]),
                        previous_bands + ((band_height, band_blocks),),
                    )
                    state_key = (row_offset + band_height, blocks_used + band_blocks)
                    incumbent = states.get(state_key)
                    if incumbent is None or candidate < incumbent:
                        states[state_key] = candidate

    final = states.get((height, target_blocks))
    if final is None:
        raise RuntimeError("stripe partition failed to find an exact-capacity cover")

    cost, bands = final
    blocks: list[tuple[int, ...]] = []
    row_offset = 0
    for band_height, band_blocks in bands:
        local_blocks = band_cache[(band_height, band_blocks)][0]
        blocks.extend(
            tuple((token // width + row_offset) * width + token % width for token in block)
            for block in local_blocks
        )
        row_offset += band_height
    return tuple(blocks), cost


def _transpose_to_original_raster(
    blocks: tuple[tuple[int, ...], ...],
    height: int,
    width: int,
) -> tuple[tuple[int, ...], ...]:
    """Map blocks built on a ``width x height`` transpose back to HxW."""

    return tuple(
        tuple(
            transposed_column * width + transposed_row
            for token in block
            for transposed_row, transposed_column in (divmod(token, height),)
        )
        for block in blocks
    )


def _is_connected(block: tuple[int, ...], height: int, width: int) -> bool:
    cells = set(block)
    reached = {next(iter(cells))}
    frontier = list(reached)
    while frontier:
        token = frontier.pop()
        row, column = divmod(token, width)
        for neighbor_row, neighbor_column in (
            (row - 1, column),
            (row + 1, column),
            (row, column - 1),
            (row, column + 1),
        ):
            if not (0 <= neighbor_row < height and 0 <= neighbor_column < width):
                continue
            neighbor = neighbor_row * width + neighbor_column
            if neighbor in cells and neighbor not in reached:
                reached.add(neighbor)
                frontier.append(neighbor)
    return len(reached) == len(cells)


@lru_cache(maxsize=128)
def _make_partition(height: int, width: int, capacity: int) -> _RaggedPartition:
    if any(type(value) is not int or value <= 0 for value in (height, width, capacity)):
        raise ValueError("height, width, and capacity must be positive integers")

    target_blocks = math.ceil(height * width / capacity)
    if height == 1 or width == 1:
        selected = _serpentine_band_blocks(1, height * width, target_blocks)
    else:
        horizontal, _ = _best_horizontal_stripes(
            height, width, capacity, target_blocks
        )
        transposed, _ = _best_horizontal_stripes(
            width, height, capacity, target_blocks
        )
        vertical = _transpose_to_original_raster(transposed, height, width)
        selected = (
            horizontal
            if (_partition_cost(horizontal, width), False)
            <= (_partition_cost(vertical, width), True)
            else vertical
        )

    # Canonical raster order is deterministic and does not change connectivity.
    blocks = tuple(tuple(sorted(block)) for block in selected)
    seen: set[int] = set()
    for block in blocks:
        if not block or len(block) > capacity:
            raise RuntimeError("ragged partition violates its physical capacity")
        if not _is_connected(block, height, width):
            raise RuntimeError("ragged partition produced a disconnected block")
        for token in block:
            if not 0 <= token < height * width or token in seen:
                raise RuntimeError("ragged partition contains an invalid or repeated token")
            seen.add(token)
    if seen != set(range(height * width)):
        raise RuntimeError("ragged partition does not exactly cover the frame")
    if len(blocks) != target_blocks:
        raise RuntimeError("ragged partition did not reach the capacity lower bound")
    return _RaggedPartition(height, width, capacity, blocks)


@dataclass(frozen=True)
class Ragged2DAxisLayout:
    """Physical slot metadata for one capacity (Q or KV)."""

    frames: int
    grid_height: int
    grid_width: int
    capacity: int
    blocks_per_frame: int
    packed_to_original: torch.Tensor
    slot_valid: torch.Tensor
    counts: torch.Tensor
    original_to_packed: torch.Tensor

    @property
    def original_tokens(self) -> int:
        return self.frames * self.grid_height * self.grid_width

    @property
    def total_blocks(self) -> int:
        return self.frames * self.blocks_per_frame

    @property
    def packed_tokens(self) -> int:
        return self.total_blocks * self.capacity

    @property
    def padding_tokens(self) -> int:
        return self.packed_tokens - self.original_tokens

    @property
    def padding_ratio(self) -> float:
        return self.padding_tokens / self.packed_tokens

    @property
    def inverse(self) -> torch.Tensor:
        """Alias used by EVG-style layout contracts."""

        return self.original_to_packed

    def pack(self, tensor: torch.Tensor) -> torch.Tensor:
        """Pack ``[..., frame*H*W, D]`` and zero synthetic physical slots."""

        if tensor.ndim < 2 or tensor.shape[-2] != self.original_tokens:
            actual = tensor.shape[-2] if tensor.ndim >= 2 else "missing"
            raise ValueError(
                f"layout expects {self.original_tokens} tokens on axis -2, got {actual}"
            )
        if tensor.device != self.packed_to_original.device:
            raise ValueError(
                f"layout is on {self.packed_to_original.device}, tensor is on {tensor.device}"
            )
        output = tensor.new_zeros(
            (*tensor.shape[:-2], self.packed_tokens, tensor.shape[-1])
        )
        output[..., self.slot_valid, :] = tensor.index_select(
            -2, self.packed_to_original[self.slot_valid]
        )
        return output.contiguous()

    def unpack(self, tensor: torch.Tensor) -> torch.Tensor:
        """Restore real tokens from a packed ``[..., slots, D]`` tensor."""

        if tensor.ndim < 2 or tensor.shape[-2] != self.packed_tokens:
            actual = tensor.shape[-2] if tensor.ndim >= 2 else "missing"
            raise ValueError(
                f"layout expects {self.packed_tokens} packed tokens on axis -2, got {actual}"
            )
        if tensor.device != self.original_to_packed.device:
            raise ValueError(
                f"layout is on {self.original_to_packed.device}, tensor is on {tensor.device}"
            )
        return tensor.index_select(-2, self.original_to_packed).contiguous()

    def metadata(self) -> dict[str, int | float]:
        return {
            "capacity": self.capacity,
            "blocks_per_frame": self.blocks_per_frame,
            "total_blocks": self.total_blocks,
            "original_tokens": self.original_tokens,
            "packed_tokens": self.packed_tokens,
            "padding_tokens": self.padding_tokens,
            "padding_ratio": self.padding_ratio,
            "minimum_count": int(self.counts.min().item()),
            "maximum_count": int(self.counts.max().item()),
            "partial_blocks": int((self.counts < self.capacity).sum().item()),
        }


def _materialize_axis_layout(
    *,
    frames: int,
    grid_height: int,
    grid_width: int,
    capacity: int,
    device: torch.device,
) -> Ragged2DAxisLayout:
    partition = _make_partition(grid_height, grid_width, capacity)
    packed: list[int] = []
    counts: list[int] = []
    frame_tokens = grid_height * grid_width
    for frame in range(frames):
        frame_offset = frame * frame_tokens
        for block in partition.blocks:
            counts.append(len(block))
            packed.extend(frame_offset + token for token in block)
            packed.extend([-1] * (capacity - len(block)))

    packed_to_original = torch.tensor(packed, dtype=torch.long, device=device)
    slot_valid = packed_to_original >= 0
    original_to_packed = torch.empty(
        frames * frame_tokens, dtype=torch.long, device=device
    )
    physical_slots = torch.arange(len(packed), dtype=torch.long, device=device)
    original_to_packed.scatter_(
        0, packed_to_original[slot_valid], physical_slots[slot_valid]
    )
    return Ragged2DAxisLayout(
        frames=frames,
        grid_height=grid_height,
        grid_width=grid_width,
        capacity=capacity,
        blocks_per_frame=partition.block_count,
        packed_to_original=packed_to_original,
        slot_valid=slot_valid,
        counts=torch.tensor(counts, dtype=torch.int32, device=device),
        original_to_packed=original_to_packed,
    )


@dataclass(frozen=True)
class Ragged2DLayout:
    """Asymmetric Q128/K64 ragged layout, opt-in and kernel-independent."""

    frames: int
    grid_height: int
    grid_width: int
    q: Ragged2DAxisLayout
    kv: Ragged2DAxisLayout

    @property
    def original_tokens(self) -> int:
        return self.frames * self.grid_height * self.grid_width

    @property
    def q_packed_to_original(self) -> torch.Tensor:
        return self.q.packed_to_original

    @property
    def kv_packed_to_original(self) -> torch.Tensor:
        return self.kv.packed_to_original

    @property
    def q_slot_valid(self) -> torch.Tensor:
        return self.q.slot_valid

    @property
    def kv_slot_valid(self) -> torch.Tensor:
        return self.kv.slot_valid

    @property
    def q_counts(self) -> torch.Tensor:
        return self.q.counts

    @property
    def kv_counts(self) -> torch.Tensor:
        return self.kv.counts

    @property
    def q_inverse(self) -> torch.Tensor:
        return self.q.inverse

    def pack_q(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.q.pack(tensor)

    def pack_kv(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.kv.pack(tensor)

    def unpack_q(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.q.unpack(tensor)

    def unpack_kv(self, tensor: torch.Tensor) -> torch.Tensor:
        return self.kv.unpack(tensor)

    def metadata(self) -> dict[str, object]:
        return {
            "name": "ragged_2d_q128_k64",
            "frames": self.frames,
            "grid_height": self.grid_height,
            "grid_width": self.grid_width,
            "original_tokens": self.original_tokens,
            "query": self.q.metadata(),
            "key_value": self.kv.metadata(),
        }


def build_ragged_2d_layout(
    *,
    frames: int,
    grid_height: int,
    grid_width: int,
    q_capacity: int = 128,
    kv_capacity: int = 64,
    device: torch.device | str = "cpu",
) -> Ragged2DLayout:
    """Build independent per-frame Q and KV exact-cover layouts.

    The defaults match MosaicAttention's Q128 x K64 block contract.  Capacities are
    arguments to make CPU oracle experiments possible without touching any
    production kernel configuration.
    """

    if any(
        type(value) is not int or value <= 0
        for value in (frames, grid_height, grid_width, q_capacity, kv_capacity)
    ):
        raise ValueError("frames, grid dimensions, and capacities must be positive integers")
    resolved_device = torch.device(device)
    q = _materialize_axis_layout(
        frames=frames,
        grid_height=grid_height,
        grid_width=grid_width,
        capacity=q_capacity,
        device=resolved_device,
    )
    kv = _materialize_axis_layout(
        frames=frames,
        grid_height=grid_height,
        grid_width=grid_width,
        capacity=kv_capacity,
        device=resolved_device,
    )
    return Ragged2DLayout(
        frames=frames,
        grid_height=grid_height,
        grid_width=grid_width,
        q=q,
        kv=kv,
    )


__all__ = [
    "Ragged2DAxisLayout",
    "Ragged2DLayout",
    "build_ragged_2d_layout",
]
