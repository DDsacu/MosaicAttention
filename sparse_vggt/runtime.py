from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import torch

from sparse_vggt.schedule import allocate_integer_removal_budget

SparseBackend = Literal["fp16_sparse", "int8_fp16_sparse", "int8_fp8_sparse"]
MaskMode = Literal["compute", "capture", "replay"]
SPARSE_BACKENDS: tuple[SparseBackend, ...] = (
    "fp16_sparse",
    "int8_fp16_sparse",
    "int8_fp8_sparse",
)
MASK_MODES: tuple[MaskMode, ...] = ("compute", "capture", "replay")


@dataclass
class SparseAttentionRuntime:
    """Mutable state shared by all sparse global-attention layers in one model."""

    backend: SparseBackend = "fp16_sparse"
    mask_mode: MaskMode = "compute"
    profile: bool = False
    run_selector_on_replay: bool = False
    block_masks: dict[int, torch.Tensor] = field(default_factory=dict)
    layer_sparsity: dict[int, float] = field(default_factory=dict)
    layer_requested_sparsity: dict[int, float] = field(default_factory=dict)
    layer_remove_blocks: dict[int, int] = field(default_factory=dict)
    layer_selected_blocks: dict[int, int] = field(default_factory=dict)
    layer_total_blocks: dict[int, int] = field(default_factory=dict)
    layer_forced_blocks: dict[int, int] = field(default_factory=dict)
    layer_sparse_ratios: tuple[float, ...] | None = None
    concentration_accumulator: Any | None = None
    spatial_layout_cache: dict[tuple[Any, ...], Any] = field(default_factory=dict, repr=False)
    spatial_layout_metadata: dict[str, Any] | None = None
    _budget_key: tuple[int, int, tuple[float, ...]] | None = field(default=None, repr=False)
    _profile_events: list[tuple[int, str, str, torch.cuda.Event, torch.cuda.Event]] = field(
        default_factory=list, repr=False
    )

    def __post_init__(self) -> None:
        self.set_backend(self.backend)
        self.set_mask_mode(self.mask_mode)

    def set_backend(self, backend: SparseBackend) -> None:
        if backend not in SPARSE_BACKENDS:
            raise ValueError(f"Unknown backend {backend!r}; expected one of {SPARSE_BACKENDS}")
        self.backend = backend

    def set_mask_mode(self, mode: MaskMode) -> None:
        if mode not in MASK_MODES:
            raise ValueError(f"Unknown mask mode {mode!r}; expected one of {MASK_MODES}")
        self.mask_mode = mode

    def clear_masks(self) -> None:
        self.block_masks.clear()
        self.layer_sparsity.clear()
        self.layer_remove_blocks.clear()
        self.layer_selected_blocks.clear()
        self.layer_total_blocks.clear()
        self.layer_forced_blocks.clear()
        self._budget_key = None
        self.spatial_layout_metadata = None

    def resolve_hybrid_spatial_layout(
        self,
        *,
        frames: int,
        grid_height: int,
        grid_width: int,
        tile_height: int,
        tile_width: int,
        q_block_size: int,
        k_block_size: int,
        device: torch.device,
    ):
        from sparse_vggt.spatial_layout import build_hybrid_spatial_layout

        key = (
            "hybrid_2d",
            frames,
            grid_height,
            grid_width,
            tile_height,
            tile_width,
            q_block_size,
            k_block_size,
            device.type,
            device.index,
        )
        if key not in self.spatial_layout_cache:
            self.spatial_layout_cache[key] = build_hybrid_spatial_layout(
                frames=frames,
                grid_height=grid_height,
                grid_width=grid_width,
                tile_height=tile_height,
                tile_width=tile_width,
                q_block_size=q_block_size,
                k_block_size=k_block_size,
                device=device,
            )
        layout = self.spatial_layout_cache[key]
        self.spatial_layout_metadata = layout.metadata()
        return layout

    def set_layer_sparse_ratios(self, ratios: tuple[float, ...] | None) -> None:
        self.layer_sparse_ratios = ratios
        self.layer_requested_sparsity.clear()
        if ratios is not None:
            self.layer_requested_sparsity.update(enumerate(ratios))
        self._budget_key = None
        self.layer_remove_blocks.clear()

    def resolve_layer_removal_budget(
        self,
        *,
        total_blocks: int,
        forced_blocks: int,
    ) -> tuple[int, ...]:
        if self.layer_sparse_ratios is None:
            raise RuntimeError("No exact layer-wise sparsity schedule is configured")
        key = (total_blocks, forced_blocks, self.layer_sparse_ratios)
        if self._budget_key != key:
            removals = allocate_integer_removal_budget(
                self.layer_sparse_ratios,
                total_blocks=total_blocks,
                forced_blocks=forced_blocks,
            )
            self.layer_remove_blocks = dict(enumerate(removals))
            self._budget_key = key
        return tuple(
            self.layer_remove_blocks[index] for index in range(len(self.layer_sparse_ratios))
        )

    def record_layer_mask(
        self,
        layer_id: int,
        mask: torch.Tensor,
        *,
        forced_blocks_per_row: int = 0,
    ) -> None:
        total = mask.numel()
        selected = int(mask.sum().item())
        rows = total // mask.shape[-1]
        self.layer_total_blocks[layer_id] = total
        self.layer_selected_blocks[layer_id] = selected
        self.layer_forced_blocks[layer_id] = forced_blocks_per_row * rows
        self.layer_sparsity[layer_id] = 1.0 - selected / total

    def actual_global_sparsity(self) -> float | None:
        total = sum(self.layer_total_blocks.values())
        if total == 0:
            return None
        return 1.0 - sum(self.layer_selected_blocks.values()) / total

    def clear_profile(self) -> None:
        self._profile_events.clear()

    def start_event(self) -> torch.cuda.Event | None:
        if not self.profile:
            return None
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def end_event(self, layer_id: int, stage: str, start: torch.cuda.Event | None) -> None:
        if start is None:
            return
        end = torch.cuda.Event(enable_timing=True)
        end.record()
        self._profile_events.append((layer_id, self.backend, stage, start, end))

    def resolve_profile(self) -> list[dict[str, int | float | str]]:
        if not self._profile_events:
            return []
        torch.cuda.synchronize()
        return [
            {
                "layer_id": layer_id,
                "backend": backend,
                "stage": stage,
                "latency_ms": start.elapsed_time(end),
            }
            for layer_id, backend, stage, start, end in self._profile_events
        ]
