from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import torch

from sparse_vggt.schedule import allocate_integer_removal_budget

SparseBackend = Literal[
    "fp16_sparse",
    "int8_fp16_sparse",
    "int8_fp8_sparse",
    "evg_d64_fp16_sparse",
    "evg_d64_int8_fp8_sparse",
    "evg_d64_mixed_sparse",
    "anemoi_sm120_nvfp4_int8_fp8_sparse",
    "fake_fp8_fp4_sparse",
]
MaskMode = Literal["compute", "capture", "replay"]
SPARSE_BACKENDS: tuple[SparseBackend, ...] = (
    "fp16_sparse",
    "int8_fp16_sparse",
    "int8_fp8_sparse",
)
# Experimental backends are intentionally excluded from SPARSE_BACKENDS so
# existing defaults, public exports, and regression loops remain byte-for-byte
# compatible. They are available only through an explicit backend selection.
EXPERIMENTAL_SPARSE_BACKENDS: tuple[SparseBackend, ...] = (
    "evg_d64_fp16_sparse",
    "evg_d64_int8_fp8_sparse",
    "evg_d64_mixed_sparse",
    "anemoi_sm120_nvfp4_int8_fp8_sparse",
)
DIAGNOSTIC_SPARSE_BACKENDS: tuple[SparseBackend, ...] = ("fake_fp8_fp4_sparse",)
ALL_SPARSE_BACKENDS: tuple[SparseBackend, ...] = (
    *SPARSE_BACKENDS,
    *EXPERIMENTAL_SPARSE_BACKENDS,
)
MASK_MODES: tuple[MaskMode, ...] = ("compute", "capture", "replay")


@dataclass
class SparseAttentionRuntime:
    """Mutable state shared by all sparse global-attention layers in one model."""

    backend: SparseBackend = "fp16_sparse"
    mask_mode: MaskMode = "compute"
    profile: bool = False
    run_selector_on_replay: bool = False
    # Debug-only precision split for evg_d64_mixed_sparse. The current backend
    # boundary receives a binary mask, not calibrated draft scores, so this is
    # not yet the paper's final score-aware rescue policy.
    evg_fp16_fraction: float = 0.2
    fake_fp8_fraction: float = 0.5
    fake_precision_policy: str = "score"
    fake_precision_seed: int = 0
    mixed_fp8_fraction: float = 0.5
    mixed_precision_policy: str = "score"
    mixed_precision_seed: int = 0
    nvfp4_scales: tuple[float, float, float] = (1.0, 1.0, 1.0)
    nvfp4_layer_scales: dict[int, tuple[float, float, float]] = field(
        default_factory=dict, repr=False
    )
    reuse_backend_workspaces: bool = False
    evg_route_cache_mode: str = "legacy"
    # Models whose global positional encoding omits spatial coordinates set
    # this per-forward grid explicitly (DA3); VGGT/Pi3 infer it from positions.
    input_grid: tuple[int, int] | None = None
    block_masks: dict[int, torch.Tensor] = field(default_factory=dict)
    layer_sparsity: dict[int, float] = field(default_factory=dict)
    layer_requested_sparsity: dict[int, float] = field(default_factory=dict)
    layer_remove_blocks: dict[int, int] = field(default_factory=dict)
    layer_selected_blocks: dict[int, int] = field(default_factory=dict)
    layer_total_blocks: dict[int, int] = field(default_factory=dict)
    layer_forced_blocks: dict[int, int] = field(default_factory=dict)
    # Exact valid-token-pair accounting is opt-in metadata for fair baseline
    # comparisons.  It includes dense special-query rows when supplied by the
    # attention wrapper; existing mask selection is deliberately unchanged.
    layer_effective_pairs: dict[int, int] = field(default_factory=dict)
    layer_dense_effective_pairs: dict[int, int] = field(default_factory=dict)
    # Stage-2 temporal layers have a different physical mask shape.  These two
    # fields retain the matched frame-major 1-D work budget for auditing.
    layer_reference_total_blocks: dict[int, int] = field(default_factory=dict)
    layer_reference_selected_blocks: dict[int, int] = field(default_factory=dict)
    quant_stats: dict[int, dict[str, dict[str, float]]] = field(default_factory=dict)
    precision_route_stats: dict[int, dict[str, object]] = field(default_factory=dict)
    # EVG preparation is opt-in. Routes are cached per layer so mask replay
    # does not rebuild them; padded buffers are reused across sequential global
    # layers on the current CUDA stream.
    evg_routes: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = field(
        default_factory=dict, repr=False
    )
    evg_padded_workspaces: dict[tuple[Any, ...], tuple[torch.Tensor, ...]] = field(
        default_factory=dict, repr=False
    )
    # One current-shape FP8 workspace is overwritten by sequential global
    # layers on the current CUDA stream.  It stores allocation, not values:
    # Q/K/V and every quantization scale are recomputed for every layer.
    evg_quant_workspaces: dict[tuple[Any, ...], Any] = field(
        default_factory=dict, repr=False
    )
    evg_valid_k_counts: dict[tuple[Any, ...], torch.Tensor] = field(
        default_factory=dict, repr=False
    )
    # P1 stable Sparge buffers. One shape is sufficient because VGGT global
    # layers execute sequentially on the current CUDA stream.
    sparge_workspaces: dict[tuple[Any, ...], dict[str, torch.Tensor]] = field(
        default_factory=dict, repr=False
    )
    layer_sparse_ratios: tuple[float, ...] | None = None
    concentration_accumulator: Any | None = None
    # Optional frozen per-layer selector models. Empty keeps the legacy path.
    dynamic_calibrators: dict[int, Any] = field(default_factory=dict, repr=False)
    spatial_layout_cache: dict[tuple[Any, ...], Any] = field(default_factory=dict, repr=False)
    spatial_layout_metadata: dict[str, Any] | None = None
    _budget_key: tuple[int, int, tuple[float, ...]] | None = field(default=None, repr=False)
    _profile_events: list[tuple[int, str, str, torch.cuda.Event, torch.cuda.Event]] = field(
        default_factory=list, repr=False
    )

    def __post_init__(self) -> None:
        self.set_backend(self.backend)
        self.set_mask_mode(self.mask_mode)
        if self.evg_route_cache_mode not in ("legacy", "replay_only", "disabled"):
            raise ValueError(
                f"Unsupported evg_route_cache_mode: {self.evg_route_cache_mode}"
            )
        if not 0.0 <= self.fake_fp8_fraction <= 1.0:
            raise ValueError("fake_fp8_fraction must be in [0,1]")
        if self.fake_precision_policy not in ("score", "random", "reverse"):
            raise ValueError("fake_precision_policy must be score, random, or reverse")
        if not 0.0 <= self.mixed_fp8_fraction <= 1.0:
            raise ValueError("mixed_fp8_fraction must be in [0,1]")
        if self.mixed_precision_policy not in ("score", "random", "reverse"):
            raise ValueError("mixed_precision_policy must be score, random, or reverse")
        if len(self.nvfp4_scales) != 3 or any(
            not math.isfinite(scale) or scale <= 0 for scale in self.nvfp4_scales
        ):
            raise ValueError("nvfp4_scales must contain three positive values")

    def set_backend(self, backend: SparseBackend) -> None:
        if backend not in (*ALL_SPARSE_BACKENDS, *DIAGNOSTIC_SPARSE_BACKENDS):
            raise ValueError(
                f"Unknown backend {backend!r}; expected a registered sparse backend"
            )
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
        self.layer_effective_pairs.clear()
        self.layer_dense_effective_pairs.clear()
        self.layer_reference_total_blocks.clear()
        self.layer_reference_selected_blocks.clear()
        self._budget_key = None
        self.spatial_layout_metadata = None
        self.quant_stats.clear()
        self.precision_route_stats.clear()
        self.evg_routes.clear()

    def record_quant_stats(self, layer_id: int, stats: dict[str, dict[str, float]]) -> None:
        self.quant_stats[layer_id] = stats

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

    def resolve_temporal_paired_ragged_3d_layout(
        self,
        *,
        frames: int,
        grid_height: int,
        grid_width: int,
        device: torch.device,
    ):
        """Build/cache the opt-in temporal Q2F/K1F physical layout."""
        from sparse_vggt.ragged_3d_layout import (
            build_temporal_paired_ragged_3d_layout,
        )

        key = (
            "temporal_ragged_3d_stage2",
            frames,
            grid_height,
            grid_width,
            device.type,
            device.index,
        )
        if key not in self.spatial_layout_cache:
            self.spatial_layout_cache[key] = build_temporal_paired_ragged_3d_layout(
                frames=frames,
                grid_height=grid_height,
                grid_width=grid_width,
                device=device,
            )
        layout = self.spatial_layout_cache[key]
        self.spatial_layout_metadata = layout.metadata()
        return layout

    def resolve_anemoi_ragged_2d_layout(
        self,
        *,
        frames: int,
        grid_height: int,
        grid_width: int,
        device: torch.device,
    ):
        """Build/cache the exact Anemoi Q128-region layout used by calibration."""
        from sparse_vggt.anemoi_ragged_2d import build_anemoi_ragged_2d_layout

        key = (
            "anemoi_ragged_2d_calibrated",
            frames,
            grid_height,
            grid_width,
            device.type,
            device.index,
        )
        if key not in self.spatial_layout_cache:
            self.spatial_layout_cache[key] = build_anemoi_ragged_2d_layout(
                frames=frames,
                grid_height=grid_height,
                grid_width=grid_width,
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

    def record_effective_pairs(
        self, layer_id: int, *, selected: int, dense: int
    ) -> None:
        if selected < 0 or dense <= 0 or selected > dense:
            raise ValueError("invalid effective token-pair accounting")
        self.layer_effective_pairs[layer_id] = selected
        self.layer_dense_effective_pairs[layer_id] = dense

    def actual_effective_pair_sparsity(self) -> float | None:
        dense = sum(self.layer_dense_effective_pairs.values())
        if dense == 0:
            return None
        return 1.0 - sum(self.layer_effective_pairs.values()) / dense

    def reference_global_sparsity(self) -> float | None:
        """Sparsity in stable frame-major block-pair units.

        For ordinary layers this equals the physical mask.  Temporal Stage-2
        layers substitute their explicitly matched 1-D reference budget.
        """
        layer_ids = set(self.layer_total_blocks)
        if not layer_ids:
            return None
        total = sum(
            self.layer_reference_total_blocks.get(
                layer_id, self.layer_total_blocks[layer_id]
            )
            for layer_id in layer_ids
        )
        selected = sum(
            self.layer_reference_selected_blocks.get(
                layer_id, self.layer_selected_blocks[layer_id]
            )
            for layer_id in layer_ids
        )
        return 1.0 - selected / total

    def clear_profile(self) -> None:
        self._profile_events.clear()

    def start_event(self) -> torch.cuda.Event | None:
        if not self.profile:
            return None
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        return event

    def end_event(
        self,
        layer_id: int,
        stage: str,
        start: torch.cuda.Event | None,
        *,
        aliases: tuple[str, ...] = (),
    ) -> None:
        if start is None:
            return
        end = torch.cuda.Event(enable_timing=True)
        end.record()
        self._profile_events.append((layer_id, self.backend, stage, start, end))
        self._profile_events.extend(
            (layer_id, self.backend, alias, start, end) for alias in aliases
        )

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
