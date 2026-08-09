from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from sparse_vggt.runtime import MaskMode, SparseBackend

PoolMode = Literal[
    "avg",
    "max",
    "max_avg",
    "avg_max",
    "dual_intersection",
    "dual_union",
    "dual_budget",
    "dual_avg_max_avg",
    "dual_avg_avg_max",
]
TaskPolicy = Literal["none", "camera", "point"]
TokenLayout = Literal["frame_major_1d", "hybrid_2d"]
SelectionScope = Literal["row", "head_global"]


@dataclass(frozen=True)
class SparseAttentionConfig:
    """Immutable algorithm configuration for VGGT global attention."""

    sparse_ratio: float | None = 0.5
    # None intentionally preserves the original scalar/CDF behavior.
    layer_sparse_ratios: tuple[float, ...] | None = None
    cdf_threshold: float | None = None
    pool_mode: PoolMode = "avg"
    # Only dual_budget consumes the task policy. The policy reorders the
    # avg/max disagreement group; it never overrides selector consensus.
    task_policy: TaskPolicy = "none"
    # ``row`` preserves the original equal-budget-per-query behavior.
    # ``head_global`` preserves the same total blocks per (batch, head), while
    # allowing spatial query blocks to receive different numbers of key blocks.
    selection_scope: SelectionScope = "row"
    token_layout: TokenLayout = "frame_major_1d"
    spatial_tile_height: int = 8
    spatial_tile_width: int = 8
    q_block_size: int = 128
    k_block_size: int = 64
    num_special_tokens: int = 5
    backend: SparseBackend = "fp16_sparse"
    mask_mode: MaskMode = "compute"
    keep_special_blocks: bool = True
    profile: bool = False
    run_selector_on_replay: bool = False

    def __post_init__(self) -> None:
        if (
            self.sparse_ratio is None
            and self.cdf_threshold is None
            and self.layer_sparse_ratios is None
        ):
            raise ValueError(
                "Set sparse_ratio, cdf_threshold, layer_sparse_ratios, or a combination"
            )
        if self.sparse_ratio is not None and not 0.0 <= self.sparse_ratio <= 1.0:
            raise ValueError("sparse_ratio must be in [0, 1]")
        if self.layer_sparse_ratios is not None:
            if not self.layer_sparse_ratios:
                raise ValueError("layer_sparse_ratios must not be empty")
            if any(not 0.0 <= ratio <= 1.0 for ratio in self.layer_sparse_ratios):
                raise ValueError("Every layer_sparse_ratios entry must be in [0, 1]")
            if not self.keep_special_blocks:
                raise ValueError(
                    "The first exact layer-wise budget path requires keep_special_blocks=True"
                )
        if self.cdf_threshold is not None and not 0.0 <= self.cdf_threshold <= 1.0:
            raise ValueError("cdf_threshold must be in [0, 1]")
        if self.pool_mode not in (
            "avg",
            "max",
            "max_avg",
            "avg_max",
            "dual_intersection",
            "dual_union",
            "dual_budget",
            "dual_avg_max_avg",
            "dual_avg_avg_max",
        ):
            raise ValueError(f"Unsupported pool_mode: {self.pool_mode}")
        if self.task_policy not in ("none", "camera", "point"):
            raise ValueError(f"Unsupported task_policy: {self.task_policy}")
        if self.selection_scope not in ("row", "head_global"):
            raise ValueError(f"Unsupported selection_scope: {self.selection_scope}")
        if self.selection_scope == "head_global" and self.cdf_threshold is not None:
            raise ValueError("head_global selection requires a fixed sparse ratio")
        if self.task_policy != "none" and self.pool_mode != "dual_budget":
            raise ValueError("task_policy is only supported by dual_budget pooling")
        if self.token_layout not in ("frame_major_1d", "hybrid_2d"):
            raise ValueError(f"Unsupported token_layout: {self.token_layout}")
        if self.pool_mode.startswith("dual_") and self.cdf_threshold is not None:
            raise ValueError("The first dual-pooling implementation requires a fixed ratio")
        if (self.q_block_size, self.k_block_size) != (128, 64):
            raise ValueError("The first kernel release requires 128x64 attention blocks")
        if (
            self.token_layout == "hybrid_2d"
            and self.spatial_tile_height * self.spatial_tile_width != self.k_block_size
        ):
            raise ValueError("hybrid_2d requires one spatial tile per K block")
        if self.num_special_tokens < 0:
            raise ValueError("num_special_tokens must be non-negative")
