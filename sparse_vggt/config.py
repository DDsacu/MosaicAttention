from __future__ import annotations

import math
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
    "anemoi_blend",
]
TaskPolicy = Literal["none", "camera", "point"]
QKQuantMode = Literal["none", "fake_int4"]
TokenLayout = Literal[
    "frame_major_1d",
    "hybrid_2d",
    "anemoi_ragged_2d_calibrated",
    "temporal_ragged_3d_stage2",
]
SelectionScope = Literal[
    "row",
    "head_global",
    "head_global_pure",
    "all_heads_global",
    "all_heads_global_safe",
]
MaskScoreMode = Literal[
    "legacy",
    "value",
    "special",
    "value_special",
    "oracle_mass",
    "oracle_pv",
]
SpecialScoreTokens = Literal["all", "camera"]
DualFillMode = Literal["fused_rank", "special_quota"]
GlobalTopKImpl = Literal["legacy", "threshold_safe"]
EvgRouteCacheMode = Literal["legacy", "replay_only", "disabled"]
DraftScoreBackend = Literal[
    "torch", "anemoi_sm89", "anemoi_sm89_fused_pool", "anemoi_sm120_fused_pool"
]


@dataclass(frozen=True)
class SparseAttentionConfig:
    """Immutable algorithm configuration for VGGT global attention."""

    sparse_ratio: float | None = 0.5
    # None intentionally preserves the original scalar/CDF behavior.
    layer_sparse_ratios: tuple[float, ...] | None = None
    cdf_threshold: float | None = None
    pool_mode: PoolMode = "avg"
    # P0 Anemoi integration changes only pooled-QK probability evaluation.
    # ``torch`` preserves the established selector exactly; ``anemoi_sm89``
    # requires the isolated extension selected by SPARSEVGGT_ANEMOI_ROOT.
    draft_score_backend: DraftScoreBackend = "torch"
    anemoi_maxpool_weight: float = 0.5
    # Only dual_budget consumes the task policy. The policy reorders the
    # avg/max disagreement group; it never overrides selector consensus.
    task_policy: TaskPolicy = "none"
    # ``row`` preserves the original equal-budget-per-query behavior.
    # ``head_global`` preserves the same total blocks per (batch, head), while
    # allowing spatial query blocks to receive different numbers of key blocks.
    # ``head_global_pure`` is the unsafeguarded per-head flattened top-k baseline.
    # ``all_heads_global`` concatenates every head/query block score in a batch
    # and applies one exact global top-k; VGGT special-token blocks stay forced.
    # ``all_heads_global_safe`` first keeps one patch block per head/query row,
    # then applies global top-k to the remaining shared budget.
    selection_scope: SelectionScope = "row"
    # P0 memory-bounded all-head selection is opt-in. ``legacy`` preserves the
    # original PyTorch Top-K masks and is the zero-diff rollback path.
    global_topk_impl: GlobalTopKImpl = "legacy"
    token_layout: TokenLayout = "frame_major_1d"
    spatial_tile_height: int = 8
    spatial_tile_width: int = 8
    # Stage-0 oracle found that temporal-paired ragged 3-D was beneficial only
    # for this contiguous middle-layer band.  The opt-in Stage-2 path keeps all
    # other global-attention layers on the stable frame-major layout.
    temporal_ragged_layer_ids: tuple[int, ...] = (11, 12, 13, 14, 15, 16)
    q_block_size: int = 128
    k_block_size: int = 64
    num_special_tokens: int = 5
    backend: SparseBackend = "fp16_sparse"
    evg_fp16_fraction: float = 0.2
    # Accuracy-only opt-in reference path; never use its latency as a kernel claim.
    fake_fp8_fraction: float = 0.5
    fake_precision_policy: Literal["score", "random", "reverse"] = "score"
    fake_precision_seed: int = 0
    # Native SM120 route: retained low-utility pairs use NVFP4 and the rest
    # use Anemoi's INT8-QK/FP8-PV phase. The ratio is fixed; block identities
    # are input-dependent under the selected score policy.
    mixed_fp8_fraction: float = 0.5
    mixed_precision_policy: Literal["score", "random", "reverse"] = "score"
    mixed_precision_seed: int = 0
    nvfp4_scales: tuple[float, float, float] = (1.0, 1.0, 1.0)
    nvfp4_scale_profile: str | None = None
    # P1 backend workspace reuse is inference-only and opt-in so the established
    # allocation path remains available for exact A/B and rollback.
    reuse_backend_workspaces: bool = False
    evg_route_cache_mode: EvgRouteCacheMode = "legacy"
    # P2 releases selector/QKV temporaries before the sparse kernel, keeps the
    # backend output in its FP16 compute dtype, and assembles tokens directly
    # in sequence-major order. Disabled by default for exact legacy rollback.
    optimize_attention_glue: bool = False
    mask_mode: MaskMode = "compute"
    keep_special_blocks: bool = True
    profile: bool = False
    run_selector_on_replay: bool = False
    qk_quant_mode: QKQuantMode = "none"
    qk_quant_group_size: int = 32
    qk_quant_selector: bool = True
    # P0--P3 mask-selection experiments are strictly opt-in. ``legacy`` is
    # deliberately the default so existing commands reproduce their masks.
    mask_score_mode: MaskScoreMode = "legacy"
    value_score_weight: float = 1.0
    special_score_weight: float = 1.0
    special_score_tokens: SpecialScoreTokens = "all"
    dual_fill_mode: DualFillMode = "fused_rank"
    # None patches all global layers, preserving the historical behavior.
    sparse_layer_ids: tuple[int, ...] | None = None
    # Opt-in path to a JSON file containing frozen Conditional-Dual models.
    dynamic_selector_profile: str | None = None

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
            "anemoi_blend",
        ):
            raise ValueError(f"Unsupported pool_mode: {self.pool_mode}")
        if self.draft_score_backend not in (
            "torch",
            "anemoi_sm89",
            "anemoi_sm89_fused_pool",
            "anemoi_sm120_fused_pool",
        ):
            raise ValueError(
                f"Unsupported draft_score_backend: {self.draft_score_backend}"
            )
        if self.draft_score_backend == "anemoi_sm120_fused_pool" and (
            self.token_layout != "anemoi_ragged_2d_calibrated"
            or self.backend != "anemoi_sm120_nvfp4_int8_fp8_sparse"
        ):
            raise ValueError(
                "anemoi_sm120_fused_pool is reserved for the native ragged-2D mixed backend"
            )
        if (
            self.backend == "anemoi_sm120_nvfp4_int8_fp8_sparse"
            and self.token_layout != "anemoi_ragged_2d_calibrated"
        ):
            raise ValueError("native SM120 mixed attention requires calibrated ragged-2D")
        if not 0.0 <= self.anemoi_maxpool_weight <= 1.0:
            raise ValueError("anemoi_maxpool_weight must be in [0, 1]")
        if self.pool_mode == "anemoi_blend" and not self.draft_score_backend.startswith(
            "anemoi_sm89"
        ):
            raise ValueError(
                "anemoi_blend requires draft_score_backend='anemoi_sm89*'"
            )
        if self.draft_score_backend.startswith("anemoi_sm") and self.pool_mode not in (
            "avg",
            "max",
            "dual_intersection",
            "dual_union",
            "dual_budget",
            "anemoi_blend",
        ):
            raise ValueError(
                "The first Anemoi score backend supports avg, max, standard dual modes, "
                "and anemoi_blend"
            )
        if self.task_policy not in ("none", "camera", "point"):
            raise ValueError(f"Unsupported task_policy: {self.task_policy}")
        if self.selection_scope not in (
            "row",
            "head_global",
            "head_global_pure",
            "all_heads_global",
            "all_heads_global_safe",
        ):
            raise ValueError(f"Unsupported selection_scope: {self.selection_scope}")
        if self.global_topk_impl not in ("legacy", "threshold_safe"):
            raise ValueError(f"Unsupported global_topk_impl: {self.global_topk_impl}")
        if self.global_topk_impl != "legacy" and not self.selection_scope.startswith(
            "all_heads_global"
        ):
            raise ValueError(
                "threshold_safe Top-K is only defined for all-head global selection"
            )
        if self.selection_scope != "row" and self.cdf_threshold is not None:
            raise ValueError("Global selection requires a fixed sparse ratio")
        if self.task_policy != "none" and self.pool_mode != "dual_budget":
            raise ValueError("task_policy is only supported by dual_budget pooling")
        if self.dynamic_selector_profile is not None:
            if not self.pool_mode.startswith("dual_"):
                raise ValueError("dynamic_selector_profile requires a dual pool_mode")
            if self.selection_scope != "all_heads_global_safe":
                raise ValueError(
                    "dynamic_selector_profile requires all_heads_global_safe selection"
                )
            if self.token_layout not in (
                "frame_major_1d",
                "anemoi_ragged_2d_calibrated",
            ):
                raise ValueError(
                    "dynamic_selector_profile requires frame_major_1d or the "
                    "opt-in Anemoi ragged-2D calibrated layout"
                )
        if self.token_layout not in (
            "frame_major_1d",
            "hybrid_2d",
            "anemoi_ragged_2d_calibrated",
            "temporal_ragged_3d_stage2",
        ):
            raise ValueError(f"Unsupported token_layout: {self.token_layout}")
        if (
            self.draft_score_backend.startswith("anemoi_sm89")
            and self.token_layout == "temporal_ragged_3d_stage2"
        ):
            raise ValueError(
                "The first Anemoi score backend does not support the temporal ragged selector"
            )
        if self.pool_mode.startswith("dual_") and self.cdf_threshold is not None:
            raise ValueError("The first dual-pooling implementation requires a fixed ratio")
        if (self.q_block_size, self.k_block_size) != (128, 64):
            raise ValueError("The first kernel release requires 128x64 attention blocks")
        if (
            self.token_layout == "hybrid_2d"
            and self.spatial_tile_height * self.spatial_tile_width != self.k_block_size
        ):
            raise ValueError("hybrid_2d requires one spatial tile per K block")
        if self.token_layout == "temporal_ragged_3d_stage2":
            if self.backend != "fp16_sparse":
                raise ValueError(
                    "temporal_ragged_3d_stage2 currently requires fp16_sparse"
                )
            if self.pool_mode != "dual_budget":
                raise ValueError(
                    "temporal_ragged_3d_stage2 requires dual_budget pooling"
                )
            if self.selection_scope != "all_heads_global_safe":
                raise ValueError(
                    "temporal_ragged_3d_stage2 requires all_heads_global_safe selection"
                )
            if self.cdf_threshold is not None:
                raise ValueError("temporal_ragged_3d_stage2 does not support CDF selection")
            if not self.keep_special_blocks:
                raise ValueError("temporal_ragged_3d_stage2 keeps all special-token blocks")
            if self.task_policy != "none" or self.mask_score_mode != "legacy":
                raise ValueError(
                    "temporal_ragged_3d_stage2 first release uses the plain dual selector"
                )
            if self.qk_quant_mode != "none":
                raise ValueError("temporal_ragged_3d_stage2 first release requires FP16 Q/K")
            if self.sparse_layer_ids is not None:
                raise ValueError(
                    "temporal_ragged_3d_stage2 requires all global layers to share "
                    "the exact network budget"
                )
            if not self.temporal_ragged_layer_ids:
                raise ValueError("temporal_ragged_layer_ids must not be empty")
            if any(layer_id < 0 for layer_id in self.temporal_ragged_layer_ids):
                raise ValueError("temporal_ragged_layer_ids must be non-negative")
            if len(set(self.temporal_ragged_layer_ids)) != len(
                self.temporal_ragged_layer_ids
            ):
                raise ValueError("temporal_ragged_layer_ids must be unique")
        if self.token_layout == "anemoi_ragged_2d_calibrated":
            if self.dynamic_selector_profile is None:
                raise ValueError(
                    "anemoi_ragged_2d_calibrated requires dynamic_selector_profile"
                )
            if self.backend not in (
                "fp16_sparse",
                "evg_d64_int8_fp8_sparse",
                "anemoi_sm120_nvfp4_int8_fp8_sparse",
                "fake_fp8_fp4_sparse",
            ):
                raise ValueError(
                    "anemoi_ragged_2d_calibrated requires fp16_sparse, "
                    "evg_d64_int8_fp8_sparse, native SM120 NVFP4/INT8-FP8, "
                    "or the accuracy-only "
                    "fake_fp8_fp4_sparse backend"
                )
            if self.pool_mode != "dual_budget":
                raise ValueError(
                    "anemoi_ragged_2d_calibrated requires dual_budget pooling"
                )
            if self.selection_scope != "all_heads_global_safe":
                raise ValueError(
                    "anemoi_ragged_2d_calibrated requires all_heads_global_safe selection"
                )
            if self.draft_score_backend not in (
                "torch", "anemoi_sm89_fused_pool", "anemoi_sm120_fused_pool"
            ):
                raise ValueError(
                    "anemoi_ragged_2d_calibrated supports the exact PyTorch "
                    "DraftMap or Anemoi fused ragged pooling"
                )
            if self.task_policy != "none" or self.mask_score_mode != "legacy":
                raise ValueError(
                    "anemoi_ragged_2d_calibrated uses only the frozen calibrated score"
                )
            if self.qk_quant_mode != "none":
                raise ValueError(
                    "anemoi_ragged_2d_calibrated currently requires unquantized selector Q/K"
                )
            if (
                self.backend == "anemoi_sm120_nvfp4_int8_fp8_sparse"
                and self.draft_score_backend != "anemoi_sm120_fused_pool"
            ):
                raise ValueError(
                    "native SM120 mixed attention requires its single-load fused pooling path"
                )
        if self.num_special_tokens < 0:
            raise ValueError("num_special_tokens must be non-negative")
        if not 0.0 <= self.evg_fp16_fraction <= 1.0:
            raise ValueError("evg_fp16_fraction must be in [0, 1]")
        if not 0.0 <= self.fake_fp8_fraction <= 1.0:
            raise ValueError("fake_fp8_fraction must be in [0, 1]")
        if self.fake_precision_policy not in ("score", "random", "reverse"):
            raise ValueError("fake_precision_policy must be score, random, or reverse")
        if not 0.0 <= self.mixed_fp8_fraction <= 1.0:
            raise ValueError("mixed_fp8_fraction must be in [0, 1]")
        if self.mixed_precision_policy not in ("score", "random", "reverse"):
            raise ValueError("mixed_precision_policy must be score, random, or reverse")
        if len(self.nvfp4_scales) != 3 or any(
            not math.isfinite(scale) or scale <= 0 for scale in self.nvfp4_scales
        ):
            raise ValueError("nvfp4_scales must contain three positive values")
        if (
            self.nvfp4_scale_profile is not None
            and self.backend != "anemoi_sm120_nvfp4_int8_fp8_sparse"
        ):
            raise ValueError("nvfp4_scale_profile requires the native SM120 backend")
        if self.evg_route_cache_mode not in ("legacy", "replay_only", "disabled"):
            raise ValueError(
                f"Unsupported evg_route_cache_mode: {self.evg_route_cache_mode}"
            )
        if self.qk_quant_mode not in ("none", "fake_int4"):
            raise ValueError(f"Unsupported qk_quant_mode: {self.qk_quant_mode}")
        if self.qk_quant_group_size <= 0:
            raise ValueError("qk_quant_group_size must be positive")
        if self.mask_score_mode not in (
            "legacy",
            "value",
            "special",
            "value_special",
            "oracle_mass",
            "oracle_pv",
        ):
            raise ValueError(f"Unsupported mask_score_mode: {self.mask_score_mode}")
        if self.mask_score_mode in (
            "value",
            "special",
            "value_special",
        ) and not self.pool_mode.startswith("dual_"):
            raise ValueError("Value/special score fusion requires a dual pooling mode")
        if self.value_score_weight < 0.0 or self.special_score_weight < 0.0:
            raise ValueError("Auxiliary selector weights must be non-negative")
        if self.special_score_tokens not in ("all", "camera"):
            raise ValueError(f"Unsupported special_score_tokens: {self.special_score_tokens}")
        if self.dual_fill_mode not in ("fused_rank", "special_quota"):
            raise ValueError(f"Unsupported dual_fill_mode: {self.dual_fill_mode}")
        if self.dual_fill_mode == "special_quota":
            if self.pool_mode != "dual_budget":
                raise ValueError("special_quota requires dual_budget pooling")
            if self.mask_score_mode not in ("special", "value_special"):
                raise ValueError("special_quota requires special-token scores")
            if self.selection_scope != "row":
                raise ValueError("special_quota first release requires row selection")
        if self.sparse_layer_ids is not None:
            if not self.sparse_layer_ids:
                raise ValueError("sparse_layer_ids must not be empty")
            if any(layer_id < 0 for layer_id in self.sparse_layer_ids):
                raise ValueError("sparse_layer_ids must be non-negative")
            if len(set(self.sparse_layer_ids)) != len(self.sparse_layer_ids):
                raise ValueError("sparse_layer_ids must be unique")
