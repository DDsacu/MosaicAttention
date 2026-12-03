"""Frozen MosaicAttention configurations used by the paper experiments."""

from __future__ import annotations

from os import PathLike

from sparse_vggt.config import SparseAttentionConfig

MOSAIC_SENSITIVITY_RATIOS = {
    0.5: (
        0.49130434782608684,
        0.3173913043478259,
        0.5086956521739129,
        0.6478260869565217,
        0.5956521739130434,
        0.5782608695652173,
        0.6304347826086956,
        0.6652173913043478,
        0.5608695652173912,
        0.3695652173913042,
        0.3869565217391303,
        0.4739130434782608,
        0.526086956521739,
        0.4043478260869564,
        0.3347826086956521,
        0.4217391304347825,
        0.4391304347826086,
        0.45652173913043465,
        0.3521739130434781,
        0.6826086956521739,
        0.5434782608695651,
        0.3,
        0.6130434782608695,
        0.6999999999999998,
    ),
    0.75: (
        0.7456521739130434,
        0.6586956521739129,
        0.7543478260869564,
        0.8239130434782608,
        0.7978260869565216,
        0.7891304347826086,
        0.8152173913043477,
        0.8326086956521738,
        0.7804347826086956,
        0.6847826086956521,
        0.6934782608695651,
        0.7369565217391303,
        0.7630434782608695,
        0.7021739130434782,
        0.667391304347826,
        0.7108695652173912,
        0.7195652173913042,
        0.7282608695652173,
        0.676086956521739,
        0.8413043478260869,
        0.7717391304347825,
        0.65,
        0.8065217391304347,
        0.8499999999999999,
    ),
}


def build_mosaic_attention_config(
    profile: str | PathLike[str],
    *,
    sparse_ratio: float = 0.5,
    backend: str = "fp16_sparse",
    profile_runtime: bool = False,
    mixed_fp8_fraction: float = 0.5,
    nvfp4_scales: tuple[float, float, float] = (1.0, 1.0, 1.0),
    nvfp4_scale_profile: str | PathLike[str] | None = None,
) -> SparseAttentionConfig:
    """Return the frozen VGGT paper method; no experimental defaults are inferred."""
    if sparse_ratio not in MOSAIC_SENSITIVITY_RATIOS:
        raise ValueError("MosaicAttention has frozen schedules only for sparsity 0.5 and 0.75")
    supported = (
        "fp16_sparse",
        "evg_d64_int8_fp8_sparse",
        "anemoi_sm120_nvfp4_int8_fp8_sparse",
    )
    if backend not in supported:
        raise ValueError(f"MosaicAttention backend must be one of {supported}")
    mixed_precision = backend != "fp16_sparse"
    native_fp4 = backend == "anemoi_sm120_nvfp4_int8_fp8_sparse"
    return SparseAttentionConfig(
        sparse_ratio=sparse_ratio,
        layer_sparse_ratios=MOSAIC_SENSITIVITY_RATIOS[sparse_ratio],
        pool_mode="dual_budget",
        selection_scope="all_heads_global_safe",
        global_topk_impl="threshold_safe",
        token_layout="anemoi_ragged_2d_calibrated",
        dynamic_selector_profile=str(profile),
        draft_score_backend=(
            "anemoi_sm120_fused_pool" if native_fp4 else "anemoi_sm89_fused_pool"
        ),
        task_policy="none",
        mask_score_mode="legacy",
        backend=backend,
        mixed_fp8_fraction=mixed_fp8_fraction,
        mixed_precision_policy="score",
        nvfp4_scales=nvfp4_scales,
        nvfp4_scale_profile=(
            None if nvfp4_scale_profile is None else str(nvfp4_scale_profile)
        ),
        reuse_backend_workspaces=mixed_precision,
        evg_route_cache_mode="replay_only" if mixed_precision else "legacy",
        optimize_attention_glue=True,
        profile=profile_runtime,
    )


__all__ = ["MOSAIC_SENSITIVITY_RATIOS", "build_mosaic_attention_config"]
