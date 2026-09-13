"""Small dense-teacher rank calibrator for Dual draft-attention scores.

The calibrator is an offline diagnostic.  It consumes only Dual DraftMap
features at inference; dense oracle scores are accepted solely by ``fit``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from sparse_vggt.dual_score_calibration import (
    head_ecdf_score,
    row_percentile_rank,
)


def dual_rank_features(
    average: torch.Tensor,
    maximum: torch.Tensor,
    *,
    key_valid_counts: torch.Tensor,
) -> torch.Tensor:
    """Return bounded Dual features with shape ``[B,H,Q,K,7]``."""

    if average.shape != maximum.shape or average.ndim != 4:
        raise ValueError("average and maximum must share shape [B,H,Q,K]")
    if key_valid_counts.ndim != 1 or key_valid_counts.numel() != average.shape[-1]:
        raise ValueError("key_valid_counts must match the key-block dimension")
    avg_row = row_percentile_rank(average)
    max_row = row_percentile_rank(maximum)
    avg_head = head_ecdf_score(average)
    max_head = head_ecdf_score(maximum)
    agreement = 1.0 - (avg_row - max_row).abs()
    joint = avg_row * max_row
    counts = key_valid_counts.to(device=average.device, dtype=torch.float32)
    area = counts / counts.max().clamp_min(1.0)
    area = area.view(1, 1, 1, -1).expand_as(average)
    return torch.stack(
        (avg_row, max_row, avg_head, max_head, agreement, joint, area), dim=-1
    )


def oracle_rank_target(oracle_score: torch.Tensor) -> torch.Tensor:
    """Convert dense-teacher block utility to a head-calibrated rank target."""

    if oracle_score.ndim != 3:
        raise ValueError("oracle_score must have shape [H,Q,K]")
    finite = torch.isfinite(oracle_score)
    safe = oracle_score.masked_fill(~finite, -torch.finfo(torch.float32).max)
    target = head_ecdf_score(safe.unsqueeze(0))[0]
    return target.masked_fill(~finite, 0.0)


@dataclass(frozen=True)
class RidgeRankCalibrator:
    """Per-head affine ridge models followed by head-wise ECDF calibration."""

    weights: torch.Tensor  # [H,F]
    bias: torch.Tensor  # [H]

    def predict(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 5 or features.shape[1] != self.weights.shape[0]:
            raise ValueError("features must have shape [B,H,Q,K,F]")
        if features.shape[-1] != self.weights.shape[-1]:
            raise ValueError("feature dimension does not match calibrator")
        weights = self.weights.to(device=features.device, dtype=features.dtype)
        bias = self.bias.to(device=features.device, dtype=features.dtype)
        score = (features * weights.view(1, *weights.shape, 1, 1).permute(0, 1, 3, 4, 2)).sum(dim=-1)
        score = score + bias.view(1, -1, 1, 1)
        return head_ecdf_score(score)

    def metadata(self) -> dict[str, object]:
        return {
            "weights": self.weights.cpu().tolist(),
            "bias": self.bias.cpu().tolist(),
            "num_heads": int(self.weights.shape[0]),
            "num_features": int(self.weights.shape[1]),
        }


def fit_ridge_rank_calibrator(
    feature_batches: list[torch.Tensor],
    target_batches: list[torch.Tensor],
    eligible_batches: list[torch.Tensor],
    *,
    ridge: float = 1e-3,
) -> RidgeRankCalibrator:
    """Fit independent head regressors on calibration-only oracle ranks."""

    if not feature_batches or not (
        len(feature_batches) == len(target_batches) == len(eligible_batches)
    ):
        raise ValueError("calibration batches must be non-empty and aligned")
    heads = feature_batches[0].shape[1]
    features = feature_batches[0].shape[-1]
    weights = torch.empty(heads, features, dtype=torch.float64)
    bias = torch.empty(heads, dtype=torch.float64)
    for head in range(heads):
        xs = []
        ys = []
        for feature, target, eligible in zip(
            feature_batches, target_batches, eligible_batches
        ):
            if feature.ndim != 5 or target.shape != feature.shape[:-1]:
                raise ValueError("feature and target calibration shapes do not align")
            if eligible.shape != feature.shape[-3:-1]:
                raise ValueError("eligible mask must have shape [Q,K]")
            mask = eligible.to(device=feature.device)
            xs.append(feature[0, head][mask].double().cpu())
            ys.append(target[0, head][mask].double().cpu())
        x = torch.cat(xs, dim=0)
        y = torch.cat(ys, dim=0)
        design = torch.cat((x, torch.ones(x.shape[0], 1, dtype=x.dtype)), dim=-1)
        gram = design.transpose(0, 1) @ design
        regularizer = torch.eye(gram.shape[0], dtype=gram.dtype) * ridge
        regularizer[-1, -1] = 0.0
        solution = torch.linalg.solve(
            gram + regularizer, design.transpose(0, 1) @ y
        )
        weights[head] = solution[:-1]
        bias[head] = solution[-1]
    return RidgeRankCalibrator(weights=weights.float(), bias=bias.float())


__all__ = [
    "RidgeRankCalibrator",
    "dual_rank_features",
    "fit_ridge_rank_calibrator",
    "oracle_rank_target",
]
