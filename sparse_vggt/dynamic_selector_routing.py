"""Post-training routing utilities for the Dynamic Dual selector.

The module contains only small CPU-friendly calibration models and an exact
enumerative layer-action solver.  It is opt-in and deliberately has no import
from the production attention path.
"""

from __future__ import annotations

from dataclasses import dataclass
import itertools

import torch

from sparse_vggt.dynamic_dual_calibration import CONTEXT_FEATURES


def context_descriptor(context: torch.Tensor) -> torch.Tensor:
    """Summarize inference-visible per-head context as ``[B, 2*C]``."""

    if context.ndim != 3 or context.shape[-1] != CONTEXT_FEATURES:
        raise ValueError("context must have shape [B,H,11]")
    return torch.cat(
        (context.float().mean(dim=1), context.float().std(dim=1, unbiased=False)),
        dim=-1,
    )


@dataclass(frozen=True)
class ScalarRidgeCalibrator:
    weights: torch.Tensor
    bias: torch.Tensor
    feature_mean: torch.Tensor
    feature_scale: torch.Tensor

    def predict(self, features: torch.Tensor) -> torch.Tensor:
        if features.shape[-1] != self.weights.numel():
            raise ValueError("feature dimension does not match calibrator")
        weights = self.weights.to(features.device, torch.float32)
        bias = self.bias.to(features.device, torch.float32)
        return torch.einsum("...f,f->...", features.float(), weights) + bias

    def metadata(self) -> dict[str, object]:
        return {
            "weights": self.weights.cpu().tolist(),
            "bias": float(self.bias),
            "feature_mean": self.feature_mean.cpu().tolist(),
            "feature_scale": self.feature_scale.cpu().tolist(),
        }


def fit_scalar_ridge(
    features: torch.Tensor,
    targets: torch.Tensor,
    *,
    ridge: float = 1e-3,
) -> ScalarRidgeCalibrator:
    """Fit a normalized affine ridge regressor and return raw-space weights."""

    if features.ndim != 2 or targets.shape != (features.shape[0],):
        raise ValueError("features must be [N,F] and targets must be [N]")
    if not features.shape[0] or ridge < 0:
        raise ValueError("fit data must be non-empty and ridge non-negative")
    x = features.double().cpu()
    y = targets.double().cpu()
    if not bool(torch.isfinite(x).all() and torch.isfinite(y).all()):
        raise ValueError("fit data must be finite")
    mean = x.mean(dim=0)
    scale = x.std(dim=0, unbiased=False).clamp_min(1e-6)
    normalized = (x - mean) / scale
    design = torch.cat(
        (normalized, torch.ones(normalized.shape[0], 1, dtype=normalized.dtype)),
        dim=-1,
    )
    gram = design.T @ design
    regularizer = torch.eye(gram.shape[0], dtype=gram.dtype) * ridge
    regularizer[-1, -1] = 0.0
    solution = torch.linalg.solve(gram + regularizer, design.T @ y)
    raw_weights = solution[:-1] / scale
    raw_bias = solution[-1] - (mean * raw_weights).sum()
    return ScalarRidgeCalibrator(
        weights=raw_weights.float(),
        bias=raw_bias.float(),
        feature_mean=mean.float(),
        feature_scale=scale.float(),
    )


def regret_target(*, conditional_loss: float, current_loss: float) -> float:
    """Positive regret means the calibrated selector should fall back."""

    return float(conditional_loss - current_loss)


def use_conditional_from_regret(
    predicted_regret: torch.Tensor | float,
    *,
    threshold: float = 0.0,
) -> torch.Tensor:
    """Use conditional only when predicted regret is below the frozen cutoff."""

    value = torch.as_tensor(predicted_regret, dtype=torch.float32)
    return value <= threshold


def marginal_design(descriptor: torch.Tensor, budget_delta: torch.Tensor) -> torch.Tensor:
    """Build context-conditioned action features.

    The baseline context term models sample difficulty.  Linear/quadratic
    action terms model the local loss curve, while context x action lets the
    curve change with the current input distribution.
    """

    if descriptor.ndim != 2 or descriptor.shape[-1] != 2 * CONTEXT_FEATURES:
        raise ValueError("descriptor must have shape [N,22]")
    if budget_delta.shape != (descriptor.shape[0],):
        raise ValueError("budget_delta must have shape [N]")
    delta = budget_delta.float().unsqueeze(-1)
    return torch.cat(
        (descriptor.float(), delta, delta.square(), descriptor.float() * delta),
        dim=-1,
    )


@dataclass(frozen=True)
class MarginalLossCalibrator:
    model: ScalarRidgeCalibrator

    def predict(self, descriptor: torch.Tensor, budget_delta: torch.Tensor) -> torch.Tensor:
        return self.model.predict(marginal_design(descriptor, budget_delta))

    def metadata(self) -> dict[str, object]:
        return {"design": "context+delta+delta2+context*delta", **self.model.metadata()}


def fit_marginal_loss_calibrator(
    descriptors: torch.Tensor,
    budget_deltas: torch.Tensor,
    observed_losses: torch.Tensor,
    *,
    ridge: float = 1e-3,
) -> MarginalLossCalibrator:
    if observed_losses.shape != budget_deltas.shape:
        raise ValueError("observed_losses and budget_deltas must align")
    return MarginalLossCalibrator(
        fit_scalar_ridge(
            marginal_design(descriptors, budget_deltas), observed_losses, ridge=ridge
        )
    )


def choose_layer_budget_actions(
    predicted_losses: torch.Tensor,
    *,
    candidate_budgets: torch.Tensor,
    reference_total: int,
    max_total_error: int = 0,
) -> tuple[tuple[int, ...], dict[str, float | int]]:
    """Choose one action per layer under an exact (or explicit) total budget.

    ``predicted_losses`` and ``candidate_budgets`` both have shape ``[L,A]``.
    Enumeration is intentional: the planned four-layer, five-action gate has
    only 625 combinations and therefore gives a deterministic global optimum
    without introducing a heuristic allocator.
    """

    if predicted_losses.ndim != 2 or candidate_budgets.shape != predicted_losses.shape:
        raise ValueError("losses and budgets must share shape [layers, actions]")
    if max_total_error < 0:
        raise ValueError("max_total_error must be non-negative")
    layers, actions = predicted_losses.shape
    best: tuple[float, int, tuple[int, ...]] | None = None
    for choice in itertools.product(range(actions), repeat=layers):
        total = sum(int(candidate_budgets[layer, action]) for layer, action in enumerate(choice))
        error = abs(total - int(reference_total))
        if error > max_total_error:
            continue
        loss = sum(float(predicted_losses[layer, action]) for layer, action in enumerate(choice))
        candidate = (loss, error, choice)
        if best is None or candidate < best:
            best = candidate
    if best is None:
        raise ValueError("no layer-action combination satisfies the total-budget constraint")
    loss, error, choice = best
    selected_total = sum(
        int(candidate_budgets[layer, action]) for layer, action in enumerate(choice)
    )
    return choice, {
        "predicted_total_loss": loss,
        "selected_total_budget": selected_total,
        "budget_error": selected_total - int(reference_total),
    }


__all__ = [
    "MarginalLossCalibrator",
    "ScalarRidgeCalibrator",
    "choose_layer_budget_actions",
    "context_descriptor",
    "fit_marginal_loss_calibrator",
    "fit_scalar_ridge",
    "marginal_design",
    "regret_target",
    "use_conditional_from_regret",
]
