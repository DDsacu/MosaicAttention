"""Alternative offline objectives for the Dynamic Dual selector.

This module is diagnostic-only and is not imported by the production attention
forward.  It keeps the same inference-time ``ConditionalDualCalibrator`` as P0
while changing only the dense-teacher objective used to fit its score.
"""

from __future__ import annotations

from typing import Literal

import torch
import torch.nn.functional as F

from sparse_vggt.dynamic_dual_calibration import (
    ConditionalDualCalibrator,
    _conditional_design,
    _sample_context_summary,
)


TargetObjective = Literal["membership_bce", "global_kl"]


def fit_conditional_dual_objective(
    feature_batches: list[torch.Tensor],
    context_batches: list[torch.Tensor],
    target_batches: list[torch.Tensor],
    eligible_batches: list[torch.Tensor],
    *,
    objective: TargetObjective,
    ridge: float = 1e-3,
    max_iter: int = 80,
) -> ConditionalDualCalibrator:
    """Fit a conditional score with BCE or sample-global KL.

    ``membership_bce`` treats every eligible block as an oracle keep/drop
    decision.  ``global_kl`` normalizes teacher mass and student logits jointly
    over all eligible heads/query/key blocks of each sample.  The latter is an
    intentional adaptation of SeerAttention's row-wise KL because our runtime
    mask uses one all-head shared budget and therefore requires comparable
    scores across heads and query rows.
    """

    if objective not in ("membership_bce", "global_kl"):
        raise ValueError(f"unsupported target objective: {objective!r}")
    lengths = {
        len(feature_batches),
        len(context_batches),
        len(target_batches),
        len(eligible_batches),
    }
    if lengths != {len(feature_batches)} or not feature_batches:
        raise ValueError("target calibration batches must be non-empty and aligned")
    if ridge < 0 or max_iter <= 0:
        raise ValueError("ridge must be non-negative and max_iter positive")

    heads = feature_batches[0].shape[1]
    raw_designs: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    summaries: list[torch.Tensor] = []
    for features, context, target, eligible in zip(
        feature_batches, context_batches, target_batches, eligible_batches
    ):
        if target.shape != features.shape[:-1]:
            raise ValueError("target and block feature shapes do not align")
        if eligible.shape != features.shape[-3:-1]:
            raise ValueError("eligible must have shape [Q,K]")
        if features.shape[1] != heads:
            raise ValueError("all batches must use the same head count")
        design = _conditional_design(features, context)
        mask = eligible.to(features.device).view(1, 1, *eligible.shape)
        mask = mask.expand(features.shape[:-1])
        selected_target = target[mask].double().cpu()
        if not bool(torch.isfinite(selected_target).all()):
            raise ValueError("teacher target contains non-finite eligible values")
        if objective == "membership_bce" and not bool(
            ((selected_target == 0) | (selected_target == 1)).all()
        ):
            raise ValueError("membership BCE targets must be binary")
        if objective == "global_kl" and (
            bool((selected_target < 0).any()) or float(selected_target.sum()) <= 0
        ):
            raise ValueError("global KL targets must be non-negative with positive mass")
        raw_designs.append(design[mask].double().cpu())
        targets.append(selected_target)
        summaries.append(_sample_context_summary(context).double().cpu())

    all_design = torch.cat(raw_designs, dim=0)
    mean = all_design.mean(dim=0)
    scale = all_design.std(dim=0, unbiased=False).clamp_min(1e-6)
    designs = [(design - mean) / scale for design in raw_designs]
    parameters = torch.nn.Parameter(
        torch.zeros(all_design.shape[-1] + 1, dtype=torch.float64)
    )
    optimizer = torch.optim.LBFGS(
        [parameters],
        lr=1.0,
        max_iter=max_iter,
        tolerance_grad=1e-9,
        tolerance_change=1e-11,
        line_search_fn="strong_wolfe",
    )

    def closure() -> torch.Tensor:
        optimizer.zero_grad()
        weight, bias = parameters[:-1], parameters[-1]
        if objective == "membership_bce":
            logits = torch.cat(
                [design @ weight + bias for design in designs], dim=0
            )
            target = torch.cat(targets, dim=0)
            loss = F.binary_cross_entropy_with_logits(logits, target)
        else:
            losses = []
            for design, target in zip(designs, targets):
                log_probability = F.log_softmax(design @ weight + bias, dim=0)
                distribution = target / target.sum().clamp_min(1e-30)
                losses.append(-(distribution * log_probability).sum())
            loss = torch.stack(losses).mean()
        loss = loss + 0.5 * ridge * weight.square().sum() / max(
            all_design.shape[0], 1
        )
        loss.backward()
        return loss

    optimizer.step(closure)
    if not bool(torch.isfinite(parameters).all()):
        raise RuntimeError("target-objective optimizer produced non-finite weights")

    normalized_weight = parameters[:-1].detach()
    normalized_bias = parameters[-1].detach()
    raw_weight = normalized_weight / scale
    raw_bias = normalized_bias - (mean * raw_weight).sum()
    context_summary = torch.cat(summaries, dim=0)
    context_mean = context_summary.mean(dim=0)
    context_scale = context_summary.std(dim=0, unbiased=False).clamp_min(1e-4)
    return ConditionalDualCalibrator(
        weights=raw_weight.float(),
        bias=raw_bias.float(),
        num_heads=heads,
        context_mean=context_mean.float(),
        context_scale=context_scale.float(),
    )


__all__ = ["TargetObjective", "fit_conditional_dual_objective"]
