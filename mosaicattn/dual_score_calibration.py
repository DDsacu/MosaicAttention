"""Opt-in score calibration for dual-pooled draft attention.

This module deliberately does not participate in the production attention
forward.  It isolates score-calibration hypotheses so that they can be tested
against a dense teacher before any selector policy is promoted.
"""

from __future__ import annotations

import torch


SCORE_MODES = (
    "current_consensus",
    "rank_fusion",
    "head_ecdf_consensus",
    "area_head_ecdf_consensus",
)


def _percentile_rank(values: torch.Tensor, *, dim: int) -> torch.Tensor:
    """Map values to monotonic [0, 1] ranks along ``dim``.

    Exact ranks, rather than a parametric z-score, make the diagnostic
    invariant to positive head-specific rescaling.  Stable tie handling is not
    required for normal floating-point DraftMaps, but ``stable=True`` keeps the
    result deterministic when ties occur.
    """

    size = values.shape[dim]
    if size <= 1:
        return torch.ones_like(values, dtype=torch.float32)
    order = torch.argsort(values.float(), dim=dim, stable=True)
    ordinal = torch.arange(size, device=values.device, dtype=torch.float32)
    shape = [1] * values.ndim
    shape[dim] = size
    ordinal = ordinal.view(shape).expand_as(values)
    ranks = torch.empty_like(values, dtype=torch.float32)
    ranks.scatter_(dim, order, ordinal)
    return ranks / float(size - 1)


def row_percentile_rank(probabilities: torch.Tensor) -> torch.Tensor:
    """Rank key blocks independently for every batch/head/query row."""

    if probabilities.ndim != 4:
        raise ValueError("probabilities must have shape [B,H,Q,K]")
    return _percentile_rank(probabilities, dim=-1)


def head_ecdf_score(probabilities: torch.Tensor) -> torch.Tensor:
    """Empirical-CDF calibration across all QxK entries of each head."""

    if probabilities.ndim != 4:
        raise ValueError("probabilities must have shape [B,H,Q,K]")
    batch, heads, query_blocks, key_blocks = probabilities.shape
    flattened = probabilities.reshape(batch, heads, query_blocks * key_blocks)
    return _percentile_rank(flattened, dim=-1).reshape_as(probabilities)


def valid_area_probability(
    probabilities: torch.Tensor,
    key_valid_counts: torch.Tensor,
) -> torch.Tensor:
    """Add the key-region cardinality term to a descriptor-level DraftMap.

    If a pooled logit approximates one representative token logit, a block's
    aggregate softmax mass contains a multiplicity factor ``n_k``.  Therefore
    ``log(n_k)`` is added in log-probability space before row normalization.
    This is a hypothesis for evaluation, not a production default.
    """

    if probabilities.ndim != 4:
        raise ValueError("probabilities must have shape [B,H,Q,K]")
    if key_valid_counts.ndim != 1 or key_valid_counts.numel() != probabilities.shape[-1]:
        raise ValueError("key_valid_counts must match the DraftMap key dimension")
    counts = key_valid_counts.to(device=probabilities.device, dtype=torch.float32)
    valid = counts > 0
    logits = probabilities.float().clamp_min(torch.finfo(torch.float32).tiny).log()
    logits = logits + counts.clamp_min(1).log().view(1, 1, 1, -1)
    logits = logits.masked_fill(~valid.view(1, 1, 1, -1), -torch.inf)
    return torch.softmax(logits, dim=-1)


def dual_priority(
    average: torch.Tensor,
    maximum: torch.Tensor,
    *,
    mode: str,
    branch_keep: int,
    key_valid_counts: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build one cross-head-comparable priority map from two DraftMaps.

    ``branch_keep`` is a global count over the returned map.  It is used only
    to encode Avg/Max agreement; the caller remains responsible for the final
    safe exact-budget selection and forced blocks.
    """

    if average.shape != maximum.shape or average.ndim != 4:
        raise ValueError("average and maximum must share shape [B,H,Q,K]")
    if average.shape[0] != 1:
        raise ValueError("the diagnostic currently supports batch size one")
    if mode not in SCORE_MODES:
        raise ValueError(f"unsupported dual score mode: {mode}")
    if not 0 <= branch_keep <= average.numel():
        raise ValueError("branch_keep is outside the DraftMap capacity")

    avg = average.float()
    max_ = maximum.float()
    if mode == "area_head_ecdf_consensus":
        if key_valid_counts is None:
            raise ValueError("area calibration requires key_valid_counts")
        avg = valid_area_probability(avg, key_valid_counts)
        max_ = valid_area_probability(max_, key_valid_counts)

    row_rank = (row_percentile_rank(avg) + row_percentile_rank(max_)) * 0.5
    if mode == "rank_fusion":
        return row_rank

    branch_avg = avg if mode == "current_consensus" else head_ecdf_score(avg)
    branch_max = max_ if mode == "current_consensus" else head_ecdf_score(max_)

    def global_topk_mask(score: torch.Tensor) -> torch.Tensor:
        mask = torch.zeros_like(score, dtype=torch.bool)
        if branch_keep:
            index = score.flatten().topk(branch_keep).indices
            mask.view(-1)[index] = True
        return mask

    avg_vote = global_topk_mask(branch_avg)
    max_vote = global_topk_mask(branch_max)
    return row_rank + 10.0 * avg_vote + 10.0 * max_vote


__all__ = [
    "SCORE_MODES",
    "dual_priority",
    "head_ecdf_score",
    "row_percentile_rank",
    "valid_area_probability",
]
