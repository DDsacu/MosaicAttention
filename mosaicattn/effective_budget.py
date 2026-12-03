"""Utilities for matching real-token-pair budgets in ragged layouts."""

from __future__ import annotations

from collections.abc import Callable

import torch


def effective_token_pairs(
    mask: torch.Tensor,
    q_valid_counts: torch.Tensor,
    k_valid_counts: torch.Tensor,
) -> int:
    if mask.ndim != 3:
        raise ValueError("mask must have shape [H,Q,K]")
    if q_valid_counts.shape != (mask.shape[1],) or k_valid_counts.shape != (mask.shape[2],):
        raise ValueError("valid counts do not match mask dimensions")
    cost = q_valid_counts.to(torch.int64).view(1, -1, 1) * k_valid_counts.to(
        torch.int64
    ).view(1, 1, -1)
    return int((mask.to(torch.int64) * cost).sum())


def match_effective_budget_by_pair_count(
    selector: Callable[[int], torch.Tensor],
    *,
    target_effective_pairs: int,
    minimum_physical_pairs: int,
    maximum_physical_pairs: int,
    q_valid_counts: torch.Tensor,
    k_valid_counts: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, int]]:
    """Binary-search a physical keep count for the closest effective budget.

    The selector must return an exact mask for the requested physical count.
    Effective cost is monotonic for a nested ideal selector, but exact top-k can
    change the chosen geometry near a threshold.  We therefore retain the best
    observed mask and scan a small neighborhood around the binary-search
    boundary.  The residual is bounded and explicitly reported rather than
    silently normalized away.
    """

    if minimum_physical_pairs > maximum_physical_pairs:
        raise ValueError("invalid physical-pair search range")
    best: tuple[int, int, torch.Tensor] | None = None

    def consider(count: int) -> int:
        nonlocal best
        mask = selector(count)
        if int(mask.sum()) != count:
            raise RuntimeError("selector did not honor requested physical budget")
        effective = effective_token_pairs(mask, q_valid_counts, k_valid_counts)
        error = abs(effective - target_effective_pairs)
        candidate = (error, count, mask)
        if best is None or candidate[:2] < best[:2]:
            best = candidate
        return effective

    low, high = minimum_physical_pairs, maximum_physical_pairs
    while low <= high:
        middle = (low + high) // 2
        effective = consider(middle)
        if effective < target_effective_pairs:
            low = middle + 1
        elif effective > target_effective_pairs:
            high = middle - 1
        else:
            break
    for count in range(
        max(minimum_physical_pairs, high - 3),
        min(maximum_physical_pairs, low + 3) + 1,
    ):
        consider(count)
    assert best is not None
    error, count, mask = best
    effective = effective_token_pairs(mask, q_valid_counts, k_valid_counts)
    return mask, {
        "target_effective_pairs": target_effective_pairs,
        "selected_effective_pairs": effective,
        "effective_budget_error": effective - target_effective_pairs,
        "absolute_effective_budget_error": error,
        "selected_physical_pairs": count,
    }


__all__ = ["effective_token_pairs", "match_effective_budget_by_pair_count"]
