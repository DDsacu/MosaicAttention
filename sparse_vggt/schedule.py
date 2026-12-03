from __future__ import annotations

import math
from collections.abc import Sequence


def project_to_bounded_mean(
    values: Sequence[float],
    *,
    target_mean: float,
    minimum: float = 0.0,
    maximum: float = 1.0,
    tolerance: float = 1e-12,
) -> tuple[float, ...]:
    """Shift and clip values while preserving an exact requested mean."""
    if not values:
        raise ValueError("At least one schedule value is required")
    if not 0.0 <= minimum <= maximum <= 1.0:
        raise ValueError("Expected 0 <= minimum <= maximum <= 1")
    if not minimum <= target_mean <= maximum:
        raise ValueError("target_mean must lie inside [minimum, maximum]")
    numeric = tuple(float(value) for value in values)
    if any(not math.isfinite(value) for value in numeric):
        raise ValueError("Schedule values must be finite")

    low = minimum - max(numeric)
    high = maximum - min(numeric)
    for _ in range(100):
        shift = (low + high) / 2.0
        mean = sum(min(max(value + shift, minimum), maximum) for value in numeric) / len(numeric)
        if mean < target_mean:
            low = shift
        else:
            high = shift
    shift = (low + high) / 2.0
    result = tuple(min(max(value + shift, minimum), maximum) for value in numeric)
    if abs(sum(result) / len(result) - target_mean) > tolerance:
        raise RuntimeError("Unable to project layer sparsities to the requested mean")
    return result


def concentration_scores_to_ratios(
    scores: Sequence[float],
    *,
    target_mean: float,
    minimum: float = 0.0,
    maximum: float = 1.0,
    amplitude: float = 0.2,
) -> tuple[float, ...]:
    """Map larger concentration scores to larger sparsity ratios."""
    if amplitude < 0.0:
        raise ValueError("amplitude must be non-negative")
    numeric = tuple(float(score) for score in scores)
    if not numeric:
        raise ValueError("At least one concentration score is required")
    order = sorted(range(len(numeric)), key=lambda index: (numeric[index], index))
    ranks = [0.0] * len(numeric)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and numeric[order[end]] == numeric[order[start]]:
            end += 1
        average_rank = (start + end - 1) / 2.0
        for position in range(start, end):
            ranks[order[position]] = average_rank
        start = end
    denominator = max(len(numeric) - 1, 1)
    centered = tuple(2.0 * rank / denominator - 1.0 for rank in ranks)
    raw = tuple(target_mean + amplitude * value for value in centered)
    return project_to_bounded_mean(
        raw,
        target_mean=target_mean,
        minimum=minimum,
        maximum=maximum,
    )


def sensitivity_scores_to_ratios(
    scores: Sequence[float],
    *,
    target_mean: float,
    minimum: float = 0.0,
    maximum: float = 1.0,
    amplitude: float = 0.2,
) -> tuple[float, ...]:
    """Map larger causal task sensitivity to lower layer sparsity.

    This is intentionally separate from ``concentration_scores_to_ratios``:
    concentration estimates how easy an attention map may be to compress,
    whereas sensitivity measures the downstream cost when a layer is actually
    sparsified.  Keeping two entry points prevents accidental reinterpretation
    of historical concentration profiles.
    """
    if amplitude < 0.0:
        raise ValueError("amplitude must be non-negative")
    numeric = tuple(float(score) for score in scores)
    if not numeric:
        raise ValueError("At least one sensitivity score is required")
    if any(not math.isfinite(score) for score in numeric):
        raise ValueError("Sensitivity scores must be finite")
    order = sorted(range(len(numeric)), key=lambda index: (numeric[index], index))
    ranks = [0.0] * len(numeric)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and numeric[order[end]] == numeric[order[start]]:
            end += 1
        average_rank = (start + end - 1) / 2.0
        for position in range(start, end):
            ranks[order[position]] = average_rank
        start = end
    denominator = max(len(numeric) - 1, 1)
    centered = tuple(2.0 * rank / denominator - 1.0 for rank in ranks)
    raw = tuple(target_mean - amplitude * value for value in centered)
    return project_to_bounded_mean(
        raw,
        target_mean=target_mean,
        minimum=minimum,
        maximum=maximum,
    )


def allocate_integer_removal_budget(
    layer_ratios: Sequence[float],
    *,
    total_blocks: int,
    forced_blocks: int,
) -> tuple[int, ...]:
    """Allocate an exact global removal budget with forced blocks kept."""
    ratios = tuple(float(ratio) for ratio in layer_ratios)
    if not ratios:
        raise ValueError("At least one layer ratio is required")
    if any(not 0.0 <= ratio <= 1.0 for ratio in ratios):
        raise ValueError("Layer sparsity ratios must be in [0, 1]")
    if total_blocks <= 0:
        raise ValueError("total_blocks must be positive")
    if not 0 <= forced_blocks <= total_blocks:
        raise ValueError("forced_blocks must be in [0, total_blocks]")

    removable_blocks = total_blocks - forced_blocks
    target = round(len(ratios) * total_blocks * (sum(ratios) / len(ratios)))
    maximum = len(ratios) * removable_blocks
    if target > maximum:
        raise ValueError(
            f"Requested {target} removed blocks, but only {maximum} are removable "
            f"after keeping {forced_blocks} forced blocks per layer"
        )

    # Project real-valued desired counts onto the feasible capped simplex.
    desired = tuple(total_blocks * ratio for ratio in ratios)
    low = -max(desired)
    high = removable_blocks - min(desired)
    for _ in range(100):
        shift = (low + high) / 2.0
        current = sum(min(max(value + shift, 0.0), removable_blocks) for value in desired)
        if current < target:
            low = shift
        else:
            high = shift
    shift = (low + high) / 2.0
    projected = tuple(min(max(value + shift, 0.0), removable_blocks) for value in desired)
    removed = [math.floor(value) for value in projected]
    remainder = target - sum(removed)
    priority = sorted(
        range(len(removed)),
        key=lambda index: (projected[index] - removed[index], ratios[index], -index),
        reverse=True,
    )
    for index in priority:
        if remainder == 0:
            break
        if removed[index] < removable_blocks:
            removed[index] += 1
            remainder -= 1
    if remainder:
        raise RuntimeError("Failed to allocate the complete integer sparsity budget")
    return tuple(removed)
