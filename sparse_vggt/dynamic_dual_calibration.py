"""Input-conditioned calibration utilities for Dual draft attention.

This module is deliberately diagnostic-only.  It does not participate in the
production attention forward.  The fitted selector consumes pooled Avg/Max
DraftMaps plus cheap, inference-visible sample statistics; dense teacher
scores are accepted only by the fitting code in the evaluation driver.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch

from sparse_vggt.dual_oracle_calibration import dual_rank_features
from sparse_vggt.dual_score_calibration import row_percentile_rank


BASE_FEATURES = 7
CONTEXT_FEATURE_NAMES = (
    "log_frames",
    "grid_height",
    "grid_width",
    "log_aspect_ratio",
    "query_fill",
    "key_fill",
    "avg_entropy",
    "max_entropy",
    "rank_disagreement",
    "avg_top10_mass",
    "max_top10_mass",
)
CONTEXT_FEATURES = len(CONTEXT_FEATURE_NAMES)
# Only distribution-dependent context participates in the bilinear terms.
INTERACTION_CONTEXT = (6, 7, 8, 9, 10)
ALL_INTERACTION_CONTEXT = tuple(range(CONTEXT_FEATURES))


def _normalized_row_entropy(
    probabilities: torch.Tensor,
    *,
    active_q: torch.Tensor,
    selectable_k: torch.Tensor,
) -> torch.Tensor:
    valid = active_q.view(1, 1, -1, 1) & selectable_k.view(1, 1, 1, -1)
    probability = probabilities.float().masked_fill(~valid, 0.0)
    probability = probability / probability.sum(dim=-1, keepdim=True).clamp_min(
        torch.finfo(torch.float32).tiny
    )
    entropy = -(probability * probability.clamp_min(1e-30).log()).sum(dim=-1)
    key_count = max(int(selectable_k.sum()), 1)
    if key_count > 1:
        entropy = entropy / math.log(key_count)
    active = active_q.to(torch.float32).view(1, 1, -1)
    return (entropy * active).sum(dim=-1) / active.sum(dim=-1).clamp_min(1.0)


def _row_top_mass(
    probabilities: torch.Tensor,
    *,
    active_q: torch.Tensor,
    selectable_k: torch.Tensor,
    fraction: float = 0.1,
) -> torch.Tensor:
    key_count = int(selectable_k.sum())
    if key_count <= 0:
        return probabilities.new_zeros(probabilities.shape[:2], dtype=torch.float32)
    keep = max(1, math.ceil(key_count * fraction))
    score = probabilities.float().masked_fill(
        ~selectable_k.view(1, 1, 1, -1), -torch.inf
    )
    mass = score.topk(keep, dim=-1).values.sum(dim=-1)
    active = active_q.to(torch.float32).view(1, 1, -1)
    return (mass * active).sum(dim=-1) / active.sum(dim=-1).clamp_min(1.0)


def dual_sample_context(
    average: torch.Tensor,
    maximum: torch.Tensor,
    *,
    query_valid_counts: torch.Tensor,
    key_valid_counts: torch.Tensor,
    forced_k_blocks: torch.Tensor,
    frames: int,
    grid_height: int,
    grid_width: int,
    q_block_size: int = 128,
    k_block_size: int = 64,
) -> torch.Tensor:
    """Return finite per-sample/per-head context with shape ``[B,H,11]``.

    All statistics are available from the draft selector inputs or layout
    metadata at inference.  Padding/special columns are excluded from entropy,
    top-mass, and disagreement measurements.
    """

    if average.shape != maximum.shape or average.ndim != 4:
        raise ValueError("average and maximum must share shape [B,H,Q,K]")
    if query_valid_counts.shape != (average.shape[-2],):
        raise ValueError("query_valid_counts must match Q blocks")
    if key_valid_counts.shape != (average.shape[-1],):
        raise ValueError("key_valid_counts must match K blocks")
    if forced_k_blocks.shape != key_valid_counts.shape:
        raise ValueError("forced_k_blocks must match K blocks")
    if frames <= 0 or grid_height <= 0 or grid_width <= 0:
        raise ValueError("frames and patch-grid dimensions must be positive")

    active_q = query_valid_counts > 0
    selectable_k = (key_valid_counts > 0) & ~forced_k_blocks
    if not bool(active_q.any()) or not bool(selectable_k.any()):
        raise ValueError("context requires active query and selectable key blocks")

    batch, heads = average.shape[:2]
    shared = average.new_tensor(
        (
            math.log1p(frames) / math.log(129.0),
            min(grid_height / 64.0, 1.0),
            min(grid_width / 64.0, 1.0),
            math.tanh(math.log(grid_width / grid_height)),
            float(query_valid_counts[active_q].float().mean() / q_block_size),
            float(key_valid_counts[selectable_k].float().mean() / k_block_size),
        ),
        dtype=torch.float32,
    ).view(1, 1, -1).expand(batch, heads, -1)

    avg_entropy = _normalized_row_entropy(
        average, active_q=active_q, selectable_k=selectable_k
    )
    max_entropy = _normalized_row_entropy(
        maximum, active_q=active_q, selectable_k=selectable_k
    )
    avg_rank = row_percentile_rank(
        average.float().masked_fill(~selectable_k.view(1, 1, 1, -1), -torch.inf)
    )
    max_rank = row_percentile_rank(
        maximum.float().masked_fill(~selectable_k.view(1, 1, 1, -1), -torch.inf)
    )
    valid = active_q.view(1, 1, -1, 1) & selectable_k.view(1, 1, 1, -1)
    disagreement = ((avg_rank - max_rank).abs() * valid).sum(dim=(-2, -1))
    disagreement = disagreement / valid.sum(dim=(-2, -1)).clamp_min(1)
    avg_top = _row_top_mass(
        average, active_q=active_q, selectable_k=selectable_k
    )
    max_top = _row_top_mass(
        maximum, active_q=active_q, selectable_k=selectable_k
    )
    dynamic = torch.stack(
        (avg_entropy, max_entropy, disagreement, avg_top, max_top), dim=-1
    )
    context = torch.cat((shared, dynamic), dim=-1)
    if context.shape[-1] != CONTEXT_FEATURES or not bool(torch.isfinite(context).all()):
        raise RuntimeError("dynamic Dual context is malformed or non-finite")
    return context


def global_oracle_rank_target(
    oracle_score: torch.Tensor,
    eligible: torch.Tensor,
) -> torch.Tensor:
    """Rank dense-teacher utility jointly across all heads and eligible blocks."""

    if oracle_score.ndim != 3:
        raise ValueError("oracle_score must have shape [H,Q,K]")
    if eligible.shape != oracle_score.shape[-2:]:
        raise ValueError("eligible must have shape [Q,K]")
    expanded = eligible.view(1, *eligible.shape).expand_as(oracle_score)
    finite = expanded & torch.isfinite(oracle_score)
    values = oracle_score[finite].float()
    target = torch.zeros_like(oracle_score, dtype=torch.float32)
    if values.numel() == 0:
        return target
    if values.numel() == 1:
        target[finite] = 1.0
        return target
    order = torch.argsort(values, stable=True)
    ordinal = torch.arange(values.numel(), device=values.device, dtype=torch.float32)
    ranks = torch.empty_like(values, dtype=torch.float32)
    ranks.scatter_(0, order, ordinal)
    target[finite] = ranks / float(values.numel() - 1)
    return target


def _conditional_design(
    block_features: torch.Tensor,
    context: torch.Tensor,
    *,
    interaction_context: tuple[int, ...] = INTERACTION_CONTEXT,
) -> torch.Tensor:
    """Materialize the compact fitting design for sampled block positions."""

    if block_features.ndim != 5 or block_features.shape[-1] != BASE_FEATURES:
        raise ValueError("block_features must have shape [B,H,Q,K,7]")
    if context.shape != (*block_features.shape[:2], CONTEXT_FEATURES):
        raise ValueError("context must have shape [B,H,11]")
    batch, heads, query_blocks, key_blocks, _ = block_features.shape
    expanded_context = context[:, :, None, None, :].expand(
        batch, heads, query_blocks, key_blocks, CONTEXT_FEATURES
    )
    dynamic = expanded_context[..., list(interaction_context)]
    interaction = (
        block_features.float().unsqueeze(-1) * dynamic.unsqueeze(-2)
    ).flatten(start_dim=-2)
    head_ids = torch.eye(heads, device=block_features.device, dtype=torch.float32)
    head_ids = head_ids.view(1, heads, 1, 1, heads).expand(
        batch, heads, query_blocks, key_blocks, heads
    )
    return torch.cat(
        (block_features.float(), expanded_context, interaction, head_ids), dim=-1
    )


def _sample_context_summary(context: torch.Tensor) -> torch.Tensor:
    if context.ndim != 3 or context.shape[-1] != CONTEXT_FEATURES:
        raise ValueError("context must have shape [B,H,11]")
    return torch.cat((context.mean(dim=1), context.std(dim=1, unbiased=False)), dim=-1)


@dataclass(frozen=True)
class ConditionalDualCalibrator:
    """One shared per-layer bilinear scorer with head and sample conditioning."""

    weights: torch.Tensor
    bias: torch.Tensor
    num_heads: int
    context_mean: torch.Tensor
    context_scale: torch.Tensor
    interaction_context: tuple[int, ...] = INTERACTION_CONTEXT

    @property
    def design_features(self) -> int:
        return BASE_FEATURES + CONTEXT_FEATURES + BASE_FEATURES * len(
            self.interaction_context
        ) + self.num_heads

    def predict(
        self,
        block_features: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
        if block_features.shape[1] != self.num_heads:
            raise ValueError("head count does not match conditional calibrator")
        if block_features.ndim != 5 or block_features.shape[-1] != BASE_FEATURES:
            raise ValueError("block_features must have shape [B,H,Q,K,7]")
        if context.shape != (*block_features.shape[:2], CONTEXT_FEATURES):
            raise ValueError("context must have shape [B,H,11]")
        if self.design_features != self.weights.numel():
            raise RuntimeError("conditional design does not match fitted weights")
        # Do not materialize [B,H,Q,K,F_design] at inference.  For the 10-frame
        # 37x37 layout that temporary would exceed 100 MiB even though this is
        # only a scalar bilinear scorer.  The sampled fitting path may build the
        # compact design, while prediction evaluates its four terms directly.
        features = block_features.float()
        context = context.float()
        weights = self.weights.to(device=features.device, dtype=features.dtype)
        cursor = 0
        base_weight = weights[cursor : cursor + BASE_FEATURES]
        cursor += BASE_FEATURES
        context_weight = weights[cursor : cursor + CONTEXT_FEATURES]
        cursor += CONTEXT_FEATURES
        interaction_size = BASE_FEATURES * len(self.interaction_context)
        interaction_weight = weights[cursor : cursor + interaction_size].view(
            BASE_FEATURES, len(self.interaction_context)
        )
        cursor += interaction_size
        head_weight = weights[cursor : cursor + self.num_heads]
        cursor += self.num_heads
        if cursor != weights.numel():
            raise RuntimeError("conditional weight partition is inconsistent")

        score = torch.einsum("bhqkf,f->bhqk", features, base_weight)
        score = score + torch.einsum("bhc,c->bh", context, context_weight)[
            :, :, None, None
        ]
        dynamic = context[..., list(self.interaction_context)]
        score = score + torch.einsum(
            "bhqkf,fc,bhc->bhqk", features, interaction_weight, dynamic
        )
        score = score + head_weight.view(1, -1, 1, 1)
        return score + self.bias.to(device=score.device, dtype=score.dtype)

    def ood_distance(self, context: torch.Tensor) -> torch.Tensor:
        summary = _sample_context_summary(context).float()
        mean = self.context_mean.to(summary.device)
        scale = self.context_scale.to(summary.device)
        return (((summary - mean) / scale).square().mean(dim=-1)).sqrt()

    def metadata(self) -> dict[str, object]:
        return {
            "weights": self.weights.cpu().tolist(),
            "bias": float(self.bias),
            "num_heads": self.num_heads,
            "design_features": self.design_features,
            "context_feature_names": list(CONTEXT_FEATURE_NAMES),
            "interaction_context": [
                CONTEXT_FEATURE_NAMES[i] for i in self.interaction_context
            ],
            "context_mean": self.context_mean.cpu().tolist(),
            "context_scale": self.context_scale.cpu().tolist(),
        }

    @classmethod
    def from_metadata(cls, metadata: dict[str, object]) -> "ConditionalDualCalibrator":
        """Restore a frozen scorer without any dense-teacher state."""

        required = {
            "weights",
            "bias",
            "num_heads",
            "context_mean",
            "context_scale",
        }
        missing = required - metadata.keys()
        if missing:
            raise ValueError(f"conditional calibrator metadata misses {sorted(missing)}")
        names = metadata.get(
            "interaction_context",
            [CONTEXT_FEATURE_NAMES[i] for i in INTERACTION_CONTEXT],
        )
        try:
            interaction_context = tuple(CONTEXT_FEATURE_NAMES.index(str(name)) for name in names)
        except ValueError as error:
            raise ValueError("serialized scorer has an unknown interaction context") from error
        if len(set(interaction_context)) != len(interaction_context):
            raise ValueError("serialized scorer has duplicate interaction context")
        model = cls(
            weights=torch.tensor(metadata["weights"], dtype=torch.float32),
            bias=torch.tensor(float(metadata["bias"]), dtype=torch.float32),
            num_heads=int(metadata["num_heads"]),
            context_mean=torch.tensor(metadata["context_mean"], dtype=torch.float32),
            context_scale=torch.tensor(metadata["context_scale"], dtype=torch.float32),
            interaction_context=interaction_context,
        )
        if model.design_features != model.weights.numel():
            raise ValueError("serialized conditional scorer has incompatible dimensions")
        return model


def predict_calibrated_dual_scores(
    average: torch.Tensor,
    maximum: torch.Tensor,
    *,
    calibrator: ConditionalDualCalibrator,
    query_valid_counts: torch.Tensor,
    key_valid_counts: torch.Tensor,
    frames: int,
    grid_height: int,
    grid_width: int,
    q_block_size: int = 128,
    k_block_size: int = 64,
) -> torch.Tensor:
    """Apply a frozen Conditional-Dual scorer using inference-visible inputs only."""
    if average.shape != maximum.shape or average.ndim != 4:
        raise ValueError("average and maximum must share shape [B,H,Q,K]")
    if query_valid_counts.shape != (average.shape[-2],):
        raise ValueError("query_valid_counts must match Q blocks")
    if key_valid_counts.shape != (average.shape[-1],):
        raise ValueError("key_valid_counts must match K blocks")
    forced_k_blocks = torch.zeros_like(key_valid_counts, dtype=torch.bool)
    features = dual_rank_features(
        average,
        maximum,
        key_valid_counts=key_valid_counts,
    )
    context = dual_sample_context(
        average,
        maximum,
        query_valid_counts=query_valid_counts,
        key_valid_counts=key_valid_counts,
        forced_k_blocks=forced_k_blocks,
        frames=frames,
        grid_height=grid_height,
        grid_width=grid_width,
        q_block_size=q_block_size,
        k_block_size=k_block_size,
    )
    scores = calibrator.predict(features, context)
    if scores.shape != average.shape or not bool(torch.isfinite(scores).all()):
        raise RuntimeError("frozen Conditional-Dual scorer returned invalid scores")
    return scores


def fit_conditional_dual_calibrator(
    feature_batches: list[torch.Tensor],
    context_batches: list[torch.Tensor],
    target_batches: list[torch.Tensor],
    eligible_batches: list[torch.Tensor],
    *,
    ridge: float = 1e-3,
    interaction_context: tuple[int, ...] = INTERACTION_CONTEXT,
) -> ConditionalDualCalibrator:
    """Fit one layer-wide conditional ridge model across all heads."""

    lengths = {
        len(feature_batches),
        len(context_batches),
        len(target_batches),
        len(eligible_batches),
    }
    if lengths != {len(feature_batches)} or not feature_batches:
        raise ValueError("conditional calibration batches must be non-empty and aligned")
    heads = feature_batches[0].shape[1]
    designs: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    summaries: list[torch.Tensor] = []
    for features, context, target, eligible in zip(
        feature_batches, context_batches, target_batches, eligible_batches
    ):
        if target.shape != features.shape[:-1]:
            raise ValueError("target and block feature shapes do not align")
        if eligible.shape != features.shape[-3:-1]:
            raise ValueError("eligible must have shape [Q,K]")
        design = _conditional_design(
            features, context, interaction_context=interaction_context
        )
        mask = eligible.to(features.device).view(1, 1, *eligible.shape)
        mask = mask.expand(features.shape[:-1])
        designs.append(design[mask].double().cpu())
        targets.append(target[mask].double().cpu())
        summaries.append(_sample_context_summary(context).double().cpu())
    x = torch.cat(designs, dim=0)
    y = torch.cat(targets, dim=0)
    mean = x.mean(dim=0)
    scale = x.std(dim=0, unbiased=False).clamp_min(1e-6)
    normalized = (x - mean) / scale
    design = torch.cat(
        (normalized, torch.ones(normalized.shape[0], 1, dtype=normalized.dtype)),
        dim=-1,
    )
    gram = design.transpose(0, 1) @ design
    regularizer = torch.eye(gram.shape[0], dtype=gram.dtype) * ridge
    regularizer[-1, -1] = 0.0
    solution = torch.linalg.solve(
        gram + regularizer, design.transpose(0, 1) @ y
    )
    raw_weights = solution[:-1] / scale
    raw_bias = solution[-1] - (mean * raw_weights).sum()

    context_summary = torch.cat(summaries, dim=0)
    context_mean = context_summary.mean(dim=0)
    context_scale = context_summary.std(dim=0, unbiased=False).clamp_min(1e-4)
    return ConditionalDualCalibrator(
        weights=raw_weights.float(),
        bias=raw_bias.float(),
        num_heads=heads,
        context_mean=context_mean.float(),
        context_scale=context_scale.float(),
        interaction_context=interaction_context,
    )


def selector_difficulty(
    context: torch.Tensor,
    *,
    ood_distance: torch.Tensor | None = None,
) -> float:
    """Return one inference-visible layer difficulty used for budget routing."""

    if context.ndim != 3 or context.shape[-1] != CONTEXT_FEATURES:
        raise ValueError("context must have shape [B,H,11]")
    dynamic = context[..., [6, 7, 8]].mean()
    if ood_distance is not None:
        dynamic = dynamic + 0.25 * ood_distance.float().mean()
    return float(dynamic)


def allocate_dynamic_layer_budgets(
    reference_budgets: list[int],
    difficulties: list[float],
    *,
    total_budget: int | None = None,
    amplitude: float = 0.15,
    minimums: list[int] | None = None,
    maximums: list[int] | None = None,
) -> list[int]:
    """Allocate an exact integer budget, favoring difficult input/layer pairs."""

    if not reference_budgets or len(reference_budgets) != len(difficulties):
        raise ValueError("reference budgets and difficulties must be aligned")
    if amplitude < 0:
        raise ValueError("amplitude must be non-negative")
    count = len(reference_budgets)
    total = sum(reference_budgets) if total_budget is None else int(total_budget)
    minimums = [0] * count if minimums is None else list(minimums)
    maximums = list(reference_budgets) if maximums is None else list(maximums)
    if not (len(minimums) == len(maximums) == count):
        raise ValueError("budget bounds must match the layer count")
    if total < sum(minimums) or total > sum(maximums):
        raise ValueError("total budget is outside feasible layer bounds")

    base_sum = max(sum(reference_budgets), 1)
    scaled = torch.tensor(reference_budgets, dtype=torch.float64) * (total / base_sum)
    difficulty = torch.tensor(difficulties, dtype=torch.float64)
    std = difficulty.std(unbiased=False)
    normalized = torch.zeros_like(difficulty) if float(std) < 1e-12 else (
        (difficulty - difficulty.mean()) / std
    ).clamp(-1.5, 1.5)
    desired = scaled * (1.0 + amplitude * normalized)
    lower = torch.tensor(minimums, dtype=torch.float64)
    upper = torch.tensor(maximums, dtype=torch.float64)

    lo = float((lower - desired).min()) - 1.0
    hi = float((upper - desired).max()) + 1.0
    for _ in range(80):
        shift = (lo + hi) * 0.5
        projected = (desired + shift).clamp(min=lower, max=upper)
        if float(projected.sum()) < total:
            lo = shift
        else:
            hi = shift
    continuous = (desired + (lo + hi) * 0.5).clamp(min=lower, max=upper)
    integer = continuous.floor().to(torch.int64)
    remainder = total - int(integer.sum())
    if remainder:
        fraction = continuous - integer
        candidates = [
            index for index in range(count) if int(integer[index]) < maximums[index]
        ]
        candidates.sort(key=lambda index: (-float(fraction[index]), index))
        if remainder > len(candidates):
            # The continuous projection can put multiple units on a saturated
            # fractional tie only in degenerate integer-bound cases.
            while remainder:
                progress = False
                for index in candidates:
                    if int(integer[index]) < maximums[index] and remainder:
                        integer[index] += 1
                        remainder -= 1
                        progress = True
                if not progress:
                    raise RuntimeError("could not realize exact dynamic layer budget")
        else:
            for index in candidates[:remainder]:
                integer[index] += 1
    result = [int(value) for value in integer]
    if sum(result) != total or any(
        value < low or value > high
        for value, low, high in zip(result, minimums, maximums)
    ):
        raise RuntimeError("dynamic layer allocation violated exact bounds")
    return result


__all__ = [
    "CONTEXT_FEATURE_NAMES",
    "ConditionalDualCalibrator",
    "allocate_dynamic_layer_budgets",
    "dual_sample_context",
    "fit_conditional_dual_calibrator",
    "global_oracle_rank_target",
    "predict_calibrated_dual_scores",
    "selector_difficulty",
]
