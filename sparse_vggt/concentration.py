from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch


def _rank_normalize(values: list[float]) -> list[float]:
    if not values:
        return []
    order = sorted(range(len(values)), key=lambda index: (values[index], index))
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + end - 1) / 2.0
        for position in range(start, end):
            ranks[order[position]] = rank
        start = end
    denominator = max(len(values) - 1, 1)
    return [rank / denominator for rank in ranks]


@dataclass
class ConcentrationAccumulator:
    """Aggregate selector-aligned concentration metrics without storing maps."""

    topk_fraction: float = 0.1
    _sums: dict[int, dict[str, float]] = field(default_factory=dict)
    _counts: dict[int, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 < self.topk_fraction <= 1.0:
            raise ValueError("topk_fraction must be in (0, 1]")

    def update(self, layer_id: int, probabilities: torch.Tensor) -> None:
        if probabilities.ndim != 4:
            raise ValueError("Block probabilities must have shape (B, H, Q_blocks, K_blocks)")
        key_blocks = probabilities.shape[-1]
        if key_blocks == 0:
            raise ValueError("At least one key block is required")
        values = probabilities.detach().float().clamp_min(1e-12)
        values = values / values.sum(dim=-1, keepdim=True)
        topk = max(1, math.ceil(self.topk_fraction * key_blocks))
        topk_mass = values.topk(topk, dim=-1).values.sum(dim=-1).mean()
        if key_blocks == 1:
            normalized_entropy = torch.zeros((), device=values.device)
            gini = torch.zeros((), device=values.device)
        else:
            normalized_entropy = (
                -(values * values.log()).sum(dim=-1) / math.log(key_blocks)
            ).mean()
            sorted_values = values.sort(dim=-1).values
            indices = torch.arange(
                1,
                key_blocks + 1,
                dtype=values.dtype,
                device=values.device,
            )
            gini = (
                2.0 * (sorted_values * indices).sum(dim=-1) / key_blocks
                - (key_blocks + 1.0) / key_blocks
            ).mean()
        metrics = torch.stack((topk_mass, normalized_entropy, gini)).cpu().tolist()
        sums = self._sums.setdefault(
            layer_id,
            {"topk_mass": 0.0, "normalized_entropy": 0.0, "gini": 0.0},
        )
        sums["topk_mass"] += metrics[0]
        sums["normalized_entropy"] += metrics[1]
        sums["gini"] += metrics[2]
        self._counts[layer_id] = self._counts.get(layer_id, 0) + 1

    def profile(self) -> dict:
        layer_ids = sorted(self._sums)
        rows = []
        for layer_id in layer_ids:
            count = self._counts[layer_id]
            sums = self._sums[layer_id]
            rows.append(
                {
                    "layer_id": layer_id,
                    "num_samples": count,
                    "topk_mass": sums["topk_mass"] / count,
                    "normalized_entropy": sums["normalized_entropy"] / count,
                    "gini": sums["gini"] / count,
                }
            )
        topk_rank = _rank_normalize([row["topk_mass"] for row in rows])
        entropy_rank = _rank_normalize([1.0 - row["normalized_entropy"] for row in rows])
        gini_rank = _rank_normalize([row["gini"] for row in rows])
        for index, row in enumerate(rows):
            row["concentration_score"] = (
                topk_rank[index] + entropy_rank[index] + gini_rank[index]
            ) / 3.0
        return {
            "schema_version": 1,
            "source": "pooled_qk_block_probabilities",
            "topk_fraction": self.topk_fraction,
            "layers": rows,
        }
