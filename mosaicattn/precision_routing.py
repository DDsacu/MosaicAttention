from __future__ import annotations

import torch


def split_fp8_fp4_routes(
    production_mask: torch.Tensor,
    importance: torch.Tensor,
    *,
    forced_k_blocks: torch.Tensor,
    fp8_fraction: float,
    policy: str,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, dict[str, int | float]]:
    """Partition one fixed sparse mask into exact-cost FP8 and FP4 routes."""
    if production_mask.shape != importance.shape or production_mask.ndim not in (3, 4):
        raise ValueError("mask and importance must share [H,Q,K] or [B,H,Q,K] shape")
    if forced_k_blocks.shape != (production_mask.shape[-1],):
        raise ValueError("forced_k_blocks must match the K-block dimension")
    if not 0.0 <= fp8_fraction <= 1.0:
        raise ValueError("fp8_fraction must lie in [0,1]")
    if policy not in ("score", "random", "reverse"):
        raise ValueError("policy must be score, random, or reverse")

    squeeze = production_mask.ndim == 3
    retained = production_mask.unsqueeze(0) if squeeze else production_mask
    scores = importance.unsqueeze(0) if squeeze else importance
    fp8 = torch.zeros_like(retained, dtype=torch.bool)
    forced_total = 0
    for batch in range(retained.shape[0]):
        selected = retained[batch].bool()
        total = int(selected.sum())
        requested = round(total * fp8_fraction)
        forced = selected & forced_k_blocks.view(1, 1, -1)
        forced_count = 0 if requested == 0 else int(forced.sum())
        target = max(requested, forced_count)
        candidate = selected & ~forced
        priority = scores[batch].float().clone()
        if policy == "reverse":
            priority.neg_()
        elif policy == "random":
            generator = torch.Generator(device=priority.device)
            generator.manual_seed(seed + batch)
            priority = torch.rand(priority.shape, generator=generator, device=priority.device)
        priority.masked_fill_(~candidate, -torch.inf)
        fp8[batch] = forced if forced_count else False
        remaining = target - forced_count
        if remaining:
            fp8[batch].flatten().scatter_(0, priority.flatten().topk(remaining).indices, True)
        forced_total += forced_count
    fp4 = retained.bool() & ~fp8
    if bool((fp8 & fp4).any()) or not torch.equal(fp8 | fp4, retained.bool()):
        raise RuntimeError("precision routes do not partition the production mask")
    total = int(retained.sum())
    metadata = {
        "retained_physical_pairs": total,
        "fp8_physical_pairs": int(fp8.sum()),
        "fp4_physical_pairs": int(fp4.sum()),
        "forced_fp8_pairs": forced_total,
        "requested_fp8_fraction": fp8_fraction,
        "actual_fp8_fraction": int(fp8.sum()) / max(total, 1),
    }
    return (
        (fp8[0], fp4[0], metadata) if squeeze else (fp8, fp4, metadata)
    )


__all__ = ["split_fp8_fp4_routes"]
