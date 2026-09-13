"""Slow accuracy-only FP8/FP4 sparse-attention reference backend."""

from __future__ import annotations

import math

import torch

from sparse_vggt.precision_routing import split_fp8_fp4_routes
from sparse_vggt.quantization import fake_quant_float


Q_BLOCK = 128
K_BLOCK = 64


@torch.compiler.disable
def run(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_mask: torch.Tensor,
    *,
    precision_scores: torch.Tensor,
    forced_k_blocks: torch.Tensor,
    fp8_fraction: float,
    policy: str,
    seed: int,
    scale: float,
    query_valid_mask: torch.Tensor | None = None,
    key_valid_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, object]]:
    """Execute one global softmax using dequantized E4M3/E2M1 operands."""
    if query.shape[-1] != 64 or query.shape[:2] != key.shape[:2] or key.shape != value.shape:
        raise ValueError("fake FP8/FP4 requires compatible [B,H,T,64] Q/K/V")
    expected = (
        query.shape[0], query.shape[1], math.ceil(query.shape[-2] / Q_BLOCK),
        math.ceil(key.shape[-2] / K_BLOCK),
    )
    if tuple(block_mask.shape) != expected or precision_scores.shape != block_mask.shape:
        raise ValueError("mask/precision scores do not match Q128/K64 geometry")
    device = query.device
    q_valid = (
        torch.ones(query.shape[-2], dtype=torch.bool, device=device)
        if query_valid_mask is None else query_valid_mask
    )
    k_valid = (
        torch.ones(key.shape[-2], dtype=torch.bool, device=device)
        if key_valid_mask is None else key_valid_mask
    )
    if q_valid.shape != (query.shape[-2],) or k_valid.shape != (key.shape[-2],):
        raise ValueError("valid-token masks do not match Q/K lengths")
    route8, route4, route_stats = split_fp8_fp4_routes(
        block_mask, precision_scores, forced_k_blocks=forced_k_blocks,
        fp8_fraction=fp8_fraction, policy=policy, seed=seed,
    )
    q8, q8_stats = fake_quant_float(query, format="e4m3", group_size=32)
    k8, k8_stats = fake_quant_float(key, format="e4m3", group_size=32)
    v8, v8_stats = fake_quant_float(value, format="e4m3", group_size=32)
    q4, q4_stats = fake_quant_float(query, format="e2m1", group_size=16)
    k4, k4_stats = fake_quant_float(key, format="e2m1", group_size=16)
    v4, v4_stats = fake_quant_float(value, format="e2m1", group_size=16)
    output = torch.zeros_like(query)
    for q_block in range(expected[2]):
        start = q_block * Q_BLOCK
        stop = min(start + Q_BLOCK, query.shape[-2])
        active_q = q_valid[start:stop]
        if not bool(active_q.any()):
            continue
        logits8 = torch.matmul(q8[..., start:stop, :], k8.transpose(-1, -2)) * scale
        logits4 = torch.matmul(q4[..., start:stop, :], k4.transpose(-1, -2)) * scale
        keys8 = route8[..., q_block, :].repeat_interleave(K_BLOCK, dim=-1)[..., : key.shape[-2]]
        keys4 = route4[..., q_block, :].repeat_interleave(K_BLOCK, dim=-1)[..., : key.shape[-2]]
        keys8 &= k_valid.view(1, 1, -1)
        keys4 &= k_valid.view(1, 1, -1)
        mixed_logits = torch.where(keys8.unsqueeze(-2), logits8, logits4)
        mixed_logits.masked_fill_(~(keys8 | keys4).unsqueeze(-2), -torch.inf)
        probability = torch.softmax(mixed_logits, dim=-1)
        result = (
            torch.matmul(probability * keys8.unsqueeze(-2), v8)
            + torch.matmul(probability * keys4.unsqueeze(-2), v4)
        )
        output[..., start:stop, :] = result.masked_fill(~active_q.view(1, 1, -1, 1), 0)
    if not bool(torch.isfinite(output).all()):
        raise RuntimeError("fake FP8/FP4 attention produced non-finite output")
    return output, {
        **route_stats,
        "policy": policy,
        "q8": q8_stats, "k8": k8_stats, "v8": v8_stats,
        "q4": q4_stats, "k4": k4_stats, "v4": v4_stats,
    }


__all__ = ["run"]
