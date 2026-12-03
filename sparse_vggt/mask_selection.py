"""Opt-in mask-selection experiments used by the P0--P3 study.

The production selector remains in :mod:`sparse_vggt.selector`.  Nothing in
this module is called unless ``mask_score_mode`` is explicitly changed from
``legacy``.  In particular, the exact oracle paths are diagnostic references:
they deliberately recover dense block statistics and are not fast inference
algorithms.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def predict_value_block_scores(
    value: torch.Tensor,
    *,
    k_block_size: int = 64,
) -> torch.Tensor:
    """Return one RMS value magnitude per physical K block.

    The output has shape ``(B, H, 1, K_blocks)`` so it can be broadcast over
    query blocks.  RMS is used instead of ``||mean(V)||`` to avoid cancellation
    between value vectors with different directions.
    """
    if value.ndim != 4:
        raise ValueError("V must have shape (B, H, T, D)")
    batch, heads, tokens, channels = value.shape
    channels_first = value.float().reshape(batch * heads, tokens, channels).transpose(1, 2)
    pooled_square = F.avg_pool1d(
        channels_first.square(),
        kernel_size=k_block_size,
        stride=k_block_size,
        ceil_mode=True,
        count_include_pad=False,
    )
    rms = pooled_square.mean(dim=1).clamp_min_(0.0).sqrt_()
    return rms.reshape(batch, heads, 1, -1).to(value.dtype)


def predict_special_key_scores(
    special_query: torch.Tensor,
    complete_key: torch.Tensor,
    *,
    patch_key_len: int,
    k_block_size: int = 64,
) -> torch.Tensor:
    """Measure exact special-query attention mass received by patch K blocks.

    Softmax includes all patch and special keys, matching the dense special
    attention denominator.  Only patch-key mass is returned because special-key
    blocks are already forced to remain enabled by the production mask path.
    """
    if special_query.ndim != 4 or complete_key.ndim != 4:
        raise ValueError("Special Q and complete K must have shape (B, H, T, D)")
    if special_query.shape[:2] != complete_key.shape[:2]:
        raise ValueError("Special Q and complete K batch/head dimensions differ")
    if not 0 < patch_key_len <= complete_key.shape[-2]:
        raise ValueError("patch_key_len must identify a non-empty prefix of complete K")
    logits = torch.matmul(
        special_query.float(), complete_key.float().transpose(-1, -2)
    ) / math.sqrt(special_query.shape[-1])
    patch_probability = torch.softmax(logits, dim=-1)[..., :patch_key_len]
    padding = (-patch_key_len) % k_block_size
    if padding:
        patch_probability = F.pad(patch_probability, (0, padding))
    batch, heads, queries, _ = patch_probability.shape
    block_mass = patch_probability.reshape(
        batch, heads, queries, -1, k_block_size
    ).sum(dim=-1)
    return block_mass.mean(dim=-2, keepdim=True).to(special_query.dtype)


def predict_oracle_block_scores(
    query: torch.Tensor,
    complete_key: torch.Tensor,
    complete_value: torch.Tensor,
    *,
    patch_key_len: int,
    q_block_size: int = 128,
    k_block_size: int = 64,
    mode: str,
) -> torch.Tensor:
    """Compute exact dense-teacher block scores without storing an NxN map.

    ``oracle_mass`` ranks blocks by their true dense softmax attention mass.
    ``oracle_pv`` ranks them by the norm of their true per-block contribution
    to the attention output.  Query blocks are streamed to cap peak memory.
    These modes are intentionally slow and exist only as P0 feasibility gates.
    """
    if mode not in ("oracle_mass", "oracle_pv"):
        raise ValueError(f"Unsupported oracle mode: {mode}")
    if query.ndim != 4 or complete_key.ndim != 4 or complete_value.ndim != 4:
        raise ValueError("Q/K/V must have shape (B, H, T, D)")
    if complete_key.shape != complete_value.shape:
        raise ValueError("Complete K and V must have identical shapes")
    if query.shape[:2] != complete_key.shape[:2] or query.shape[-1] != complete_key.shape[-1]:
        raise ValueError("Q and complete K/V dimensions are incompatible")
    if not 0 < patch_key_len <= complete_key.shape[-2]:
        raise ValueError("patch_key_len must identify a non-empty prefix of complete K")

    patch_value = complete_value[..., :patch_key_len, :].float()
    key_padding = (-patch_key_len) % k_block_size
    if key_padding:
        patch_value = F.pad(patch_value, (0, 0, 0, key_padding))
    key_blocks = patch_value.shape[-2] // k_block_size
    patch_value = patch_value.reshape(
        *patch_value.shape[:2], key_blocks, k_block_size, patch_value.shape[-1]
    )

    score_rows: list[torch.Tensor] = []
    scale = 1.0 / math.sqrt(query.shape[-1])
    for q_start in range(0, query.shape[-2], q_block_size):
        q_chunk = query[..., q_start : q_start + q_block_size, :].float()
        logits = torch.matmul(q_chunk, complete_key.float().transpose(-1, -2)) * scale
        patch_probability = torch.softmax(logits, dim=-1)[..., :patch_key_len]
        if key_padding:
            patch_probability = F.pad(patch_probability, (0, key_padding))
        blocked_probability = patch_probability.reshape(
            *patch_probability.shape[:3], key_blocks, k_block_size
        )
        if mode == "oracle_mass":
            score = blocked_probability.sum(dim=-1).mean(dim=-2)
        else:
            # (B,H,Q,Kblock,Ktile) x (B,H,Kblock,Ktile,D)
            # -> (B,H,Q,Kblock,D).  Only one physical query block is live.
            contribution = torch.einsum(
                "bhqmk,bhmkd->bhqmd", blocked_probability, patch_value
            )
            score = contribution.norm(dim=-1).mean(dim=-2)
        score_rows.append(score.unsqueeze(-2))
    return torch.cat(score_rows, dim=-2).to(query.dtype)
