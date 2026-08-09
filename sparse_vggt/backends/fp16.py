from __future__ import annotations

import torch

from sparse_vggt.kernels.fp16_block_sparse import fp16_block_sparse_attention


def run(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_mask: torch.Tensor,
    *,
    scale: float,
) -> torch.Tensor:
    return fp16_block_sparse_attention(query, key, value, block_mask, scale=scale)
