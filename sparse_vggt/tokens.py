from __future__ import annotations

import torch


def get_patch_tokens(x: torch.Tensor, frames: int, tokens_per_frame: int, special: int):
    batch_dims = x.shape[:-2]
    channels = x.shape[-1]
    if x.shape[-2] != frames * tokens_per_frame:
        raise ValueError("Token count is inconsistent with frames and tokens_per_frame")
    x = x.view((*batch_dims, frames, tokens_per_frame, channels))
    return x[..., special:, :].reshape((*batch_dims, -1, channels)).contiguous()


def get_special_tokens(
    x: torch.Tensor, frames: int, tokens_per_frame: int, special: int
) -> torch.Tensor | None:
    if special == 0:
        return None
    batch_dims = x.shape[:-2]
    channels = x.shape[-1]
    if x.shape[-2] != frames * tokens_per_frame:
        raise ValueError("Token count is inconsistent with frames and tokens_per_frame")
    x = x.view((*batch_dims, frames, tokens_per_frame, channels))
    return x[..., :special, :].reshape((*batch_dims, -1, channels)).contiguous()
