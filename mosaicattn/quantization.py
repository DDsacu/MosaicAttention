from __future__ import annotations

import torch


_FP4_E2M1_POSITIVE = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def fake_quant_float(
    tensor: torch.Tensor,
    *,
    format: str,
    group_size: int,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Dequantized E4M3/E2M1 proxy for accuracy-only routing experiments.

    Scaling is per token and per contiguous channel group.  This deliberately
    does not claim bit-exact MXFP8/NVFP4 behavior; native scale encoding and
    packed arithmetic remain a future SM120 kernel validation step.
    """
    if tensor.ndim != 4 or group_size <= 0:
        raise ValueError("tensor must be [B,H,T,D] and group_size must be positive")
    if format not in ("e4m3", "e2m1"):
        raise ValueError("format must be 'e4m3' or 'e2m1'")
    dim = tensor.shape[-1]
    groups = (dim + group_size - 1) // group_size
    padded = groups * group_size - dim
    x = torch.nn.functional.pad(tensor.float(), (0, padded)) if padded else tensor.float()
    x = x.reshape(*tensor.shape[:-1], groups, group_size)
    maximum = 448.0 if format == "e4m3" else 6.0
    scale = x.abs().amax(dim=-1, keepdim=True).div(maximum).clamp_min(1e-7)
    normalized = x / scale
    if format == "e4m3":
        quantized = normalized.to(torch.float8_e4m3fn).float()
    else:
        codebook = tensor.new_tensor(_FP4_E2M1_POSITIVE, dtype=torch.float32)
        magnitude = normalized.abs().clamp_max(maximum)
        nearest = (magnitude.unsqueeze(-1) - codebook).abs().argmin(dim=-1)
        quantized = codebook[nearest] * normalized.sign()
    dequantized = (quantized * scale).reshape(*tensor.shape[:-1], groups * group_size)
    if padded:
        dequantized = dequantized[..., :dim]
    error = (dequantized - tensor.float()).abs()
    return dequantized.to(dtype=tensor.dtype), {
        "mean_abs_error": float(error.mean()),
        "max_abs_error": float(error.max()),
        "mean_scale": float(scale.mean()),
    }


def fake_quant_int4(
    tensor: torch.Tensor,
    *,
    group_size: int = 32,
    qmin: int = -8,
    qmax: int = 7,
) -> tuple[torch.Tensor, dict[str, float]]:
    """SageAttention2-style symmetric INT4 fake quantization.

    Values are stored only temporarily as integer-valued FP tensors and then
    dequantized.  This isolates Q/K quantization error from a packed INT4 CUDA
    kernel while preserving the same group-wise scale semantics.
    """
    if tensor.ndim != 4 or group_size <= 0:
        raise ValueError("tensor must be [B,H,T,D] and group_size must be positive")
    b, h, tokens, dim = tensor.shape
    groups = (tokens + group_size - 1) // group_size
    padded = groups * group_size - tokens
    x = torch.nn.functional.pad(tensor, (0, 0, 0, padded)) if padded else tensor
    x = x.reshape(b, h, groups, group_size, dim)
    scale = x.float().abs().amax(dim=(-2, -1), keepdim=True).div(7.0).clamp_min(1e-7)
    normalized = x.float() / scale
    q = torch.where(normalized >= 0, torch.floor(normalized + 0.5), torch.ceil(normalized - 0.5)).clamp(qmin, qmax)
    dequant = (q * scale).reshape(b, h, groups * group_size, dim)
    if padded:
        dequant = dequant[..., :tokens, :]
    error = (dequant - tensor.float()).abs()
    return dequant.to(dtype=tensor.dtype), {
        "mean_abs_error": float(error.mean()),
        "max_abs_error": float(error.max()),
        "mean_scale": float(scale.mean()),
    }
