from __future__ import annotations

from functools import lru_cache
from types import SimpleNamespace

import torch

from sparse_vggt.runtime import SparseAttentionRuntime

FP8_V_SCALE_MAX = 2.25
FP8_V_PAD_MULTIPLE = 64


@lru_cache(maxsize=1)
def _extensions() -> SimpleNamespace:
    try:
        import spas_sage_attn._fused as fused
        import spas_sage_attn._qattn as qattn
        from spas_sage_attn.quant_per_block import per_block_int8
        from spas_sage_attn.utils import block_map_lut_triton, hyperparameter_check
    except ImportError as error:
        raise RuntimeError(
            "The quantized backends require compiled SpargeAttn. Run "
            "`make install-kernels` after initializing third_party/SpargeAttn."
        ) from error
    return SimpleNamespace(
        fused=fused,
        qattn=qattn,
        per_block_int8=per_block_int8,
        block_map_lut_triton=block_map_lut_triton,
        hyperparameter_check=hyperparameter_check,
    )


def quantize_value_fp8(value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert V to the transposed E4M3 layout expected by the SM89 kernel."""
    if not value.is_cuda or value.ndim != 4:
        raise ValueError("FP8 V quantization expects CUDA V with shape (B, H, T, D)")
    if value.dtype not in (torch.float16, torch.bfloat16):
        raise ValueError(f"Expected FP16/BF16 V, got {value.dtype}")
    capability = torch.cuda.get_device_capability(value.device)
    if capability != (8, 9):
        raise RuntimeError(
            f"The first FP8 backend targets SM89; got compute capability {capability}"
        )

    ext = _extensions()
    batch, heads, key_len, head_dim = value.shape
    padded_len = (key_len + FP8_V_PAD_MULTIPLE - 1) // FP8_V_PAD_MULTIPLE * FP8_V_PAD_MULTIPLE
    transposed = torch.empty(
        (batch, heads, head_dim, padded_len), dtype=value.dtype, device=value.device
    )
    ext.fused.transpose_pad_permute_cuda(value, transposed, 1)
    value_fp8 = torch.empty_like(transposed, dtype=torch.float8_e4m3fn)
    value_scale = torch.empty((batch, heads, head_dim), dtype=torch.float32, device=value.device)
    ext.fused.scale_fuse_quant_cuda(
        transposed,
        value_fp8,
        value_scale,
        key_len,
        FP8_V_SCALE_MAX,
        1,
    )
    return value_fp8, value_scale


def run(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    block_mask: torch.Tensor,
    *,
    scale: float,
    fp8_value: bool,
    layer_id: int,
    runtime: SparseAttentionRuntime,
) -> torch.Tensor:
    ext = _extensions()
    lut, valid_block_num = ext.block_map_lut_triton(block_mask)
    key_mean = key.mean(dim=-2, keepdim=True)
    query_int8, query_scale, key_int8, key_scale = ext.per_block_int8(query, key - key_mean)
    query_scale = query_scale.squeeze(-1)
    key_scale = key_scale.squeeze(-1)
    pv_threshold = ext.hyperparameter_check(1e10, query.size(-3), query.device)
    output = torch.empty_like(query)

    if not fp8_value:
        kernel_start = runtime.start_event()
        ext.qattn.qk_int8_sv_f16_accum_f16_block_sparse_attn_inst_buf_with_pv_threshold(
            query_int8,
            key_int8,
            value,
            output,
            lut,
            valid_block_num,
            pv_threshold,
            query_scale,
            key_scale,
            1,
            0,
            1,
            scale,
            0,
        )
        runtime.end_event(layer_id, "attention_kernel", kernel_start)
        return output

    value_fp8, value_scale = quantize_value_fp8(value)
    kernel_start = runtime.start_event()
    ext.qattn.qk_int8_sv_f8_accum_f16_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold(
        query_int8,
        key_int8,
        value_fp8,
        output,
        lut,
        valid_block_num,
        pv_threshold,
        query_scale,
        key_scale,
        value_scale,
        1,
        0,
        1,
        scale,
        0,
    )
    runtime.end_event(layer_id, "attention_kernel", kernel_start)
    return output
