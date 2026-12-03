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
        from spas_sage_attn.quant_per_block import quant_per_block_int8_kernel
        from spas_sage_attn.utils import (
            block_map_lut_triton,
            hyperparameter_check,
            triton_block_map_to_lut_kernel,
        )
    except ImportError as error:
        raise RuntimeError(
            "The quantized backends require compiled SpargeAttn. Run "
            "`make install-kernels` after initializing third_party/SpargeAttn."
        ) from error
    return SimpleNamespace(
        fused=fused,
        qattn=qattn,
        per_block_int8=per_block_int8,
        quant_per_block_int8_kernel=quant_per_block_int8_kernel,
        block_map_lut_triton=block_map_lut_triton,
        triton_block_map_to_lut_kernel=triton_block_map_to_lut_kernel,
        hyperparameter_check=hyperparameter_check,
    )


def _resolve_reused_workspace(
    query: torch.Tensor,
    key: torch.Tensor,
    block_mask: torch.Tensor,
    runtime: SparseAttentionRuntime,
) -> dict[str, torch.Tensor]:
    """Allocate one bounded current-shape workspace for sequential VGGT layers."""
    key_blocks = (key.shape[-2] + 63) // 64
    query_blocks = (query.shape[-2] + 127) // 128
    workspace_key = (
        query.device.type,
        query.device.index,
        query.dtype,
        tuple(query.shape),
        tuple(key.shape),
        tuple(block_mask.shape),
    )
    workspace = runtime.sparge_workspaces.get(workspace_key)
    if workspace is None:
        runtime.sparge_workspaces.clear()
        workspace = {
            "lut": torch.empty(block_mask.shape, dtype=torch.int32, device=query.device),
            "valid_block_num": torch.empty(
                block_mask.shape[:-1], dtype=torch.int32, device=query.device
            ),
            "query_int8": torch.empty_like(query, dtype=torch.int8),
            "key_int8": torch.empty_like(key, dtype=torch.int8),
            "query_scale": torch.empty(
                (*query.shape[:2], query_blocks, 1),
                dtype=torch.float32,
                device=query.device,
            ),
            "key_scale": torch.empty(
                (*key.shape[:2], key_blocks, 1),
                dtype=torch.float32,
                device=query.device,
            ),
            "key_mean": torch.empty(
                (*key.shape[:2], 1, key.shape[-1]),
                dtype=key.dtype,
                device=key.device,
            ),
            "centered_key": torch.empty_like(key),
            "output": torch.empty_like(query),
        }
        runtime.sparge_workspaces[workspace_key] = workspace
    return workspace


def _block_map_lut_out(
    block_mask: torch.Tensor,
    workspace: dict[str, torch.Tensor],
    ext: SimpleNamespace,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, heads, query_blocks, key_blocks = block_mask.shape
    lut = workspace["lut"]
    valid_block_num = workspace["valid_block_num"]
    ext.triton_block_map_to_lut_kernel[(batch, heads, query_blocks)](
        block_mask,
        lut,
        valid_block_num,
        key_blocks,
    )
    return lut, valid_block_num


def _per_block_int8_out(
    query: torch.Tensor,
    centered_key: torch.Tensor,
    workspace: dict[str, torch.Tensor],
    ext: SimpleNamespace,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    query_int8 = workspace["query_int8"]
    key_int8 = workspace["key_int8"]
    query_scale = workspace["query_scale"]
    key_scale = workspace["key_scale"]
    batch, query_heads, query_len, head_dim = query.shape
    _, key_heads, key_len, _ = centered_key.shape
    ext.quant_per_block_int8_kernel[
        ((query_len + 127) // 128, query_heads, batch)
    ](
        query,
        query_int8,
        query_scale,
        query_len,
        query.stride(0),
        query.stride(1),
        query.stride(2),
        query_int8.stride(0),
        query_int8.stride(1),
        query_int8.stride(2),
        query_scale.stride(0),
        query_scale.stride(1),
        sm_scale=1.0,
        C=head_dim,
        BLK=128,
    )
    ext.quant_per_block_int8_kernel[
        ((key_len + 63) // 64, key_heads, batch)
    ](
        centered_key,
        key_int8,
        key_scale,
        key_len,
        centered_key.stride(0),
        centered_key.stride(1),
        centered_key.stride(2),
        key_int8.stride(0),
        key_int8.stride(1),
        key_int8.stride(2),
        key_scale.stride(0),
        key_scale.stride(1),
        sm_scale=1.0,
        C=head_dim,
        BLK=64,
    )
    return query_int8, query_scale, key_int8, key_scale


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
    reuse = runtime.reuse_backend_workspaces and not torch.is_grad_enabled()
    workspace = (
        _resolve_reused_workspace(query, key, block_mask, runtime) if reuse else None
    )
    route_start = runtime.start_event()
    if workspace is None:
        lut, valid_block_num = ext.block_map_lut_triton(block_mask)
    else:
        lut, valid_block_num = _block_map_lut_out(block_mask, workspace, ext)
    pv_threshold = ext.hyperparameter_check(1e10, query.size(-3), query.device)
    runtime.end_event(layer_id, "backend_route", route_start)
    quant_start = runtime.start_event()
    if workspace is None:
        key_mean = key.mean(dim=-2, keepdim=True)
        query_int8, query_scale, key_int8, key_scale = ext.per_block_int8(
            query, key - key_mean
        )
    else:
        torch.mean(key, dim=-2, keepdim=True, out=workspace["key_mean"])
        torch.sub(key, workspace["key_mean"], out=workspace["centered_key"])
        query_int8, query_scale, key_int8, key_scale = _per_block_int8_out(
            query, workspace["centered_key"], workspace, ext
        )
    query_scale = query_scale.squeeze(-1)
    key_scale = key_scale.squeeze(-1)

    if not fp8_value:
        runtime.end_event(layer_id, "backend_quant", quant_start)
        output = torch.empty_like(query) if workspace is None else workspace["output"]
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
        runtime.end_event(
            layer_id, "backend_native", kernel_start, aliases=("attention_kernel",)
        )
        return output

    value_fp8, value_scale = quantize_value_fp8(value)
    runtime.end_event(layer_id, "backend_quant", quant_start)
    output = torch.empty_like(query) if workspace is None else workspace["output"]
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
    runtime.end_event(
        layer_id, "backend_native", kernel_start, aliases=("attention_kernel",)
    )
    return output
