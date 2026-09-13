"""Break down EVG and Sparge adapter setup at a real VGGT token geometry.

Unlike the aligned square sweep, this benchmark keeps separate, non-divisible
query and key lengths.  It therefore exposes the tail-padding/materialization
cost paid by the first SparseVGGT-to-EVG adapter for a 10-frame 37x37 patch
grid with per-frame special K/V tokens.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import statistics
import sys
from typing import Any, Callable

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sparse_vggt.backends import run_sparse_backend, sparge
from sparse_vggt.backends.evg_d64 import (
    block_mask_to_absolute_route,
    pad_qkv_for_evg,
    resolve_absolute_route,
)
from sparse_vggt.runtime import SparseAttentionRuntime


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evg-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--query-tokens", type=int, default=13690)
    parser.add_argument("--key-tokens", type=int, default=13740)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--sparsity", type=float, default=0.5)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260828)
    return parser.parse_args()


def time_cuda(
    fn: Callable[[], Any], *, warmup: int, repeats: int
) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples: list[float] = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(float(start.elapsed_time(end)))
    return {
        "mean_ms": statistics.fmean(samples),
        "median_ms": statistics.median(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
    }


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        raise RuntimeError("this benchmark requires an SM89 CUDA GPU")
    if min(args.query_tokens, args.key_tokens, args.heads) <= 0:
        raise ValueError("token lengths and heads must be positive")
    if not 0.0 <= args.sparsity < 1.0:
        raise ValueError("sparsity must be in [0, 1)")

    root = args.evg_root.expanduser().resolve()
    os.environ["SPARSEVGGT_EVG_ROOT"] = str(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from anemoi.layers.attention.mpa.backends.sm89_k64 import (
        _load_k64_ops,
        allocate_k64_fp8_workspace,
        prepare_k64_fp8_operands,
        prepare_k64_fp8_operands_out,
    )

    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    q = torch.randn(
        (1, args.heads, args.query_tokens, 64),
        device="cuda",
        dtype=torch.float16,
        generator=generator,
    ) / 4
    k = torch.randn(
        (1, args.heads, args.key_tokens, 64),
        device="cuda",
        dtype=torch.float16,
        generator=generator,
    ) / 4
    v = torch.randn_like(k)
    q_blocks = math.ceil(args.query_tokens / 128)
    k_blocks = math.ceil(args.key_tokens / 64)
    keep = max(1, round(k_blocks * (1.0 - args.sparsity)))
    scores = torch.rand(
        (1, args.heads, q_blocks, k_blocks),
        device="cuda",
        generator=generator,
    )
    selected = scores.topk(keep, dim=-1, sorted=False).indices
    mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, selected, True)

    padding_runtime = SparseAttentionRuntime(backend="evg_d64_int8_fp8_sparse")
    # Allocate/compile once so the timed P0 path measures steady-state reuse.
    padded_q, padded_k, padded_v, valid_k, _ = pad_qkv_for_evg(
        q, k, v, runtime=padding_runtime
    )
    route_runtime = SparseAttentionRuntime(backend="evg_d64_int8_fp8_sparse")
    resolve_absolute_route(mask, layer_id=0, runtime=route_runtime)
    route, counts = block_mask_to_absolute_route(mask)
    q8, k8, v8, q_scale, k_scale, v_scale = prepare_k64_fp8_operands(
        padded_q, padded_k, padded_v, query_block=128
    )
    p1_quant_workspace = allocate_k64_fp8_workspace(
        q, k, v, query_block=128
    )
    prepare_k64_fp8_operands_out(
        q, k, v, p1_quant_workspace, query_block=128
    )
    ops = _load_k64_ops()
    evg_scale = 1.0 / math.sqrt(64)

    def evg_native():
        return ops.fp8_attention_q128(
            q8,
            k8,
            v8,
            route,
            counts,
            q_scale,
            k_scale,
            v_scale,
            valid_k,
            evg_scale,
        )

    ext = sparge._extensions()
    lut, valid = ext.block_map_lut_triton(mask)
    key_mean = k.mean(dim=-2, keepdim=True)
    sq8, sq_scale, sk8, sk_scale = ext.per_block_int8(q, k - key_mean)
    sq_scale = sq_scale.squeeze(-1)
    sk_scale = sk_scale.squeeze(-1)
    sv8, sv_scale = sparge.quantize_value_fp8(v)
    threshold = ext.hyperparameter_check(1.0e10, q.size(-3), q.device)
    sparge_output = torch.empty_like(q)

    def sparge_native():
        ext.qattn.qk_int8_sv_f8_accum_f16_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold(
            sq8,
            sk8,
            sv8,
            sparge_output,
            lut,
            valid,
            threshold,
            sq_scale,
            sk_scale,
            sv_scale,
            1,
            0,
            1,
            evg_scale,
            0,
        )
        return sparge_output

    evg_runtime = SparseAttentionRuntime(backend="evg_d64_int8_fp8_sparse")
    sparge_runtime = SparseAttentionRuntime(backend="int8_fp8_sparse")
    stages: dict[str, Callable[[], Any]] = {
        "evg_tail_pad_qkv_legacy": lambda: pad_qkv_for_evg(q, k, v),
        "evg_tail_pad_qkv_p0_reused": lambda: pad_qkv_for_evg(
            q, k, v, runtime=padding_runtime
        ),
        "evg_mask_to_route_legacy_argsort": lambda: (
            (~mask).to(torch.uint8).argsort(dim=-1).to(torch.int32),
            mask.sum(dim=-1, dtype=torch.int32),
        ),
        "evg_mask_to_route_p0_compact": lambda: block_mask_to_absolute_route(mask),
        "evg_mask_to_route_p0_cached": lambda: resolve_absolute_route(
            mask, layer_id=0, runtime=route_runtime
        ),
        "evg_qk_v_quantization_p0_allocating_padded": lambda: prepare_k64_fp8_operands(
            padded_q, padded_k, padded_v, query_block=128
        ),
        "evg_qk_v_quantization_p1_reused_ragged": lambda: prepare_k64_fp8_operands_out(
            q, k, v, p1_quant_workspace, query_block=128
        ),
        "evg_native_kernel": evg_native,
        "evg_adapter_total": lambda: run_sparse_backend(
            q,
            k,
            v,
            mask,
            backend="evg_d64_int8_fp8_sparse",
            layer_id=0,
            runtime=evg_runtime,
        ),
        "sparge_mask_to_lut": lambda: ext.block_map_lut_triton(mask),
        "sparge_qk_quantization": lambda: ext.per_block_int8(
            q, k - k.mean(dim=-2, keepdim=True)
        ),
        "sparge_v_quantization": lambda: sparge.quantize_value_fp8(v),
        "sparge_native_kernel": sparge_native,
        "sparge_adapter_total": lambda: run_sparse_backend(
            q,
            k,
            v,
            mask,
            backend="int8_fp8_sparse",
            layer_id=0,
            runtime=sparge_runtime,
        ),
    }
    timings = {
        name: time_cuda(fn, warmup=args.warmup, repeats=args.repeats)
        for name, fn in stages.items()
    }
    evg_total = timings["evg_adapter_total"]["median_ms"]
    evg_kernel = timings["evg_native_kernel"]["median_ms"]
    sparge_total = timings["sparge_adapter_total"]["median_ms"]
    sparge_kernel = timings["sparge_native_kernel"]["median_ms"]
    payload = {
        "metadata": {
            "gpu": torch.cuda.get_device_name(),
            "compute_capability": list(torch.cuda.get_device_capability()),
            "torch": torch.__version__,
            "query_tokens": args.query_tokens,
            "key_tokens": args.key_tokens,
            "padded_query_tokens": padded_q.size(2),
            "padded_key_tokens": padded_k.size(2),
            "heads": args.heads,
            "head_dim": 64,
            "sparsity": args.sparsity,
            "warmup": args.warmup,
            "repeats": args.repeats,
        },
        "timings": timings,
        "derived": {
            "evg_adapter_over_native_ms": evg_total - evg_kernel,
            "evg_non_native_fraction": 1.0 - evg_kernel / evg_total,
            "sparge_adapter_over_native_ms": sparge_total - sparge_kernel,
            "sparge_non_native_fraction": 1.0 - sparge_kernel / sparge_total,
            "evg_over_sparge_adapter_ratio": evg_total / sparge_total,
            "evg_over_sparge_native_ratio": evg_kernel / sparge_kernel,
            "p1_quant_over_p0_ratio": (
                timings["evg_qk_v_quantization_p1_reused_ragged"]["median_ms"]
                / timings["evg_qk_v_quantization_p0_allocating_padded"]["median_ms"]
            ),
            "p1_quant_saved_ms": (
                timings["evg_qk_v_quantization_p0_allocating_padded"]["median_ms"]
                - timings["evg_qk_v_quantization_p1_reused_ragged"]["median_ms"]
            ),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"saved {args.output.resolve()}")


if __name__ == "__main__":
    main()
