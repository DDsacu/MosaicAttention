"""One-command D64 latency/numerical sweep for SparseVGGT and EVG.

The benchmark uses one identical Q128xK64 binary block mask for every sparse
backend and reports two different boundaries:

* ``adapter_total``: the production-like Python backend call, including route
  conversion, padding, and (for low precision) quantization/preprocessing.
* ``native_kernel``: EVG attention operator only, with route and quantized
  operands prepared once outside the timed region.

Run only on an otherwise idle SM89 GPU when using the results for a paper.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import statistics
import sys
from typing import Any, Callable

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sparse_vggt.backends import run_sparse_backend, sparge
from sparse_vggt.backends.evg_d64 import (
    block_mask_to_absolute_route,
    pad_qkv_for_evg,
)
from sparse_vggt.runtime import SparseAttentionRuntime


STABLE = ("fp16_sparse", "int8_fp16_sparse", "int8_fp8_sparse")
EVG = (
    "evg_d64_fp16_sparse",
    "evg_d64_int8_fp8_sparse",
    "evg_d64_mixed_sparse",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evg-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lengths", type=int, nargs="+", default=(512, 1024, 2048, 4096))
    parser.add_argument("--sparsities", type=float, nargs="+", default=(0.5, 0.75))
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--numerical-length", type=int, default=512)
    parser.add_argument("--evg-fp16-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20260827)
    return parser.parse_args()


def make_case(
    *, batch: int, heads: int, length: int, sparsity: float, seed: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if length <= 0 or length % 128:
        raise ValueError("every length must be a positive multiple of 128")
    if not 0.0 <= sparsity < 1.0:
        raise ValueError("sparsity must be in [0, 1)")
    generator = torch.Generator(device="cuda").manual_seed(seed)
    shape = (batch, heads, length, 64)
    query = torch.randn(shape, device="cuda", dtype=torch.float16, generator=generator) / 4
    key = torch.randn(shape, device="cuda", dtype=torch.float16, generator=generator) / 4
    value = torch.randn(shape, device="cuda", dtype=torch.float16, generator=generator) / 4
    scores = torch.rand(
        batch, heads, length // 128, length // 64, device="cuda", generator=generator
    )
    keep = max(1, round((length // 64) * (1.0 - sparsity)))
    selected = scores.topk(keep, dim=-1, sorted=False).indices
    mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, selected, True)
    return query.contiguous(), key.contiguous(), value.contiguous(), mask.contiguous()


def time_cuda(fn: Callable[[], Any], *, warmup: int, repeats: int) -> dict[str, float]:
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
    ordered = sorted(samples)
    return {
        "mean_ms": statistics.fmean(samples),
        "median_ms": statistics.median(samples),
        "p10_ms": ordered[int(0.10 * (len(ordered) - 1))],
        "p90_ms": ordered[int(0.90 * (len(ordered) - 1))],
        "min_ms": min(samples),
        "max_ms": max(samples),
    }


def metrics(actual: torch.Tensor, reference: torch.Tensor) -> dict[str, float | bool]:
    actual_f = actual.float()
    reference_f = reference.float()
    rel_l2 = torch.linalg.vector_norm(actual_f - reference_f) / torch.linalg.vector_norm(
        reference_f
    ).clamp_min(1.0e-12)
    cosine = F.cosine_similarity(actual_f.flatten(), reference_f.flatten(), dim=0)
    return {
        "rel_l2": float(rel_l2),
        "cosine": float(cosine),
        "finite": bool(torch.isfinite(actual_f).all()),
    }


def masked_reference(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor,
) -> torch.Tensor:
    token_mask = mask.repeat_interleave(128, dim=-2).repeat_interleave(64, dim=-1)
    return F.scaled_dot_product_attention(query, key, value, attn_mask=token_mask)


def load_native_evg(evg_root: Path):
    root = evg_root.expanduser().resolve()
    os.environ["SPARSEVGGT_EVG_ROOT"] = str(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from anemoi.layers.attention.mpa.backends.sm89_k64 import (
        _load_k64_ops,
        prepare_k64_fp8_operands,
    )

    return _load_k64_ops(), prepare_k64_fp8_operands


def prepare_native(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor,
    *,
    evg_fp16_fraction: float,
    ops,
    prepare_k64_fp8_operands,
) -> dict[str, Callable[[], Any]]:
    query, key, value, valid_k, _ = pad_qkv_for_evg(query, key, value)
    route, counts = block_mask_to_absolute_route(mask)
    q8, k8, v8, q_scale, k_scale, v_scale = prepare_k64_fp8_operands(
        query, key, value, query_block=128
    )
    high = torch.round(counts.float() * evg_fp16_fraction).to(torch.int32)
    high = torch.minimum(high, counts).contiguous()
    low = (counts - high).contiguous()
    scale = 64**-0.5
    return {
        "evg_d64_fp16_native_kernel": lambda: ops.fp16_attention_q128(
            query, key, value, route, counts, valid_k, scale
        ),
        "evg_d64_int8_fp8_native_kernel": lambda: ops.fp8_attention_q128(
            q8, k8, v8, route, counts, q_scale, k_scale, v_scale, valid_k, scale
        ),
        "evg_d64_mixed_native_kernel": lambda: ops.mixed_attention_q128(
            q8,
            k8,
            v8,
            query,
            key,
            value,
            route,
            low,
            route,
            high,
            q_scale,
            k_scale,
            v_scale,
            valid_k,
            0,
            scale,
        ),
    }


def prepare_sparge_native(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: torch.Tensor,
) -> dict[str, Callable[[], torch.Tensor]]:
    """Prepare SpargeAttn operands so only its attention kernel is timed.

    This is the apples-to-apples counterpart of ``prepare_native``: LUT
    construction, Q/K quantization, V quantization, threshold setup, and output
    allocation all happen before CUDA events are recorded.  Both implementations
    consume the same Q128xK64 binary mask, although their compact metadata layouts
    and quantizers remain implementation-specific.
    """

    ext = sparge._extensions()
    lut, valid = ext.block_map_lut_triton(mask)
    key_mean = key.mean(dim=-2, keepdim=True)
    q8, q_scale, k8, k_scale = ext.per_block_int8(query, key - key_mean)
    q_scale = q_scale.squeeze(-1)
    k_scale = k_scale.squeeze(-1)
    v8, v_scale = sparge.quantize_value_fp8(value)
    pv_threshold = ext.hyperparameter_check(1.0e10, query.size(-3), query.device)
    output_fp16 = torch.empty_like(query)
    output_fp8 = torch.empty_like(query)
    scale = query.size(-1) ** -0.5

    def fp16_kernel() -> torch.Tensor:
        ext.qattn.qk_int8_sv_f16_accum_f16_block_sparse_attn_inst_buf_with_pv_threshold(
            q8,
            k8,
            value,
            output_fp16,
            lut,
            valid,
            pv_threshold,
            q_scale,
            k_scale,
            1,
            0,
            1,
            scale,
            0,
        )
        return output_fp16

    def fp8_kernel() -> torch.Tensor:
        ext.qattn.qk_int8_sv_f8_accum_f16_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold(
            q8,
            k8,
            v8,
            output_fp8,
            lut,
            valid,
            pv_threshold,
            q_scale,
            k_scale,
            v_scale,
            1,
            0,
            1,
            scale,
            0,
        )
        return output_fp8

    return {
        "sparge_int8_fp16_native_kernel": fp16_kernel,
        "sparge_int8_fp8_native_kernel": fp8_kernel,
    }


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        raise RuntimeError("benchmark_evg_d64 requires an SM89 CUDA GPU")
    if args.repeats <= 0 or args.warmup < 0:
        raise ValueError("repeats must be positive and warmup non-negative")
    if not 0.0 <= args.evg_fp16_fraction <= 1.0:
        raise ValueError("evg_fp16_fraction must be in [0, 1]")
    ops, prepare_operands = load_native_evg(args.evg_root)

    rows: list[dict[str, Any]] = []
    numerical: dict[str, Any] = {}
    for length in args.lengths:
        for sparsity in args.sparsities:
            query, key, value, mask = make_case(
                batch=args.batch,
                heads=args.heads,
                length=length,
                sparsity=sparsity,
                seed=args.seed + length + round(sparsity * 1000),
            )
            callables: dict[str, tuple[str, Callable[[], Any]]] = {
                "dense_sdpa": (
                    "dense",
                    lambda q=query, k=key, v=value: F.scaled_dot_product_attention(q, k, v),
                )
            }
            for backend in (*STABLE, *EVG):
                runtime = SparseAttentionRuntime(
                    backend=backend, evg_fp16_fraction=args.evg_fp16_fraction
                )
                callables[backend] = (
                    "adapter_total",
                    lambda backend=backend, runtime=runtime, q=query, k=key, v=value, m=mask: (
                        run_sparse_backend(
                            q,
                            k,
                            v,
                            m,
                            backend=backend,
                            layer_id=0,
                            runtime=runtime,
                        )
                    ),
                )
            native = prepare_native(
                query,
                key,
                value,
                mask,
                evg_fp16_fraction=args.evg_fp16_fraction,
                ops=ops,
                prepare_k64_fp8_operands=prepare_operands,
            )
            native.update(prepare_sparge_native(query, key, value, mask))
            callables.update({name: ("native_kernel", fn) for name, fn in native.items()})

            for name, (boundary, fn) in callables.items():
                timing = time_cuda(fn, warmup=args.warmup, repeats=args.repeats)
                rows.append(
                    {
                        "length": length,
                        "sparsity": sparsity,
                        "method": name,
                        "boundary": boundary,
                        **timing,
                    }
                )

            if length == args.numerical_length:
                reference = masked_reference(query, key, value, mask)
                for backend in (*STABLE, *EVG):
                    output = callables[backend][1]()
                    numerical[f"s{sparsity:.2f}/{backend}"] = metrics(output, reference)
                for name in (
                    "sparge_int8_fp16_native_kernel",
                    "sparge_int8_fp8_native_kernel",
                    "evg_d64_fp16_native_kernel",
                    "evg_d64_int8_fp8_native_kernel",
                    "evg_d64_mixed_native_kernel",
                ):
                    output = callables[name][1]()[0] if name.startswith("evg_") else callables[name][1]()
                    numerical[f"s{sparsity:.2f}/{name}"] = metrics(output, reference)
            del query, key, value, mask, callables, native
            torch.cuda.empty_cache()

    payload = {
        "metadata": {
            "gpu": torch.cuda.get_device_name(),
            "compute_capability": list(torch.cuda.get_device_capability()),
            "torch": torch.__version__,
            "evg_root": str(args.evg_root.expanduser().resolve()),
            "mask_contract": "Q128xK64 identical binary mask",
            "head_dim": 64,
            "batch": args.batch,
            "heads": args.heads,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "evg_fp16_fraction": args.evg_fp16_fraction,
        },
        "numerical": numerical,
        "latency": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"saved {args.output.resolve()}")


if __name__ == "__main__":
    main()
