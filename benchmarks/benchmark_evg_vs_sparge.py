"""Microbenchmark EVG K64 attention against SparseVGGT's SpargeAttn backend.

This benchmark deliberately lives outside the production attention path.  EVG's
released native kernel currently supports head_dim=128, while VGGT uses
head_dim=64.  The default experiment therefore measures the common D=128 kernel
contract and must not be reported as an end-to-end VGGT speedup.

Fair-mask rule: SparseVGGT uses Q128 x K64 masks and EVG uses Q64 x K64 routes.
Every SparseVGGT query row is copied to its two Q64 children, so both kernels
evaluate exactly the same retained query/key token pairs.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from sparse_vggt.backends import sparge
from sparse_vggt.kernels.fp16_block_sparse import fp16_block_sparse_attention


@dataclass
class PreparedCase:
    query: torch.Tensor
    key: torch.Tensor
    value: torch.Tensor
    mask_q128: torch.Tensor
    route_q64: torch.Tensor
    route_counts: torch.Tensor
    valid_k_counts: torch.Tensor


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evg-root", type=Path, default=Path("/home/pzz/evg"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--lengths", type=int, nargs="+", default=[1024, 2048, 4096, 8192])
    parser.add_argument("--sparsities", type=float, nargs="+", default=[0.5, 0.75, 0.9])
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--head-dim", type=int, default=128)
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--numerical-length", type=int, default=512)
    parser.add_argument("--evg-fp16-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20260821)
    return parser.parse_args()


def add_evg_to_path(evg_root: Path) -> None:
    root = evg_root.resolve()
    if not (root / "evg").is_dir():
        raise FileNotFoundError(f"EVG package not found under {root}")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))


def load_evg_ops(evg_root: Path) -> dict[str, Any]:
    add_evg_to_path(evg_root)
    from evg.layers.attention.mpa.backends._sm89_qk_quant import quantize_qk_k64
    from evg.layers.attention.mpa.build_identity import (
        import_native_extension,
        resolve_mixed_attention_operator,
    )

    import_native_extension("attention")
    return {
        "quantize_qk": quantize_qk_k64,
        "preprocess_v": resolve_mixed_attention_operator("preprocess_v_fp8"),
        "fp16": resolve_mixed_attention_operator("k64_fp16_attention_forward"),
        "mixed": resolve_mixed_attention_operator("k64_mixed_attention_forward"),
    }


def mask_to_evg_route(mask_q128: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert the current bool mask to an all-FP8 absolute Q64 route.

    This is intentionally a simple PyTorch reference adapter.  A production
    integration should replace the full-row argsort with a fused compaction
    kernel after the route contract is numerically validated.
    """

    mask_q64 = mask_q128.repeat_interleave(2, dim=2)
    route = (~mask_q64).to(torch.uint8).argsort(dim=-1).to(torch.int32).contiguous()
    counts = mask_q64.sum(dim=-1, dtype=torch.int32).contiguous()
    return route, counts


def split_evg_precision_counts(
    retained_counts: torch.Tensor, fp16_fraction: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split a fixed retained budget into FP8 then FP16 stage counts."""

    if not 0.0 <= fp16_fraction <= 1.0:
        raise ValueError("fp16_fraction must be in [0, 1]")
    fp16_counts = torch.round(retained_counts.float() * fp16_fraction).to(torch.int32)
    fp16_counts = torch.minimum(fp16_counts, retained_counts)
    return (retained_counts - fp16_counts).contiguous(), fp16_counts.contiguous()


def make_case(
    *, batch: int, heads: int, length: int, head_dim: int, sparsity: float, seed: int
) -> PreparedCase:
    if length % 128:
        raise ValueError("length must be a multiple of 128 for the fair Q128-to-Q64 mapping")
    if not 0.0 <= sparsity < 1.0:
        raise ValueError("sparsity must be in [0, 1)")
    generator = torch.Generator(device="cuda").manual_seed(seed)
    shape = (batch, heads, length, head_dim)
    query = torch.randn(shape, device="cuda", dtype=torch.float16, generator=generator) * 0.25
    key = torch.randn(shape, device="cuda", dtype=torch.float16, generator=generator) * 0.25
    value = torch.randn(shape, device="cuda", dtype=torch.float16, generator=generator) * 0.25

    q128 = length // 128
    k64 = length // 64
    keep = max(1, min(k64, round(k64 * (1.0 - sparsity))))
    scores = torch.rand((batch, heads, q128, k64), device="cuda", generator=generator)
    selected = scores.topk(keep, dim=-1, sorted=True).indices
    mask = torch.zeros_like(scores, dtype=torch.bool).scatter_(-1, selected, True)

    route, counts = mask_to_evg_route(mask)
    valid_k_counts = torch.full(
        (batch, k64), 64, device="cuda", dtype=torch.int32
    )
    return PreparedCase(query, key, value, mask.contiguous(), route, counts, valid_k_counts)


def stats(actual: torch.Tensor, reference: torch.Tensor) -> dict[str, float | bool]:
    actual_f = actual.detach().float()
    reference_f = reference.detach().float()
    delta = actual_f - reference_f
    reference_norm = torch.linalg.vector_norm(reference_f).clamp_min(1.0e-12)
    cosine = F.cosine_similarity(actual_f.flatten(), reference_f.flatten(), dim=0)
    return {
        "rel_l2": float(torch.linalg.vector_norm(delta) / reference_norm),
        "mae": float(delta.abs().mean()),
        "max_abs": float(delta.abs().max()),
        "cosine": float(cosine),
        "finite": bool(torch.isfinite(actual_f).all()),
    }


def dense_masked_reference(case: PreparedCase) -> torch.Tensor:
    batch, heads, length, _ = case.query.shape
    token_mask = case.mask_q128.repeat_interleave(128, dim=2).repeat_interleave(64, dim=3)
    token_mask = token_mask[..., :length, :length]
    assert token_mask.shape == (batch, heads, length, length)
    return F.scaled_dot_product_attention(case.query, case.key, case.value, attn_mask=token_mask)


def timed(fn: Callable[[], Any], *, warmup: int, repeats: int) -> dict[str, float]:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    samples: list[float] = []
    for _ in range(repeats):
        start.record()
        fn()
        end.record()
        end.synchronize()
        samples.append(float(start.elapsed_time(end)))
    ordered = sorted(samples)
    return {
        "mean_ms": statistics.fmean(samples),
        "median_ms": statistics.median(samples),
        "p10_ms": ordered[max(0, int(0.10 * (len(ordered) - 1)))],
        "p90_ms": ordered[min(len(ordered) - 1, int(0.90 * (len(ordered) - 1)))],
        "min_ms": min(samples),
        "max_ms": max(samples),
    }


def prepare_sparge(case: PreparedCase, *, fp8_value: bool = True) -> dict[str, Any]:
    ext = sparge._extensions()
    lut, valid = ext.block_map_lut_triton(case.mask_q128)
    key_mean = case.key.mean(dim=-2, keepdim=True)
    q8, q_scale, k8, k_scale = ext.per_block_int8(case.query, case.key - key_mean)
    v8 = None
    v_scale = None
    if fp8_value:
        v8, v_scale = sparge.quantize_value_fp8(case.value)
    return {
        "ext": ext,
        "lut": lut,
        "valid": valid,
        "q8": q8,
        "k8": k8,
        "q_scale": q_scale.squeeze(-1),
        "k_scale": k_scale.squeeze(-1),
        "v8": v8,
        "v_scale": v_scale,
        # Sparge expects one PV threshold per query head, not per token.
        "pv_threshold": ext.hyperparameter_check(1.0e10, case.query.size(-3), case.query.device),
        "output_fp16": torch.empty_like(case.query),
        "output_fp8": torch.empty_like(case.query),
    }


def prepare_sparge_operands_only(case: PreparedCase) -> tuple[Any, ...]:
    """Prepare INT8 Q/K and FP8 V without building sparse metadata."""

    ext = sparge._extensions()
    key_mean = case.key.mean(dim=-2, keepdim=True)
    q8, q_scale, k8, k_scale = ext.per_block_int8(case.query, case.key - key_mean)
    v8, v_scale = sparge.quantize_value_fp8(case.value)
    return q8, q_scale, k8, k_scale, v8, v_scale


def prepare_evg(case: PreparedCase, ops: dict[str, Any]) -> dict[str, Any]:
    q8, q_scale, k8, k_scale = ops["quantize_qk"](
        case.query, case.key, None, 64, 64
    )
    v8, v_scale = ops["preprocess_v"](case.value)
    zeros = torch.zeros_like(case.route_counts)
    return {
        "q8": q8,
        "k8": k8,
        "v8": v8,
        "q_scale": q_scale,
        "k_scale": k_scale,
        "v_scale": v_scale,
        "zeros": zeros,
    }


def prepare_evg_operands_only(
    case: PreparedCase, ops: dict[str, Any]
) -> tuple[torch.Tensor, ...]:
    """Prepare EVG Q64/K64 INT8 operands and transposed FP8 V only."""

    q8, q_scale, k8, k_scale = ops["quantize_qk"](
        case.query, case.key, None, 64, 64
    )
    v8, v_scale = ops["preprocess_v"](case.value)
    return q8, q_scale, k8, k_scale, v8, v_scale


def sparge_fp16_pv_kernel(case: PreparedCase, prepared: dict[str, Any]) -> torch.Tensor:
    prepared["ext"].qattn.qk_int8_sv_f16_accum_f16_block_sparse_attn_inst_buf_with_pv_threshold(
        prepared["q8"], prepared["k8"], case.value, prepared["output_fp16"],
        prepared["lut"], prepared["valid"], prepared["pv_threshold"],
        prepared["q_scale"], prepared["k_scale"], 1, 0, 1,
        case.query.size(-1) ** -0.5, 0,
    )
    return prepared["output_fp16"]


def sparge_fp8_pv_kernel(case: PreparedCase, prepared: dict[str, Any]) -> torch.Tensor:
    prepared["ext"].qattn.qk_int8_sv_f8_accum_f16_block_sparse_attn_inst_buf_fuse_v_scale_with_pv_threshold(
        prepared["q8"], prepared["k8"], prepared["v8"], prepared["output_fp8"],
        prepared["lut"], prepared["valid"], prepared["pv_threshold"],
        prepared["q_scale"], prepared["k_scale"], prepared["v_scale"],
        1, 0, 1, case.query.size(-1) ** -0.5, 0,
    )
    return prepared["output_fp8"]


def evg_fp16_kernel(case: PreparedCase, ops: dict[str, Any]) -> torch.Tensor:
    return ops["fp16"](
        case.query, case.key, case.value, case.route_q64, case.route_counts,
        case.valid_k_counts, case.query.size(-1) ** -0.5,
    )[0]


def evg_fp8_kernel(
    case: PreparedCase, prepared: dict[str, Any], ops: dict[str, Any]
) -> torch.Tensor:
    return ops["mixed"](
        prepared["q8"], prepared["k8"], prepared["v8"],
        case.query, case.key, case.value,
        case.route_q64, case.route_counts, case.route_q64, prepared["zeros"],
        prepared["q_scale"], prepared["k_scale"], prepared["v_scale"],
        case.valid_k_counts, 0, case.query.size(-1) ** -0.5,
    )[0]


def evg_mixed_kernel(
    case: PreparedCase,
    prepared: dict[str, Any],
    ops: dict[str, Any],
    fp8_counts: torch.Tensor,
    fp16_counts: torch.Tensor,
) -> torch.Tensor:
    return ops["mixed"](
        prepared["q8"], prepared["k8"], prepared["v8"],
        case.query, case.key, case.value,
        case.route_q64, fp8_counts, case.route_q64, fp16_counts,
        prepared["q_scale"], prepared["k_scale"], prepared["v_scale"],
        case.valid_k_counts, 0, case.query.size(-1) ** -0.5,
    )[0]


def sparge_backend_total(case: PreparedCase, *, fp8: bool) -> torch.Tensor:
    prepared = prepare_sparge(case, fp8_value=fp8)
    return sparge_fp8_pv_kernel(case, prepared) if fp8 else sparge_fp16_pv_kernel(case, prepared)


def evg_backend_total(
    case: PreparedCase, ops: dict[str, Any], *, fp16_fraction: float
) -> torch.Tensor:
    route, counts = mask_to_evg_route(case.mask_q128)
    fp8_counts, fp16_counts = split_evg_precision_counts(counts, fp16_fraction)
    prepared = prepare_evg(case, ops)
    return ops["mixed"](
        prepared["q8"], prepared["k8"], prepared["v8"],
        case.query, case.key, case.value,
        route, fp8_counts, route, fp16_counts,
        prepared["q_scale"], prepared["k_scale"], prepared["v_scale"],
        case.valid_k_counts, 0, case.query.size(-1) ** -0.5,
    )[0]


def benchmark_case(
    case: PreparedCase,
    ops: dict[str, Any],
    *,
    warmup: int,
    repeats: int,
    evg_fp16_fraction: float,
) -> dict[str, Any]:
    sparge_prepared = prepare_sparge(case)
    evg_prepared = prepare_evg(case, ops)
    evg_fp8_counts, evg_fp16_counts = split_evg_precision_counts(
        case.route_counts, evg_fp16_fraction
    )
    callables = {
        "sparsevggt_fp16_triton": lambda: fp16_block_sparse_attention(
            case.query, case.key, case.value, case.mask_q128
        ),
        "sparge_int8_qk_fp16_pv": lambda: sparge_fp16_pv_kernel(case, sparge_prepared),
        "sparge_int8_qk_fp8_pv": lambda: sparge_fp8_pv_kernel(case, sparge_prepared),
        "evg_fp16": lambda: evg_fp16_kernel(case, ops),
        "evg_int8_qk_fp8_pv": lambda: evg_fp8_kernel(case, evg_prepared, ops),
        "evg_int8_qk_mixed_pv": lambda: evg_mixed_kernel(
            case, evg_prepared, ops, evg_fp8_counts, evg_fp16_counts
        ),
    }
    kernel = {
        name: timed(fn, warmup=warmup, repeats=repeats) for name, fn in callables.items()
    }
    backend_total = {
        "sparge_int8_qk_fp16_pv": timed(
            lambda: sparge_backend_total(case, fp8=False), warmup=warmup, repeats=repeats
        ),
        "sparge_int8_qk_fp8_pv": timed(
            lambda: sparge_backend_total(case, fp8=True), warmup=warmup, repeats=repeats
        ),
        "evg_int8_qk_fp8_pv": timed(
            lambda: evg_backend_total(case, ops, fp16_fraction=0.0),
            warmup=warmup,
            repeats=repeats,
        ),
        "evg_int8_qk_mixed_pv": timed(
            lambda: evg_backend_total(
                case, ops, fp16_fraction=evg_fp16_fraction
            ),
            warmup=warmup,
            repeats=repeats,
        ),
    }
    ext = sparge_prepared["ext"]
    metadata_only = {
        "sparge_mask_to_delta_lut": timed(
            lambda: ext.block_map_lut_triton(case.mask_q128),
            warmup=warmup,
            repeats=repeats,
        ),
        "evg_mask_to_absolute_route_reference": timed(
            lambda: mask_to_evg_route(case.mask_q128),
            warmup=warmup,
            repeats=repeats,
        ),
    }
    operand_prep_only = {
        "sparge_int8_qk_fp8_v": timed(
            lambda: prepare_sparge_operands_only(case),
            warmup=warmup,
            repeats=repeats,
        ),
        "evg_int8_qk_fp8_v": timed(
            lambda: prepare_evg_operands_only(case, ops),
            warmup=warmup,
            repeats=repeats,
        ),
    }
    return {
        "kernel_only": kernel,
        "metadata_only": metadata_only,
        "operand_prep_only": operand_prep_only,
        "backend_total": backend_total,
    }


def numerical_test(
    *,
    ops: dict[str, Any],
    batch: int,
    heads: int,
    length: int,
    head_dim: int,
    seed: int,
    evg_fp16_fraction: float,
) -> dict[str, Any]:
    case = make_case(
        batch=batch, heads=heads, length=length, head_dim=head_dim,
        sparsity=0.5, seed=seed,
    )
    reference = dense_masked_reference(case)
    sparge_prepared = prepare_sparge(case)
    evg_prepared = prepare_evg(case, ops)
    evg_fp8_counts, evg_fp16_counts = split_evg_precision_counts(
        case.route_counts, evg_fp16_fraction
    )
    outputs = {
        "sparsevggt_fp16_triton": fp16_block_sparse_attention(
            case.query, case.key, case.value, case.mask_q128
        ),
        "sparge_int8_qk_fp16_pv": sparge_fp16_pv_kernel(case, sparge_prepared),
        "sparge_int8_qk_fp8_pv": sparge_fp8_pv_kernel(case, sparge_prepared),
        "evg_fp16": evg_fp16_kernel(case, ops),
        "evg_int8_qk_fp8_pv": evg_fp8_kernel(case, evg_prepared, ops),
        "evg_int8_qk_mixed_pv": evg_mixed_kernel(
            case, evg_prepared, ops, evg_fp8_counts, evg_fp16_counts
        ),
    }
    torch.cuda.synchronize()
    return {name: stats(output, reference) for name, output in outputs.items()}


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required")
    capability = torch.cuda.get_device_capability()
    if capability != (8, 9):
        raise RuntimeError(f"EVG's released kernel requires SM89, got {capability}")
    if args.head_dim != 128:
        raise ValueError("EVG's released K64 operator currently supports only --head-dim 128")
    if args.numerical_length % 128:
        raise ValueError("--numerical-length must be a multiple of 128")
    if not 0.0 <= args.evg_fp16_fraction <= 1.0:
        raise ValueError("--evg-fp16-fraction must be in [0, 1]")
    ops = load_evg_ops(args.evg_root)
    results: dict[str, Any] = {
        "protocol": {
            "fair_mask": "Each Q128 mask row is copied to two Q64 EVG rows",
            "kernel_only": "routing/LUT and QKV quantization excluded",
            "backend_total": "binary-mask conversion and QKV quantization included",
            "warning": "D=128 common-contract microbenchmark; VGGT production uses D=64",
            "warmup": args.warmup,
            "repeats": args.repeats,
            "seed": args.seed,
            "evg_fp16_fraction": args.evg_fp16_fraction,
        },
        "environment": {
            "gpu": torch.cuda.get_device_name(),
            "compute_capability": list(torch.cuda.get_device_capability()),
            "torch": torch.__version__,
            "cuda_runtime": torch.version.cuda,
        },
        "shape": {"batch": args.batch, "heads": args.heads, "head_dim": args.head_dim},
        "numerical": numerical_test(
            ops=ops, batch=args.batch, heads=args.heads,
            length=args.numerical_length, head_dim=args.head_dim, seed=args.seed,
            evg_fp16_fraction=args.evg_fp16_fraction,
        ),
        "cases": [],
    }
    for length in args.lengths:
        for sparsity in args.sparsities:
            case = make_case(
                batch=args.batch, heads=args.heads, length=length,
                head_dim=args.head_dim, sparsity=sparsity,
                seed=args.seed + length + round(sparsity * 1000),
            )
            item = {
                "length": length,
                "target_sparsity": sparsity,
                "actual_sparsity": 1.0 - float(case.route_counts[0, 0, 0]) / (length // 64),
                **benchmark_case(
                    case,
                    ops,
                    warmup=args.warmup,
                    repeats=args.repeats,
                    evg_fp16_fraction=args.evg_fp16_fraction,
                ),
            }
            results["cases"].append(item)
            print(
                f"N={length:5d} sparsity={item['actual_sparsity']:.3f} "
                f"Sparge-FP8={item['kernel_only']['sparge_int8_qk_fp8_pv']['median_ms']:.3f} ms "
                f"EVG-FP8={item['kernel_only']['evg_int8_qk_fp8_pv']['median_ms']:.3f} ms",
                flush=True,
            )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved {args.output.resolve()}")


if __name__ == "__main__":
    main()
