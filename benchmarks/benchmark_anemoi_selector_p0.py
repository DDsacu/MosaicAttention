#!/usr/bin/env python3
"""Benchmark the opt-in Anemoi DraftMap scorer used by SparseVGGT.

The timed boundary is deliberately narrow and identical for both paths:

    FP16 Q/K -> 1-D block pooling -> draft QK GEMM -> row softmax

It does not include block ranking/mask construction, sparse attention, or VGGT
model work.  This isolates the P0 integration before P1 fuses pooling and
quantization preparation.  The default 1369 tokens/frame corresponds to the
37x37 patch grid produced by VGGT's usual 518x518 model input.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path

import torch

from sparse_vggt.anemoi_selector import (
    predict_anemoi_block_probabilities,
    predict_anemoi_dual_block_probabilities,
)
from sparse_vggt.selector import (
    predict_block_probabilities,
    predict_dual_block_probabilities,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, nargs="+", default=[4, 8, 16, 32, 64, 96, 128])
    parser.add_argument("--tokens-per-frame", type=int, default=37 * 37)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--input-dtype", choices=("float16", "float32"), default="float16")
    parser.add_argument("--q-block-size", type=int, default=128)
    parser.add_argument("--k-block-size", type=int, default=64)
    parser.add_argument("--sparse-ratio", type=float, default=0.5)
    parser.add_argument("--maxpool-weight", type=float, default=0.5)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iterations", type=int, default=30)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def timed_cuda(callable_, *, warmup: int, iterations: int, repeats: int) -> dict[str, object]:
    for _ in range(warmup):
        callable_()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()

    samples = []
    for _ in range(repeats):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(iterations):
            callable_()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) / iterations)
    return {
        "samples_ms": samples,
        "mean_ms": statistics.fmean(samples),
        "median_ms": statistics.median(samples),
        "min_ms": min(samples),
        "max_ms": max(samples),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
    }


def topk_agreement(reference: torch.Tensor, candidate: torch.Tensor, sparse_ratio: float) -> float:
    flat_reference = reference.flatten()
    flat_candidate = candidate.flatten()
    keep = max(1, min(flat_reference.numel(), round(flat_reference.numel() * (1.0 - sparse_ratio))))
    reference_ids = torch.topk(flat_reference, keep, sorted=False).indices
    candidate_ids = torch.topk(flat_candidate, keep, sorted=False).indices
    reference_mask = torch.zeros_like(flat_reference, dtype=torch.bool)
    candidate_mask = torch.zeros_like(flat_candidate, dtype=torch.bool)
    reference_mask[reference_ids] = True
    candidate_mask[candidate_ids] = True
    return float((reference_mask & candidate_mask).sum().item() / keep)


def numerical_metrics(reference: torch.Tensor, candidate: torch.Tensor, sparse_ratio: float) -> dict[str, float]:
    difference = (reference.float() - candidate.float()).abs()
    return {
        "max_abs": float(difference.max().item()),
        "mean_abs": float(difference.mean().item()),
        "max_row_sum_error": float((candidate.float().sum(dim=-1) - 1.0).abs().max().item()),
        "global_topk_agreement": topk_agreement(reference, candidate, sparse_ratio),
    }


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("A CUDA GPU is required")
    if args.head_dim not in (64, 128):
        raise ValueError("Anemoi DraftMap supports head_dim 64 or 128")

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    input_dtype = getattr(torch, args.input_dtype)
    metadata = {
        "timestamp_unix": time.time(),
        "torch_version": torch.__version__,
        "device": torch.cuda.get_device_name(device),
        "capability": list(torch.cuda.get_device_capability(device)),
        "timing_boundary": "FP16 Q/K + 1-D pooling + draft QK GEMM + softmax",
        "excluded": ["mask/ranking", "sparse-attention kernel", "VGGT E2E"],
        "parameters": vars(args) | {"output": str(args.output)},
    }
    results = []

    # Trigger extension loading before any timed region.
    tiny = torch.randn(
        1,
        args.heads,
        args.q_block_size,
        args.head_dim,
        device=device,
        dtype=input_dtype,
    )
    predict_anemoi_block_probabilities(tiny, tiny, mode="avg")
    del tiny

    for frames in args.frames:
        tokens = frames * args.tokens_per_frame
        try:
            query = torch.randn(
                1, args.heads, tokens, args.head_dim, device=device, dtype=input_dtype
            )
            key = torch.randn_like(query)

            calls = {
                "torch_avg": lambda: predict_block_probabilities(
                    query,
                    key,
                    q_block_size=args.q_block_size,
                    k_block_size=args.k_block_size,
                    pool_mode="avg",
                ),
                "anemoi_avg": lambda: predict_anemoi_block_probabilities(
                    query,
                    key,
                    q_block_size=args.q_block_size,
                    k_block_size=args.k_block_size,
                    mode="avg",
                ),
                "torch_dual": lambda: predict_dual_block_probabilities(
                    query,
                    key,
                    q_block_size=args.q_block_size,
                    k_block_size=args.k_block_size,
                ),
                "anemoi_dual": lambda: predict_anemoi_dual_block_probabilities(
                    query,
                    key,
                    q_block_size=args.q_block_size,
                    k_block_size=args.k_block_size,
                ),
                "anemoi_fused_dual": lambda: predict_anemoi_dual_block_probabilities(
                    query,
                    key,
                    q_block_size=args.q_block_size,
                    k_block_size=args.k_block_size,
                    fused_pool=True,
                ),
                "anemoi_blend": lambda: predict_anemoi_block_probabilities(
                    query,
                    key,
                    q_block_size=args.q_block_size,
                    k_block_size=args.k_block_size,
                    mode="anemoi_blend",
                    maxpool_weight=args.maxpool_weight,
                ),
            }

            torch_avg = calls["torch_avg"]()
            anemoi_avg = calls["anemoi_avg"]()
            torch_avg_metrics = numerical_metrics(torch_avg, anemoi_avg, args.sparse_ratio)
            torch_dual = calls["torch_dual"]()
            anemoi_dual = calls["anemoi_dual"]()
            anemoi_fused_dual = calls["anemoi_fused_dual"]()
            dual_metrics = {
                "avg": numerical_metrics(torch_dual[0], anemoi_dual[0], args.sparse_ratio),
                "max": numerical_metrics(torch_dual[1], anemoi_dual[1], args.sparse_ratio),
                "fused_avg": numerical_metrics(
                    torch_dual[0], anemoi_fused_dual[0], args.sparse_ratio
                ),
                "fused_max": numerical_metrics(
                    torch_dual[1], anemoi_fused_dual[1], args.sparse_ratio
                ),
            }
            del torch_avg, anemoi_avg, torch_dual, anemoi_dual, anemoi_fused_dual

            timings = {}
            for name, callable_ in calls.items():
                timings[name] = timed_cuda(
                    callable_,
                    warmup=args.warmup,
                    iterations=args.iterations,
                    repeats=args.repeats,
                )

            q_blocks = math.ceil(tokens / args.q_block_size)
            k_blocks = math.ceil(tokens / args.k_block_size)
            row = {
                "frames": frames,
                "tokens": tokens,
                "draft_shape": [1, args.heads, q_blocks, k_blocks],
                "draft_elements": args.heads * q_blocks * k_blocks,
                "numerical_avg": torch_avg_metrics,
                "numerical_dual": dual_metrics,
                "timings": timings,
            }
            results.append(row)
            print(
                f"frames={frames:3d} shape={row['draft_shape']} "
                f"avg torch/native={timings['torch_avg']['median_ms']:.3f}/"
                f"{timings['anemoi_avg']['median_ms']:.3f} ms "
                f"dual torch/native={timings['torch_dual']['median_ms']:.3f}/"
                f"{timings['anemoi_dual']['median_ms']:.3f}/"
                f"{timings['anemoi_fused_dual']['median_ms']:.3f} ms"
            )
            del query, key
            torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError as exc:
            results.append({"frames": frames, "tokens": tokens, "oom": str(exc)})
            print(f"frames={frames}: OOM")
            torch.cuda.empty_cache()
            break

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps({"metadata": metadata, "results": results}, indent=2) + "\n")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
