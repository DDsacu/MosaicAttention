#!/usr/bin/env python3
"""ABBA benchmark for the ragged-2D pooling + DraftMap boundary."""

from __future__ import annotations

import argparse
import json
import math
from statistics import median

import torch

from anemoi.layers.attention.mpa.backends.sm89_k64 import (
    pool_sparsevggt_qk,
    sm89_h3_draft_probability,
)
from anemoi.layers.attention.mpa.ragged_2d import make_ragged_2d_partition


def _measure(operation, *, warmup: int, iterations: int) -> float:
    for _ in range(warmup):
        operation()
    torch.cuda.synchronize()
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    for _ in range(iterations):
        result = operation()
    end.record()
    end.synchronize()
    del result
    return start.elapsed_time(end) / iterations


def _case(frames: int, *, heads: int, height: int, width: int, dtype: torch.dtype, warmup: int, iterations: int, repeats: int):
    partition = make_ragged_2d_partition(height, width, 128, include_adjacency=False)
    counts = torch.tensor(partition.counts * frames, device="cuda", dtype=torch.int32)
    regions = counts.numel()
    half_counts = torch.stack((counts.clamp(max=64), (counts - 64).clamp(min=0)))
    half_counts = half_counts.t().reshape(-1).contiguous()
    query = torch.randn(1, heads, regions * 128, 64, device="cuda", dtype=dtype)
    key = torch.randn_like(query)

    def torch_selector():
        q = query.view(1, heads, regions, 128, 64).float()
        k = key.view(1, heads, regions, 128, 64).float()
        valid = torch.arange(128, device="cuda").view(1, 1, 1, 128, 1) < counts.view(1, 1, -1, 1, 1)
        denominator = counts.view(1, 1, -1, 1).float()
        q_mean = (q * valid).sum(3).div(denominator).half()
        k_mean = (k * valid).sum(3).div(denominator).half()
        q_max = q.masked_fill(~valid, -torch.inf).amax(3).half()
        k_max = k.masked_fill(~valid, -torch.inf).amax(3).half()
        scale = 1 / math.sqrt(64)
        return (
            torch.softmax(q_mean.float() @ k_mean.float().transpose(-1, -2) * scale, dim=-1),
            torch.softmax(q_max.float() @ k_max.float().transpose(-1, -2) * scale, dim=-1),
        )

    def native_selector():
        q_mean, k_half_mean, q_max, k_half_max = pool_sparsevggt_qk(
            query,
            key,
            has_maxpool=True,
            query_valid_counts=counts,
            key_valid_counts=half_counts,
        )
        weights = half_counts.float().view(1, 1, regions, 2, 1)
        k_mean = (
            k_half_mean.view(1, heads, regions, 2, 64).float()
            .mul(weights)
            .sum(3)
            .div(counts.float().view(1, 1, regions, 1))
            .half()
            .contiguous()
        )
        k_max = k_half_max.view(1, heads, regions, 2, 64).amax(3).contiguous()
        return (
            sm89_h3_draft_probability(q_mean, k_mean),
            sm89_h3_draft_probability(q_max, k_max, q_max, k_max, maxpool_weight=1.0),
        )

    reference, actual = torch_selector(), native_selector()
    errors = []
    for expected, observed in zip(reference, actual):
        errors.append({
            "relative_l2": float(torch.linalg.vector_norm(observed.float() - expected) / torch.linalg.vector_norm(expected)),
            "max_abs": float((observed.float() - expected).abs().max()),
        })
    timings = {"torch_ms": [], "anemoi_ms": []}
    for _ in range(repeats):
        timings["torch_ms"].append(_measure(torch_selector, warmup=warmup, iterations=iterations))
        timings["anemoi_ms"].append(_measure(native_selector, warmup=warmup, iterations=iterations))
        timings["anemoi_ms"].append(_measure(native_selector, warmup=warmup, iterations=iterations))
        timings["torch_ms"].append(_measure(torch_selector, warmup=warmup, iterations=iterations))
    torch_ms, anemoi_ms = median(timings["torch_ms"]), median(timings["anemoi_ms"])
    return {
        "frames": frames,
        "input_dtype": str(dtype).removeprefix("torch."),
        "grid": [height, width],
        "regions": regions,
        "packed_tokens": regions * 128,
        "torch_ms": torch_ms,
        "anemoi_ms": anemoi_ms,
        "speedup": torch_ms / anemoi_ms,
        "avg_error": errors[0],
        "max_error": errors[1],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--frames", type=int, nargs="+", default=(4, 10, 32, 64))
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--height", type=int, default=37)
    parser.add_argument("--width", type=int, default=37)
    parser.add_argument("--input-dtype", choices=("float16", "float32"), default="float32")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=2)
    args = parser.parse_args()
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        raise RuntimeError("This benchmark requires an SM89 CUDA GPU")
    dtype = torch.float16 if args.input_dtype == "float16" else torch.float32
    print(json.dumps({"cases": [_case(frame, heads=args.heads, height=args.height, width=args.width, dtype=dtype, warmup=args.warmup, iterations=args.iterations, repeats=args.repeats) for frame in args.frames]}, indent=2))


if __name__ == "__main__":
    main()
