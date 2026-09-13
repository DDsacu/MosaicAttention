"""Matched ABBA benchmark for EVG Q64xK64 and Q128xK64 D64 kernels.

Q64 receives the same retained K-block route as each corresponding half of a
Q128 query block.  Quantization and route construction are outside the timed
region, so the result isolates the two native attention operator shapes.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import statistics
import sys

import torch


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evg-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=8192)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--sparsity", type=float, default=0.5)
    parser.add_argument("--warmup-cycles", type=int, default=10)
    parser.add_argument("--cycles", type=int, default=100)
    parser.add_argument("--seed", type=int, default=20260828)
    return parser.parse_args()


def summarize(samples: list[float]) -> dict[str, float]:
    ordered = sorted(samples)
    return {
        "mean_ms": statistics.fmean(samples),
        "median_ms": statistics.median(samples),
        "p10_ms": ordered[int(0.10 * (len(ordered) - 1))],
        "p90_ms": ordered[int(0.90 * (len(ordered) - 1))],
        "min_ms": min(samples),
        "max_ms": max(samples),
    }


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        raise RuntimeError("benchmark requires an SM89 GPU")
    if args.tokens <= 0 or args.tokens % 128:
        raise ValueError("tokens must be a positive multiple of 128")
    if not 0.0 <= args.sparsity < 1.0:
        raise ValueError("sparsity must be in [0, 1)")
    if args.cycles <= 0 or args.warmup_cycles < 0:
        raise ValueError("cycles must be positive and warmup-cycles non-negative")

    evg_root = args.evg_root.expanduser().resolve()
    os.environ["SPARSEVGGT_EVG_ROOT"] = str(evg_root)
    if str(evg_root) not in sys.path:
        sys.path.insert(0, str(evg_root))
    from anemoi.layers.attention.mpa.backends.sm89_k64 import (
        _load_k64_ops,
        prepare_k64_fp8_operands,
    )

    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    shape = (1, args.heads, args.tokens, 64)
    query = torch.randn(shape, device="cuda", dtype=torch.float16, generator=generator) / 4
    key = torch.randn(shape, device="cuda", dtype=torch.float16, generator=generator) / 4
    value = torch.randn(shape, device="cuda", dtype=torch.float16, generator=generator) / 4
    q128_rows = args.tokens // 128
    key_blocks = args.tokens // 64
    keep = max(1, round(key_blocks * (1.0 - args.sparsity)))
    route_scores = torch.rand(
        1, args.heads, q128_rows, key_blocks, device="cuda", generator=generator
    )
    selected128 = route_scores.topk(keep, dim=-1, sorted=False).indices.to(torch.int32)
    selected128 = torch.sort(selected128, dim=-1).values
    # EVG keeps a full K-block-capacity route tensor and reads only the first
    # ``counts`` entries.  Do not shrink the physical last dimension to top-k.
    route128 = torch.zeros(
        (1, args.heads, q128_rows, key_blocks),
        device="cuda",
        dtype=torch.int32,
    )
    route128[..., :keep] = selected128
    counts128 = torch.full(
        (1, args.heads, q128_rows), keep, device="cuda", dtype=torch.int32
    )
    route64 = route128.repeat_interleave(2, dim=-2).contiguous()
    counts64 = counts128.repeat_interleave(2, dim=-1).contiguous()
    valid = torch.full((1, key_blocks), 64, device="cuda", dtype=torch.int32)

    q8_64, k8_64, v8_64, qs64, ks64, vs64 = prepare_k64_fp8_operands(
        query, key, value, query_block=64
    )
    q8_128, k8_128, v8_128, qs128, ks128, vs128 = prepare_k64_fp8_operands(
        query, key, value, query_block=128
    )
    ops = _load_k64_ops()
    scale = 1.0 / math.sqrt(64)

    def q64():
        return ops.fp8_attention_q64(
            q8_64, k8_64, v8_64, route64, counts64,
            qs64, ks64, vs64, valid, scale,
        )

    def q128():
        return ops.fp8_attention_q128(
            q8_128, k8_128, v8_128, route128, counts128,
            qs128, ks128, vs128, valid, scale,
        )

    def timed(fn) -> float:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        output, _ = fn()
        end.record()
        end.synchronize()
        if not torch.isfinite(output).all():
            raise RuntimeError("native kernel produced non-finite output")
        return float(start.elapsed_time(end))

    for _ in range(args.warmup_cycles):
        q64()
        q128()
        q128()
        q64()
    torch.cuda.synchronize()

    output64, _ = q64()
    output128, _ = q128()
    torch.cuda.synchronize()
    output64_f = output64.float()
    output128_f = output128.float()
    relative_l2 = float(
        torch.linalg.vector_norm(output64_f - output128_f)
        / torch.linalg.vector_norm(output128_f).clamp_min(1.0e-12)
    )
    cosine = float(
        torch.nn.functional.cosine_similarity(
            output64_f.flatten(), output128_f.flatten(), dim=0
        )
    )

    samples = {"q64": [], "q128": []}
    for _ in range(args.cycles):
        samples["q64"].append(timed(q64))
        samples["q128"].append(timed(q128))
        samples["q128"].append(timed(q128))
        samples["q64"].append(timed(q64))

    summary = {name: summarize(values) for name, values in samples.items()}
    result = {
        "metadata": {
            "boundary": "evg_native_attention_only_prequantized_prerouted",
            "gpu": torch.cuda.get_device_name(),
            "tokens": args.tokens,
            "heads": args.heads,
            "head_dim": 64,
            "key_block": 64,
            "sparsity": args.sparsity,
            "kept_key_blocks_per_row": keep,
            "warmup_cycles": args.warmup_cycles,
            "cycles": args.cycles,
            "samples_per_variant": 2 * args.cycles,
            "route_contract": "Q64 rows duplicate the corresponding Q128 route",
        },
        "summary": summary,
        "derived": {
            "q64_over_q128_median_ratio": (
                summary["q64"]["median_ms"] / summary["q128"]["median_ms"]
            ),
            "q64_vs_q128_relative_l2": relative_l2,
            "q64_vs_q128_cosine": cosine,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
