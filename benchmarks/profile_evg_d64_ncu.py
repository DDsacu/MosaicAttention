"""Single-shape EVG D64 launch used by Nsight Compute in P1."""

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
    parser.add_argument("--query-block", type=int, choices=(64, 128), required=True)
    parser.add_argument("--tokens", type=int, default=8192)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--sparsity", type=float, default=0.5)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=0)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if torch.cuda.get_device_capability() != (8, 9):
        raise RuntimeError("This profile launcher requires SM89")
    root = args.evg_root.expanduser().resolve()
    os.environ["SPARSEVGGT_EVG_ROOT"] = str(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from anemoi.layers.attention.mpa.backends.sm89_k64 import (
        _load_k64_ops,
        prepare_k64_fp8_operands,
    )

    if args.tokens % 128:
        raise ValueError("tokens must be a multiple of 128")
    if args.repeats < 0:
        raise ValueError("repeats must be non-negative")
    generator = torch.Generator(device="cuda").manual_seed(20260828)
    q = torch.randn(
        1,
        args.heads,
        args.tokens,
        64,
        device="cuda",
        dtype=torch.float16,
        generator=generator,
    ) / 4
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    q8, k8, v8, q_scale, k_scale, v_scale = prepare_k64_fp8_operands(
        q, k, v, query_block=args.query_block
    )
    q_blocks = args.tokens // args.query_block
    k_blocks = args.tokens // 64
    keep = max(1, round(k_blocks * (1.0 - args.sparsity)))
    ids = torch.arange(k_blocks, device="cuda", dtype=torch.int32)
    ids = ids.view(1, 1, 1, k_blocks).expand(
        1, args.heads, q_blocks, k_blocks
    ).contiguous()
    counts = torch.full(
        (1, args.heads, q_blocks), keep, device="cuda", dtype=torch.int32
    )
    valid = torch.full((1, k_blocks), 64, device="cuda", dtype=torch.int32)
    ops = _load_k64_ops()
    operator = (
        ops.fp8_attention_q128
        if args.query_block == 128
        else ops.fp8_attention_q64
    )

    def launch():
        output, _ = operator(
            q8,
            k8,
            v8,
            ids,
            counts,
            q_scale,
            k_scale,
            v_scale,
            valid,
            1.0 / math.sqrt(64),
        )
        return output

    for _ in range(args.warmup):
        launch()
    torch.cuda.synchronize()
    output = launch()
    torch.cuda.synchronize()
    if not torch.isfinite(output).all():
        raise RuntimeError("Non-finite EVG D64 profile output")
    print(
        f"profiled Q{args.query_block}xK64 D64, tokens={args.tokens}, "
        f"heads={args.heads}, keep={keep}/{k_blocks}"
    )
    if args.repeats:
        samples: list[float] = []
        for _ in range(args.repeats):
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            launch()
            end.record()
            end.synchronize()
            samples.append(float(start.elapsed_time(end)))
        ordered = sorted(samples)
        result = {
            "boundary": "evg_native_attention_only_prequantized_prerouted",
            "query_block": args.query_block,
            "key_block": 64,
            "head_dim": 64,
            "tokens": args.tokens,
            "heads": args.heads,
            "sparsity": args.sparsity,
            "kept_key_blocks_per_row": keep,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "mean_ms": statistics.fmean(samples),
            "median_ms": statistics.median(samples),
            "p10_ms": ordered[int(0.10 * (len(ordered) - 1))],
            "p90_ms": ordered[int(0.90 * (len(ordered) - 1))],
            "min_ms": min(samples),
            "max_ms": max(samples),
            "device": torch.cuda.get_device_name(),
        }
        print(json.dumps(result, indent=2))
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
