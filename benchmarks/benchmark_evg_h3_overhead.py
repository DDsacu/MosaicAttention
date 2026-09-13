"""Profile the native MiniMax-H3 SM89 attention wrapper stage by stage.

This diagnostic intentionally uses synthetic Q/K/V with the production H3
per-rank geometry.  It does not require model weights and does not modify the
H3 implementation.  The goal is to distinguish the native attention kernel
from the packing, DraftMap routing, quantization, prefix attention, and output
assembly that the integrated H3 path executes around it.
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evg-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=37)
    parser.add_argument("--height", type=int, default=24)
    parser.add_argument("--width", type=int, default=42)
    parser.add_argument("--prefix-tokens", type=int, default=951)
    parser.add_argument("--heads", type=int, default=14)
    parser.add_argument("--sparsity", type=float, default=0.88)
    parser.add_argument("--fp8-ratio", type=float, default=0.8)
    parser.add_argument("--fp16-ratio", type=float, default=0.2)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=10)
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
    ordered = sorted(samples)
    return {
        "mean_ms": statistics.fmean(samples),
        "median_ms": statistics.median(samples),
        "min_ms": ordered[0],
        "max_ms": ordered[-1],
    }


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        raise RuntimeError("the MiniMax-H3 SM89 benchmark requires an SM89 CUDA GPU")
    if args.warmup < 0 or args.repeats <= 0:
        raise ValueError("warmup must be nonnegative and repeats must be positive")
    if not 0.0 <= args.sparsity < 1.0:
        raise ValueError("sparsity must be in [0, 1)")
    if not math.isclose(args.fp8_ratio + args.fp16_ratio, 1.0, abs_tol=1.0e-6):
        raise ValueError("FP8 and FP16 ratios must sum to one")

    root = args.evg_root.expanduser().resolve()
    os.environ["SPARSEVGGT_EVG_ROOT"] = str(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from anemoi.layers.attention.mpa.backends.sm89_k64 import (
        _load_k64_ops,
        assemble_h3_k64_output,
        pack_h3_k64_qkv,
        pool_compact_k64_key,
        prepare_k64_fp8_operands,
    )
    from anemoi.layers.attention.mpa.layout import materialize_ragged_2d_layout
    from anemoi.layers.attention.mpa.routing import (
        draft_probability,
        route_probability,
    )
    from anemoi.models.minimax_h3.native_k64_attention import (
        _dense_prefix_sdpa,
        _pool_query,
        sm89_ragged_h3_attention,
    )

    torch.manual_seed(args.seed)
    device = torch.device("cuda")
    video_shape = (args.frames, args.height, args.width)
    video_tokens = math.prod(video_shape)
    sequence_tokens = args.prefix_tokens + video_tokens
    qkv_shape = (1, sequence_tokens, args.heads, 128)
    q = torch.randn(qkv_shape, device=device, dtype=torch.float16) / 4
    k = torch.randn(qkv_shape, device=device, dtype=torch.float16) / 4
    v = torch.randn(qkv_shape, device=device, dtype=torch.float16) / 4

    # The layout is request-static and cached in production, so its host-side
    # construction is deliberately outside every timed boundary below.
    layout = materialize_ragged_2d_layout(
        device,
        frames=args.frames,
        height=args.height,
        width=args.width,
        logical_block=64,
        enable_anchors=True,
    )
    video_blocks = layout.counts.numel()
    video_counts = layout.counts.view(1, video_blocks).contiguous()
    prefix_blocks = math.ceil(args.prefix_tokens / 64)
    prefix_capacity = prefix_blocks * 64
    prefix_counts = torch.clamp(
        args.prefix_tokens
        - torch.arange(prefix_blocks, device=device, dtype=torch.int32) * 64,
        min=0,
        max=64,
    ).view(1, prefix_blocks)
    valid_k = torch.cat((prefix_counts, video_counts), dim=1).contiguous()

    def pack():
        return pack_h3_k64_qkv(
            q.permute(0, 2, 1, 3),
            k.permute(0, 2, 1, 3),
            v.permute(0, 2, 1, 3),
            layout.indices,
            layout.slot_valid,
            args.prefix_tokens,
        )

    q_packed, key_fp16, value_fp16 = pack()
    key_video = key_fp16[:, :, prefix_capacity:]

    def draft():
        q_pool = _pool_query(q_packed, video_counts)
        k_pool = pool_compact_k64_key(key_video, video_counts)
        return draft_probability(q_pool, k_pool)

    probability = draft()

    def route_only():
        return route_probability(
            probability,
            layout.anchors,
            anchor_count=layout.anchor_count,
            prefix_blocks=prefix_blocks,
            sparsity_ratio=args.sparsity,
            fp8_ratio=args.fp8_ratio,
            fp16_ratio=args.fp16_ratio,
        )

    route = route_only()

    def materialize_ids():
        ids = torch.zeros(
            (1, args.heads, video_blocks, prefix_blocks + video_blocks),
            device=device,
            dtype=torch.int32,
        )
        ids[..., :video_blocks] = route.block_ids
        return ids

    ids = materialize_ids()
    fp8_counts = route.fp8_counts.contiguous()
    fp16_counts = (route.fp16_counts + prefix_blocks).contiguous()

    def quantize():
        return prepare_k64_fp8_operands(q_packed, key_fp16, value_fp16)

    q8, k8, v8, q_scale, k_scale, v_scale = quantize()
    ops = _load_k64_ops()
    scale = 1.0 / math.sqrt(128)

    def native_kernel():
        return ops.mixed_attention_q64(
            q8,
            k8,
            v8,
            q_packed,
            key_fp16,
            value_fp16,
            ids,
            fp8_counts,
            ids,
            fp16_counts,
            q_scale,
            k_scale,
            v_scale,
            valid_k,
            prefix_blocks,
            scale,
        )

    video_output, _ = native_kernel()
    prefix_output = _dense_prefix_sdpa(
        q[:, : args.prefix_tokens], k, v
    )

    stages: dict[str, Callable[[], Any]] = {
        "dense_full_sdpa": lambda: _dense_prefix_sdpa(q, k, v),
        "dense_prefix_sdpa": lambda: _dense_prefix_sdpa(
            q[:, : args.prefix_tokens], k, v
        ),
        "qkv_pack": pack,
        "draft_pool_probability": draft,
        "route_topk_sort": route_only,
        "route_id_materialization": materialize_ids,
        "qk_v_quantization": quantize,
        "native_mixed_kernel": native_kernel,
        "output_assembly": lambda: assemble_h3_k64_output(
            prefix_output, video_output, layout.inverse
        ),
        "h3_attention_total": lambda: sm89_ragged_h3_attention(
            q,
            k,
            v,
            prefix_tokens=args.prefix_tokens,
            sparsity_ratio=args.sparsity,
            retained_fp8_ratio=args.fp8_ratio,
            retained_fp16_ratio=args.fp16_ratio,
            video_shape=video_shape,
            enable_anchors=True,
        ),
    }
    timings = {
        name: time_cuda(fn, warmup=args.warmup, repeats=args.repeats)
        for name, fn in stages.items()
    }
    total = timings["h3_attention_total"]["median_ms"]
    kernel = timings["native_mixed_kernel"]["median_ms"]
    dense = timings["dense_full_sdpa"]["median_ms"]
    payload = {
        "metadata": {
            "gpu": torch.cuda.get_device_name(),
            "compute_capability": list(torch.cuda.get_device_capability()),
            "torch": torch.__version__,
            "evg_root": str(root),
            "video_shape": list(video_shape),
            "video_tokens": video_tokens,
            "prefix_tokens": args.prefix_tokens,
            "sequence_tokens": sequence_tokens,
            "heads_per_rank": args.heads,
            "head_dim": 128,
            "video_blocks": video_blocks,
            "prefix_blocks": prefix_blocks,
            "sparsity": args.sparsity,
            "fp8_ratio": args.fp8_ratio,
            "fp16_ratio": args.fp16_ratio,
            "warmup": args.warmup,
            "repeats": args.repeats,
            "gpu_scope": "one Ulysses rank with production H3 sequence geometry",
        },
        "timings": timings,
        "derived": {
            "total_over_native_kernel_ms": total - kernel,
            "native_kernel_fraction_of_total": kernel / total,
            "non_native_fraction_of_total": 1.0 - kernel / total,
            "dense_over_native_kernel": dense / kernel,
            "dense_over_h3_attention_total": dense / total,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"saved {args.output.resolve()}")


if __name__ == "__main__":
    main()
