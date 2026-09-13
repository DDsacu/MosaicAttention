"""ABBA replay of P0, P1, and Sparge on exact 24-layer VGGT masks."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Callable

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from sparse_vggt.backends import run_sparse_backend
from sparse_vggt.backends.evg_d64 import pad_qkv_for_evg, resolve_absolute_route
from sparse_vggt.runtime import SparseAttentionRuntime


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--evg-root", type=Path, required=True)
    parser.add_argument("--mask-bundle", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--warmup-cycles", type=int, default=3)
    parser.add_argument("--cycles", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20260828)
    return parser.parse_args()


def summarize(values: list[float]) -> dict[str, float]:
    ordered = sorted(values)
    return {
        "mean_ms": statistics.fmean(values),
        "median_ms": statistics.median(values),
        "p10_ms": ordered[max(0, round(0.10 * (len(ordered) - 1)))],
        "p90_ms": ordered[min(len(ordered) - 1, round(0.90 * (len(ordered) - 1)))],
        "min_ms": ordered[0],
        "max_ms": ordered[-1],
    }


def timed(fn: Callable[[], torch.Tensor]) -> float:
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    start.record()
    output = fn()
    end.record()
    end.synchronize()
    if not torch.isfinite(output).all():
        raise RuntimeError("Non-finite attention output during ABBA replay")
    return float(start.elapsed_time(end))


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        raise RuntimeError("ABBA benchmark requires an SM89 GPU")
    root = args.evg_root.expanduser().resolve()
    import os

    os.environ["SPARSEVGGT_EVG_ROOT"] = str(root)
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from anemoi.layers.attention.mpa.backends.sm89_k64 import (
        _load_k64_ops,
        prepare_k64_fp8_operands,
    )

    bundle = torch.load(args.mask_bundle, map_location="cpu")
    if bundle.get("format") != "sparsevggt_evg_p1_mask_bundle_v1":
        raise ValueError("Unsupported mask bundle")
    masks = [bundle["masks"][layer].to("cuda") for layer in range(24)]
    batch, heads, query_blocks, key_blocks = masks[0].shape
    if batch != 1 or heads != 16:
        raise ValueError(f"Expected VGGT B=1,H=16 masks, got {masks[0].shape}")
    frames = int(bundle["metadata"]["num_frames"])
    height = int(bundle["metadata"]["processed_height"])
    width = int(bundle["metadata"]["processed_width"])
    if height % 14 or width % 14:
        raise ValueError("Captured VGGT input resolution must be patch-size aligned")
    patches_per_frame = (height // 14) * (width // 14)
    query_tokens = frames * patches_per_frame
    # Five special K/V tokens are appended per frame in the stable adapter.
    key_tokens = query_tokens + frames * 5
    if math.ceil(query_tokens / 128) != query_blocks:
        raise ValueError("Mask Q geometry does not match the captured frame count")
    if math.ceil(key_tokens / 64) != key_blocks:
        raise ValueError("Mask K geometry does not match the captured frame count")

    generator = torch.Generator(device="cuda").manual_seed(args.seed)
    q = torch.randn(
        (1, heads, query_tokens, 64),
        device="cuda",
        dtype=torch.float16,
        generator=generator,
    ) / 4
    k = torch.randn(
        (1, heads, key_tokens, 64),
        device="cuda",
        dtype=torch.float16,
        generator=generator,
    ) / 4
    v = torch.randn_like(k)

    p0_runtime = SparseAttentionRuntime(backend="evg_d64_int8_fp8_sparse")
    p1_runtime = SparseAttentionRuntime(backend="evg_d64_int8_fp8_sparse")
    sparge_runtime = SparseAttentionRuntime(backend="int8_fp8_sparse")
    padded_q, padded_k, padded_v, valid_k, _ = pad_qkv_for_evg(
        q, k, v, runtime=p0_runtime
    )
    routes = [
        resolve_absolute_route(mask, layer_id=layer, runtime=p0_runtime)
        for layer, mask in enumerate(masks)
    ]
    # Prime P1/Sparge per-layer route/LUT caches and all JIT kernels.
    for layer, mask in enumerate(masks):
        run_sparse_backend(
            q, k, v, mask, backend=p1_runtime.backend, layer_id=layer, runtime=p1_runtime
        )
        run_sparse_backend(
            q,
            k,
            v,
            mask,
            backend=sparge_runtime.backend,
            layer_id=layer,
            runtime=sparge_runtime,
        )
    ops = _load_k64_ops()
    scale = 1.0 / math.sqrt(64)

    def p0(layer: int) -> torch.Tensor:
        route, counts = routes[layer]
        current_q, current_k, current_v, current_valid_k, _ = pad_qkv_for_evg(
            q, k, v, runtime=p0_runtime
        )
        q8, k8, v8, q_scale, k_scale, v_scale = prepare_k64_fp8_operands(
            current_q, current_k, current_v, query_block=128
        )
        output, _ = ops.fp8_attention_q128(
            q8,
            k8,
            v8,
            route,
            counts,
            q_scale,
            k_scale,
            v_scale,
            current_valid_k,
            scale,
        )
        return output[..., :query_tokens, :]

    def p1(layer: int) -> torch.Tensor:
        return run_sparse_backend(
            q,
            k,
            v,
            masks[layer],
            backend=p1_runtime.backend,
            layer_id=layer,
            runtime=p1_runtime,
        )

    def sparge(layer: int) -> torch.Tensor:
        return run_sparse_backend(
            q,
            k,
            v,
            masks[layer],
            backend=sparge_runtime.backend,
            layer_id=layer,
            runtime=sparge_runtime,
        )

    for _ in range(args.warmup_cycles):
        for layer in range(24):
            p0(layer)
            p1(layer)
            sparge(layer)
    torch.cuda.synchronize()

    samples: dict[str, list[float]] = {"p0": [], "p1": [], "sparge": []}
    by_layer: dict[str, dict[int, list[float]]] = {
        name: {layer: [] for layer in range(24)} for name in samples
    }
    for cycle in range(args.cycles):
        for layer in range(24):
            # Alternate A-B-B-A direction every cycle to cancel monotonic clock drift.
            order = (
                (("p0", p0), ("p1", p1), ("sparge", sparge), ("p1", p1), ("p0", p0))
                if cycle % 2 == 0
                else (("p1", p1), ("p0", p0), ("sparge", sparge), ("p0", p0), ("p1", p1))
            )
            for name, fn in order:
                elapsed = timed(lambda selected=fn, index=layer: selected(index))
                samples[name].append(elapsed)
                by_layer[name][layer].append(elapsed)

    summaries = {name: summarize(values) for name, values in samples.items()}
    payload = {
        "metadata": {
            **bundle["metadata"],
            "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "warmup_cycles": args.warmup_cycles,
            "cycles": args.cycles,
            "sample_counts": {name: len(values) for name, values in samples.items()},
            "protocol": "24 captured masks, alternating ABBA replay, CUDA events",
        },
        "summary": summaries,
        "derived": {
            "p1_over_p0": summaries["p1"]["median_ms"] / summaries["p0"]["median_ms"],
            "p1_over_sparge": summaries["p1"]["median_ms"]
            / summaries["sparge"]["median_ms"],
            "p1_saved_vs_p0_ms": summaries["p0"]["median_ms"]
            - summaries["p1"]["median_ms"],
        },
        "per_layer": {
            name: {str(layer): summarize(values) for layer, values in layers.items()}
            for name, layers in by_layer.items()
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload["summary"], indent=2))
    print(json.dumps(payload["derived"], indent=2))
    print(f"saved {args.output.resolve()}")


if __name__ == "__main__":
    main()
