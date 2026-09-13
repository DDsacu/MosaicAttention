"""Capture the exact 24 SparseVGGT global-attention masks for P1 replay.

This utility is intentionally separate from evaluation.  It runs the stable
FP16 sparse backend once, copies only the boolean block masks to CPU, and does
not alter the model, selector, or EVG routing contract.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.model_runner import RunnerConfig, VGGTInferenceRunner


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", nargs="+", type=Path, required=True)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", default="facebook/VGGT-1B")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    schedule = json.loads(args.schedule.read_text(encoding="utf-8"))
    ratios = tuple(float(value) for value in schedule["ratios"])
    if len(ratios) != 24:
        raise ValueError(f"Expected a 24-layer schedule, got {len(ratios)}")
    missing = [str(path) for path in args.images if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing input images: {missing[:3]}")

    runner = VGGTInferenceRunner(
        RunnerConfig(
            checkpoint=args.checkpoint,
            attention="sparse",
            sparse_backend="fp16_sparse",
            sparse_ratio=0.5,
            layer_sparse_ratios=ratios,
            pool_mode="dual_budget",
            selection_scope="all_heads_global_safe",
            token_layout="frame_major_1d",
            dtype="float16",
        )
    )
    assert runner.sparse_runtime is not None
    runner.sparse_runtime.set_mask_mode("capture")
    images = runner.load_images([str(path.resolve()) for path in args.images])
    _, stats = runner.infer(images)
    masks = {
        int(layer): mask.detach().to(device="cpu", dtype=torch.bool).contiguous()
        for layer, mask in sorted(runner.sparse_runtime.block_masks.items())
    }
    if tuple(masks) != tuple(range(24)):
        raise RuntimeError(f"Expected masks for layers 0..23, got {tuple(masks)}")
    shapes = {tuple(mask.shape) for mask in masks.values()}
    if len(shapes) != 1:
        raise RuntimeError(f"Global layers produced different mask shapes: {shapes}")
    payload = {
        "format": "sparsevggt_evg_p1_mask_bundle_v1",
        "metadata": {
            "image_paths": [str(path.resolve()) for path in args.images],
            "num_frames": len(args.images),
            "processed_height": int(images.shape[-2]),
            "processed_width": int(images.shape[-1]),
            "mask_shape": list(next(iter(shapes))),
            "layer_sparse_ratios": list(ratios),
            "actual_global_sparsity": stats.get("actual_global_sparsity"),
            "pool_mode": "dual_budget",
            "selection_scope": "all_heads_global_safe",
            "token_layout": "frame_major_1d",
        },
        "masks": masks,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    print(json.dumps(payload["metadata"], indent=2))
    print(f"saved {args.output.resolve()}")


if __name__ == "__main__":
    main()
