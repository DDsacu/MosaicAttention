"""Probe whether avg/max/dual visual inference fits at one frame count."""

from __future__ import annotations

import argparse
from argparse import Namespace
from pathlib import Path

from evaluation.run_visual_frame_sweep import ordered_images, uniform_sample
from evaluation.run_visual_inference import (
    benchmark_method,
    configure_method,
    load_model,
    resolve_dtype,
    resolve_methods,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--checkpoint", default="facebook/VGGT-1B")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("auto", "float16", "bfloat16"), default="auto")
    parser.add_argument("--backend", default="fp16_sparse")
    parser.add_argument("--sparse-ratio", type=float, default=0.5)
    parser.add_argument("--preprocess-mode", choices=("crop", "pad"), default="crop")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    all_images = ordered_images(args.image_dir)
    window = all_images[args.start_index : args.start_index + args.frames]
    if len(window) != args.frames:
        raise ValueError("Not enough frames after --start-index")
    selected = uniform_sample(window, args.frames)

    import torch

    from vggt.utils.load_fn import load_and_preprocess_images

    images = load_and_preprocess_images(
        [str(path) for path in selected], mode=args.preprocess_mode
    ).to(args.device)
    dtype = resolve_dtype(args.dtype, args.device)
    model = load_model(args.checkpoint, args.device)
    config = Namespace(
        sparse_ratio=args.sparse_ratio,
        task_policy="none",
        selection_scope="row",
        token_layout="frame_major_1d",
        backend=args.backend,
    )
    for method in resolve_methods(["avg", "max", "dual"]):
        configure_method(model, method, config)
        prediction, stats = benchmark_method(
            model,
            images,
            device=args.device,
            dtype=dtype,
            warmup=0,
            repeats=1,
        )
        del prediction
        print(
            f"FIT frames={args.frames} method={method.code} "
            f"latency_ms={stats['latency_ms']:.3f} "
            f"peak_memory_gib={stats['peak_memory_gib']:.3f}",
            flush=True,
        )
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
