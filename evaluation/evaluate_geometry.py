"""Joint depth and point-reconstruction evaluation on RGB-D benchmarks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from tqdm import tqdm

from evaluation.common import (
    dataset_config,
    load_yaml,
    resolved_path,
    seed_everything,
    write_json_atomic,
)
from evaluation.depth_metrics import evaluate_depth
from evaluation.evaluate_depth import aggregate as aggregate_depth
from evaluation.evaluate_reconstruction import aggregate as aggregate_reconstruction
from evaluation.model_runner import add_runner_arguments, build_runner
from evaluation.preprocessing import prepare_rgbd_frames
from evaluation.reconstruction_metrics import evaluate_reconstruction
from evaluation.rgbd_datasets import iter_dataset

DEFAULT_STRIDE = {"seven_scenes": 20, "nrgbd": 40, "dtu": 5}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="evaluation/configs/datasets.local.yaml")
    parser.add_argument("--dataset", choices=tuple(DEFAULT_STRIDE), required=True)
    parser.add_argument("--stride", type=int)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--max-scenes", type=int, default=0)
    parser.add_argument("--alignment-percentile", type=float, default=85.0)
    parser.add_argument("--metric-percentile", type=float, default=0.0)
    parser.add_argument("--max-metric-points", type=int, default=0)
    parser.add_argument("--skip-normal-metrics", action="store_true")
    parser.add_argument("--metric-workers", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    add_runner_arguments(parser)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    config = load_yaml(args.config)
    root = resolved_path(dataset_config(config, args.dataset)["root"])
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")
    stride = args.stride or DEFAULT_STRIDE[args.dataset]
    output = args.output or Path(
        f"evaluation/outputs/{args.dataset}_geometry_{args.attention}_{args.sparse_backend}.json"
    )
    payload = {
        "protocol": {
            "depth": "one scene-global median scale",
            "reconstruction": "Fast3R/Spann3R adapted VGGT protocol",
        },
        "dataset": args.dataset,
        "dataset_root": str(root),
        "seed": args.seed,
        "stride": stride,
        "max_frames": args.max_frames,
        "alignment_percentile": args.alignment_percentile,
        "metric_percentile": args.metric_percentile,
        "max_metric_points": args.max_metric_points,
        "normal_metrics": "disabled" if args.skip_normal_metrics else "enabled",
        "metric_workers": args.metric_workers,
        "scenes": {},
        "failures": {},
    }
    previous = None
    if args.resume and output.is_file():
        previous = json.loads(output.read_text(encoding="utf-8"))
        for key in (
            "protocol",
            "dataset",
            "dataset_root",
            "seed",
            "stride",
            "max_frames",
            "alignment_percentile",
            "metric_percentile",
            "max_metric_points",
            "normal_metrics",
            "metric_workers",
        ):
            if previous.get(key) != payload.get(key):
                raise ValueError(
                    f"Cannot resume {output}: {key}={previous.get(key)!r}, "
                    f"expected {payload.get(key)!r}"
                )

    runner = build_runner(args)
    if runner.config.model_family == "omega":
        runner.model.text_alignment_head = None
    elif runner.config.model_family == "vggt":
        runner.model.camera_head = None
        runner.model.track_head = None
    metadata = runner.metadata()
    metadata["task"] = "depth+point"
    if previous is not None:
        for key in (
            "attention",
            "sparse_backend",
            "pool_mode",
            "sparse_ratio",
            "selection_scope",
            "task_policy",
            "token_layout",
            "keep_special_blocks",
        ):
            observed = previous.get("model", {}).get(key)
            expected = metadata.get(key)
            if observed != expected:
                raise ValueError(
                    f"Cannot resume {output}: model.{key}={observed!r}, "
                    f"expected {expected!r}"
                )
        payload = previous
    payload["model"] = metadata
    scenes = list(iter_dataset(args.dataset, root, stride, args.max_frames))
    if args.max_scenes > 0:
        scenes = scenes[: args.max_scenes]
    if not scenes:
        raise RuntimeError(f"No valid {args.dataset} scenes found under {root}")

    for scene_index, (scene_name, records) in enumerate(
        tqdm(scenes, desc=f"{args.dataset}-geometry")
    ):
        if scene_name in payload["scenes"]:
            continue
        try:
            prepared = prepare_rgbd_frames(
                records,
                target_size=args.image_resolution if runner.config.model_family == "omega" else 518,
                patch_size=16 if runner.config.model_family == "omega" else 14,
                balanced=runner.config.model_family == "omega" and args.image_mode == "balanced",
            )
            predictions, inference_stats = runner.infer(prepared.images)
            depth = predictions["depth"][0].detach().float().cpu().numpy()
            points = predictions["world_points"][0].detach().float().cpu().numpy()
            confidence = predictions["world_points_conf"][0].detach().float().cpu().numpy()
            depth_metrics = evaluate_depth(depth, prepared.depths)
            reconstruction_metrics = evaluate_reconstruction(
                points,
                confidence,
                prepared.depths,
                prepared.intrinsics,
                prepared.c2w,
                alignment_percentile=args.alignment_percentile,
                metric_percentile=args.metric_percentile,
                max_metric_points=args.max_metric_points,
                seed=args.seed + scene_index,
                compute_normals=not args.skip_normal_metrics,
                workers=args.metric_workers,
            )
            payload["scenes"][scene_name] = {
                "num_frames": len(records),
                "inference": inference_stats,
                "depth": depth_metrics,
                "reconstruction": reconstruction_metrics,
            }
            payload["failures"].pop(scene_name, None)
        except Exception as error:  # noqa: BLE001
            payload["failures"][scene_name] = f"{type(error).__name__}: {error}"
        payload["summary"] = {
            "depth": aggregate_depth(
                {name: result["depth"] for name, result in payload["scenes"].items()}
            ),
            "reconstruction": aggregate_reconstruction(
                {
                    name: result["reconstruction"]
                    for name, result in payload["scenes"].items()
                }
            ),
            "num_failures": len(payload["failures"]),
        }
        write_json_atomic(output, payload)

    print(payload["summary"])
    print(f"Saved: {output.resolve()}")


if __name__ == "__main__":
    main()
