from __future__ import annotations

import argparse
import statistics
from pathlib import Path

from tqdm import tqdm

from evaluation.common import (
    dataset_config,
    finite_float,
    load_yaml,
    resolved_path,
    seed_everything,
    write_json_atomic,
)
from evaluation.model_runner import (
    add_runner_arguments,
    build_runner,
)
from evaluation.preprocessing import prepare_rgbd_frames
from evaluation.reconstruction_metrics import evaluate_reconstruction
from evaluation.rgbd_datasets import iter_dataset

DEFAULT_STRIDE = {"seven_scenes": 20, "nrgbd": 40, "dtu": 5}


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate VGGT/Sparse-VGGT point reconstruction on DTU, 7Scenes, or NRGBD."
    )
    parser.add_argument("--config", default="evaluation/configs/datasets.local.yaml")
    parser.add_argument("--dataset", choices=tuple(DEFAULT_STRIDE), required=True)
    parser.add_argument("--stride", type=int, help="Frame stride; defaults to the Spann3R protocol")
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--max-scenes", type=int, default=0)
    parser.add_argument("--alignment-percentile", type=float, default=85.0)
    parser.add_argument("--metric-percentile", type=float, default=0.0)
    parser.add_argument(
        "--max-metric-points",
        type=int,
        default=0,
        help="0 keeps all points (protocol default); set a cap only for smoke tests",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--skip-normal-metrics", action="store_true")
    parser.add_argument("--metric-workers", type=int, default=-1)
    add_runner_arguments(parser)
    return parser.parse_args()


def aggregate(scene_results: dict[str, dict]) -> dict[str, float | int | None]:
    keys = (
        "accuracy",
        "accuracy_median",
        "completion",
        "completion_median",
        "chamfer",
        "completion_ratio@0.05",
        "normal_accuracy",
        "normal_accuracy_median",
        "normal_completion",
        "normal_completion_median",
    )
    summary: dict[str, float | int | None] = {"num_scenes": len(scene_results)}
    for key in keys:
        values = [result[key] for result in scene_results.values() if key in result]
        summary[f"mean_{key}"] = finite_float(statistics.fmean(values)) if values else None
    return summary


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    config = load_yaml(args.config)
    root = resolved_path(dataset_config(config, args.dataset)["root"])
    if not root.is_dir():
        raise FileNotFoundError(f"Dataset root does not exist: {root}")
    stride = args.stride or DEFAULT_STRIDE[args.dataset]
    output = args.output or Path(
        f"evaluation/outputs/{args.dataset}_{args.attention}_{args.sparse_backend}.json"
    )
    payload = {
        "protocol": "Fast3R/Spann3R reconstruction protocol adapted for VGGT",
        "dataset": args.dataset,
        "dataset_root": str(root),
        "seed": args.seed,
        "stride": stride,
        "max_frames": args.max_frames,
        "alignment_percentile": args.alignment_percentile,
        "metric_percentile": args.metric_percentile,
        "max_metric_points": args.max_metric_points,
        "scenes": {},
        "failures": {},
    }
    if args.resume and output.is_file():
        import json

        payload = json.loads(output.read_text(encoding="utf-8"))

    runner = build_runner(args)
    if runner.config.model_family == "omega":
        # Omega needs both camera and dense heads to convert depth to world points.
        runner.model.text_alignment_head = None
    else:
        runner.model.camera_head = None
        runner.model.depth_head = None
        runner.model.track_head = None
    model_metadata = runner.metadata()
    model_metadata["task"] = "point"
    payload["model"] = model_metadata
    scenes = list(iter_dataset(args.dataset, root, stride, args.max_frames))
    if args.max_scenes > 0:
        scenes = scenes[: args.max_scenes]
    if not scenes:
        raise RuntimeError(f"No valid {args.dataset} scenes found under {root}")

    for scene_index, (scene_name, records) in enumerate(tqdm(scenes, desc=args.dataset)):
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
            points = predictions["world_points"][0].detach().float().cpu().numpy()
            confidence = predictions["world_points_conf"][0].detach().float().cpu().numpy()
            metrics = evaluate_reconstruction(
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
            metrics["num_frames"] = len(records)
            metrics["inference"] = inference_stats
            payload["scenes"][scene_name] = metrics
            payload["failures"].pop(scene_name, None)
        # Preserve progress when one malformed scene fails; the exact error is
        # retained in the JSON and the evaluator proceeds to the next scene.
        except Exception as error:  # noqa: BLE001
            payload["failures"][scene_name] = f"{type(error).__name__}: {error}"
        payload["summary"] = aggregate(payload["scenes"])
        write_json_atomic(output, payload)

    print(payload["summary"])
    print(f"Saved: {output.resolve()}")


if __name__ == "__main__":
    main()
