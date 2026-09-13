"""Evaluate VGGT depth on 7Scenes, Neural RGB-D, or DTU."""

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
from evaluation.depth_metrics import evaluate_depth
from evaluation.model_runner import add_runner_arguments, build_runner
from evaluation.preprocessing import prepare_rgbd_frames
from evaluation.rgbd_datasets import iter_dataset

DEFAULT_STRIDE = {"seven_scenes": 20, "nrgbd": 40, "dtu": 5}
SUMMARY_KEYS = (
    "abs_rel",
    "sq_rel",
    "rmse",
    "rmse_log",
    "silog",
    "delta1",
    "delta2",
    "delta3",
    "log_gradient_l1",
    "edge_precision",
    "edge_recall",
    "edge_f1",
    "frame_scale_log_std",
)


def aggregate(scene_results: dict[str, dict]) -> dict[str, float | int | None]:
    summary: dict[str, float | int | None] = {"num_scenes": len(scene_results)}
    for key in SUMMARY_KEYS:
        values = [result[key] for result in scene_results.values() if key in result]
        summary[f"mean_{key}"] = finite_float(statistics.fmean(values)) if values else None
    return summary


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="evaluation/configs/datasets.local.yaml")
    parser.add_argument("--dataset", choices=tuple(DEFAULT_STRIDE), required=True)
    parser.add_argument("--stride", type=int)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--max-scenes", type=int, default=0)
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
        f"evaluation/outputs/{args.dataset}_depth_{args.attention}_{args.sparse_backend}.json"
    )
    payload = {
        "protocol": "VGGT multi-view depth with one scene-global median scale",
        "dataset": args.dataset,
        "dataset_root": str(root),
        "seed": args.seed,
        "stride": stride,
        "max_frames": args.max_frames,
        "edge_relative_threshold": 0.05,
        "scenes": {},
        "failures": {},
    }
    if args.resume and output.is_file():
        import json

        payload = json.loads(output.read_text(encoding="utf-8"))

    runner = build_runner(args)
    if runner.config.model_family == "omega":
        runner.model.text_alignment_head = None
        runner.model.point_head = None
    else:
        runner.model.camera_head = None
        runner.model.point_head = None
        runner.model.track_head = None
    metadata = runner.metadata()
    metadata["task"] = "depth"
    payload["model"] = metadata
    scenes = list(iter_dataset(args.dataset, root, stride, args.max_frames))
    if args.max_scenes > 0:
        scenes = scenes[: args.max_scenes]
    if not scenes:
        raise RuntimeError(f"No valid {args.dataset} scenes found under {root}")

    for scene_name, records in tqdm(scenes, desc=f"{args.dataset}-depth"):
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
            predicted_depth = predictions["depth"][0].detach().float().cpu().numpy()
            metrics = evaluate_depth(predicted_depth, prepared.depths)
            metrics["inference"] = inference_stats
            payload["scenes"][scene_name] = metrics
            payload["failures"].pop(scene_name, None)
        except Exception as error:  # noqa: BLE001
            payload["failures"][scene_name] = f"{type(error).__name__}: {error}"
        payload["summary"] = aggregate(payload["scenes"])
        write_json_atomic(output, payload)

    print(payload["summary"])
    print(f"Saved: {output.resolve()}")


if __name__ == "__main__":
    main()
