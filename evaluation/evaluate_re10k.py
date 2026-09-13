"""RealEstate10K camera-pose evaluation using the public Fast3R split."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np
from tqdm import tqdm

from evaluation.common import (
    dataset_config,
    finite_float,
    load_yaml,
    resolved_path,
    seed_everything,
    stable_rng,
    write_json_atomic,
)
from evaluation.model_runner import (
    add_runner_arguments,
    build_runner,
)
from evaluation.pose_inference import configure_camera_only, infer_w2c
from evaluation.pose_metrics import pairwise_pose_errors, summarize_pose_errors

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")


def parse_metadata(path: Path) -> tuple[str, dict[str, np.ndarray]]:
    lines = path.read_text(encoding="utf-8").splitlines()
    if len(lines) < 2:
        return "", {}
    poses = {}
    for line in lines[1:]:
        columns = line.split()
        if len(columns) < 19:
            continue
        poses[columns[0]] = np.array(columns[7:19], dtype=np.float64).reshape(3, 4)
    return lines[0].strip(), poses


def find_image(frame_dir: Path, timestamp: str) -> Path | None:
    for extension in IMAGE_EXTENSIONS:
        path = frame_dir / f"{timestamp}{extension}"
        if path.is_file():
            return path
    return None


def parse_args():
    parser = argparse.ArgumentParser(description="VGGT pose evaluation on RealEstate10K")
    parser.add_argument("--config", default="evaluation/configs/datasets.local.yaml")
    parser.add_argument("--num-frames", type=int, default=10)
    parser.add_argument("--max-scenes", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume", action="store_true")
    add_runner_arguments(parser)
    return parser.parse_args()


def main() -> None:

    args = parse_args()
    seed_everything(args.seed)
    config = load_yaml(args.config)
    re10k = dataset_config(config, "realestate10k")
    metadata_root = resolved_path(re10k["metadata_test"])
    frames_root = resolved_path(re10k["frames_test"])
    split_path = resolved_path(re10k["split"])
    for path in (metadata_root, frames_root):
        if not path.is_dir():
            raise FileNotFoundError(path)
    if not split_path.is_file():
        raise FileNotFoundError(
            f"{split_path} is missing; run `python -m evaluation.prepare fetch-assets`."
        )
    scene_names = [line.strip() for line in split_path.read_text().splitlines() if line.strip()]
    if args.max_scenes > 0:
        scene_names = scene_names[: args.max_scenes]
    output = args.output or Path(
        f"evaluation/outputs/re10k_pose_{args.attention}_{args.sparse_backend}.json"
    )
    runner = configure_camera_only(build_runner(args))
    payload = {
        "protocol": "Fast3R RealEstate10K split with direct VGGT camera-head poses",
        "metadata_root": str(metadata_root),
        "frames_root": str(frames_root),
        "split": str(split_path),
        "seed": args.seed,
        "num_frames": args.num_frames,
        "model": {**runner.metadata(), "task": "camera"},
        "scenes": {},
        "skipped": {},
    }
    if args.resume and output.is_file():
        previous = json.loads(output.read_text(encoding="utf-8"))
        for key, expected in (
            ("protocol", payload["protocol"]),
            ("frames_root", payload["frames_root"]),
            ("seed", payload["seed"]),
            ("num_frames", payload["num_frames"]),
        ):
            if previous.get(key) != expected:
                raise ValueError(
                    f"Cannot resume {output}: {key}={previous.get(key)!r}, "
                    f"expected {expected!r}"
                )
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
            expected = payload["model"].get(key)
            if observed != expected:
                raise ValueError(
                    f"Cannot resume {output}: model.{key}={observed!r}, "
                    f"expected {expected!r}"
                )
        payload = previous
    all_rotation = [
        np.asarray(value["rotation_error"]) for value in payload["scenes"].values()
    ]
    all_translation = [
        np.asarray(value["translation_error"]) for value in payload["scenes"].values()
    ]
    for scene_name in tqdm(scene_names, desc="RealEstate10K"):
        if scene_name in payload["scenes"] or scene_name in payload["skipped"]:
            continue
        metadata_path = metadata_root / f"{scene_name}.txt"
        frame_dir = frames_root / scene_name
        if not metadata_path.is_file() or not frame_dir.is_dir():
            payload["skipped"][scene_name] = "metadata or frame directory missing"
            continue
        _, poses = parse_metadata(metadata_path)
        available = [(timestamp, find_image(frame_dir, timestamp)) for timestamp in poses]
        available = [(timestamp, path) for timestamp, path in available if path is not None]
        if len(available) < args.num_frames:
            payload["skipped"][scene_name] = f"only {len(available)} usable frames"
            continue
        selected = stable_rng(args.seed, scene_name).sample(available, args.num_frames)
        selected.sort(key=lambda item: int(item[0]))
        timestamps = [item[0] for item in selected]
        images = runner.load_images([str(item[1]) for item in selected])
        gt_w2c = np.stack([poses[timestamp] for timestamp in timestamps])
        predicted_w2c, inference_stats = infer_w2c(runner, images)
        rotation_error, translation_error = pairwise_pose_errors(predicted_w2c, gt_w2c)
        all_rotation.append(rotation_error)
        all_translation.append(translation_error)
        payload["scenes"][scene_name] = {
            "timestamps": timestamps,
            "rotation_error": rotation_error.tolist(),
            "translation_error": translation_error.tolist(),
            "metrics": summarize_pose_errors(rotation_error, translation_error),
            "inference": inference_stats,
        }
        scene_metrics = [value["metrics"] for value in payload["scenes"].values()]
        global_metrics = summarize_pose_errors(
            np.concatenate(all_rotation), np.concatenate(all_translation)
        )
        payload["summary"] = {
            "num_requested_scenes": len(scene_names),
            "num_evaluated_scenes": len(scene_metrics),
            "num_skipped_scenes": len(payload["skipped"]),
            "global_pairs": global_metrics,
            "scene_mean": {
                f"auc@{threshold}": finite_float(
                    statistics.fmean(metric[f"auc@{threshold}"] for metric in scene_metrics)
                )
                for threshold in (3, 5, 15, 30)
            },
        }
        write_json_atomic(output, payload)
    if "summary" not in payload:
        payload["summary"] = {
            "num_requested_scenes": len(scene_names),
            "num_evaluated_scenes": 0,
            "num_skipped_scenes": len(payload["skipped"]),
            "global_pairs": None,
            "scene_mean": None,
        }
    # A split may end with skipped scenes, after the last metric-triggered save.
    payload["summary"]["num_requested_scenes"] = len(scene_names)
    payload["summary"]["num_evaluated_scenes"] = len(payload["scenes"])
    payload["summary"]["num_skipped_scenes"] = len(payload["skipped"])
    write_json_atomic(output, payload)
    print(payload.get("summary", {}))
    print(f"Saved: {output.resolve()}")


if __name__ == "__main__":
    main()
