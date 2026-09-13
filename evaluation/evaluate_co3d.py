"""Feed-forward camera-pose evaluation from the official VGGT evaluation branch."""

from __future__ import annotations

import argparse
import gzip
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

QVGGGT_SEEN_CATEGORIES = (
    "apple", "backpack", "banana", "baseballbat", "baseballglove",
    "bench", "bicycle", "bottle", "bowl", "broccoli", "cake", "car",
    "carrot", "cellphone", "chair", "cup", "donut", "hairdryer",
    "handbag", "hydrant", "keyboard", "laptop", "microwave", "motorcycle",
    "mouse", "orange", "parkingmeter", "pizza", "plant", "stopsign",
    "teddybear", "toaster", "toilet", "toybus", "toyplane", "toytrain",
    "toytruck", "tv", "umbrella", "vase", "wineglass",
)

SEEN_CATEGORIES = (
    "apple",
    "backpack",
    "banana",
    "baseballbat",
    "baseballglove",
    "bench",
    "bicycle",
    "bottle",
    "bowl",
    "broccoli",
    "cake",
    "car",
    "carrot",
    "cellphone",
    "chair",
    "cup",
    "donut",
    "hairdryer",
    "handbag",
    "hydrant",
    "keyboard",
    "laptop",
    "microwave",
    "motorcycle",
    "mouse",
    "orange",
    "parkingmeter",
    "pizza",
    "plant",
    "stopsign",
    "teddybear",
    "toaster",
    "toilet",
    "toybus",
    "toyplane",
    "toytrain",
    "toytruck",
    "tv",
    "umbrella",
    "vase",
    "wineglass",
)


def pt3d_to_opencv(rotation, translation) -> np.ndarray:
    rotation = np.asarray(rotation, dtype=np.float64).copy()
    translation = np.asarray(translation, dtype=np.float64).copy()
    translation[:2] *= -1
    rotation[:, :2] *= -1
    return np.hstack((rotation.T, translation[:, None]))


def parse_args():
    parser = argparse.ArgumentParser(description="Official-style VGGT CO3Dv2 pose evaluation")
    parser.add_argument("--config", default="evaluation/configs/datasets.local.yaml")
    parser.add_argument("--categories", default="seen")
    parser.add_argument("--num-frames", type=int, default=10)
    parser.add_argument("--min-num-images", type=int, default=50)
    parser.add_argument("--fast-eval", action="store_true")
    parser.add_argument("--max-sequences", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--sample-root", type=Path)
    parser.add_argument("--sample-all-sequences", action="store_true")
    parser.add_argument("--qvggt-compatible", action="store_true", help="Use QVGGT CO3D sample test protocol.")
    parser.add_argument("--sample-set-list", default="auto")
    parser.add_argument("--sample-min-quality", type=float, default=0.5)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an interrupted output by skipping already completed categories.",
    )
    add_runner_arguments(parser)
    return parser.parse_args()


def category_summary(sequences: dict[str, dict]) -> dict:
    rotations = np.concatenate(
        [np.asarray(value["rotation_error"]) for value in sequences.values()]
    )
    translations = np.concatenate(
        [np.asarray(value["translation_error"]) for value in sequences.values()]
    )
    return summarize_pose_errors(rotations, translations)


def main() -> None:

    args = parse_args()
    seed_everything(args.seed)
    config = load_yaml(args.config)
    co3d = dataset_config(config, "co3d")
    sample_mode = args.sample_root is not None
    root = args.sample_root.expanduser().resolve() if sample_mode else resolved_path(co3d["root"])
    annotations = root if sample_mode else resolved_path(co3d["annotations"])
    if not root.is_dir() or not annotations.is_dir():
        raise FileNotFoundError(
            f"CO3D root/annotations missing: root={root}, annotations={annotations}"
        )
    if sample_mode and args.qvggt_compatible and args.categories == "seen":
        categories = QVGGGT_SEEN_CATEGORIES
    elif sample_mode and args.categories == "seen":
        categories = tuple(sorted(path.name for path in root.iterdir() if path.is_dir()))
    else:
        categories = (
            SEEN_CATEGORIES
            if args.categories == "seen"
            else tuple(part.strip() for part in args.categories.split(",") if part.strip())
        )
    output = args.output or Path(
        f"evaluation/outputs/co3d_pose_{args.attention}_{args.sparse_backend}.json"
    )
    runner = configure_camera_only(build_runner(args))
    payload = {
        "protocol": "VGGT official CO3Dv2 feed-forward pose evaluation",
        "dataset_root": str(root),
        "annotations": str(annotations),
        "seed": args.seed,
        "num_frames": args.num_frames,
        "min_num_images": args.min_num_images,
        "sample_mode": sample_mode,
        "qvggt_compatible": bool(args.qvggt_compatible),
        "sample_set_list": args.sample_set_list if sample_mode else None,
        "sample_min_quality": args.sample_min_quality if sample_mode else None,
        "use_ba": False,
        "model": {**runner.metadata(), "task": "camera"},
        "categories": {},
        "skipped": {},
    }
    if args.resume and output.is_file():
        previous = json.loads(output.read_text(encoding="utf-8"))
        for key, expected in (
            ("protocol", payload["protocol"]),
            ("dataset_root", payload["dataset_root"]),
            ("seed", payload["seed"]),
            ("num_frames", payload["num_frames"]),
        ):
            if previous.get(key) != expected:
                raise ValueError(
                    f"Cannot resume {output}: {key}={previous.get(key)!r}, expected {expected!r}"
                )
        for key in (
            "attention",
            "sparse_backend",
            "pool_mode",
            "sparse_ratio",
            "selection_scope",
            "task_policy",
            "token_layout",
            "temporal_ragged_layer_ids",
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

    for category in tqdm(categories, desc="CO3D categories"):
        if category in payload.get("categories", {}):
            continue
        annotation_path = root / category / "frame_annotations.jgz" if sample_mode else annotations / f"{category}_test.jgz"
        if not annotation_path.is_file():
            payload["skipped"][category] = "annotation missing"
            continue
        with gzip.open(annotation_path, "rt", encoding="utf-8") as handle:
            raw_annotation = json.load(handle)
        if sample_mode and args.qvggt_compatible:
            sequence_path = root / category / "sequence_annotations.jgz"
            set_lists_dir = root / category / "set_lists"
            if args.sample_set_list == "auto":
                candidates = [set_lists_dir / "set_lists_fewview_dev.json"]
                candidates += sorted(set_lists_dir.glob("set_lists_*_dev_*.json"))
                candidates += sorted(set_lists_dir.glob("set_lists_*_test_*.json"))
                set_list_path = next((candidate for candidate in candidates if candidate.is_file()), None)
            else:
                set_list_path = set_lists_dir / args.sample_set_list
            if not sequence_path.is_file() or set_list_path is None or not set_list_path.is_file():
                payload["skipped"][category] = "sample sequence annotation or set list missing"
                continue
            with gzip.open(sequence_path, "rt", encoding="utf-8") as handle:
                sequence_records = json.load(handle)
            good_sequences = {
                record["sequence_name"]
                for record in sequence_records
                if float(record.get("viewpoint_quality_score") or 0.0) > args.sample_min_quality
            }
            set_list = json.loads(set_list_path.read_text(encoding="utf-8"))
            frame_by_sequence = {}
            for frame in raw_annotation:
                frame_by_sequence.setdefault(frame["sequence_name"], {})[int(frame["frame_number"])] = frame
            annotation = {}
            for item in set_list.get("test", []):
                if not isinstance(item, list) or len(item) < 3:
                    continue
                sequence_name, frame_number, filepath = item[:3]
                if sequence_name not in good_sequences:
                    continue
                frame = frame_by_sequence.get(sequence_name, {}).get(int(frame_number))
                viewpoint = frame.get("viewpoint") if frame else None
                if viewpoint is None:
                    continue
                annotation.setdefault(sequence_name, []).append({
                    "filepath": filepath,
                    "frame_number": int(frame_number),
                    "R": viewpoint["R"],
                    "T": viewpoint["T"],
                })
            for frames in annotation.values():
                frames.sort(key=lambda frame: frame["frame_number"])
        elif sample_mode:
            annotation = {}
            for frame in raw_annotation:
                viewpoint = frame.get("viewpoint")
                filepath = frame.get("image", {}).get("path")
                if viewpoint is None or not filepath:
                    continue
                annotation.setdefault(frame["sequence_name"], []).append({
                    "filepath": filepath,
                    "frame_number": int(frame["frame_number"]),
                    "R": viewpoint["R"],
                    "T": viewpoint["T"],
                })
            for frames in annotation.values():
                frames.sort(key=lambda frame: frame["frame_number"])
        else:
            annotation = raw_annotation
        sequence_names = sorted(annotation)
        maximum = 10 if args.fast_eval else args.max_sequences
        if sample_mode and (args.sample_all_sequences or args.qvggt_compatible):
            maximum = 0
        if maximum > 0 and len(sequence_names) > maximum:
            sequence_names = stable_rng(args.seed, category).sample(sequence_names, maximum)
            sequence_names.sort()
        sequence_results = {}
        for sequence_name in tqdm(sequence_names, desc=category, leave=False):
            frames = annotation[sequence_name]
            if len(frames) < max(args.min_num_images, args.num_frames):
                continue
            if args.qvggt_compatible:
                selected = np.random.choice(len(frames), args.num_frames, replace=False).tolist()
            else:
                selected = stable_rng(args.seed, f"{category}/{sequence_name}").sample(
                    range(len(frames)), args.num_frames
                )
                selected.sort()
            image_paths = [root / frames[index]["filepath"] for index in selected]
            if not all(path.is_file() for path in image_paths):
                continue
            gt_w2c = np.stack(
                [pt3d_to_opencv(frames[index]["R"], frames[index]["T"]) for index in selected]
            )
            images = runner.load_images([str(path) for path in image_paths])
            predicted_w2c, inference_stats = infer_w2c(runner, images)
            rotation_error, translation_error = pairwise_pose_errors(predicted_w2c, gt_w2c)
            finite_prediction = bool(
                np.isfinite(rotation_error).all() and np.isfinite(translation_error).all()
            )
            if not finite_prediction:
                # Preserve failed sequences and score them as worst-case errors.
                rotation_error = np.full_like(rotation_error, 180.0, dtype=np.float64)
                translation_error = np.full_like(
                    translation_error, 180.0, dtype=np.float64
                )
            sequence_results[sequence_name] = {
                "frame_indices": selected,
                "finite_prediction": finite_prediction,
                "rotation_error": rotation_error.tolist(),
                "translation_error": translation_error.tolist(),
                "metrics": summarize_pose_errors(rotation_error, translation_error),
                "inference": inference_stats,
            }
        if sequence_results:
            payload["categories"][category] = {
                "sequences": sequence_results,
                "metrics": category_summary(sequence_results),
            }
        else:
            payload["skipped"][category] = "no valid sequences"
        category_metrics = [value["metrics"] for value in payload["categories"].values()]
        payload["summary"] = {"num_categories": len(category_metrics)}
        payload["summary"]["num_invalid_predictions"] = sum(
            not sequence.get("finite_prediction", True)
            for category_data in payload["categories"].values()
            for sequence in category_data["sequences"].values()
        )
        for threshold in (3, 5, 15, 30):
            payload["summary"][f"mean_category_auc@{threshold}"] = (
                finite_float(
                    statistics.fmean(metric[f"auc@{threshold}"] for metric in category_metrics)
                )
                if category_metrics
                else None
            )
        write_json_atomic(output, payload)
    write_json_atomic(output, payload)
    if args.concentration_output is not None:
        profile = runner.concentration_profile()
        profile["calibration"] = {
            "dataset_root": str(root),
            "sample_mode": sample_mode,
            "categories": sorted(payload["categories"]),
            "num_categories": len(payload["categories"]),
            "num_sequences": sum(
                len(category["sequences"]) for category in payload["categories"].values()
            ),
            "num_frames": args.num_frames,
            "seed": args.seed,
            "dtype": str(runner.dtype).replace("torch.", ""),
            "attention_backend": args.sparse_backend,
            "mask": "100% mask is recommended for unbiased collection",
        }
        write_json_atomic(args.concentration_output, profile)
        print(f"Saved concentration profile: {args.concentration_output.resolve()}")
    print(payload.get("summary", {}))
    print(f"Saved: {output.resolve()}")


if __name__ == "__main__":
    main()
