"""Calibrate P1 layer sparsity from causal camera-output perturbations.

Each trial sparsifies exactly one VGGT global-attention layer while leaving the
other 23 layers on their original dense forward.  The calibration categories
default to CO3Dv2 sample categories outside the 41-category seen evaluation,
which prevents direct category overlap with the final benchmark.
"""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
from pathlib import Path

import torch

from evaluation.common import seed_everything, stable_rng, write_json_atomic
from evaluation.model_runner import RunnerConfig, VGGTInferenceRunner
from evaluation.pose_inference import configure_camera_only
from sparse_vggt import SparseAttentionConfig
from sparse_vggt.integration.vggt import (
    disable_sparse_global_attention,
    enable_sparse_global_attention,
)
from sparse_vggt.schedule import sensitivity_scores_to_ratios


DEFAULT_DISJOINT_CATEGORIES = (
    "ball",
    "book",
    "couch",
    "frisbee",
    "hotdog",
    "kite",
    "remote",
    "sandwich",
    "skateboard",
    "suitcase",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-root", type=Path, default=Path("/home/pzz/data/CO3Dv2_sample"))
    parser.add_argument("--categories", default=",".join(DEFAULT_DISJOINT_CATEGORIES))
    parser.add_argument("--num-frames", type=int, default=10)
    parser.add_argument("--max-sequences-per-category", type=int, default=1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model-family", choices=("vggt", "pi3", "da3"), default="vggt")
    parser.add_argument("--checkpoint", default="facebook/VGGT-1B")
    parser.add_argument("--pi3-root", default="/home/pzz/sparse-vggt/external/Pi3")
    parser.add_argument("--da3-root", default="/home/pzz/external/depth-anything-3")
    parser.add_argument("--dtype", choices=("float16", "bfloat16"), default="float16")
    parser.add_argument("--sparse-ratio", type=float, default=0.5)
    parser.add_argument(
        "--sparse-backend",
        choices=("fp16_sparse", "int8_fp16_sparse", "int8_fp8_sparse"),
        default="int8_fp16_sparse",
    )
    parser.add_argument("--target-mean", type=float, default=0.5)
    parser.add_argument("--minimum", type=float, default=0.3)
    parser.add_argument("--maximum", type=float, default=0.7)
    parser.add_argument("--amplitude", type=float, default=0.2)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--schedule-output", type=Path, required=True)
    return parser.parse_args()


def _calibration_sequences(
    root: Path,
    categories: tuple[str, ...],
    *,
    num_frames: int,
    maximum: int,
    seed: int,
) -> list[dict]:
    result: list[dict] = []
    for category in categories:
        annotation_path = root / category / "frame_annotations.jgz"
        if not annotation_path.is_file():
            continue
        with gzip.open(annotation_path, "rt", encoding="utf-8") as handle:
            records = json.load(handle)
        grouped: dict[str, list[dict]] = {}
        for frame in records:
            relative = frame.get("image", {}).get("path")
            if relative and (root / relative).is_file():
                grouped.setdefault(frame["sequence_name"], []).append(frame)
        valid = []
        for name, frames in sorted(grouped.items()):
            frames.sort(key=lambda row: int(row["frame_number"]))
            if len(frames) >= num_frames:
                valid.append((name, frames))
        for name, frames in valid[:maximum]:
            selected = stable_rng(seed, f"p1/{category}/{name}").sample(
                range(len(frames)), num_frames
            )
            selected.sort()
            result.append(
                {
                    "category": category,
                    "sequence": name,
                    "frame_indices": selected,
                    "paths": [str(root / frames[index]["image"]["path"]) for index in selected],
                }
            )
    if not result:
        raise RuntimeError("No valid calibration sequences were found")
    return result


def _relative_l2(reference: torch.Tensor, candidate: torch.Tensor) -> float:
    difference = (candidate.float() - reference.float()).norm()
    denominator = reference.float().norm().clamp_min(1e-12)
    return float((difference / denominator).item())


def _camera_target(model_family: str, predictions: dict) -> torch.Tensor:
    if model_family == "pi3":
        return predictions["camera_poses"]
    if model_family == "da3":
        return predictions["extrinsics"]
    return predictions["pose_enc"]


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    root = args.sample_root.expanduser().resolve()
    categories = tuple(value.strip() for value in args.categories.split(",") if value.strip())
    sequences = _calibration_sequences(
        root,
        categories,
        num_frames=args.num_frames,
        maximum=args.max_sequences_per_category,
        seed=args.seed,
    )

    runner = configure_camera_only(
        VGGTInferenceRunner(
            RunnerConfig(
                model_family=args.model_family,
                checkpoint=args.checkpoint,
                pi3_root=args.pi3_root,
                da3_root=args.da3_root,
                attention="dense",
                dtype=args.dtype,
                device="cuda",
            )
        )
    )
    loaded = [(row, runner.load_images(row["paths"])) for row in sequences]
    dense_pose: dict[str, torch.Tensor] = {}
    for row, images in loaded:
        predictions, _ = runner.infer(images)
        dense_pose[f"{row['category']}/{row['sequence']}"] = _camera_target(
            args.model_family, predictions
        ).detach().cpu()

    layer_rows = []
    sparse_target = runner.sparse_target()
    num_layers = len(runner.global_blocks())
    try:
        for layer_id in range(num_layers):
            disable_sparse_global_attention(sparse_target)
            sparse_config = SparseAttentionConfig(
                sparse_ratio=args.sparse_ratio,
                pool_mode="dual_budget",
                task_policy="none",
                backend=args.sparse_backend,
                sparse_layer_ids=(layer_id,),
                num_special_tokens=runner.special_tokens_per_frame,
            )
            runner.sparse_runtime = enable_sparse_global_attention(
                sparse_target, config=sparse_config
            )
            errors = []
            for row, images in loaded:
                predictions, _ = runner.infer(images)
                key = f"{row['category']}/{row['sequence']}"
                errors.append(
                    _relative_l2(
                        dense_pose[key],
                        _camera_target(args.model_family, predictions).detach().cpu(),
                    )
                )
            layer_rows.append(
                {
                    "layer_id": layer_id,
                    "num_samples": len(errors),
                    "sensitivity_score": statistics.fmean(errors),
                    "median_relative_pose_l2": statistics.median(errors),
                    "max_relative_pose_l2": max(errors),
                    "per_sequence_relative_pose_l2": {
                        f"{row['category']}/{row['sequence']}": error
                        for (row, _), error in zip(loaded, errors)
                    },
                }
            )
            print(
                f"layer {layer_id:02d}: mean relative pose L2 "
                f"{layer_rows[-1]['sensitivity_score']:.6f}",
                flush=True,
            )
    finally:
        disable_sparse_global_attention(sparse_target)
        runner.sparse_runtime = None

    profile = {
        "schema_version": 1,
        "source": "single_global_layer_sparse_causal_pose_perturbation",
        "single_layer_sparse_ratio": args.sparse_ratio,
        "selector": "dual_budget",
        "backend": args.sparse_backend,
        "dtype": args.dtype,
        "model_family": args.model_family,
        "checkpoint": args.checkpoint,
        "calibration": {
            "root": str(root),
            "categories": categories,
            "category_disjoint_from_co3d_seen": set(categories).isdisjoint(
                {
                    "apple", "backpack", "banana", "baseballbat", "baseballglove", "bench",
                    "bicycle", "bottle", "bowl", "broccoli", "cake", "car", "carrot",
                    "cellphone", "chair", "cup", "donut", "hairdryer", "handbag", "hydrant",
                    "keyboard", "laptop", "microwave", "motorcycle", "mouse", "orange",
                    "parkingmeter", "pizza", "plant", "stopsign", "teddybear", "toaster",
                    "toilet", "toybus", "toyplane", "toytrain", "toytruck", "tv", "umbrella",
                    "vase", "wineglass",
                }
            ),
            "num_sequences": len(sequences),
            "num_frames": args.num_frames,
            "seed": args.seed,
            "sequences": [
                {key: value for key, value in row.items() if key != "paths"} for row in sequences
            ],
        },
        "layers": layer_rows,
    }
    write_json_atomic(args.output, profile)

    scores = tuple(row["sensitivity_score"] for row in layer_rows)
    ratios = sensitivity_scores_to_ratios(
        scores,
        target_mean=args.target_mean,
        minimum=args.minimum,
        maximum=args.maximum,
        amplitude=args.amplitude,
    )
    schedule = {
        "schema_version": 1,
        "source_profile": str(args.output.resolve()),
        "mapping": "higher causal pose sensitivity -> lower sparsity",
        "target_mean": args.target_mean,
        "minimum": args.minimum,
        "maximum": args.maximum,
        "amplitude": args.amplitude,
        "ratios": list(ratios),
        "layers": [
            {
                "layer_id": row["layer_id"],
                "sensitivity_score": row["sensitivity_score"],
                "sparse_ratio": ratios[row["layer_id"]],
            }
            for row in layer_rows
        ],
    }
    write_json_atomic(args.schedule_output, schedule)
    print(f"Saved sensitivity profile: {args.output.resolve()}")
    print(f"Saved causal schedule: {args.schedule_output.resolve()}")


if __name__ == "__main__":
    main()
