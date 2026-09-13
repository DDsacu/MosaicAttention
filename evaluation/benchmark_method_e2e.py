"""Benchmark one VGGT method over real-image frame counts.

Run every method in a separate process because the external baselines vendor
incompatible top-level ``vggt`` packages.  The orchestration script invokes
this worker and later checks that all methods produced identical input hashes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import traceback
from pathlib import Path

from evaluation.common import write_json_atomic


DEFAULT_CHECKPOINT = Path(
    "/home/pzz/.cache/huggingface/hub/models--facebook--VGGT-1B/"
    "snapshots/860abec7937da0a4c03c41d3c269c366e82abdf9"
)
DEFAULT_SCHEDULE = Path(
    "/home/pzz/sparsevggt/results/mask_selection_p0_p3/"
    "p1_causal_schedule_50.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method",
        choices=("dense_vggt", "sparse_vggt", "fast_vggt", "ours"),
        required=True,
    )
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--frames", default="4,8,16,32,64")
    parser.add_argument(
        "--input-size",
        help="Optional model-input HxW (both dimensions must be divisible by 14).",
    )
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--schedule", type=Path, default=DEFAULT_SCHEDULE)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--fast-merging", type=int, default=0)
    parser.add_argument("--fast-merge-ratio", type=float, default=0.9)
    parser.add_argument("--fast-target-pair-sparsity", type=float)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Reuse completed frame points from a protocol-compatible output JSON.",
    )
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def input_digest(images) -> str:
    array = images.detach().cpu().contiguous().numpy()
    return hashlib.sha256(memoryview(array)).hexdigest()


def build_config(args):
    from evaluation.model_runner import RunnerConfig

    checkpoint = str(args.checkpoint.resolve())
    common = dict(checkpoint=checkpoint, device="cuda", image_resolution=512)
    if args.method == "dense_vggt":
        return RunnerConfig(attention="dense", dtype="float16", **common)
    if args.method == "sparse_vggt":
        return RunnerConfig(
            attention="sparse",
            dtype="float16",
            sparse_ratio=0.5,
            cdf_threshold=0.7,
            sparse_backend="int8_fp16_sparse",
            pool_mode="avg",
            **common,
        )
    if args.method == "fast_vggt":
        return RunnerConfig(attention="dense", dtype="bfloat16", **common)
    schedule = json.loads(args.schedule.read_text(encoding="utf-8"))
    ratios = tuple(float(value) for value in schedule["ratios"])
    return RunnerConfig(
        attention="sparse",
        dtype="float16",
        sparse_ratio=0.5,
        layer_sparse_ratios=ratios,
        sparse_backend="int8_fp16_sparse",
        pool_mode="dual_budget",
        selection_scope="all_heads_global_safe",
        token_layout="frame_major_1d",
        keep_special_blocks=True,
        **common,
    )


def build_runner(args):
    if args.method in {"sparse_vggt", "fast_vggt"}:
        from evaluation.external_baselines import install_external_runner

        install_external_runner(
            args.method,
            fast_merging=args.fast_merging,
            fast_merge_ratio=args.fast_merge_ratio,
            fast_target_pair_sparsity=args.fast_target_pair_sparsity,
        )
    from evaluation.model_runner import VGGTInferenceRunner

    return VGGTInferenceRunner(build_config(args))


def main() -> None:
    args = parse_args()
    if args.warmup < 1 or args.runs < 1:
        raise ValueError("warmup and runs must both be positive")
    frame_counts = tuple(int(value) for value in args.frames.split(","))
    if any(value <= 0 for value in frame_counts):
        raise ValueError(f"Invalid frame counts: {frame_counts}")
    input_size = None
    if args.input_size:
        input_size = tuple(int(value) for value in args.input_size.lower().split("x"))
        if len(input_size) != 2 or any(value <= 0 or value % 14 for value in input_size):
            raise ValueError("--input-size must be HxW with both values divisible by 14")
    image_exts = {".jpg", ".jpeg", ".png", ".webp"}
    paths = sorted(
        path
        for path in args.images_dir.expanduser().resolve().iterdir()
        if path.is_file() and path.suffix.lower() in image_exts
    )
    if len(paths) < min(frame_counts):
        raise RuntimeError(
            f"Only {len(paths)} images under {args.images_dir}; need {min(frame_counts)}"
        )

    runner = build_runner(args)
    fresh_payload = {
        "schema_version": 1,
        "method": args.method,
        "images_dir": str(args.images_dir.resolve()),
        "available_images": len(paths),
        "requested_frames": list(frame_counts),
        "warmup": args.warmup,
        "runs": args.runs,
        "input_size": list(input_size) if input_size else None,
        "model": runner.metadata(),
        "points": {},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    payload = fresh_payload
    if args.resume and args.output.is_file():
        previous = json.loads(args.output.read_text(encoding="utf-8"))
        protocol_keys = (
            "schema_version",
            "method",
            "images_dir",
            "available_images",
            "requested_frames",
            "warmup",
            "runs",
            "input_size",
        )
        mismatches = {
            key: (previous.get(key), fresh_payload.get(key))
            for key in protocol_keys
            if previous.get(key) != fresh_payload.get(key)
        }
        if mismatches:
            raise RuntimeError(
                "Cannot resume latency sweep with a different protocol: "
                f"{mismatches}"
            )
        payload = previous
        payload["model"] = fresh_payload["model"]
        payload.pop("completion", None)

    for frame_count in frame_counts:
        previous_point = payload["points"].get(str(frame_count))
        if previous_point is not None and previous_point.get("status") == "completed":
            print(f"Resume: keeping completed {frame_count}-frame point", flush=True)
            continue
        selected = paths[:frame_count]
        point = {
            "frames": frame_count,
            "image_paths": [str(path) for path in selected],
            "image_path_sha256": hashlib.sha256(
                "\n".join(str(path) for path in selected).encode()
            ).hexdigest(),
        }
        if len(selected) < frame_count:
            point.update(
                status="insufficient_images",
                error=f"requested {frame_count}, found {len(selected)}",
            )
            payload["points"][str(frame_count)] = point
            write_json_atomic(args.output, payload)
            break
        try:
            images = runner.load_images([str(path) for path in selected])
            if input_size is not None and tuple(images.shape[-2:]) != input_size:
                import torch.nn.functional as F

                leading = images.shape[:-3]
                channels, height, width = images.shape[-3:]
                images = F.interpolate(
                    images.reshape(-1, channels, height, width),
                    size=input_size,
                    mode="bilinear",
                    align_corners=False,
                ).reshape(*leading, channels, *input_size)
            point["input_shape"] = list(images.shape)
            point["input_dtype"] = str(images.dtype).replace("torch.", "")
            point["input_sha256"] = input_digest(images)
            for _ in range(args.warmup):
                runner.infer(images)
            samples = []
            peaks = []
            actual_sparsities = []
            last_stats = None
            for _ in range(args.runs):
                _, stats = runner.infer(images)
                last_stats = stats
                samples.append(float(stats["elapsed_ms"]))
                if stats.get("peak_memory_gib") is not None:
                    peaks.append(float(stats["peak_memory_gib"]))
                if stats.get("actual_global_sparsity") is not None:
                    actual_sparsities.append(
                        float(stats["actual_global_sparsity"])
                    )
            ordered = sorted(samples)
            p95_index = max(0, min(len(ordered) - 1, round(0.95 * len(ordered)) - 1))
            point.update(
                status="completed",
                latency_ms={
                    "values": samples,
                    "mean": statistics.fmean(samples),
                    "median": statistics.median(samples),
                    "std": statistics.pstdev(samples),
                    "min": min(samples),
                    "max": max(samples),
                    "p95": ordered[p95_index],
                },
                peak_memory_gib=max(peaks) if peaks else None,
                actual_global_sparsity=(
                    statistics.fmean(actual_sparsities)
                    if actual_sparsities
                    else None
                ),
                last_inference_stats=last_stats,
            )
        except Exception as error:  # noqa: BLE001 - preserve experiment failure.
            message = f"{type(error).__name__}: {error}"
            status = "oom" if "out of memory" in message.lower() else "failed"
            point.update(
                status=status,
                error=message,
                traceback=traceback.format_exc(),
            )
        payload["points"][str(frame_count)] = point
        write_json_atomic(args.output, payload)
        if point["status"] in {"oom", "failed", "insufficient_images"}:
            break

    statuses = [
        payload["points"][str(frame_count)]["status"]
        for frame_count in frame_counts
        if str(frame_count) in payload["points"]
    ]
    payload["completion"] = {
        "completed_points": statuses.count("completed"),
        "requested_points": len(frame_counts),
        "all_completed": statuses.count("completed") == len(frame_counts),
        "terminal_status": statuses[-1] if statuses else "not_started",
    }
    write_json_atomic(args.output, payload)
    print(json.dumps(payload["completion"], indent=2))
    print(f"Saved: {args.output.resolve()}")


if __name__ == "__main__":
    main()
