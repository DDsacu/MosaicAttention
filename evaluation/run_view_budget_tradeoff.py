"""Compare more sparse views with fewer dense views on shared CO3Dv2 frames.

The primary metric always uses the same uniformly sampled ``subset_frames``.
For a 100-frame run, predictions are sliced back to those shared 50 frames,
so extra context is the only accuracy variable.  Each configuration records
theoretical global-attention work, measured E2E latency, and peak memory.
"""

from __future__ import annotations

import argparse
import gc
import json
import statistics
from pathlib import Path

from evaluation.common import seed_everything, write_json_atomic
from evaluation.model_runner import RunnerConfig, VGGTInferenceRunner
from evaluation.pose_inference import configure_camera_only, infer_w2c
from evaluation.pose_metrics import pairwise_pose_errors, summarize_pose_errors
from evaluation.view_overlap import (
    ground_truth_w2c,
    load_local_sequences,
    pose_affinity,
    sequence_affinity_score,
    uniform_indices,
)

RUNS = {
    "dense50": {"frames": "subset", "attention": "dense", "sparse_ratio": 0.0},
    "sparse100_50": {"frames": "all", "attention": "sparse", "sparse_ratio": 0.5},
    "sparse100_75": {"frames": "all", "attention": "sparse", "sparse_ratio": 0.75},
    "dense100": {"frames": "all", "attention": "dense", "sparse_ratio": 0.0},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-root", type=Path, default=Path("/home/pzz/data/CO3Dv2_sample"))
    parser.add_argument("--categories", default="auto")
    parser.add_argument("--sequence")
    parser.add_argument("--max-sequences", type=int, default=1)
    parser.add_argument("--all-frames", type=int, default=100)
    parser.add_argument("--subset-frames", type=int, default=50)
    parser.add_argument("--runs", default="dense50,sparse100_50,sparse100_75")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument(
        "--warmup-runs",
        type=int,
        default=1,
        help="Untimed full-shape warm-ups per configuration before measurement.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", default="facebook/VGGT-1B")
    parser.add_argument("--sparse-backend", default="int8_fp16_sparse")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--protocol-only",
        action="store_true",
        help="Write frame selections and theoretical work without loading VGGT.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/view_budget_tradeoff/view_budget_tradeoff.json"),
    )
    return parser.parse_args()


def _runner_config(args: argparse.Namespace, run_name: str) -> RunnerConfig:
    specification = RUNS[run_name]
    if specification["attention"] == "dense":
        return RunnerConfig(
            checkpoint=args.checkpoint,
            attention="dense",
            dtype="float16",
            device="cuda",
        )
    ratio = float(specification["sparse_ratio"])
    return RunnerConfig(
        checkpoint=args.checkpoint,
        attention="sparse",
        dtype="float16",
        device="cuda",
        sparse_ratio=ratio,
        layer_sparse_ratios=(ratio,) * 24,
        sparse_backend=args.sparse_backend,
        pool_mode="dual_budget",
        selection_scope="all_heads_global_safe",
        token_layout="frame_major_1d",
        profile=True,
    )


def _aggregate_stats(rows: list[dict]) -> dict:
    elapsed = [float(row["elapsed_ms"]) for row in rows]
    peak = [float(row["peak_memory_gib"]) for row in rows if "peak_memory_gib" in row]
    result = {
        "repeats": len(rows),
        "elapsed_mean_ms": statistics.fmean(elapsed),
        "elapsed_median_ms": statistics.median(elapsed),
        "elapsed_samples_ms": elapsed,
    }
    if peak:
        result["peak_memory_max_gib"] = max(peak)
    for key in ("actual_global_sparsity", "mean_layer_sparsity"):
        values = [float(row[key]) for row in rows if row.get(key) is not None]
        if values:
            result[key] = statistics.fmean(values)
    profile_rows = [event for row in rows for event in row.get("profile", ())]
    if profile_rows:
        stages: dict[str, list[float]] = {}
        for event in profile_rows:
            stages.setdefault(event["stage"], []).append(float(event["latency_ms"]))
        result["profile_mean_ms_per_inference"] = {
            stage: sum(values) / len(rows) for stage, values in sorted(stages.items())
        }
    return result


def _summarize(payload: dict) -> dict:
    result = {}
    for run_name, run in payload["runs"].items():
        completed = [row for row in run["sequences"] if row.get("status") == "ok"]
        if not completed:
            result[run_name] = {"completed_sequences": 0}
            continue
        summary = {"completed_sequences": len(completed)}
        for threshold in (3, 5, 15, 30):
            summary[f"mean_common_auc@{threshold}"] = statistics.fmean(
                row["common_metrics"][f"auc@{threshold}"] for row in completed
            )
        summary["mean_elapsed_ms"] = statistics.fmean(
            row["inference"]["elapsed_mean_ms"] for row in completed
        )
        summary["mean_peak_memory_gib"] = statistics.fmean(
            row["inference"].get("peak_memory_max_gib", 0.0) for row in completed
        )
        summary["theoretical_attention_work_vs_dense_subset"] = run[
            "theoretical_attention_work_vs_dense_subset"
        ]
        result[run_name] = summary
    return result


def main() -> None:
    args = parse_args()
    if not 1 <= args.subset_frames <= args.all_frames:
        raise ValueError("Require 1 <= subset_frames <= all_frames")
    if args.repeats <= 0:
        raise ValueError("repeats must be positive")
    if args.warmup_runs < 0:
        raise ValueError("warmup-runs must be non-negative")
    run_names = tuple(item.strip() for item in args.runs.split(",") if item.strip())
    unknown = sorted(set(run_names) - set(RUNS))
    if unknown:
        raise ValueError(f"Unknown runs: {unknown}; choose from {sorted(RUNS)}")
    seed_everything(args.seed)
    categories = (
        None
        if args.categories == "auto"
        else tuple(item.strip() for item in args.categories.split(",") if item.strip())
    )
    sequences = load_local_sequences(args.sample_root, categories)
    candidates = [
        (key, records)
        for key, records in sorted(sequences.items())
        if len(records) >= args.all_frames and (args.sequence is None or key[1] == args.sequence)
    ]
    if args.max_sequences > 0:
        candidates = candidates[: args.max_sequences]
    if not candidates:
        raise RuntimeError("No local sequence satisfies the requested all-frame count")

    payload = {
        "schema_version": 1,
        "experiment": "more sparse views versus fewer dense views",
        "primary_protocol": "pose AUC on identical uniform subset frames",
        "sample_root": str(args.sample_root.expanduser().resolve()),
        "all_frames": args.all_frames,
        "subset_frames": args.subset_frames,
        "warmup_runs": args.warmup_runs,
        "seed": args.seed,
        "runs": {},
    }
    if args.resume and args.output.is_file():
        previous = json.loads(args.output.read_text(encoding="utf-8"))
        for key in ("sample_root", "all_frames", "subset_frames", "warmup_runs", "seed"):
            if previous.get(key) != payload[key]:
                raise ValueError(f"Cannot resume: {key} differs")
        payload = previous

    sequence_protocols = []
    for (category, sequence), records in candidates:
        all_source_indices = uniform_indices(len(records), args.all_frames)
        all_records = [records[index] for index in all_source_indices]
        shared_positions = uniform_indices(args.all_frames, args.subset_frames)
        shared_records = [all_records[index] for index in shared_positions]
        sequence_protocols.append(
            {
                "category": category,
                "sequence": sequence,
                "source_frame_count": len(records),
                "all_source_indices": all_source_indices,
                "all_frame_numbers": [record.frame_number for record in all_records],
                "shared_positions_in_all": shared_positions,
                "shared_frame_numbers": [record.frame_number for record in shared_records],
                "all_records": all_records,
                "shared_records": shared_records,
                "sequence_affinity_all": sequence_affinity_score(pose_affinity(all_records)),
                "sequence_affinity_shared": sequence_affinity_score(pose_affinity(shared_records)),
            }
        )

    payload["sequence_protocols"] = [
        {
            key: value
            for key, value in protocol.items()
            if key not in ("all_records", "shared_records")
        }
        for protocol in sequence_protocols
    ]
    if args.protocol_only:
        payload["theoretical_runs"] = {
            run_name: {
                "input_frames": (
                    args.subset_frames if RUNS[run_name]["frames"] == "subset" else args.all_frames
                ),
                "sparse_ratio": RUNS[run_name]["sparse_ratio"],
                "attention_work_vs_dense_subset": (
                    (1.0 - RUNS[run_name]["sparse_ratio"])
                    * (
                        args.subset_frames
                        if RUNS[run_name]["frames"] == "subset"
                        else args.all_frames
                    )
                    ** 2
                    / args.subset_frames**2
                ),
            }
            for run_name in run_names
        }
        write_json_atomic(args.output, payload)
        print(json.dumps(payload["theoretical_runs"], indent=2), flush=True)
        print(f"Saved protocol: {args.output.resolve()}", flush=True)
        return

    import torch

    for run_name in run_names:
        specification = RUNS[run_name]
        input_frames = (
            args.subset_frames if specification["frames"] == "subset" else args.all_frames
        )
        ratio = float(specification["sparse_ratio"])
        run = payload["runs"].setdefault(
            run_name,
            {
                "attention": specification["attention"],
                "input_frames": input_frames,
                "sparse_ratio": ratio,
                "theoretical_attention_work_vs_dense_subset": (
                    (1.0 - ratio) * input_frames**2 / args.subset_frames**2
                ),
                "sequences": [],
            },
        )
        completed_keys = {
            (row["category"], row["sequence"])
            for row in run["sequences"]
            if row.get("status") == "ok"
        }
        pending = [
            protocol
            for protocol in sequence_protocols
            if (protocol["category"], protocol["sequence"]) not in completed_keys
        ]
        if not pending:
            continue
        print(f"[load] {run_name}", flush=True)
        runner = configure_camera_only(VGGTInferenceRunner(_runner_config(args, run_name)))
        for protocol in pending:
            records = (
                protocol["shared_records"]
                if specification["frames"] == "subset"
                else protocol["all_records"]
            )
            row = {
                "category": protocol["category"],
                "sequence": protocol["sequence"],
                "source_frame_count": protocol["source_frame_count"],
                "input_frame_numbers": [record.frame_number for record in records],
                "shared_frame_numbers": protocol["shared_frame_numbers"],
                "shared_positions_in_all": protocol["shared_positions_in_all"],
                "sequence_affinity_all": protocol["sequence_affinity_all"],
                "sequence_affinity_shared": protocol["sequence_affinity_shared"],
            }
            try:
                images = runner.load_images([str(record.image_path) for record in records])
                for _ in range(args.warmup_runs):
                    runner.infer(images)
                inference_rows = []
                predicted_w2c = None
                for _ in range(args.repeats):
                    predicted_w2c, stats = infer_w2c(runner, images)
                    inference_rows.append(stats)
                if specification["frames"] == "subset":
                    common_prediction = predicted_w2c
                else:
                    common_prediction = predicted_w2c[list(protocol["shared_positions_in_all"])]
                common_gt = ground_truth_w2c(protocol["shared_records"])
                rotation, translation = pairwise_pose_errors(common_prediction, common_gt)
                row["common_metrics"] = summarize_pose_errors(rotation, translation)
                row["inference"] = _aggregate_stats(inference_rows)
                if specification["frames"] == "all":
                    full_gt = ground_truth_w2c(protocol["all_records"])
                    full_rotation, full_translation = pairwise_pose_errors(predicted_w2c, full_gt)
                    row["full_context_metrics"] = summarize_pose_errors(
                        full_rotation, full_translation
                    )
                row["status"] = "ok"
            except RuntimeError as error:
                if "out of memory" not in str(error).lower():
                    raise
                row["status"] = "oom"
                row["error"] = str(error)
                torch.cuda.empty_cache()
            run["sequences"] = [
                existing
                for existing in run["sequences"]
                if (existing["category"], existing["sequence"])
                != (row["category"], row["sequence"])
            ]
            run["sequences"].append(row)
            payload["summary"] = _summarize(payload)
            write_json_atomic(args.output, payload)
            print(
                f"[{run_name}] {row['category']}/{row['sequence']} status={row['status']}",
                flush=True,
            )
        del runner
        gc.collect()
        torch.cuda.empty_cache()
    payload["summary"] = _summarize(payload)
    write_json_atomic(args.output, payload)
    print(json.dumps(payload["summary"], indent=2), flush=True)
    print(f"Saved: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
