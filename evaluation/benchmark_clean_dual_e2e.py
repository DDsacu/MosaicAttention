"""Exclusive camera-only ABBA timing for clean DualCalib FP16 vs INT8/FP8."""

from __future__ import annotations

import argparse
import gzip
import json
import statistics
from pathlib import Path

from evaluation.common import write_json_atomic
from evaluation.model_runner import RunnerConfig, VGGTInferenceRunner
from evaluation.pose_inference import configure_camera_only
from sparse_vggt import SparseAttentionConfig, enable_sparse_global_attention


BACKENDS = ("fp16_sparse", "evg_d64_int8_fp8_sparse")


def summarize(values: list[float]) -> dict[str, object]:
    ordered = sorted(values)
    return {
        "values": values,
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "p95": ordered[max(0, round(0.95 * len(ordered)) - 1)],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--schedule", type=Path, required=True)
    parser.add_argument("--reference-result", type=Path, required=True)
    parser.add_argument("--annotation", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--cycles", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    reference = json.loads(args.reference_result.read_text())
    category_name, category = next(iter(reference["categories"].items()))
    sequence, row = next(iter(category["sequences"].items()))
    with gzip.open(args.annotation, "rt") as handle:
        annotation = json.load(handle)[sequence]
    image_paths = [args.data_root / annotation[index]["filepath"] for index in row["frame_indices"]]
    ratios = tuple(float(value) for value in json.loads(args.schedule.read_text())["ratios"])
    common = dict(
        sparse_ratio=statistics.fmean(ratios),
        layer_sparse_ratios=ratios,
        dynamic_selector_profile=str(args.profile),
        pool_mode="dual_budget",
        selection_scope="all_heads_global_safe",
        global_topk_impl="threshold_safe",
        optimize_attention_glue=True,
        token_layout="anemoi_ragged_2d_calibrated",
        draft_score_backend="anemoi_sm89_fused_pool",
    )
    runner = configure_camera_only(
        VGGTInferenceRunner(
            RunnerConfig(
                checkpoint=str(args.checkpoint),
                attention="sparse",
                dtype="float16",
                sparse_backend="fp16_sparse",
                **common,
            )
        )
    )
    images = runner.load_images([str(path) for path in image_paths])

    def select(backend: str) -> None:
        quantized = backend == "evg_d64_int8_fp8_sparse"
        runner.sparse_runtime = enable_sparse_global_attention(
            runner.model,
            SparseAttentionConfig(
                backend=backend,
                reuse_backend_workspaces=quantized,
                evg_route_cache_mode="replay_only" if quantized else "legacy",
                **common,
            ),
        )

    for backend in BACKENDS:
        select(backend)
        for _ in range(args.warmup):
            runner.infer(images)

    records = {backend: [] for backend in BACKENDS}
    peaks = {backend: [] for backend in BACKENDS}
    sparsities = {backend: [] for backend in BACKENDS}
    for _ in range(args.cycles):
        for backend in (*BACKENDS, *reversed(BACKENDS)):
            select(backend)
            _, stats = runner.infer(images)
            records[backend].append(float(stats["elapsed_ms"]))
            peaks[backend].append(float(stats["peak_memory_gib"]))
            sparsities[backend].append(float(stats["actual_global_sparsity"]))

    payload = {
        "protocol": "exclusive camera-only E2E ABBA; preprocessing excluded",
        "category": category_name,
        "sequence": sequence,
        "frame_indices": row["frame_indices"],
        "input_shape": list(images.shape),
        "warmup_per_backend": args.warmup,
        "cycles": args.cycles,
        "schedule_mean": statistics.fmean(ratios),
        "backends": {
            backend: {
                "latency_ms": summarize(records[backend]),
                "peak_memory_gib": max(peaks[backend]),
                "actual_global_sparsity": statistics.fmean(sparsities[backend]),
            }
            for backend in BACKENDS
        },
        "fp16_over_int8_fp8_speedup": (
            statistics.median(records["fp16_sparse"])
            / statistics.median(records["evg_d64_int8_fp8_sparse"])
        ),
    }
    write_json_atomic(args.output, payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
