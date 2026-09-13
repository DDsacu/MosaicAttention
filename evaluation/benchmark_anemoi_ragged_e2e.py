"""Matched camera-only E2E ABBA benchmark for ragged-2D DraftMap backends."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import statistics
from pathlib import Path

import torch

from evaluation.common import write_json_atomic
from evaluation.model_runner import RunnerConfig, VGGTInferenceRunner
from evaluation.pose_inference import configure_camera_only
from sparse_vggt import SparseAttentionConfig, enable_sparse_global_attention


def summary(values: list[float]) -> dict[str, object]:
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
    parser.add_argument("--cycles", type=int, default=5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.warmup < 1 or args.cycles < 1:
        raise ValueError("warmup and cycles must be positive")

    reference = json.loads(args.reference_result.read_text())
    category = next(iter(reference["categories"].values()))
    sequence, row = next(iter(category["sequences"].items()))
    with gzip.open(args.annotation, "rt") as handle:
        annotation = json.load(handle)[sequence]
    image_paths = [args.data_root / annotation[index]["filepath"] for index in row["frame_indices"]]
    if not all(path.is_file() for path in image_paths):
        raise FileNotFoundError("A selected CO3D frame is missing")

    ratios = tuple(float(value) for value in json.loads(args.schedule.read_text())["ratios"])
    common = dict(
        checkpoint=str(args.checkpoint),
        attention="sparse",
        dtype="float16",
        sparse_ratio=0.5,
        layer_sparse_ratios=ratios,
        dynamic_selector_profile=str(args.profile),
        sparse_backend="fp16_sparse",
        pool_mode="dual_budget",
        selection_scope="all_heads_global_safe",
        global_topk_impl="threshold_safe",
        token_layout="anemoi_ragged_2d_calibrated",
    )
    runner = configure_camera_only(VGGTInferenceRunner(RunnerConfig(**common)))
    images = runner.load_images([str(path) for path in image_paths])
    input_sha256 = hashlib.sha256(memoryview(images.contiguous().numpy())).hexdigest()

    def select_backend(name: str, *, capture: bool = False) -> None:
        config = SparseAttentionConfig(
            sparse_ratio=0.5,
            layer_sparse_ratios=ratios,
            dynamic_selector_profile=str(args.profile),
            backend="fp16_sparse",
            pool_mode="dual_budget",
            selection_scope="all_heads_global_safe",
            global_topk_impl="threshold_safe",
            token_layout="anemoi_ragged_2d_calibrated",
            draft_score_backend=name,
            mask_mode="capture" if capture else "compute",
        )
        runner.sparse_runtime = enable_sparse_global_attention(runner.model, config)

    for backend in ("torch", "anemoi_sm89_fused_pool"):
        select_backend(backend)
        for _ in range(args.warmup):
            runner.infer(images)

    records = {"torch": [], "anemoi_sm89_fused_pool": []}
    predictions = {}
    sparsities = {key: [] for key in records}
    peaks = {key: [] for key in records}
    for _ in range(args.cycles):
        for backend in ("torch", "anemoi_sm89_fused_pool", "anemoi_sm89_fused_pool", "torch"):
            select_backend(backend)
            prediction, stats = runner.infer(images)
            records[backend].append(float(stats["elapsed_ms"]))
            sparsities[backend].append(float(stats["actual_global_sparsity"]))
            peaks[backend].append(float(stats["peak_memory_gib"]))
            predictions.setdefault(backend, prediction["pose_enc"].detach().float().cpu())

    torch_pose = predictions["torch"]
    anemoi_pose = predictions["anemoi_sm89_fused_pool"]
    captured = {}
    for backend in ("torch", "anemoi_sm89_fused_pool"):
        select_backend(backend, capture=True)
        runner.infer(images)
        captured[backend] = {
            layer: mask.detach().cpu()
            for layer, mask in runner.sparse_runtime.block_masks.items()
        }
    mask_total = sum(mask.numel() for mask in captured["torch"].values())
    mask_changed = sum(
        int(torch.count_nonzero(mask ^ captured["anemoi_sm89_fused_pool"][layer]))
        for layer, mask in captured["torch"].items()
    )
    mask_union = sum(
        int(torch.count_nonzero(mask | captured["anemoi_sm89_fused_pool"][layer]))
        for layer, mask in captured["torch"].items()
    )
    mask_intersection = sum(
        int(torch.count_nonzero(mask & captured["anemoi_sm89_fused_pool"][layer]))
        for layer, mask in captured["torch"].items()
    )
    payload = {
        "protocol": "camera-only E2E ABBA; preprocessing excluded; reconfiguration excluded",
        "sequence": sequence,
        "frame_indices": row["frame_indices"],
        "input_shape": list(images.shape),
        "input_sha256": input_sha256,
        "warmup_per_backend": args.warmup,
        "cycles": args.cycles,
        "schedule_mean": statistics.fmean(ratios),
        "backends": {
            backend: {
                "latency_ms": summary(values),
                "actual_global_sparsity": statistics.fmean(sparsities[backend]),
                "peak_memory_gib": max(peaks[backend]),
            }
            for backend, values in records.items()
        },
        "torch_over_anemoi_speedup": (
            statistics.median(records["torch"])
            / statistics.median(records["anemoi_sm89_fused_pool"])
        ),
        "pose_relative_l2": float(
            torch.linalg.vector_norm(anemoi_pose - torch_pose)
            / torch.linalg.vector_norm(torch_pose)
        ),
        "pose_max_abs": float((anemoi_pose - torch_pose).abs().max()),
        "mask_comparison": {
            "layers": len(captured["torch"]),
            "total_entries": mask_total,
            "changed_entries": mask_changed,
            "agreement": 1.0 - mask_changed / mask_total,
            "selected_iou": mask_intersection / mask_union,
        },
    }
    write_json_atomic(args.output, payload)
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
