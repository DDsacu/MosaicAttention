"""Summarize the 80%/90% multi-task pooling collapse experiment."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
from pathlib import Path
from typing import Any

CONFIGS = (
    ("dense", "Dense", None, None),
    ("avg_s80", "Avg", "avg", 0.8),
    ("max_s80", "Max", "max", 0.8),
    ("dual_s80", "Dual", "dual_budget", 0.8),
    ("avg_s90", "Avg", "avg", 0.9),
    ("max_s90", "Max", "max", 0.9),
    ("dual_s90", "Dual", "dual_budget", 0.9),
)
CAMERA_DATASETS = ("co3d", "re10k")
GEOMETRY_DATASETS = ("seven_scenes", "nrgbd", "dtu")
EXEMPLAR_SIGNALS = {
    "camera": {
        "pose_auc3": ("auc@3", True),
        "pose_auc30": ("auc@30", True),
    },
    "geometry": {
        "depth_abs_rel": ("depth.abs_rel", False),
        "depth_edge_f1": ("depth.edge_f1", True),
        "depth_frame_scale_log_std": ("depth.frame_scale_log_std", False),
        "recon_chamfer": ("reconstruction.chamfer", False),
        "recon_completion_ratio_005": (
            "reconstruction.completion_ratio@0.05",
            True,
        ),
    },
}


def output_path(root: Path, task: str, dataset: str, config: str) -> Path:
    return root / f"{task}_{dataset}_{config}.json"


def inference_rows(payload: dict[str, Any]) -> list[dict[str, Any]]:
    if "categories" in payload:
        return [
            sequence["inference"]
            for category in payload["categories"].values()
            for sequence in category["sequences"].values()
        ]
    return [scene["inference"] for scene in payload.get("scenes", {}).values()]


def signature(payload: dict[str, Any]) -> list[Any]:
    if "categories" in payload:
        return sorted(
            (category_name, sequence_name, tuple(sequence["frame_indices"]))
            for category_name, category in payload["categories"].items()
            for sequence_name, sequence in category["sequences"].items()
        )
    if payload.get("protocol") == "Fast3R RealEstate10K split with direct VGGT camera-head poses":
        return sorted(
            (name, tuple(scene["timestamps"]))
            for name, scene in payload.get("scenes", {}).items()
        )
    return sorted(
        (name, int(scene["num_frames"])) for name, scene in payload.get("scenes", {}).items()
    )


def camera_metrics(dataset: str, payload: dict[str, Any]) -> dict[str, float | int | None]:
    summary = payload["summary"]
    metrics = summary if dataset == "co3d" else summary["scene_mean"]
    prefix = "mean_category_" if dataset == "co3d" else ""
    return {
        "num_units": (
            sum(len(category["sequences"]) for category in payload["categories"].values())
            if dataset == "co3d"
            else summary["num_evaluated_scenes"]
        ),
        **{
            f"pose_auc{threshold}": metrics[f"{prefix}auc@{threshold}"]
            for threshold in (3, 5, 15, 30)
        },
    }


def geometry_metrics(payload: dict[str, Any]) -> dict[str, float | int | None]:
    depth = payload["summary"]["depth"]
    reconstruction = payload["summary"]["reconstruction"]
    return {
        "num_units": depth["num_scenes"],
        "depth_abs_rel": depth["mean_abs_rel"],
        "depth_delta1": depth["mean_delta1"],
        "depth_silog": depth["mean_silog"],
        "depth_edge_f1": depth["mean_edge_f1"],
        "depth_gradient_l1": depth["mean_log_gradient_l1"],
        "depth_frame_scale_log_std": depth["mean_frame_scale_log_std"],
        "recon_accuracy": reconstruction["mean_accuracy"],
        "recon_completion": reconstruction["mean_completion"],
        "recon_chamfer": reconstruction["mean_chamfer"],
        "recon_completion_ratio_005": reconstruction["mean_completion_ratio@0.05"],
        "num_failures": payload["summary"]["num_failures"],
    }


def unit_results(
    task: str, dataset: str, payload: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    if task == "camera" and dataset == "co3d":
        return {
            f"{category_name}/{sequence_name}": sequence
            for category_name, category in payload["categories"].items()
            for sequence_name, sequence in category["sequences"].items()
        }
    return payload.get("scenes", {})


def nested_metric(unit: dict[str, Any], path: str, task: str) -> float:
    value: Any = unit["metrics"] if task == "camera" else unit
    # Geometry paths have exactly one structural separator. Metric names may
    # themselves contain a decimal point (for example
    # ``completion_ratio@0.05``), so splitting every dot corrupts the key.
    for part in path.split(".", maxsplit=1):
        value = value[part]
    return float(value)


def build_exemplars(root: Path, limit: int = 5) -> dict[str, Any]:
    result: dict[str, Any] = {
        "definition": (
            "degradation is positive when sparse is worse than Dense; top_preserved has "
            "the smallest degradation and top_collapsed has the largest"
        ),
        "configs": {},
    }
    for task, datasets in (("camera", CAMERA_DATASETS), ("geometry", GEOMETRY_DATASETS)):
        for dataset in datasets:
            dense_path = output_path(root, task, dataset, "dense")
            if not dense_path.is_file():
                continue
            dense_units = unit_results(
                task, dataset, json.loads(dense_path.read_text(encoding="utf-8"))
            )
            for config, label, _, sparse_ratio in CONFIGS:
                if config == "dense":
                    continue
                path = output_path(root, task, dataset, config)
                if not path.is_file():
                    continue
                sparse_units = unit_results(
                    task, dataset, json.loads(path.read_text(encoding="utf-8"))
                )
                config_key = f"{task}/{dataset}/{config}"
                config_result: dict[str, Any] = {
                    "method": label,
                    "requested_sparsity": sparse_ratio,
                    "signals": {},
                }
                for signal, (metric_path, higher_is_better) in EXEMPLAR_SIGNALS[
                    task
                ].items():
                    comparisons = []
                    for name in sorted(dense_units.keys() & sparse_units.keys()):
                        dense_value = nested_metric(dense_units[name], metric_path, task)
                        sparse_value = nested_metric(sparse_units[name], metric_path, task)
                        degradation = (
                            dense_value - sparse_value
                            if higher_is_better
                            else sparse_value - dense_value
                        )
                        comparisons.append(
                            {
                                "unit": name,
                                "dense": dense_value,
                                "sparse": sparse_value,
                                "degradation": degradation,
                            }
                        )
                    comparisons.sort(key=lambda item: item["degradation"])
                    config_result["signals"][signal] = {
                        "higher_is_better": higher_is_better,
                        "top_preserved": comparisons[:limit],
                        "top_collapsed": list(reversed(comparisons[-limit:])),
                    }
                result["configs"][config_key] = config_result
    return result


def collect(root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    completion: dict[str, Any] = {
        "missing": [],
        "mismatched_signatures": [],
        "invalid_rows": {},
        "rows": {},
    }
    for task, datasets in (("camera", CAMERA_DATASETS), ("geometry", GEOMETRY_DATASETS)):
        for dataset in datasets:
            dense_path = output_path(root, task, dataset, "dense")
            dense_payload = json.loads(dense_path.read_text(encoding="utf-8")) if dense_path.is_file() else None
            dense_signature = signature(dense_payload) if dense_payload is not None else None
            for config, label, pool_mode, sparse_ratio in CONFIGS:
                path = output_path(root, task, dataset, config)
                key = f"{task}/{dataset}/{config}"
                if not path.is_file():
                    completion["missing"].append(str(path))
                    continue
                payload = json.loads(path.read_text(encoding="utf-8"))
                current_signature = signature(payload)
                signature_match = dense_signature is None or current_signature == dense_signature
                if not signature_match:
                    completion["mismatched_signatures"].append(key)
                inferences = inference_rows(payload)
                latencies = [float(row["elapsed_ms"]) for row in inferences]
                memories = [float(row.get("peak_memory_gib", 0.0)) for row in inferences]
                actual = [
                    float(row["actual_global_sparsity"])
                    for row in inferences
                    if row.get("actual_global_sparsity") is not None
                ]
                row: dict[str, Any] = {
                    "task": task,
                    "dataset": dataset,
                    "config": config,
                    "method": label,
                    "pool_mode": pool_mode or "dense",
                    "requested_sparsity": sparse_ratio,
                    "actual_sparsity": statistics.fmean(actual) if actual else None,
                    "median_latency_ms": statistics.median(latencies) if latencies else None,
                    "median_peak_memory_gib": statistics.median(memories) if memories else None,
                    "signature_match_dense": signature_match,
                    "path": str(path),
                }
                row.update(
                    camera_metrics(dataset, payload)
                    if task == "camera"
                    else geometry_metrics(payload)
                )
                reasons: list[str] = []
                if not current_signature:
                    reasons.append("no evaluated units")
                if config == "dense":
                    if payload.get("model", {}).get("attention") != "dense":
                        reasons.append("dense file does not report attention=dense")
                else:
                    model = payload.get("model", {})
                    if model.get("attention") != "sparse":
                        reasons.append("sparse file does not report attention=sparse")
                    if model.get("pool_mode") != pool_mode:
                        reasons.append(
                            f"pool_mode={model.get('pool_mode')!r}, expected {pool_mode!r}"
                        )
                    if model.get("sparse_backend") != "fp16_sparse":
                        reasons.append(
                            f"sparse_backend={model.get('sparse_backend')!r}, expected 'fp16_sparse'"
                        )
                    reported_ratio = model.get("sparse_ratio")
                    if reported_ratio is None or abs(float(reported_ratio) - sparse_ratio) > 1e-6:
                        reasons.append(
                            f"sparse_ratio={reported_ratio!r}, expected {sparse_ratio!r}"
                        )
                    if row["actual_sparsity"] is None:
                        reasons.append("missing actual sparsity")
                    elif abs(float(row["actual_sparsity"]) - sparse_ratio) > 0.03:
                        reasons.append(
                            f"actual sparsity {row['actual_sparsity']:.4f} is too far from {sparse_ratio:.2f}"
                        )
                if task == "geometry" and row.get("num_failures"):
                    reasons.append(f"{row['num_failures']} failed geometry scenes")
                if reasons:
                    completion["invalid_rows"][key] = reasons
                rows.append(row)
                completion["rows"][key] = {
                    "units": row["num_units"],
                    "signature_match_dense": signature_match,
                    "actual_sparsity": row["actual_sparsity"],
                    "valid": not reasons,
                }
    completion["complete"] = (
        not completion["missing"]
        and not completion["mismatched_signatures"]
        and not completion["invalid_rows"]
    )
    return rows, completion


def format_value(value: Any, digits: int = 4) -> str:
    return "-" if value is None else f"{float(value):.{digits}f}"


def best_method(rows: list[dict[str, Any]], metric: str, higher: bool) -> str:
    candidates = [row for row in rows if row.get(metric) is not None]
    if not candidates:
        return "-"
    selected = (max if higher else min)(candidates, key=lambda row: row[metric])
    return f"{selected['method']} ({format_value(selected[metric])})"


def write_report(path: Path, rows: list[dict[str, Any]], completion: dict[str, Any]) -> None:
    lines = [
        "# Avg / Max / Dual collapse study at 80% and 90% sparsity",
        "",
        "## Protocol",
        "",
        "- Dense is evaluated once and reused in both sparsity comparisons.",
        "- Sparse backend: FP16 sparse; row-local exact budget; special blocks retained.",
        "- Every dataset uses a deterministic 10-view input budget.",
        "- Geometry uses 50k metric points, four KD-tree workers, and skips normal estimation.",
        "- Depth uses one scene-global median scale; per-frame scale drift remains observable.",
        (
            "- Latency/peak memory were collected during three concurrent workers on a shared "
            "server; treat them as run diagnostics, not an exclusive-GPU kernel benchmark."
        ),
        "",
        f"Completion gate: **{'PASS' if completion['complete'] else 'INCOMPLETE'}**",
        "",
    ]
    for sparsity in (0.8, 0.9):
        lines.extend([f"## {int(100 * sparsity)}% sparsity", "", "### Camera pose", ""])
        lines.append(
            "| Dataset | Method | Actual | AUC@3 | AUC@5 | AUC@15 | AUC@30 | "
            "Latency ms | Peak GiB |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
        for dataset in CAMERA_DATASETS:
            selected = [
                row
                for row in rows
                if row["task"] == "camera"
                and row["dataset"] == dataset
                and (row["config"] == "dense" or row["requested_sparsity"] == sparsity)
            ]
            for row in selected:
                lines.append(
                    f"| {dataset} | {row['method']} | {format_value(row['actual_sparsity'])} | "
                    f"{format_value(row['pose_auc3'])} | {format_value(row['pose_auc5'])} | "
                    f"{format_value(row['pose_auc15'])} | {format_value(row['pose_auc30'])} | "
                    f"{format_value(row['median_latency_ms'], 1)} | "
                    f"{format_value(row['median_peak_memory_gib'], 2)} |"
                )
        lines.extend(["", "### Depth", ""])
        lines.append(
            "| Dataset | Method | Actual | AbsRel ↓ | δ1 ↑ | Edge F1 ↑ | "
            "Grad L1 ↓ | Frame-scale drift ↓ | Latency ms | Peak GiB |"
        )
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for dataset in GEOMETRY_DATASETS:
            selected = [
                row
                for row in rows
                if row["task"] == "geometry"
                and row["dataset"] == dataset
                and (row["config"] == "dense" or row["requested_sparsity"] == sparsity)
            ]
            for row in selected:
                lines.append(
                    f"| {dataset} | {row['method']} | {format_value(row['actual_sparsity'])} | "
                    f"{format_value(row['depth_abs_rel'])} | "
                    f"{format_value(row['depth_delta1'])} | {format_value(row['depth_edge_f1'])} | "
                    f"{format_value(row['depth_gradient_l1'])} | "
                    f"{format_value(row['depth_frame_scale_log_std'])} | "
                    f"{format_value(row['median_latency_ms'], 1)} | "
                    f"{format_value(row['median_peak_memory_gib'], 2)} |"
                )
        lines.extend(["", "### Reconstruction", ""])
        lines.append("| Dataset | Method | Accuracy ↓ | Completion ↓ | Chamfer ↓ | Completion@5cm ↑ |")
        lines.append("|---|---|---:|---:|---:|---:|")
        for dataset in GEOMETRY_DATASETS:
            selected = [
                row
                for row in rows
                if row["task"] == "geometry"
                and row["dataset"] == dataset
                and (row["config"] == "dense" or row["requested_sparsity"] == sparsity)
            ]
            for row in selected:
                lines.append(
                    f"| {dataset} | {row['method']} | {format_value(row['recon_accuracy'])} | "
                    f"{format_value(row['recon_completion'])} | {format_value(row['recon_chamfer'])} | "
                    f"{format_value(row['recon_completion_ratio_005'])} |"
                )
        lines.extend(["", "### Which sparse selector retains each signal best?", ""])
        for dataset in CAMERA_DATASETS:
            candidates = [
                row
                for row in rows
                if row["task"] == "camera"
                and row["dataset"] == dataset
                and row["requested_sparsity"] == sparsity
            ]
            lines.append(
                f"- {dataset} pose precision/global: AUC@3 {best_method(candidates, 'pose_auc3', True)}; "
                f"AUC@30 {best_method(candidates, 'pose_auc30', True)}."
            )
        for dataset in GEOMETRY_DATASETS:
            candidates = [
                row
                for row in rows
                if row["task"] == "geometry"
                and row["dataset"] == dataset
                and row["requested_sparsity"] == sparsity
            ]
            lines.append(
                f"- {dataset}: depth global {best_method(candidates, 'depth_abs_rel', False)}; "
                f"depth edge {best_method(candidates, 'depth_edge_f1', True)}; "
                f"reconstruction {best_method(candidates, 'recon_chamfer', False)}."
            )
        lines.append("")
    lines.extend(
        [
            "## Interpretation guardrails",
            "",
            "- AUC@3 tests precise pose retention; AUC@30 tests coarse/global pose retention.",
            (
                "- AbsRel tests global depth, edge F1 and gradient L1 test discontinuities/detail, "
                "and frame-scale drift tests cross-view consistency."
            ),
            (
                "- Reconstruction accuracy is prediction-to-GT, completion is GT-to-prediction, "
                "and Chamfer balances both directions."
            ),
            (
                "- Selector differences are attributed only after checking the same scene/frame "
                "signature and actual achieved sparsity."
            ),
            (
                "- Do not infer selector speed rankings from this run: methods occupied different "
                "GPUs with unrelated external workloads."
            ),
            "",
            (
                "- `collapse_exemplars.json` records the most preserved and most collapsed "
                "units for targeted qualitative visualization."
            ),
            "",
        ]
    )
    if completion["missing"]:
        lines.extend(["## Missing outputs", ""])
        lines.extend(f"- {item}" for item in completion["missing"])
        lines.append("")
    if completion["mismatched_signatures"]:
        lines.extend(["## Mismatched evaluation signatures", ""])
        lines.extend(f"- {item}" for item in completion["mismatched_signatures"])
        lines.append("")
    if completion["invalid_rows"]:
        lines.extend(["## Invalid result rows", ""])
        for key, reasons in completion["invalid_rows"].items():
            lines.append(f"- {key}: {'; '.join(reasons)}")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows, completion = collect(args.output_dir)
    columns = sorted({key for row in rows for key in row})
    with (args.output_dir / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    (args.output_dir / "summary.json").write_text(
        json.dumps(rows, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.output_dir / "completion.json").write_text(
        json.dumps(completion, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (args.output_dir / "collapse_exemplars.json").write_text(
        json.dumps(build_exemplars(args.output_dir), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    write_report(args.output_dir / "REPORT.md", rows, completion)
    print(json.dumps(completion, indent=2))
    if args.strict and not completion["complete"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
