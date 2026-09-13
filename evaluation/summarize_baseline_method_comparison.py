"""Validate and summarize dense/Sparse-VGGT/FastVGGT/ours experiments."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from evaluation.common import write_json_atomic


METHODS = ("dense_vggt", "sparse_vggt", "fast_vggt", "ours")
METHOD_LABELS = {
    "dense_vggt": "Dense VGGT",
    "sparse_vggt": "Sparse-VGGT",
    "fast_vggt": "FastVGGT",
    "ours": "Ours (best-50%)",
}
DATASETS = ("seven_scenes", "nrgbd", "dtu")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--methods", default=",".join(METHODS))
    return parser.parse_args()


def load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def finite_mean(values) -> float | None:
    numbers = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    return statistics.fmean(numbers) if numbers else None


def sequence_signature(camera: dict) -> dict[str, list[int]]:
    return {
        f"{category}/{sequence}": list(row["frame_indices"])
        for category, category_row in sorted(camera["categories"].items())
        for sequence, row in sorted(category_row["sequences"].items())
    }


def scene_signature(geometry: dict) -> dict[str, int]:
    return {
        name: int(row["num_frames"])
        for name, row in sorted(geometry["scenes"].items())
    }


def main() -> None:
    args = parse_args()
    root = args.root.expanduser().resolve()
    methods = tuple(value.strip() for value in args.methods.split(",") if value.strip())
    rows = []
    latency_inputs: dict[int, tuple[str, str]] = {}
    latency_complete = True

    for method in methods:
        path = root / "latency" / f"{method}.json"
        if not path.is_file():
            latency_complete = False
            continue
        payload = load(path)
        for frame_text, point in payload.get("points", {}).items():
            if point.get("status") != "completed":
                latency_complete = False
                continue
            frame = int(frame_text)
            signature = (point["image_path_sha256"], point["input_sha256"])
            if frame in latency_inputs and latency_inputs[frame] != signature:
                raise RuntimeError(f"Latency input mismatch at {frame} frames")
            latency_inputs[frame] = signature
            rows.append(
                {
                    "section": "latency",
                    "dataset": "CO3Dv2 real image sequence",
                    "method": method,
                    "frames": frame,
                    "resolution": "x".join(str(value) for value in point["input_shape"][-2:]),
                    "e2e_mean_ms": point["latency_ms"]["mean"],
                    "e2e_median_ms": point["latency_ms"]["median"],
                    "e2e_p95_ms": point["latency_ms"]["p95"],
                    "peak_memory_gib": point.get("peak_memory_gib"),
                    "actual_sparsity": point.get("actual_global_sparsity"),
                    "output": str(path),
                }
            )

    camera_signatures = {}
    geometry_signatures: dict[str, dict[str, dict[str, int]]] = {dataset: {} for dataset in DATASETS}
    for method in methods:
        path = root / "multitask" / f"camera_co3d_{method}.json"
        if path.is_file():
            payload = load(path)
            camera_signatures[method] = sequence_signature(payload)
            summary = payload["summary"]
            inference = [
                sequence["inference"]
                for category in payload["categories"].values()
                for sequence in category["sequences"].values()
            ]
            rows.append(
                {
                    "section": "camera",
                    "dataset": "CO3Dv2",
                    "method": method,
                    "num_items": len(inference),
                    "auc@3": summary["mean_category_auc@3"],
                    "auc@5": summary["mean_category_auc@5"],
                    "auc@15": summary["mean_category_auc@15"],
                    "auc@30": summary["mean_category_auc@30"],
                    "e2e_mean_ms": finite_mean(row.get("elapsed_ms") for row in inference),
                    "peak_memory_gib": max(float(row["peak_memory_gib"]) for row in inference),
                    "actual_sparsity": finite_mean(row.get("actual_global_sparsity") for row in inference),
                    "output": str(path),
                }
            )

        for dataset in DATASETS:
            path = root / "multitask" / f"geometry_{dataset}_{method}.json"
            if not path.is_file():
                continue
            payload = load(path)
            geometry_signatures[dataset][method] = scene_signature(payload)
            summary = payload["summary"]
            inference = [row["inference"] for row in payload["scenes"].values()]
            rows.append(
                {
                    "section": "geometry",
                    "dataset": dataset,
                    "method": method,
                    "num_items": len(inference),
                    "depth_abs_rel": summary["depth"].get("mean_abs_rel"),
                    "depth_delta1": summary["depth"].get("mean_delta1"),
                    "depth_edge_f1": summary["depth"].get("mean_edge_f1"),
                    "depth_scale_drift": summary["depth"].get("mean_frame_scale_log_std"),
                    "recon_accuracy": summary["reconstruction"].get("mean_accuracy"),
                    "recon_completion": summary["reconstruction"].get("mean_completion"),
                    "recon_chamfer": summary["reconstruction"].get("mean_chamfer"),
                    "recon_completion@0.05": summary["reconstruction"].get("mean_completion_ratio@0.05"),
                    "recon_normal_accuracy": summary["reconstruction"].get("mean_normal_accuracy"),
                    "e2e_mean_ms": finite_mean(row.get("elapsed_ms") for row in inference),
                    "peak_memory_gib": max(float(row["peak_memory_gib"]) for row in inference),
                    "actual_sparsity": finite_mean(row.get("actual_global_sparsity") for row in inference),
                    "output": str(path),
                }
            )

    camera_match = bool(camera_signatures) and len(camera_signatures) == len(methods) and len(
        {json.dumps(value, sort_keys=True) for value in camera_signatures.values()}
    ) == 1
    geometry_match = {
        dataset: bool(values) and len(values) == len(methods) and len(
            {json.dumps(value, sort_keys=True) for value in values.values()}
        ) == 1
        for dataset, values in geometry_signatures.items()
    }
    summary_payload = {
        "schema_version": 1,
        "methods": list(methods),
        "latency_complete": latency_complete and len(latency_inputs) > 0,
        "latency_inputs_match": len(latency_inputs) > 0,
        "camera_sequence_and_frame_signatures_match": camera_match,
        "geometry_scene_and_frame_signatures_match": geometry_match,
        "rows": rows,
    }
    write_json_atomic(root / "comparison.json", summary_payload)
    if rows:
        fieldnames = sorted({key for row in rows for key in row})
        with (root / "comparison.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)

    latency_rows = [row for row in rows if row["section"] == "latency"]
    if latency_rows:
        try:
            import matplotlib.pyplot as plt

            figure, axis = plt.subplots(figsize=(8.5, 5.2))
            for method in methods:
                points = sorted(
                    (row for row in latency_rows if row["method"] == method),
                    key=lambda row: row["frames"],
                )
                if points:
                    axis.plot(
                        [row["frames"] for row in points],
                        [row["e2e_mean_ms"] for row in points],
                        marker="o",
                        label=METHOD_LABELS[method],
                    )
            axis.set_xlabel("Input frames")
            axis.set_ylabel("Model E2E latency (ms)")
            axis.grid(alpha=0.25)
            axis.legend()
            figure.tight_layout()
            figure.savefig(root / "latency_sweep.png", dpi=180)
            plt.close(figure)
        except ImportError:
            pass

    def fmt(value, scale=1.0, digits=2):
        return "--" if value is None else f"{scale * float(value):.{digits}f}"

    lines = [
        "# Sparse-VGGT / FastVGGT / current-best comparison",
        "",
        "## Protocol and fairness boundary",
        "",
        "- All methods use the same local VGGT-1B `model.pt` and the same ordered inputs. Formal latency runs require an exclusive RTX 4090; task-quality jobs may run on shared GPUs, and their embedded timing is not used as performance evidence.",
        "- Latency is synchronized model-forward E2E only; image loading and task metrics are excluded. Warm-up=2, measured runs=5.",
        "- Dense, Sparse-VGGT, and ours run FP16 autocast. The released FastVGGT code forces BF16 and retains its internal per-block synchronization/cache-empty operations.",
        "- Sparse-VGGT uses upstream commit `7e8824f`, requested sparsity 0.5 plus CDF 0.7; report its measured sparsity because this rule may retain more than 50% blocks.",
        "- FastVGGT uses release commit `6526e27`, merge from global layer 0 and merge ratio 0.9.",
        "- Ours uses camera-calibrated sensitivity schedule + dual pooling + `all_heads_global_safe`, exact mean sparsity 0.5, INT8-QK/FP16-PV.",
        "- Camera is CO3Dv2 seen (41 categories, 2080 sequences, 10 frames, seed 0, no BA). Geometry jointly evaluates depth and world-point reconstruction with one forward per scene.",
        "",
        f"Input/signature gates: latency={'PASS' if summary_payload['latency_inputs_match'] else 'INCOMPLETE'}; "
        f"camera={'PASS' if camera_match else 'INCOMPLETE'}; geometry="
        + ", ".join(f"{key}:{'PASS' if value else 'INCOMPLETE'}" for key, value in geometry_match.items())
        + ".",
        "",
    ]
    if latency_inputs:
        lines.extend(
            [
                "## Real-frame E2E latency",
                "",
                "| Method | " + " | ".join(f"{frame} frames" for frame in sorted(latency_inputs)) + " |",
                "|---|" + "---:|" * len(latency_inputs),
            ]
        )
        latency_lookup = {(row["method"], row["frames"]): row for row in latency_rows}
        for method in methods:
            lines.append(
                f"| {METHOD_LABELS[method]} | "
                + " | ".join(
                    fmt(latency_lookup.get((method, frame), {}).get("e2e_mean_ms"))
                    for frame in sorted(latency_inputs)
                )
                + " |"
            )
        lines.extend(["", "Values are mean milliseconds. See [latency plot](latency_sweep.png).", ""])
    else:
        lines.extend(
            [
                "## Real-frame E2E latency",
                "",
                "Pending: no GPU result has passed the completion and identical-input gates.",
                "",
            ]
        )

    camera_rows = {row["method"]: row for row in rows if row["section"] == "camera"}
    machine_tables = "[comparison.json](comparison.json)"
    if rows:
        machine_tables += ", [comparison.csv](comparison.csv)"
    lines.extend(
        [
            "## Camera pose: CO3Dv2",
            "",
            "| Method | AUC@3 | AUC@5 | AUC@15 | AUC@30 | Actual sparsity | Output |",
            "|---|---:|---:|---:|---:|---:|---|",
        ]
    )
    for method in methods:
        row = camera_rows.get(method)
        if row is None:
            continue
        relative = Path(row["output"]).relative_to(root)
        lines.append(
            f"| {METHOD_LABELS[method]} | {fmt(row.get('auc@3'), 100)} | "
            f"{fmt(row.get('auc@5'), 100)} | {fmt(row.get('auc@15'), 100)} | "
            f"{fmt(row.get('auc@30'), 100)} | {fmt(row.get('actual_sparsity'), 100)}% | "
            f"[{relative.name}]({relative.as_posix()}) |"
        )

    for dataset in DATASETS:
        geometry_rows = {
            row["method"]: row
            for row in rows
            if row["section"] == "geometry" and row["dataset"] == dataset
        }
        lines.extend(
            [
                "",
                f"## Depth + point reconstruction: {dataset}",
                "",
                "| Method | AbsRel ↓ | delta1 ↑ | Edge F1 ↑ | Chamfer ↓ | Completion@5cm ↑ | Scenes | Output |",
                "|---|---:|---:|---:|---:|---:|---:|---|",
            ]
        )
        for method in methods:
            row = geometry_rows.get(method)
            if row is None:
                continue
            relative = Path(row["output"]).relative_to(root)
            lines.append(
                f"| {METHOD_LABELS[method]} | {fmt(row.get('depth_abs_rel'), digits=4)} | "
                f"{fmt(row.get('depth_delta1'), digits=4)} | {fmt(row.get('depth_edge_f1'), digits=4)} | "
                f"{fmt(row.get('recon_chamfer'), digits=4)} | "
                f"{fmt(row.get('recon_completion@0.05'), digits=4)} | {row['num_items']} | "
                f"[{relative.name}]({relative.as_posix()}) |"
            )
    lines.extend(
        [
            "",
            "## Interpretation rule",
            "",
            "Do not attribute a difference solely to the attention operator: Sparse-VGGT couples Top-K with a CDF floor, FastVGGT uses BF16 token merging, and ours uses an exact sparse block budget. The paired datasets/checkpoint make task quality comparable, while measured actual sparsity and native precision must remain visible when interpreting efficiency.",
            "",
            f"Machine-readable tables: {machine_tables}.",
            "",
        ]
    )
    (root / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved: {root / 'REPORT.md'}")


if __name__ == "__main__":
    main()
