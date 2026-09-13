"""Run and summarize the 0--90% CO3Dv2 sparsity comparison.

The comparison uses the current accuracy-best P3 selector in this repository
and the unmodified upstream Sparse-VGGT implementation at commit 7e8824f.
Every output is resumable, and the aggregate tables are refreshed after each
completed configuration.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

from evaluation.common import write_json_atomic
from sparse_vggt.schedule import sensitivity_scores_to_ratios

REPOSITORY_ROOT = Path("/home/pzz/sparsevggt")
UPSTREAM_RUNNER = Path(
    "/home/pzz/sparse-vggt/reports/paper_baseline/run_co3d_upstream.py"
)
CHECKPOINT = Path(
    "/home/pzz/.cache/huggingface/hub/models--facebook--VGGT-1B/"
    "snapshots/860abec7937da0a4c03c41d3c269c366e82abdf9"
)
SENSITIVITY_PROFILE = REPOSITORY_ROOT / (
    "results/mask_selection_p0_p3/p1_causal_sensitivity_profile.json"
)
DEFAULT_OUTPUT_DIR = REPOSITORY_ROOT / "results/sparse_comparison_0_90"
RATIOS = tuple(index / 10 for index in range(10))
THRESHOLDS = (3, 5, 15, 30)
EXPECTED_CATEGORIES = 41
EXPECTED_SEQUENCES = 2080


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--ratios",
        default=",".join(f"{ratio:.1f}" for ratio in RATIOS),
        help="Comma-separated requested sparsity ratios.",
    )
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--summarize-only", action="store_true")
    return parser.parse_args()


def ratio_tag(ratio: float) -> str:
    return f"s{round(100 * ratio):02d}"


def result_path(output_dir: Path, method: str, ratio: float) -> Path:
    return output_dir / "outputs" / f"co3d_{method}_{ratio_tag(ratio)}.json"


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sequence_rows(data: dict[str, Any]) -> list[tuple[str, str, dict[str, Any]]]:
    rows = []
    for category, category_data in sorted(data.get("categories", {}).items()):
        for sequence, sequence_data in sorted(category_data.get("sequences", {}).items()):
            rows.append((category, sequence, sequence_data))
    return rows


def is_complete(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        data = load_json(path)
        summary = data["summary"]
        if int(summary.get("num_categories", 0)) != EXPECTED_CATEGORIES:
            return False
        if len(sequence_rows(data)) != EXPECTED_SEQUENCES:
            return False
        return all(
            math.isfinite(float(summary[f"mean_category_auc@{threshold}"]))
            for threshold in THRESHOLDS
        )
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
        return False


def causal_schedule(target: float) -> tuple[float, ...]:
    profile = load_json(SENSITIVITY_PROFILE)
    scores = tuple(float(row["sensitivity_score"]) for row in profile["layers"])
    return sensitivity_scores_to_ratios(
        scores,
        target_mean=target,
        minimum=0.0,
        maximum=1.0,
        amplitude=0.2,
    )


def write_schedule(output_dir: Path, target: float, ratios: tuple[float, ...]) -> None:
    write_json_atomic(
        output_dir / "schedules" / f"p3_causal_{ratio_tag(target)}.json",
        {
            "schema_version": 1,
            "source_profile": str(SENSITIVITY_PROFILE),
            "mapping": "higher causal pose sensitivity -> lower sparsity",
            "target_mean": target,
            "minimum": 0.0,
            "maximum": 1.0,
            "amplitude": 0.2,
            "ratios": list(ratios),
        },
    )


def ours_command(output: Path, target: float, schedule: tuple[float, ...]) -> list[str]:
    ratio_csv = ",".join(f"{value:.12g}" for value in schedule)
    return [
        sys.executable,
        "-m",
        "evaluation.evaluate_co3d",
        "--checkpoint",
        str(CHECKPOINT),
        "--attention",
        "sparse",
        "--sparse-backend",
        "int8_fp16_sparse",
        "--sparse-ratio",
        str(target),
        "--layer-sparse-ratios",
        ratio_csv,
        "--pool-mode",
        "dual_budget",
        "--task-policy",
        "none",
        "--selection-scope",
        "row",
        "--token-layout",
        "frame_major_1d",
        "--mask-score-mode",
        "value_special",
        "--value-score-weight",
        "1.0",
        "--special-score-weight",
        "1.0",
        "--special-score-tokens",
        "camera",
        "--dtype",
        "float16",
        "--num-frames",
        "10",
        "--seed",
        "0",
        "--resume",
        "--output",
        str(output),
    ]


def baseline_command(output: Path, target: float) -> list[str]:
    return [
        sys.executable,
        str(UPSTREAM_RUNNER),
        "--output",
        str(output),
        "--checkpoint",
        str(CHECKPOINT),
        "--categories",
        "seen",
        "--sparse-ratio",
        str(target),
        "--cdf-threshold",
        "0.7",
        "--dtype",
        "float16",
        "--resume",
    ]


def percentile(values: list[float], percentage: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentage
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight


def summarize_result(path: Path, method: str, target: float) -> dict[str, Any]:
    data = load_json(path)
    sequences = sequence_rows(data)
    latencies = [float(row[2]["inference"]["elapsed_ms"]) for row in sequences]
    sparsities = [
        float(row[2]["inference"]["actual_global_sparsity"]) for row in sequences
    ]
    memories = [float(row[2]["inference"]["peak_memory_gib"]) for row in sequences]
    invalid_predictions = sum(
        not row[2].get("finite_prediction", True) for row in sequences
    )
    summary = data["summary"]
    return {
        "method": method,
        "requested_sparsity": target,
        "actual_sparsity_min": min(sparsities),
        "actual_sparsity_mean": statistics.fmean(sparsities),
        "actual_sparsity_max": max(sparsities),
        **{
            f"auc@{threshold}": float(summary[f"mean_category_auc@{threshold}"])
            for threshold in THRESHOLDS
        },
        "latency_mean_ms": statistics.fmean(latencies),
        "latency_median_ms": statistics.median(latencies),
        "latency_p95_ms": percentile(latencies, 0.95),
        "latency_min_ms": min(latencies),
        "latency_max_ms": max(latencies),
        "throughput_sequences_per_s": 1000.0 / statistics.fmean(latencies),
        "peak_memory_mean_gib": statistics.fmean(memories),
        "peak_memory_max_gib": max(memories),
        "num_categories": int(summary["num_categories"]),
        "num_sequences": len(sequences),
        "num_invalid_predictions": invalid_predictions,
        "output": str(path.resolve()),
    }


def sequence_signature(path: Path) -> dict[tuple[str, str], tuple[int, ...]]:
    return {
        (category, sequence): tuple(int(value) for value in row.get("frame_indices", ()))
        for category, sequence, row in sequence_rows(load_json(path))
    }


def write_aggregates(output_dir: Path, ratios: tuple[float, ...]) -> None:
    rows = []
    for ratio in ratios:
        for method in ("ours_p3", "baseline_upstream"):
            path = result_path(output_dir, method, ratio)
            if is_complete(path):
                rows.append(summarize_result(path, method, ratio))

    reference_signature = None
    signatures_match = True
    for row in rows:
        signature = sequence_signature(Path(row["output"]))
        if reference_signature is None:
            reference_signature = signature
        elif signature != reference_signature:
            signatures_match = False

    latency_lookup: dict[float, dict[str, Any]] = {}
    latency_path = output_dir / "latency.json"
    if latency_path.is_file():
        latency_lookup = {
            float(row["requested_sparsity"]): row
            for row in load_json(latency_path).get("paired", [])
        }

    paired = []
    by_key = {(row["method"], row["requested_sparsity"]): row for row in rows}
    for ratio in ratios:
        ours = by_key.get(("ours_p3", ratio))
        baseline = by_key.get(("baseline_upstream", ratio))
        if ours is None or baseline is None:
            continue
        dedicated_latency = latency_lookup.get(ratio)
        latency_source = "dedicated_serial" if dedicated_latency else "full_eval"
        ours_latency_mean = (
            dedicated_latency["ours_latency_mean_ms"]
            if dedicated_latency
            else ours["latency_mean_ms"]
        )
        baseline_latency_mean = (
            dedicated_latency["baseline_latency_mean_ms"]
            if dedicated_latency
            else baseline["latency_mean_ms"]
        )
        ours_latency_median = (
            dedicated_latency["ours_latency_median_ms"]
            if dedicated_latency
            else ours["latency_median_ms"]
        )
        baseline_latency_median = (
            dedicated_latency["baseline_latency_median_ms"]
            if dedicated_latency
            else baseline["latency_median_ms"]
        )
        ours_latency_p95 = (
            dedicated_latency["ours_latency_p95_ms"]
            if dedicated_latency
            else ours["latency_p95_ms"]
        )
        baseline_latency_p95 = (
            dedicated_latency["baseline_latency_p95_ms"]
            if dedicated_latency
            else baseline["latency_p95_ms"]
        )
        paired.append(
            {
                "requested_sparsity": ratio,
                "ours_actual_sparsity": ours["actual_sparsity_mean"],
                "baseline_actual_sparsity": baseline["actual_sparsity_mean"],
                **{
                    f"ours_auc@{threshold}": ours[f"auc@{threshold}"]
                    for threshold in THRESHOLDS
                },
                **{
                    f"baseline_auc@{threshold}": baseline[f"auc@{threshold}"]
                    for threshold in THRESHOLDS
                },
                **{
                    f"delta_auc@{threshold}": (
                        ours[f"auc@{threshold}"] - baseline[f"auc@{threshold}"]
                    )
                    for threshold in THRESHOLDS
                },
                "ours_invalid_predictions": ours["num_invalid_predictions"],
                "baseline_invalid_predictions": baseline["num_invalid_predictions"],
                "latency_source": latency_source,
                "ours_latency_mean_ms": ours_latency_mean,
                "baseline_latency_mean_ms": baseline_latency_mean,
                "ours_latency_median_ms": ours_latency_median,
                "baseline_latency_median_ms": baseline_latency_median,
                "ours_latency_p95_ms": ours_latency_p95,
                "baseline_latency_p95_ms": baseline_latency_p95,
                "latency_speedup_ours_vs_baseline": baseline_latency_mean / ours_latency_mean,
                "latency_reduction_percent": 100.0
                * (baseline_latency_mean - ours_latency_mean)
                / baseline_latency_mean,
                "ours_peak_memory_max_gib": ours["peak_memory_max_gib"],
                "baseline_peak_memory_max_gib": baseline["peak_memory_max_gib"],
            }
        )

    payload = {
        "schema_version": 1,
        "protocol": {
            "dataset": "CO3Dv2 seen",
            "categories": EXPECTED_CATEGORIES,
            "sequences": EXPECTED_SEQUENCES,
            "frames_per_sequence": 10,
            "seed": 0,
            "dtype": "float16",
            "gpu": "NVIDIA GeForce RTX 4090",
            "ours": "P3 causal + dual-budget + V RMS + camera register, INT8-QK/FP16-PV",
            "baseline": "upstream Sparse-VGGT 7e8824f, rho sweep + CDF=0.7, INT8-QK/FP16-PV",
            "sequence_and_frame_signatures_match": signatures_match,
        },
        "completed_results": len(rows),
        "expected_results": 2 * len(ratios),
        "rows": rows,
        "paired": paired,
    }
    write_json_atomic(output_dir / "comparison.json", payload)

    if paired:
        with (output_dir / "comparison.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(paired[0]))
            writer.writeheader()
            writer.writerows(paired)

    report_lines = [
        "# CO3Dv2 sparsity comparison：0%–90%",
        "",
        "## 实验协议",
        "",
        "- 数据：CO3Dv2 seen，41 类、2080 序列、每序列 10 帧、seed 0、无 BA。",
        "- 我们：P3 causal schedule + dual-budget Avg/Max + V RMS + camera-register score；INT8-QK/FP16-PV。",
        "- Baseline：未修改的官方 Sparse-VGGT commit `7e8824f`；CDF=0.7；INT8-QK/FP16-PV。",
        "- 0% 表示 full-mask sparse/INT8 路径，不等价于 dense FP16 attention。",
        "- Latency 优先采用无 GPU 竞争的串行 benchmark；固定 50 个同输入，前 5 个作 warm-up。",
        "- Latency 是单序列端到端模型推理 CUDA 同步计时，不含数据读取和 pose metric。",
        "",
        f"完成度：{len(rows)}/{2 * len(ratios)} 个配置；配对点 {len(paired)}/{len(ratios)}。",
        f"所有已完成输出的 sequence/frame signature 一致：{'是' if signatures_match else '否'}。",
        "",
        "## 精度对比",
        "",
        "| Req. sparsity | Actual ours/base | Ours AUC@3/5/15/30 | Baseline AUC@3/5/15/30 | Δ ours-base | Invalid ours/base |",
        "|---:|---:|---:|---:|---:|---:|",
    ]
    for row in paired:
        ours_auc = "/".join(f"{100 * row[f'ours_auc@{t}']:.2f}" for t in THRESHOLDS)
        base_auc = "/".join(f"{100 * row[f'baseline_auc@{t}']:.2f}" for t in THRESHOLDS)
        delta_auc = "/".join(f"{100 * row[f'delta_auc@{t}']:+.2f}" for t in THRESHOLDS)
        report_lines.append(
            f"| {100 * row['requested_sparsity']:.0f}% | "
            f"{100 * row['ours_actual_sparsity']:.2f}% / "
            f"{100 * row['baseline_actual_sparsity']:.2f}% | {ours_auc} | "
            f"{base_auc} | {delta_auc} | "
            f"{row['ours_invalid_predictions']} / {row['baseline_invalid_predictions']} |"
        )
    report_lines.extend(
        [
            "",
            "## Latency 对比",
            "",
            "| Req. sparsity | Ours mean / median / p95 | Baseline mean / median / p95 | Speedup ours/base | Reduction | Source |",
            "|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for row in paired:
        report_lines.append(
            f"| {100 * row['requested_sparsity']:.0f}% | "
            f"{row['ours_latency_mean_ms']:.2f} / {row['ours_latency_median_ms']:.2f} / "
            f"{row['ours_latency_p95_ms']:.2f} ms | {row['baseline_latency_mean_ms']:.2f} / "
            f"{row['baseline_latency_median_ms']:.2f} / {row['baseline_latency_p95_ms']:.2f} ms | "
            f"{row['latency_speedup_ours_vs_baseline']:.3f}× | "
            f"{row['latency_reduction_percent']:+.2f}% | {row['latency_source']} |"
        )
    report_lines.extend(
        [
            "",
            "完整机器可读数据见 `comparison.csv` 和 `comparison.json`。每个原始 JSON 位于 `outputs/`。",
            "",
        ]
    )
    (output_dir / "REPORT.md").write_text("\n".join(report_lines), encoding="utf-8")


def run_one(command: list[str], path: Path, force: bool) -> None:
    if not force and is_complete(path):
        print(f"[reuse] {path}", flush=True)
        return
    print("[run] " + " ".join(command), flush=True)
    subprocess.run(command, check=True, cwd=REPOSITORY_ROOT, env=os.environ.copy())
    if not is_complete(path):
        raise RuntimeError(f"Result did not pass completeness checks: {path}")


def main() -> None:
    args = parse_args()
    ratios = tuple(float(value.strip()) for value in args.ratios.split(",") if value.strip())
    if any(ratio < 0.0 or ratio > 0.9 for ratio in ratios):
        raise ValueError("Every ratio must lie in [0.0, 0.9]")
    output_dir = args.output_dir.expanduser().resolve()
    (output_dir / "outputs").mkdir(parents=True, exist_ok=True)
    (output_dir / "schedules").mkdir(parents=True, exist_ok=True)

    schedules = {ratio: causal_schedule(ratio) for ratio in ratios}
    for ratio, schedule in schedules.items():
        write_schedule(output_dir, ratio, schedule)
    write_aggregates(output_dir, ratios)
    if args.summarize_only:
        return

    for index, ratio in enumerate(ratios):
        ours_path = result_path(output_dir, "ours_p3", ratio)
        baseline_path = result_path(output_dir, "baseline_upstream", ratio)
        jobs = (
            (
                (ours_command(ours_path, ratio, schedules[ratio]), ours_path),
                (baseline_command(baseline_path, ratio), baseline_path),
            )
            if index % 2 == 0
            else (
                (baseline_command(baseline_path, ratio), baseline_path),
                (ours_command(ours_path, ratio, schedules[ratio]), ours_path),
            )
        )
        for command, path in jobs:
            run_one(command, path, args.force)
            write_aggregates(output_dir, ratios)

    print(f"[done] {output_dir / 'REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
