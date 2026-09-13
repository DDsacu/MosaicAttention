"""Run a serial, warm latency benchmark for the 0--90% comparison."""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics
import subprocess
from pathlib import Path
from typing import Any

from evaluation.common import write_json_atomic
from evaluation.run_sparse_comparison_0_90 import (
    DEFAULT_OUTPUT_DIR,
    RATIOS,
    REPOSITORY_ROOT,
    baseline_command,
    causal_schedule,
    load_json,
    ours_command,
    percentile,
    ratio_tag,
    write_aggregates,
)

EXPECTED_SEQUENCES = 50
WARMUP_SEQUENCES = 5


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--ratios", default=",".join(f"{ratio:.1f}" for ratio in RATIOS)
    )
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def path_for(output_dir: Path, method: str, ratio: float) -> Path:
    return output_dir / "latency_outputs" / f"apple_{method}_{ratio_tag(ratio)}.json"


def sequence_rows(data: dict[str, Any]) -> list[dict[str, Any]]:
    result = []
    for category_data in data.get("categories", {}).values():
        result.extend(category_data.get("sequences", {}).values())
    return result


def complete(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        data = load_json(path)
        return (
            int(data["summary"]["num_categories"]) == 1
            and len(sequence_rows(data)) == EXPECTED_SEQUENCES
        )
    except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
        return False


def latency_command(method: str, output: Path, ratio: float) -> list[str]:
    if method == "ours_p3":
        command = ours_command(output, ratio, causal_schedule(ratio))
        output_index = command.index("--output")
        command[output_index:output_index] = [
            "--categories",
            "apple",
            "--max-sequences",
            str(EXPECTED_SEQUENCES),
        ]
        return command
    command = baseline_command(output, ratio)
    command[command.index("--categories") + 1] = "apple"
    return command


def summarize(path: Path) -> dict[str, float | int]:
    measured = sequence_rows(load_json(path))[WARMUP_SEQUENCES:]
    values = [float(row["inference"]["elapsed_ms"]) for row in measured]
    return {
        "mean_ms": statistics.fmean(values),
        "median_ms": statistics.median(values),
        "p95_ms": percentile(values, 0.95),
        "min_ms": min(values),
        "max_ms": max(values),
        "cv_percent": 100.0 * statistics.pstdev(values) / statistics.fmean(values),
        "measured_sequences": len(values),
    }


def write_summary(output_dir: Path, ratios: tuple[float, ...]) -> None:
    paired = []
    for ratio in ratios:
        ours_path = path_for(output_dir, "ours_p3", ratio)
        baseline_path = path_for(output_dir, "baseline_upstream", ratio)
        if not complete(ours_path) or not complete(baseline_path):
            continue
        ours = summarize(ours_path)
        baseline = summarize(baseline_path)
        paired.append(
            {
                "requested_sparsity": ratio,
                **{f"ours_latency_{key}": value for key, value in ours.items()},
                **{f"baseline_latency_{key}": value for key, value in baseline.items()},
                "speedup_ours_vs_baseline": baseline["mean_ms"] / ours["mean_ms"],
                "latency_reduction_percent": 100.0
                * (baseline["mean_ms"] - ours["mean_ms"])
                / baseline["mean_ms"],
                "ours_output": str(ours_path.resolve()),
                "baseline_output": str(baseline_path.resolve()),
            }
        )
    payload = {
        "schema_version": 1,
        "protocol": {
            "mode": "serial single-GPU E2E inference",
            "category": "apple",
            "input_sequences": EXPECTED_SEQUENCES,
            "warmup_sequences_discarded": WARMUP_SEQUENCES,
            "measured_sequences": EXPECTED_SEQUENCES - WARMUP_SEQUENCES,
            "same_sequence_and_frame_selection": True,
            "cuda_synchronize": True,
            "includes": "model forward including selector and sparse attention",
            "excludes": "data loading, preprocessing, and pose metrics",
        },
        "completed_pairs": len(paired),
        "expected_pairs": len(ratios),
        "paired": paired,
    }
    write_json_atomic(output_dir / "latency.json", payload)
    if paired:
        with (output_dir / "latency.csv").open(
            "w", newline="", encoding="utf-8"
        ) as handle:
            writer = csv.DictWriter(handle, fieldnames=list(paired[0]))
            writer.writeheader()
            writer.writerows(paired)
    lines = [
        "# Serial latency benchmark",
        "",
        (f"完成度：{len(paired)}/{len(ratios)} 个配对点。固定 apple 的 "
        f"{EXPECTED_SEQUENCES} 个序列；丢弃前 {WARMUP_SEQUENCES} 个 warm-up，"
        f"统计后 {EXPECTED_SEQUENCES - WARMUP_SEQUENCES} 个。"),
        "",
        "| Sparsity | Ours mean / median / p95 | Baseline mean / median / p95 | Speedup | Reduction |",
        "|---:|---:|---:|---:|---:|",
    ]
    for row in paired:
        lines.append(
            f"| {100 * row['requested_sparsity']:.0f}% | "
            f"{row['ours_latency_mean_ms']:.2f} / {row['ours_latency_median_ms']:.2f} / "
            f"{row['ours_latency_p95_ms']:.2f} ms | "
            f"{row['baseline_latency_mean_ms']:.2f} / "
            f"{row['baseline_latency_median_ms']:.2f} / "
            f"{row['baseline_latency_p95_ms']:.2f} ms | "
            f"{row['speedup_ours_vs_baseline']:.3f}x | "
            f"{row['latency_reduction_percent']:+.2f}% |"
        )
    (output_dir / "LATENCY_REPORT.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    write_aggregates(output_dir, RATIOS)


def run_one(command: list[str], output: Path, force: bool) -> None:
    if not force and complete(output):
        print(f"[reuse] {output}", flush=True)
        return
    effective_command = (
        [argument for argument in command if argument != "--resume"]
        if force
        else command
    )
    print("[run] " + " ".join(effective_command), flush=True)
    subprocess.run(
        effective_command, cwd=REPOSITORY_ROOT, env=os.environ.copy(), check=True
    )
    if not complete(output):
        raise RuntimeError(f"Incomplete latency result: {output}")


def main() -> None:
    args = parse_args()
    ratios = tuple(float(value.strip()) for value in args.ratios.split(",") if value.strip())
    if any(not math.isfinite(value) or value < 0.0 or value > 0.9 for value in ratios):
        raise ValueError("Ratios must be finite and inside [0.0, 0.9]")
    output_dir = args.output_dir.expanduser().resolve()
    (output_dir / "latency_outputs").mkdir(parents=True, exist_ok=True)
    for index, ratio in enumerate(ratios):
        methods = (
            ("ours_p3", "baseline_upstream")
            if index % 2 == 0
            else ("baseline_upstream", "ours_p3")
        )
        for method in methods:
            output = path_for(output_dir, method, ratio)
            run_one(latency_command(method, output, ratio), output, args.force)
            write_summary(output_dir, ratios)
    print(f"[done] {output_dir / 'LATENCY_REPORT.md'}", flush=True)


if __name__ == "__main__":
    main()
