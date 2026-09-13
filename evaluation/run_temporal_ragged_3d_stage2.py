"""One-command matched evaluation for temporal-ragged 3-D Stage 2.

The baseline and treatment share the exact 24-layer reference budget.  The
only algorithmic difference is whether L11--L16 use Q2F/K1F temporal packing.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scope", choices=("smoke", "fast", "full"), default="smoke")
    parser.add_argument("--output-dir", type=Path, default=Path("results/temporal_ragged_3d_stage2"))
    parser.add_argument("--categories", default="apple")
    parser.add_argument("--num-frames", type=int, default=10)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def _inference_rows(payload: dict) -> list[dict]:
    return [
        sequence["inference"]
        for category in payload.get("categories", {}).values()
        for sequence in category.get("sequences", {}).values()
    ]


def _summarize(path: Path) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    rows = _inference_rows(payload)
    latencies = [float(row["elapsed_ms"]) for row in rows]
    peak_memory = [float(row["peak_memory_gib"]) for row in rows]
    ordered_latency = sorted(latencies)
    summary = dict(payload.get("summary", {}))
    summary.update(
        {
            "output": str(path.resolve()),
            "num_sequences": len(rows),
            "mean_e2e_latency_ms": (
                statistics.fmean(latencies) if rows else None
            ),
            "median_e2e_latency_ms": statistics.median(latencies) if rows else None,
            "p90_e2e_latency_ms": (
                ordered_latency[int(0.9 * (len(ordered_latency) - 1))]
                if rows
                else None
            ),
            "mean_peak_memory_gib": (
                statistics.fmean(peak_memory) if rows else None
            ),
            "max_peak_memory_gib": max(peak_memory) if rows else None,
            "reference_global_sparsity_min": (
                min(float(row["reference_global_sparsity"]) for row in rows)
                if rows
                else None
            ),
            "reference_global_sparsity_max": (
                max(float(row["reference_global_sparsity"]) for row in rows)
                if rows
                else None
            ),
        }
    )
    return summary


def main() -> None:
    args = _parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    exact_ratios = ",".join(["0.5"] * 24)
    common = [
        sys.executable,
        "-m",
        "evaluation.evaluate_co3d",
        "--attention",
        "sparse",
        "--sparse-backend",
        "fp16_sparse",
        "--sparse-ratio",
        "0.5",
        "--layer-sparse-ratios",
        exact_ratios,
        "--pool-mode",
        "dual_budget",
        "--selection-scope",
        "all_heads_global_safe",
        "--dtype",
        "float16",
        "--num-frames",
        str(args.num_frames),
        "--seed",
        "0",
        "--profile",
    ]
    if args.scope == "smoke":
        common.extend(("--categories", args.categories, "--max-sequences", "1"))
    elif args.scope == "fast":
        common.append("--fast-eval")
    if args.resume:
        common.append("--resume")

    outputs = {
        "stable_1d": args.output_dir / f"{args.scope}_stable_1d_exact50.json",
        "temporal_stage2": args.output_dir / f"{args.scope}_temporal_l11_l16_exact50.json",
    }
    experiments = {
        "stable_1d": ("frame_major_1d", None),
        "temporal_stage2": ("temporal_ragged_3d_stage2", "11,12,13,14,15,16"),
    }
    for name, (layout, temporal_layers) in experiments.items():
        command = [*common, "--token-layout", layout, "--output", str(outputs[name])]
        if temporal_layers is not None:
            command.extend(("--temporal-ragged-layer-ids", temporal_layers))
        subprocess.run(command, check=True)

    summary = {name: _summarize(path) for name, path in outputs.items()}
    summary_path = args.output_dir / f"{args.scope}_SUMMARY.json"
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"Saved: {summary_path.resolve()}")


if __name__ == "__main__":
    main()
