"""Summarize completed Dynamic Dual multi-frame LOFO artifacts."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("results/dynamic_dual_selector_p0/stage1_multiframe"),
    )
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def _percent_change(value: float, reference: float) -> float:
    return 100.0 * (value / reference - 1.0)


def summarize(input_dir: Path) -> str:
    rows = []
    for path in sorted(input_dir.glob("lofo_f*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        validation_frames = tuple(int(value) for value in payload["validation_frames"])
        if len(validation_frames) != 1:
            raise RuntimeError(f"LOFO artifact must have one validation frame: {path}")
        frame = validation_frames[0]
        summary = payload["summary_by_validation_frame"][str(frame)]
        current = float(summary["current"]["global_sparse_output_relative_l2"])
        conditional = float(
            summary["conditional"]["global_sparse_output_relative_l2"]
        )
        oracle = float(summary["oracle_pv"]["global_sparse_output_relative_l2"])
        dynamic = float(
            summary["selected_policy_dynamic_layer"]["global_sparse_output_relative_l2"]
        )
        sample_layer_wins = 0
        sample_layer_losses = 0
        category_wins = 0
        category_losses = 0
        max_budget_ppm = 0.0
        for sample in payload["validation_samples"]:
            current_diff = current_ref = conditional_diff = conditional_ref = 0.0
            for entry in sample["per_layer"].values():
                current_raw = entry["metrics"]["current"]["raw"]
                conditional_raw = entry["metrics"]["conditional"]["raw"]
                current_diff += float(current_raw["diff_sq"])
                current_ref += float(current_raw["ref_sq"])
                conditional_diff += float(conditional_raw["diff_sq"])
                conditional_ref += float(conditional_raw["ref_sq"])
                current_local = float(entry["metrics"]["current"]["sparse_output_relative_l2"])
                conditional_local = float(
                    entry["metrics"]["conditional"]["sparse_output_relative_l2"]
                )
                sample_layer_wins += conditional_local < current_local
                sample_layer_losses += conditional_local > current_local
                match = entry["selected_fixed_match"]
                max_budget_ppm = max(
                    max_budget_ppm,
                    abs(float(match["effective_budget_error"]))
                    / max(float(match["target_effective_pairs"]), 1.0)
                    * 1e6,
                )
            current_category = math.sqrt(current_diff / max(current_ref, 1e-20))
            conditional_category = math.sqrt(
                conditional_diff / max(conditional_ref, 1e-20)
            )
            category_wins += conditional_category < current_category
            category_losses += conditional_category > current_category
        rows.append(
            {
                "frame": frame,
                "current": current,
                "conditional": conditional,
                "oracle": oracle,
                "dynamic": dynamic,
                "change": _percent_change(conditional, current),
                "gap_closed": 100.0 * (current - conditional) / max(current - oracle, 1e-20),
                "category_wins": category_wins,
                "category_losses": category_losses,
                "sample_layer_wins": sample_layer_wins,
                "sample_layer_losses": sample_layer_losses,
                "max_budget_ppm": max_budget_ppm,
                "path": path,
            }
        )
    lines = [
        "# Dynamic Dual Stage 1: multi-frame LOFO",
        "",
        "Only successfully completed, non-empty `lofo_f*.json` artifacts are listed.",
        "",
        "| Held-out frames | Current L2 ↓ | Conditional L2 ↓ | Change | Gap closed | Dynamic-layer L2 ↓ | PV oracle L2 ↓ |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in sorted(rows, key=lambda item: item["frame"]):
        lines.append(
            f"| {row['frame']} | {row['current']:.5f} | "
            f"{row['conditional']:.5f} | {row['change']:+.2f}% | "
            f"{row['gap_closed']:.2f}% | {row['dynamic']:.5f} | "
            f"{row['oracle']:.5f} |"
        )
    if not rows:
        lines.extend(("", "No completed LOFO artifact is available yet."))
    else:
        wins = sum(row["conditional"] < row["current"] for row in rows)
        lines.extend(
            (
                "",
                f"Conditional beats Current on {wins}/{len(rows)} held-out frame counts.",
                "",
                "| Frames | Category W/L | Sample-layer W/L | Max fixed-budget error | Artifact |",
                "|---:|---:|---:|---:|---|",
            )
        )
        for row in sorted(rows, key=lambda item: item["frame"]):
            lines.append(
                f"| {row['frame']} | {row['category_wins']}/{row['category_losses']} | "
                f"{row['sample_layer_wins']}/{row['sample_layer_losses']} | "
                f"{row['max_budget_ppm']:.3f} ppm | "
                f"[{row['path'].name}]({row['path'].name}) |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    output = args.output or args.input_dir / "SUMMARY.md"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(summarize(args.input_dir), encoding="utf-8")
    print(output.resolve())


if __name__ == "__main__":
    main()
