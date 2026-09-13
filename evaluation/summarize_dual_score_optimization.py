"""Summarize Dual score diagnostics by layout, layer, and patch grid."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from evaluation.common import write_json_atomic


def _aggregate(entries: list[dict[str, object]], layout: str, mode: str) -> dict[str, float]:
    rows = [entry[layout][mode] for entry in entries]
    raw = [row["raw"] for row in rows]
    diff_sq = sum(float(item["diff_sq"]) for item in raw)
    ref_sq = sum(float(item["ref_sq"]) for item in raw)
    candidate_sq = sum(float(item["cand_sq"]) for item in raw)
    dot = sum(float(item["dot"]) for item in raw)
    return {
        "relative_l2": math.sqrt(diff_sq / max(ref_sq, 1e-20)),
        "retained_dense_attention_mass": (
            sum(float(item["mass"]) for item in raw)
            / sum(int(item["queries"]) for item in raw)
        ),
        "cosine": dot / math.sqrt(max(ref_sq * candidate_sq, 1e-20)),
        "mean_real_token_pairs": sum(float(row["real_token_pairs"]) for row in rows)
        / len(rows),
        "mean_useful_lane_utilization": sum(
            float(row["useful_lane_utilization"]) for row in rows
        )
        / len(rows),
    }


def summarize(payload: dict[str, object]) -> dict[str, object]:
    samples = payload.get("samples")
    modes = tuple(payload.get("score_modes", ()))
    layers = tuple(int(value) for value in payload.get("layers", ()))
    if not isinstance(samples, list) or not samples or not modes or not layers:
        raise ValueError("payload is missing samples, score_modes, or layers")
    layouts = ("production_frame_major_1d", "anemoi_ragged_2d_q128_region_k64x2")
    all_entries = []
    by_layer: dict[int, list] = defaultdict(list)
    by_grid: dict[str, list] = defaultdict(list)
    by_category: dict[str, list] = defaultdict(list)
    for sample in samples:
        grid = "x".join(str(value) for value in sample["patch_grid"])
        for layer in layers:
            entry = sample["per_layer"][str(layer)]
            all_entries.append(entry)
            by_layer[layer].append(entry)
            by_grid[grid].append(entry)
            by_category[str(sample["category"])].append(entry)

    def group(entries: list[dict[str, object]]) -> dict[str, object]:
        return {
            layout: {
                mode: _aggregate(entries, layout, mode)
                for mode in (*modes, "oracle_pv")
            }
            for layout in layouts
        }

    overall = group(all_entries)
    baseline_mode = "current_consensus"
    for layout in layouts:
        baseline = overall[layout][baseline_mode]["relative_l2"]
        for mode in modes:
            row = overall[layout][mode]
            row["relative_l2_change_vs_current_percent"] = (
                row["relative_l2"] / baseline - 1.0
            ) * 100.0
            oracle = overall[layout]["oracle_pv"]["relative_l2"]
            row["remaining_l2_gap_to_oracle"] = row["relative_l2"] - oracle
    return {
        "overall": overall,
        "per_layer": {str(key): group(value) for key, value in sorted(by_layer.items())},
        "per_grid": {key: group(value) for key, value in sorted(by_grid.items())},
        "per_category": {
            key: group(value) for key, value in sorted(by_category.items())
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = json.loads(args.input.read_text())
    result = summarize(payload)
    output = args.output or args.input.with_name(args.input.stem + "_summary.json")
    write_json_atomic(output, result)
    print(json.dumps(result["overall"], indent=2))
    print(f"Saved: {output.resolve()}")


if __name__ == "__main__":
    main()
