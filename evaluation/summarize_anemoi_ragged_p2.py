"""Summarize an Anemoi ragged-2D P2 gate without rerunning VGGT.

The P2 oracle JSON intentionally stores raw squared-error accumulators.  This
tool re-aggregates them by layer, patch-grid, and category so that a favorable
result on one common resolution cannot hide failures on another geometry.
It is diagnostic-only and never imports or changes the production attention
path.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Iterable

from evaluation.common import write_json_atomic


BASELINE = "production_frame_major_1d"
RAGGED = "anemoi_ragged_2d_q128_region_k64x2"
BASELINE_DUAL = "dual_draft"
RAGGED_DUAL = "dual_region_coupled"


def _aggregate(
    entries: Iterable[dict[str, object]], layout: str, mode: str
) -> dict[str, float]:
    rows = [entry[layout][mode] for entry in entries]
    if not rows:
        raise ValueError("Cannot aggregate an empty P2 group")
    raw = [row["raw"] for row in rows]
    diff_sq = sum(float(item["diff_sq"]) for item in raw)
    ref_sq = sum(float(item["ref_sq"]) for item in raw)
    return {
        "relative_l2": math.sqrt(diff_sq / max(ref_sq, 1e-20)),
        "retained_dense_attention_mass": (
            sum(float(item["mass"]) for item in raw)
            / sum(int(item["queries"]) for item in raw)
        ),
        "useful_lane_utilization": sum(
            float(row["useful_lane_utilization"]) for row in rows
        )
        / len(rows),
    }


def _comparison(entries: list[dict[str, object]]) -> dict[str, object]:
    stable = _aggregate(entries, BASELINE, BASELINE_DUAL)
    ragged = _aggregate(entries, RAGGED, RAGGED_DUAL)
    stable_oracle = _aggregate(entries, BASELINE, "oracle_pv")
    ragged_oracle = _aggregate(entries, RAGGED, "oracle_pv")
    return {
        "stable_1d_dual": stable,
        "ragged_2d_dual": ragged,
        "dual_relative_l2_change_percent": (
            ragged["relative_l2"] / stable["relative_l2"] - 1.0
        )
        * 100.0,
        "stable_1d_oracle_pv": stable_oracle,
        "ragged_2d_oracle_pv": ragged_oracle,
        "oracle_pv_relative_l2_change_percent": (
            ragged_oracle["relative_l2"] / stable_oracle["relative_l2"] - 1.0
        )
        * 100.0,
    }


def summarize(payload: dict[str, object]) -> dict[str, object]:
    samples = payload.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError("P2 payload must contain non-empty samples")
    layer_ids = [int(layer) for layer in payload.get("layers", [])]
    if not layer_ids:
        raise ValueError("P2 payload must contain layer IDs")

    all_entries: list[dict[str, object]] = []
    per_layer_entries: dict[int, list[dict[str, object]]] = defaultdict(list)
    per_grid_entries: dict[str, list[dict[str, object]]] = defaultdict(list)
    per_category_entries: dict[str, list[dict[str, object]]] = defaultdict(list)
    grid_layouts: dict[str, dict[str, object]] = {}
    for sample in samples:
        category = str(sample["category"])
        grid = "x".join(str(value) for value in sample["patch_grid"])
        grid_layouts.setdefault(
            grid,
            {
                "baseline": sample["baseline_layout"],
                "ragged": sample["anemoi_layout"],
            },
        )
        per_layer = sample["per_layer"]
        for layer in layer_ids:
            entry = per_layer[str(layer)]
            all_entries.append(entry)
            per_layer_entries[layer].append(entry)
            per_grid_entries[grid].append(entry)
            per_category_entries[category].append(entry)

    overall = _comparison(all_entries)
    per_layer = {
        str(layer): _comparison(per_layer_entries[layer]) for layer in layer_ids
    }
    per_grid = {}
    for grid, entries in sorted(per_grid_entries.items()):
        row = _comparison(entries)
        row["num_categories"] = sum(
            "x".join(str(value) for value in sample["patch_grid"]) == grid
            for sample in samples
        )
        row["layouts"] = grid_layouts[grid]
        per_grid[grid] = row
    per_category = {
        category: _comparison(entries)
        for category, entries in sorted(per_category_entries.items())
    }
    dual_wins = sum(
        row["dual_relative_l2_change_percent"] < 0.0
        for row in per_category.values()
    )
    oracle_wins = sum(
        row["oracle_pv_relative_l2_change_percent"] < 0.0
        for row in per_category.values()
    )
    original_gate = payload.get("gate", {})
    prerequisites = bool(original_gate.get("budget_exact")) and bool(
        original_gate.get("full_mask_dense_invariant")
    )
    proceed = prerequisites and overall["dual_relative_l2_change_percent"] <= 0.0
    return {
        "schema_version": 1,
        "source_experiment": payload.get("experiment"),
        "categories": payload.get("categories"),
        "layers": layer_ids,
        "num_frames": payload.get("num_frames"),
        "sparse_ratio": payload.get("sparse_ratio"),
        "overall": overall,
        "per_layer": per_layer,
        "per_grid": per_grid,
        "per_category": per_category,
        "category_win_counts": {
            "ragged_dual_better": dual_wins,
            "ragged_oracle_pv_better": oracle_wins,
            "total": len(per_category),
        },
        "stage_decision": {
            "prerequisites_pass": prerequisites,
            "proceed_to_pack_execute": proceed,
            "reason": (
                "expanded proxy passed; pack/execute correctness may proceed"
                if proceed
                else "expanded actual-dual proxy failed; stop before pack/execute"
            ),
        },
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    payload = json.loads(args.input.read_text())
    summary = summarize(payload)
    write_json_atomic(args.output, summary)
    print(json.dumps(summary, indent=2))
    print(f"Saved: {args.output.resolve()}")


if __name__ == "__main__":
    main()
