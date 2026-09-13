"""Freeze Top-K Dynamic-Dual layers from meta utility and score held-out data."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path

from evaluation.common import write_json_atomic


def _raw(entry: dict, mode: str) -> dict[str, float]:
    return entry["metrics"][mode]["raw"]


def _l2(diff_sq: float, ref_sq: float) -> float:
    return math.sqrt(diff_sq / max(ref_sq, 1e-20))


def summarize(payloads: list[dict], *, top_k: int) -> dict:
    layers: dict[int, dict] = {}
    meta = defaultdict(lambda: {"current": 0.0, "conditional": 0.0, "ref": 0.0})
    validation: list[tuple[str, int, int, dict]] = []
    calibrators: dict[str, dict] = {}

    for payload in payloads:
        for layer in map(int, payload["layers"]):
            if layer in layers:
                raise ValueError(f"duplicate layer across inputs: {layer}")
            layers[layer] = payload
            calibrators[str(layer)] = payload["conditional_calibrators"][str(layer)]
        for sample in payload["meta_samples"]:
            for layer_text, entry in sample["per_layer"].items():
                layer = int(layer_text)
                current = _raw(entry, "current")
                conditional = _raw(entry, "conditional")
                meta[layer]["current"] += float(current["diff_sq"])
                meta[layer]["conditional"] += float(conditional["diff_sq"])
                meta[layer]["ref"] += float(current["ref_sq"])
        for sample in payload["validation_samples"]:
            key = (str(sample["category"]), int(sample["frames"]))
            for layer_text, entry in sample["per_layer"].items():
                validation.append((*key, int(layer_text), entry))

    expected = set(range(24))
    if set(layers) != expected:
        raise ValueError(f"expected layers 0..23, got {sorted(layers)}")
    if not 0 < top_k <= len(layers):
        raise ValueError("top_k must be in [1, 24]")

    total_meta_ref = sum(row["ref"] for row in meta.values())
    ranking = []
    for layer in sorted(layers):
        row = meta[layer]
        gain = row["current"] - row["conditional"]
        ranking.append(
            {
                "layer": layer,
                "meta_current_l2": _l2(row["current"], row["ref"]),
                "meta_conditional_l2": _l2(row["conditional"], row["ref"]),
                "meta_diff_sq_reduction": gain,
                "meta_relative_diff_sq_reduction": gain / max(row["current"], 1e-20),
                "meta_global_utility": gain / max(total_meta_ref, 1e-20),
            }
        )
    ranking.sort(key=lambda row: (-row["meta_diff_sq_reduction"], row["layer"]))
    selected = {int(row["layer"]) for row in ranking[:top_k]}

    totals = {
        mode: {"diff": 0.0, "ref": 0.0}
        for mode in ("current", "topk", "all24", "oracle_pv")
    }
    by_sample = defaultdict(
        lambda: {
            mode: {"diff": 0.0, "ref": 0.0}
            for mode in ("current", "topk", "all24")
        }
    )
    for category, frames, layer, entry in validation:
        modes = {
            "current": "current",
            "topk": "conditional" if layer in selected else "current",
            "all24": "conditional",
            "oracle_pv": "oracle_pv",
        }
        for output_mode, source_mode in modes.items():
            raw = _raw(entry, source_mode)
            totals[output_mode]["diff"] += float(raw["diff_sq"])
            totals[output_mode]["ref"] += float(raw["ref_sq"])
            if output_mode != "oracle_pv":
                by_sample[(category, frames)][output_mode]["diff"] += float(raw["diff_sq"])
                by_sample[(category, frames)][output_mode]["ref"] += float(raw["ref_sq"])

    metrics = {
        mode: {"global_sparse_output_relative_l2": _l2(row["diff"], row["ref"])}
        for mode, row in totals.items()
    }
    current = metrics["current"]["global_sparse_output_relative_l2"]
    oracle = metrics["oracle_pv"]["global_sparse_output_relative_l2"]
    for mode in ("topk", "all24"):
        value = metrics[mode]["global_sparse_output_relative_l2"]
        wins = losses = 0
        for sample in by_sample.values():
            base = _l2(sample["current"]["diff"], sample["current"]["ref"])
            candidate = _l2(sample[mode]["diff"], sample[mode]["ref"])
            wins += candidate < base
            losses += candidate > base
        metrics[mode].update(
            {
                "relative_change_vs_current": value / current - 1.0,
                "current_to_oracle_gap_closed": (current - value)
                / max(current - oracle, 1e-20),
                "sample_wins": wins,
                "sample_losses": losses,
            }
        )

    return {
        "schema_version": 1,
        "selection_split": "meta only",
        "selection_metric": "sum(current_diff_sq - conditional_diff_sq)",
        "top_k": top_k,
        "selected_layers": sorted(selected),
        "ranking": ranking,
        "validation": metrics,
        "conditional_calibrators": calibrators,
    }


def _profile(summary: dict, selected: list[int], sources: list[Path]) -> dict:
    return {
        "schema_version": 1,
        "experiment": "Dynamic-Dual layer utility selection",
        "selection_split": summary["selection_split"],
        "selection_metric": summary["selection_metric"],
        "layers": selected,
        "source_artifacts": [str(path) for path in sources],
        "conditional_calibrators": {
            str(layer): summary["conditional_calibrators"][str(layer)]
            for layer in selected
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True)
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    payloads = [json.loads(path.read_text(encoding="utf-8")) for path in args.input]
    summary = summarize(payloads, top_k=args.top_k)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json_atomic(args.output_dir / "layer_utility_summary.json", summary)
    top_layers = list(summary["selected_layers"])
    write_json_atomic(
        args.output_dir / f"top{args.top_k}_profile.json",
        _profile(summary, top_layers, args.input),
    )
    write_json_atomic(
        args.output_dir / "all24_profile.json",
        _profile(summary, list(range(24)), args.input),
    )
    print(json.dumps({"selected_layers": top_layers, "validation": summary["validation"]}, indent=2))


if __name__ == "__main__":
    main()
