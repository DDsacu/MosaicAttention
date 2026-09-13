"""Collect dense-teacher marginal curves for a frozen Dynamic Dual selector.

The collector is diagnostic-only.  It restores already-fitted per-layer
conditional scorers, evaluates several effective-token-pair budgets, and
writes inference-visible context plus dense PV/output proxy measurements.
Router fitting is intentionally performed by a separate CPU-only script.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from evaluation.analyze_dynamic_dual_selector import (
    _match_one_mask,
    _prepare_layer,
    _select_score,
)
from evaluation.analyze_dual_teacher_calibration import _parse_categories
from evaluation.analyze_ragged_2d_layout_oracle import _oracle_metrics
from evaluation.analyze_spatiotemporal_layout_oracle import (
    _capture_qkv,
    _parse_ids,
    _sample_paths,
)
from evaluation.analyze_anemoi_ragged_2d_p2 import build_anemoi_physical_layout
from evaluation.common import seed_everything, write_json_atomic
from evaluation.model_runner import RunnerConfig, VGGTInferenceRunner
from evaluation.pose_inference import configure_camera_only
from sparse_vggt.anemoi_ragged_2d import build_anemoi_ragged_2d_layout
from sparse_vggt.dynamic_dual_calibration import ConditionalDualCalibrator
from sparse_vggt.dynamic_selector_routing import context_descriptor
from sparse_vggt.effective_budget import effective_token_pairs
from sparse_vggt.schedule import allocate_integer_removal_budget


def _parse_deltas(value: str) -> tuple[float, ...]:
    result = tuple(float(item.strip()) for item in value.split(",") if item.strip())
    if not result or len(set(result)) != len(result):
        raise ValueError("budget deltas must be non-empty and unique")
    if any(not -0.5 < item < 0.5 for item in result) or 0.0 not in result:
        raise ValueError("budget deltas must be in (-0.5,0.5) and contain 0")
    return result


def _mode(delta: float) -> str:
    sign = "p" if delta >= 0 else "m"
    return f"delta_{sign}{abs(delta):.3f}".replace(".", "_")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-json", type=Path, required=True)
    parser.add_argument("--sample-root", type=Path, default=Path("/home/pzz/data/CO3Dv2_sample"))
    parser.add_argument("--anemoi-root", type=Path, default=Path("/home/pzz/anemoi-sparsevggt"))
    parser.add_argument("--categories", required=True)
    parser.add_argument("--num-frames", type=int, default=10)
    parser.add_argument("--layers", default="12,13,14,15")
    parser.add_argument("--heads", default="all")
    parser.add_argument("--sparse-ratio", type=float, default=0.5)
    parser.add_argument("--budget-deltas", default="-0.10,-0.05,0,0.05,0.10")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--split-name", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0 <= args.sparse_ratio < 1:
        raise ValueError("sparse ratio must be in [0,1)")
    categories = _parse_categories(args.categories)
    layers = _parse_ids(args.layers)
    deltas = _parse_deltas(args.budget_deltas)
    calibration = json.loads(args.calibration_json.read_text(encoding="utf-8"))
    metadata = calibration.get("conditional_calibrators", {})
    if set(str(layer) for layer in layers) - metadata.keys():
        raise ValueError("calibration JSON does not contain every requested layer")
    models = {
        layer: ConditionalDualCalibrator.from_metadata(metadata[str(layer)])
        for layer in layers
    }

    seed_everything(args.seed)
    runner = configure_camera_only(
        VGGTInferenceRunner(RunnerConfig(attention="dense", dtype="float16", device="cuda"))
    )
    head_ids = (
        tuple(range(runner.model.aggregator.global_blocks[0].attn.num_heads))
        if args.heads == "all"
        else _parse_ids(args.heads)
    )
    if any(models[layer].num_heads != len(head_ids) for layer in layers):
        raise ValueError("calibrator head count does not match requested heads")

    samples = []
    for category in categories:
        sequence, paths = _sample_paths(
            args.sample_root.resolve(), category, frames=args.num_frames, seed=args.seed
        )
        images = runner.load_images(paths)
        height, width = int(images.shape[-2] // 14), int(images.shape[-1] // 14)
        captured = _capture_qkv(runner, images, layer_ids=layers, head_ids=head_ids)
        ragged = build_anemoi_ragged_2d_layout(
            frames=args.num_frames,
            grid_height=height,
            grid_width=width,
            device=runner.device,
            anemoi_root=args.anemoi_root,
        )
        layout = build_anemoi_physical_layout(
            ragged,
            special_tokens=int(captured[layers[0]]["special_k"].shape[-2]),
            device=runner.device,
        )
        removals = allocate_integer_removal_budget(
            [args.sparse_ratio] * 24,
            total_blocks=layout.key_blocks,
            forced_blocks=int(layout.forced_k_blocks.sum()),
        )
        per_layer = {}
        for layer in layers:
            item = _prepare_layer(
                captured[layer],
                ragged_meta=ragged,
                layout=layout,
                frames=args.num_frames,
                grid_height=height,
                grid_width=width,
                device=runner.device,
            )
            score = models[layer].predict(item["features"], item["context"])[0]
            selector = lambda count, score=score: _select_score(score, layout, count)
            base_physical = len(head_ids) * layout.query_blocks * (
                layout.key_blocks - removals[layer]
            )
            # The reference effective budget remains the old Current Dual
            # contract, matching P0 and preventing a better scorer from being
            # rewarded for retaining a larger ragged real-token area.
            from evaluation.analyze_anemoi_ragged_2d_p2 import _dual_exact_selection

            current_mask = _dual_exact_selection(
                item["average"],
                item["maximum"],
                layout=layout,
                target_total_pairs=base_physical,
            )
            reference_effective = effective_token_pairs(
                current_mask, layout.q_counts, layout.k_counts
            )
            masks = {"current": current_mask}
            matches = {}
            for delta in deltas:
                target = int(round(reference_effective * (1.0 + delta)))
                mask, match = _match_one_mask(
                    selector,
                    target_effective=target,
                    layout=layout,
                    heads=len(head_ids),
                )
                masks[_mode(delta)] = mask
                matches[_mode(delta)] = {"delta": delta, **match}
            metrics = _oracle_metrics(
                captured[layer],
                layout,
                target_total_pairs=base_physical,
                device=runner.device,
                extra_selections=masks,
                allow_variable_extra_physical_budget=True,
            )
            per_layer[str(layer)] = {
                "context_descriptor": context_descriptor(item["context"])[0].cpu().tolist(),
                "reference_effective_pairs": reference_effective,
                "matches": matches,
                "metrics": metrics,
            }
            print(
                f"[routing-collect] {args.split_name} {category} F{args.num_frames} "
                f"{height}x{width} L{layer:02d}",
                flush=True,
            )
        samples.append(
            {
                "category": category,
                "sequence": sequence,
                "frames": args.num_frames,
                "patch_grid": [height, width],
                "per_layer": per_layer,
            }
        )
    payload = {
        "schema_version": 1,
        "experiment": "Dynamic Dual teacher marginal routing collection",
        "diagnostic_only": True,
        "split_name": args.split_name,
        "calibration_json": str(args.calibration_json.resolve()),
        "categories": categories,
        "frames": args.num_frames,
        "layers": layers,
        "heads": head_ids,
        "sparse_ratio": args.sparse_ratio,
        "budget_deltas": deltas,
        "samples": samples,
    }
    write_json_atomic(args.output, payload)
    print(f"Saved: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
