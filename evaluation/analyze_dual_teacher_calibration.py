"""Stage S1: calibration/validation split for a dense-teacher Dual rank model.

This is an offline, expanded-K64 diagnostic.  Dense PV block utility is used
only to fit per-layer/per-head ridge weights on the calibration categories.
Validation predictions consume pooled Avg/Max DraftMaps and valid counts only.
The production forward and selector are never patched.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from evaluation.analyze_anemoi_ragged_2d_p2 import (
    _extend_patch_scores,
    _selector_inputs,
    build_anemoi_physical_layout,
)
from evaluation.analyze_dual_score_optimization import _calibrated_selection
from evaluation.analyze_ragged_2d_layout_oracle import (
    _aggregate,
    _exact_all_heads_safe_mask,
    _gather_padded,
    _oracle_metrics,
    _score_blocks,
)
from evaluation.analyze_spatiotemporal_layout_oracle import (
    _capture_qkv,
    _parse_ids,
    _sample_paths,
)
from evaluation.common import seed_everything, stable_rng, write_json_atomic
from evaluation.model_runner import RunnerConfig, VGGTInferenceRunner
from evaluation.pose_inference import configure_camera_only
from sparse_vggt.anemoi_ragged_2d import (
    build_anemoi_ragged_2d_layout,
    predict_anemoi_ragged_dual_probabilities,
)
from sparse_vggt.dual_oracle_calibration import (
    dual_rank_features,
    fit_ridge_rank_calibrator,
    oracle_rank_target,
)
from sparse_vggt.schedule import allocate_integer_removal_budget


BASELINE_MODES = (
    "current_consensus",
    "rank_fusion",
    "head_ecdf_consensus",
    "area_head_ecdf_consensus",
)


def _parse_categories(value: str) -> tuple[str, ...]:
    result = tuple(item.strip() for item in value.split(",") if item.strip())
    if not result or len(set(result)) != len(result):
        raise ValueError("categories must be non-empty and unique")
    return result


def _oracle_pv_scores(
    tensors: dict[str, torch.Tensor], layout, *, device: torch.device
) -> torch.Tensor:
    patch_q = tensors["patch_q"].to(device).float()
    complete_k = torch.cat((tensors["patch_k"], tensors["special_k"]), dim=-2).to(device).float()
    complete_v = torch.cat((tensors["patch_v"], tensors["special_v"]), dim=-2).to(device).float()
    query = _gather_padded(patch_q, layout.q_indices)
    key = _gather_padded(complete_k, layout.k_indices)
    value = _gather_padded(complete_v, layout.k_indices)
    scores, _ = _score_blocks(query, key, value, layout=layout)
    return scores["oracle_pv"]


def _sample_calibration_blocks(
    features: torch.Tensor,
    target: torch.Tensor,
    eligible: torch.Tensor,
    *,
    maximum: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    positions = eligible.flatten().nonzero(as_tuple=False).flatten().cpu().tolist()
    if len(positions) > maximum:
        positions = stable_rng(seed, "dual-teacher-blocks").sample(positions, maximum)
    index = torch.tensor(sorted(positions), dtype=torch.long, device=features.device)
    batch, heads, query_blocks, key_blocks, feature_dim = features.shape
    sampled_features = features.reshape(batch, heads, query_blocks * key_blocks, feature_dim)
    sampled_target = target.reshape(batch, heads, query_blocks * key_blocks)
    sampled_features = sampled_features.index_select(-2, index).unsqueeze(-3)
    sampled_target = sampled_target.index_select(-1, index).unsqueeze(-2)
    sampled_eligible = torch.ones(1, index.numel(), dtype=torch.bool)
    return sampled_features.cpu(), sampled_target.cpu(), sampled_eligible


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-root", type=Path, default=Path("/home/pzz/data/CO3Dv2_sample"))
    parser.add_argument("--anemoi-root", type=Path, default=Path("/home/pzz/anemoi-sparsevggt"))
    parser.add_argument("--calibration-categories", required=True)
    parser.add_argument("--validation-categories", required=True)
    parser.add_argument("--num-frames", type=int, default=10)
    parser.add_argument("--layers", default="12,13,14,15")
    parser.add_argument("--heads", default="all")
    parser.add_argument("--sparse-ratio", type=float, default=0.5)
    parser.add_argument("--max-calibration-blocks", type=int, default=4096)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/anemoi_ragged_2d_p2/selector_score/s1_teacher.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    calibration_categories = _parse_categories(args.calibration_categories)
    validation_categories = _parse_categories(args.validation_categories)
    if set(calibration_categories) & set(validation_categories):
        raise ValueError("calibration and validation categories must be disjoint")
    layer_ids = _parse_ids(args.layers)
    seed_everything(args.seed)
    runner = configure_camera_only(
        VGGTInferenceRunner(RunnerConfig(attention="dense", dtype="float16", device="cuda"))
    )
    head_ids = (
        tuple(range(runner.model.aggregator.global_blocks[0].attn.num_heads))
        if args.heads == "all"
        else _parse_ids(args.heads)
    )
    calibration = {
        layer: {"features": [], "targets": [], "eligible": []}
        for layer in layer_ids
    }
    calibration_samples = []
    for category_index, category in enumerate(calibration_categories):
        sequence, paths = _sample_paths(
            args.sample_root.resolve(), category, frames=args.num_frames, seed=args.seed
        )
        images = runner.load_images(paths)
        height, width = int(images.shape[-2] // 14), int(images.shape[-1] // 14)
        captured = _capture_qkv(runner, images, layer_ids=layer_ids, head_ids=head_ids)
        ragged_meta = build_anemoi_ragged_2d_layout(
            frames=args.num_frames,
            grid_height=height,
            grid_width=width,
            device=runner.device,
            anemoi_root=args.anemoi_root,
        )
        layout = build_anemoi_physical_layout(
            ragged_meta,
            special_tokens=int(captured[layer_ids[0]]["special_k"].shape[-2]),
            device=runner.device,
        )
        eligible = (layout.q_counts > 0).view(-1, 1) & (
            ((layout.k_counts > 0) & ~layout.forced_k_blocks).view(1, -1)
        )
        for layer in layer_ids:
            patch_q, patch_k = _selector_inputs(captured[layer], device=runner.device)
            average, maximum = predict_anemoi_ragged_dual_probabilities(
                patch_q, patch_k, layout=ragged_meta
            )
            average = _extend_patch_scores(
                average.repeat_interleave(2, dim=-1), key_blocks=layout.key_blocks
            )
            maximum = _extend_patch_scores(
                maximum.repeat_interleave(2, dim=-1), key_blocks=layout.key_blocks
            )
            features = dual_rank_features(
                average, maximum, key_valid_counts=layout.k_counts
            )
            target = oracle_rank_target(
                _oracle_pv_scores(captured[layer], layout, device=runner.device)
            ).unsqueeze(0)
            sampled = _sample_calibration_blocks(
                features,
                target,
                eligible,
                maximum=args.max_calibration_blocks,
                seed=args.seed * 10000 + category_index * 100 + layer,
            )
            calibration[layer]["features"].append(sampled[0])
            calibration[layer]["targets"].append(sampled[1])
            calibration[layer]["eligible"].append(sampled[2])
            print(f"[dual-teacher-cal] {category} {height}x{width} L{layer:02d}", flush=True)
        calibration_samples.append({"category": category, "sequence": sequence, "patch_grid": [height, width]})

    calibrators = {
        layer: fit_ridge_rank_calibrator(
            calibration[layer]["features"],
            calibration[layer]["targets"],
            calibration[layer]["eligible"],
            ridge=args.ridge,
        )
        for layer in layer_ids
    }
    rows = []
    validation_samples = []
    for category in validation_categories:
        sequence, paths = _sample_paths(
            args.sample_root.resolve(), category, frames=args.num_frames, seed=args.seed
        )
        images = runner.load_images(paths)
        height, width = int(images.shape[-2] // 14), int(images.shape[-1] // 14)
        captured = _capture_qkv(runner, images, layer_ids=layer_ids, head_ids=head_ids)
        ragged_meta = build_anemoi_ragged_2d_layout(
            frames=args.num_frames,
            grid_height=height,
            grid_width=width,
            device=runner.device,
            anemoi_root=args.anemoi_root,
        )
        layout = build_anemoi_physical_layout(
            ragged_meta,
            special_tokens=int(captured[layer_ids[0]]["special_k"].shape[-2]),
            device=runner.device,
        )
        removals = allocate_integer_removal_budget(
            [args.sparse_ratio] * 24,
            total_blocks=layout.key_blocks,
            forced_blocks=int(layout.forced_k_blocks.sum()),
        )
        per_layer = {}
        for layer in layer_ids:
            target_pairs = len(head_ids) * layout.query_blocks * (
                layout.key_blocks - removals[layer]
            )
            patch_q, patch_k = _selector_inputs(captured[layer], device=runner.device)
            average, maximum = predict_anemoi_ragged_dual_probabilities(
                patch_q, patch_k, layout=ragged_meta
            )
            average = _extend_patch_scores(
                average.repeat_interleave(2, dim=-1), key_blocks=layout.key_blocks
            )
            maximum = _extend_patch_scores(
                maximum.repeat_interleave(2, dim=-1), key_blocks=layout.key_blocks
            )
            selections = {
                mode: _calibrated_selection(
                    average,
                    maximum,
                    layout=layout,
                    target_total_pairs=target_pairs,
                    mode=mode,
                )
                for mode in BASELINE_MODES
            }
            features = dual_rank_features(
                average, maximum, key_valid_counts=layout.k_counts
            )
            learned_score = calibrators[layer].predict(features)[0]
            selections["oracle_calibrated_rank"] = _exact_all_heads_safe_mask(
                learned_score,
                active_q=layout.q_counts > 0,
                selectable_k=(layout.k_counts > 0) & ~layout.forced_k_blocks,
                forced_k=layout.forced_k_blocks,
                target_total_pairs=target_pairs,
            )
            metrics = _oracle_metrics(
                captured[layer],
                layout,
                target_total_pairs=target_pairs,
                device=runner.device,
                extra_selections=selections,
            )
            rows.append(metrics)
            per_layer[str(layer)] = metrics
            print(f"[dual-teacher-val] {category} {height}x{width} L{layer:02d}", flush=True)
        validation_samples.append(
            {"category": category, "sequence": sequence, "patch_grid": [height, width], "per_layer": per_layer}
        )

    modes = (*BASELINE_MODES, "oracle_calibrated_rank", "oracle_pv")
    summary = {mode: _aggregate(rows, mode) for mode in modes}
    payload = {
        "schema_version": 1,
        "experiment": "Dual pooling dense-teacher rank calibration S1",
        "diagnostic_only": True,
        "model_forward_modified": False,
        "ragged_lowering": "expanded_k64",
        "oracle_available_during_validation_prediction": False,
        "calibration_categories": calibration_categories,
        "validation_categories": validation_categories,
        "layers": layer_ids,
        "heads": head_ids,
        "num_frames": args.num_frames,
        "sparse_ratio": args.sparse_ratio,
        "ridge": args.ridge,
        "calibrators": {str(layer): calibrators[layer].metadata() for layer in layer_ids},
        "summary": summary,
        "calibration_samples": calibration_samples,
        "validation_samples": validation_samples,
    }
    write_json_atomic(args.output, payload)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
