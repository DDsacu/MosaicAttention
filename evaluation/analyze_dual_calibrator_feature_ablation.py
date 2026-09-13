"""Retrain-and-evaluate leave-one-feature-out Dual calibrator ablations.

This is an offline diagnostic. It reuses the production feature definitions,
dense-PV teacher, and exact effective-token-pair matching without modifying the
production attention path.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import torch

from evaluation.analyze_anemoi_ragged_2d_p2 import build_anemoi_physical_layout
from evaluation.analyze_dynamic_dual_selector import (
    _dual_exact_selection,
    _fit_cache_path,
    _load_fit_cache,
    _match_one_mask,
    _parse_categories,
    _parse_frame_counts,
    _prepare_layer,
    _sample_fit_blocks,
    _sample_paths,
    _select_score,
    _write_fit_cache,
)
from evaluation.analyze_ragged_2d_layout_oracle import _aggregate, _oracle_metrics
from evaluation.analyze_spatiotemporal_layout_oracle import _capture_qkv, _parse_ids
from evaluation.common import seed_everything, write_json_atomic
from evaluation.model_runner import RunnerConfig, VGGTInferenceRunner
from evaluation.pose_inference import configure_camera_only
from sparse_vggt.anemoi_ragged_2d import build_anemoi_ragged_2d_layout
from sparse_vggt.dynamic_dual_calibration import (
    ALL_INTERACTION_CONTEXT,
    BASE_FEATURES,
    CONTEXT_FEATURE_NAMES,
    CONTEXT_FEATURES,
    INTERACTION_CONTEXT,
    ConditionalDualCalibrator,
    _conditional_design,
    _sample_context_summary,
    global_oracle_rank_target,
)
from sparse_vggt.effective_budget import effective_token_pairs
from sparse_vggt.schedule import allocate_integer_removal_budget


BLOCK_FEATURE_NAMES = (
    "avg_row_rank",
    "max_row_rank",
    "avg_head_ecdf",
    "max_head_ecdf",
    "agreement",
    "rank_product",
    "valid_area",
)


def ablation_variants(
    num_heads: int,
    interaction_context: tuple[int, ...] = INTERACTION_CONTEXT,
) -> dict[str, tuple[int, ...]]:
    """Return retained design columns for every retrained ablation."""
    total = BASE_FEATURES + CONTEXT_FEATURES + BASE_FEATURES * len(interaction_context) + num_heads
    base = set(range(BASE_FEATURES))
    context = set(range(BASE_FEATURES, BASE_FEATURES + CONTEXT_FEATURES))
    interaction_start = BASE_FEATURES + CONTEXT_FEATURES
    interaction = set(range(interaction_start, interaction_start + BASE_FEATURES * len(interaction_context)))
    head = set(range(interaction_start + BASE_FEATURES * len(interaction_context), total))

    def without(*groups: set[int]) -> tuple[int, ...]:
        removed = set().union(*groups)
        return tuple(index for index in range(total) if index not in removed)

    def interaction_columns(features: set[int]) -> set[int]:
        columns: set[int] = set()
        for feature in features.intersection(interaction_context):
            offset = interaction_context.index(feature)
            columns.update(
                interaction_start + block * len(interaction_context) + offset
                for block in range(BASE_FEATURES)
            )
        return columns

    def context_columns(features: set[int]) -> set[int]:
        return {
            *(BASE_FEATURES + feature for feature in features),
            *interaction_columns(features),
        }

    variants = {"full": tuple(range(total))}
    for feature, name in enumerate(BLOCK_FEATURE_NAMES):
        coupled = {interaction_start + feature * len(interaction_context) + item for item in range(len(interaction_context))}
        variants[f"drop_block_{name}"] = without({feature}, coupled)
    for context_feature, name in enumerate(CONTEXT_FEATURE_NAMES):
        coupled = set()
        if context_feature in interaction_context:
            dynamic_index = interaction_context.index(context_feature)
            coupled = {
                interaction_start + feature * len(interaction_context) + dynamic_index
                for feature in range(BASE_FEATURES)
            }
        variants[f"drop_context_{name}"] = without({BASE_FEATURES + context_feature}, coupled)

    variants["no_interactions"] = without(interaction)
    variants["drop_max_head_ecdf_no_interactions"] = without({3}, interaction)
    variants["no_head_identity"] = without(head)
    variants["no_context"] = without(context, interaction)
    variants["no_static_context"] = without(context_columns(set(range(6))))
    variants["no_dynamic_context"] = without(context_columns(set(range(6, 11))))
    variants["no_static_interactions"] = without(interaction_columns(set(range(6))))
    variants["no_dynamic_interactions"] = without(interaction_columns(set(range(6, 11))))
    variants["no_geometry_context"] = without(context_columns({1, 2, 3}))
    variants["no_fill_context"] = without(context_columns({4, 5}))

    avg_removed = {1, 3, 4, 5}
    avg_context_removed = {7, 8, 10}
    max_removed = {0, 2, 4, 5}
    max_context_removed = {6, 8, 9}
    for name, block_removed, context_removed in (
        ("avg_only", avg_removed, avg_context_removed),
        ("max_only", max_removed, max_context_removed),
    ):
        removed = set(block_removed)
        for feature in block_removed:
            removed.update(
                interaction_start + feature * len(interaction_context) + item
                for item in range(len(interaction_context))
            )
        for context_feature in context_removed:
            removed.add(BASE_FEATURES + context_feature)
            dynamic_index = interaction_context.index(context_feature)
            removed.update(
                interaction_start + feature * len(interaction_context) + dynamic_index
                for feature in range(BASE_FEATURES)
            )
        variants[name] = without(removed)
    return variants


def fit_ablation_models(
    feature_batches: list[torch.Tensor],
    context_batches: list[torch.Tensor],
    target_batches: list[torch.Tensor],
    eligible_batches: list[torch.Tensor],
    *,
    ridge: float,
    interaction_context: tuple[int, ...] = INTERACTION_CONTEXT,
) -> dict[str, ConditionalDualCalibrator]:
    """Build the fit Gram matrix once, then solve every column ablation."""
    heads = feature_batches[0].shape[1]
    designs, targets, summaries = [], [], []
    for features, context, target, eligible in zip(
        feature_batches, context_batches, target_batches, eligible_batches
    ):
        design = _conditional_design(
            features, context, interaction_context=interaction_context
        )
        mask = eligible.to(features.device).view(1, 1, *eligible.shape).expand(features.shape[:-1])
        designs.append(design[mask].double().cpu())
        targets.append(target[mask].double().cpu())
        summaries.append(_sample_context_summary(context).double().cpu())
    x, y = torch.cat(designs), torch.cat(targets)
    mean = x.mean(dim=0)
    scale = x.std(dim=0, unbiased=False).clamp_min(1e-6)
    normalized = (x - mean) / scale
    augmented = torch.cat((normalized, torch.ones(normalized.shape[0], 1, dtype=normalized.dtype)), dim=-1)
    gram = augmented.T @ augmented
    rhs = augmented.T @ y
    context_summary = torch.cat(summaries)
    context_mean = context_summary.mean(dim=0)
    context_scale = context_summary.std(dim=0, unbiased=False).clamp_min(1e-4)

    models = {}
    feature_count = x.shape[1]
    for name, retained in ablation_variants(heads, interaction_context).items():
        indices = torch.tensor((*retained, feature_count), dtype=torch.long)
        subgram = gram.index_select(0, indices).index_select(1, indices).clone()
        subrhs = rhs.index_select(0, indices)
        subgram.diagonal()[:-1].add_(ridge)
        solution = torch.linalg.solve(subgram, subrhs)
        normalized_weights = torch.zeros(feature_count, dtype=torch.float64)
        normalized_weights[list(retained)] = solution[:-1]
        raw_weights = normalized_weights / scale
        raw_bias = solution[-1] - (mean * raw_weights).sum()
        models[name] = ConditionalDualCalibrator(
            weights=raw_weights.float(),
            bias=raw_bias.float(),
            num_heads=heads,
            context_mean=context_mean.float(),
            context_scale=context_scale.float(),
            interaction_context=interaction_context,
        )
    return models


def _rank_stats(prediction: torch.Tensor, target: torch.Tensor, eligible: torch.Tensor) -> dict[str, float]:
    valid = eligible.view(1, *eligible.shape).expand_as(prediction)
    pred = prediction[valid].float()
    truth = target[valid].float()
    pred_rank = global_oracle_rank_target(prediction, eligible)[valid].float()
    return {
        "count": int(pred.numel()),
        "squared_error": float((pred - truth).square().sum()),
        "rank_x": float(pred_rank.sum()),
        "rank_y": float(truth.sum()),
        "rank_x2": float(pred_rank.square().sum()),
        "rank_y2": float(truth.square().sum()),
        "rank_xy": float((pred_rank * truth).sum()),
    }


def _merge_rank_stats(rows: list[dict[str, float]]) -> dict[str, float]:
    merged = {key: sum(row[key] for row in rows) for key in rows[0]}
    count = merged["count"]
    covariance = merged["rank_xy"] - merged["rank_x"] * merged["rank_y"] / count
    x_var = merged["rank_x2"] - merged["rank_x"] ** 2 / count
    y_var = merged["rank_y2"] - merged["rank_y"] ** 2 / count
    return {
        "prediction_mse": merged["squared_error"] / count,
        "global_spearman": covariance / math.sqrt(max(x_var * y_var, 1e-20)),
        "eligible_blocks": int(count),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-root", type=Path, default=Path("/home/pzz/data/CO3Dv2_sample"))
    parser.add_argument("--anemoi-root", type=Path, default=Path("/home/pzz/anemoi"))
    parser.add_argument("--checkpoint", default="facebook/VGGT-1B")
    parser.add_argument("--fit-categories", required=True)
    parser.add_argument("--validation-categories", required=True)
    parser.add_argument("--fit-frames", default="4,8,16")
    parser.add_argument("--validation-frames", default="10")
    parser.add_argument("--layers", default="12,13,14,15")
    parser.add_argument("--heads", default="all")
    parser.add_argument("--sparse-ratio", type=float, default=0.5)
    parser.add_argument("--max-fit-blocks", type=int, default=1024)
    parser.add_argument("--fit-cache-dir", type=Path, default=None)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument(
        "--interaction-context",
        choices=("dynamic", "all"),
        default="dynamic",
        help="Opt-in static-context interactions; dynamic preserves old profiles.",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    fit_categories = _parse_categories(args.fit_categories)
    validation_categories = _parse_categories(args.validation_categories)
    if set(fit_categories) & set(validation_categories):
        raise ValueError("fit and validation categories must be disjoint")
    fit_frames = _parse_frame_counts(args.fit_frames, fallback=10)
    validation_frames = _parse_frame_counts(args.validation_frames, fallback=10)
    layer_ids = _parse_ids(args.layers)
    interaction_context = (
        ALL_INTERACTION_CONTEXT
        if args.interaction_context == "all"
        else INTERACTION_CONTEXT
    )
    seed_everything(args.seed)
    runner = configure_camera_only(
        VGGTInferenceRunner(
            RunnerConfig(checkpoint=args.checkpoint, attention="dense", dtype="float16", device="cuda")
        )
    )
    blocks = runner.global_blocks()
    head_ids = tuple(range(blocks[0].attn.num_heads)) if args.heads == "all" else _parse_ids(args.heads)
    heads = len(head_ids)
    fit_data = {
        layer: {"features": [], "contexts": [], "targets": [], "eligible": []}
        for layer in layer_ids
    }

    for category_index, category in enumerate(fit_categories):
        for frames in fit_frames:
            cache_path = None
            cache = None
            if args.fit_cache_dir is not None:
                cache_path = _fit_cache_path(
                    args.fit_cache_dir, category=category, frames=frames,
                    layer_ids=layer_ids, head_ids=head_ids,
                    maximum=args.max_fit_blocks, seed=args.seed,
                )
                cache = _load_fit_cache(cache_path, layer_ids=layer_ids)
            if cache is None:
                sequence, paths = _sample_paths(args.sample_root.resolve(), category, frames=frames, seed=args.seed)
                images = runner.load_images(paths)
                height, width = int(images.shape[-2] // 14), int(images.shape[-1] // 14)
                captured = _capture_qkv(runner, images, layer_ids=layer_ids, head_ids=head_ids)
                ragged = build_anemoi_ragged_2d_layout(
                    frames=frames, grid_height=height, grid_width=width,
                    device=runner.device, anemoi_root=args.anemoi_root,
                )
                layout = build_anemoi_physical_layout(
                    ragged, special_tokens=int(captured[layer_ids[0]]["special_k"].shape[-2]),
                    device=runner.device,
                )
                eligible = (layout.q_counts > 0).view(-1, 1) & (
                    ((layout.k_counts > 0) & ~layout.forced_k_blocks).view(1, -1)
                )
                cache_layers = {}
                for layer in layer_ids:
                    item = _prepare_layer(
                        captured[layer], ragged_meta=ragged, layout=layout,
                        frames=frames, grid_height=height, grid_width=width,
                        device=runner.device,
                    )
                    target = global_oracle_rank_target(item["oracle"], eligible).unsqueeze(0)
                    sampled = _sample_fit_blocks(
                        item["features"], target, target, eligible,
                        maximum=args.max_fit_blocks,
                        seed=args.seed * 1_000_000 + category_index * 10_000 + frames * 100 + layer,
                    )
                    cache_layers[str(layer)] = {
                        "features": sampled[0], "context": item["context"].cpu(),
                        "per_head_target": sampled[1], "global_target": sampled[2],
                        "eligible": sampled[3],
                    }
                cache = {
                    "schema_version": 1, "category": category, "sequence": sequence,
                    "frames": frames, "patch_grid": [height, width], "layers": layer_ids,
                    "heads": head_ids, "max_fit_blocks": args.max_fit_blocks,
                    "seed": args.seed, "per_layer": cache_layers,
                }
                if cache_path is not None:
                    _write_fit_cache(cache_path, cache)
            for layer in layer_ids:
                item = cache["per_layer"][str(layer)]
                fit_data[layer]["features"].append(item["features"])
                fit_data[layer]["contexts"].append(item["context"])
                fit_data[layer]["targets"].append(item["global_target"])
                fit_data[layer]["eligible"].append(item["eligible"])
            print(f"[feature-fit] {category} F{frames}", flush=True)

    models = {
        layer: fit_ablation_models(
            fit_data[layer]["features"], fit_data[layer]["contexts"],
            fit_data[layer]["targets"], fit_data[layer]["eligible"], ridge=args.ridge,
            interaction_context=interaction_context,
        )
        for layer in layer_ids
    }
    variant_names = tuple(next(iter(models.values())))
    rows = {name: [] for name in variant_names}
    rows_by_layer = {layer: {name: [] for name in variant_names} for layer in layer_ids}
    rows_by_frame = {frames: {name: [] for name in variant_names} for frames in validation_frames}
    rows_by_grid: dict[str, dict[str, list[dict[str, object]]]] = {}
    rank_rows = {name: [] for name in variant_names}
    rank_rows_by_layer = {layer: {name: [] for name in variant_names} for layer in layer_ids}
    rank_rows_by_frame = {frames: {name: [] for name in variant_names} for frames in validation_frames}
    rank_rows_by_grid: dict[str, dict[str, list[dict[str, float]]]] = {}
    samples = []

    for category in validation_categories:
        for frames in validation_frames:
            sequence, paths = _sample_paths(args.sample_root.resolve(), category, frames=frames, seed=args.seed)
            images = runner.load_images(paths)
            height, width = int(images.shape[-2] // 14), int(images.shape[-1] // 14)
            grid_key = f"{height}x{width}"
            rows_by_grid.setdefault(grid_key, {name: [] for name in variant_names})
            rank_rows_by_grid.setdefault(grid_key, {name: [] for name in variant_names})
            captured = _capture_qkv(runner, images, layer_ids=layer_ids, head_ids=head_ids)
            ragged = build_anemoi_ragged_2d_layout(
                frames=frames, grid_height=height, grid_width=width,
                device=runner.device, anemoi_root=args.anemoi_root,
            )
            layout = build_anemoi_physical_layout(
                ragged, special_tokens=int(captured[layer_ids[0]]["special_k"].shape[-2]),
                device=runner.device,
            )
            removals = allocate_integer_removal_budget(
                [args.sparse_ratio] * len(blocks), total_blocks=layout.key_blocks,
                forced_blocks=int(layout.forced_k_blocks.sum()),
            )
            sample_layers = {}
            for layer in layer_ids:
                item = _prepare_layer(
                    captured[layer], ragged_meta=ragged, layout=layout,
                    frames=frames, grid_height=height, grid_width=width,
                    device=runner.device,
                )
                eligible = (layout.q_counts > 0).view(-1, 1) & (
                    ((layout.k_counts > 0) & ~layout.forced_k_blocks).view(1, -1)
                )
                target = global_oracle_rank_target(item["oracle"], eligible)
                base_pairs = heads * layout.query_blocks * (layout.key_blocks - removals[layer])
                current_mask = _dual_exact_selection(
                    item["average"], item["maximum"],
                    layout=layout, target_total_pairs=base_pairs,
                )
                target_effective = effective_token_pairs(current_mask, layout.q_counts, layout.k_counts)
                selections = {}
                matches = {}
                for name, model in models[layer].items():
                    prediction = model.predict(item["features"], item["context"])[0]
                    mask, match = _match_one_mask(
                        lambda count, score=prediction: _select_score(score, layout, count),
                        target_effective=target_effective, layout=layout, heads=heads,
                    )
                    selections[name] = mask
                    matches[name] = match
                    stats = _rank_stats(prediction, target, eligible)
                    rank_rows[name].append(stats)
                    rank_rows_by_layer[layer][name].append(stats)
                    rank_rows_by_frame[frames][name].append(stats)
                    rank_rows_by_grid[grid_key][name].append(stats)
                metrics = _oracle_metrics(
                    captured[layer], layout, target_total_pairs=base_pairs,
                    device=runner.device, extra_selections=selections,
                    allow_variable_extra_physical_budget=True,
                )
                for name in variant_names:
                    rows[name].append(metrics)
                    rows_by_layer[layer][name].append(metrics)
                    rows_by_frame[frames][name].append(metrics)
                    rows_by_grid[grid_key][name].append(metrics)
                sample_layers[str(layer)] = {
                    "effective_budget_error": {
                        name: int(match["effective_budget_error"]) for name, match in matches.items()
                    }
                }
                print(f"[feature-val] {category} F{frames} L{layer}", flush=True)
            samples.append({
                "category": category, "sequence": sequence, "frames": frames,
                "patch_grid": [height, width], "per_layer": sample_layers,
            })

    def summarize(mode: str, mode_rows: list[dict[str, object]], rank: list[dict[str, float]]) -> dict[str, float]:
        summary = _aggregate(mode_rows, mode)
        overlaps = [row["selection_overlap_with_oracle_pv"][mode] for row in mode_rows]
        summary.update(_merge_rank_stats(rank))
        summary["mean_oracle_mask_iou"] = statistics.fmean(float(item["iou"]) for item in overlaps)
        summary["mean_oracle_mask_recall"] = statistics.fmean(float(item["recall"]) for item in overlaps)
        return summary

    summary = {name: summarize(name, rows[name], rank_rows[name]) for name in variant_names}
    summary_by_layer = {
        str(layer): {
            name: summarize(name, rows_by_layer[layer][name], rank_rows_by_layer[layer][name])
            for name in variant_names
        }
        for layer in layer_ids
    }
    summary_by_validation_frame = {
        str(frames): {
            name: summarize(name, rows_by_frame[frames][name], rank_rows_by_frame[frames][name])
            for name in variant_names
        }
        for frames in validation_frames
    }
    summary_by_patch_grid = {
        grid: {
            name: summarize(name, rows_by_grid[grid][name], rank_rows_by_grid[grid][name])
            for name in variant_names
        }
        for grid in sorted(rows_by_grid)
    }
    payload = {
        "schema_version": 1,
        "experiment": "Conditional-Dual retrained feature ablation",
        "diagnostic_only": True,
        "production_forward_modified": False,
        "teacher": "dense PV block utility global percentile rank",
        "budget_matching": "per-sample effective token pairs",
        "fit_categories": fit_categories,
        "validation_categories": validation_categories,
        "fit_frames": fit_frames,
        "validation_frames": validation_frames,
        "layers": layer_ids,
        "heads": head_ids,
        "sparse_ratio": args.sparse_ratio,
        "ridge": args.ridge,
        "block_feature_names": BLOCK_FEATURE_NAMES,
        "context_feature_names": CONTEXT_FEATURE_NAMES,
        "interaction_context": [
            CONTEXT_FEATURE_NAMES[index] for index in interaction_context
        ],
        "variant_retained_design_columns": {
            name: list(columns)
            for name, columns in ablation_variants(heads, interaction_context).items()
        },
        "calibrator_metadata": {
            str(layer): {
                name: model.metadata() for name, model in variants.items()
            }
            for layer, variants in models.items()
        },
        "summary": summary,
        "summary_by_layer": summary_by_layer,
        "summary_by_validation_frame": summary_by_validation_frame,
        "summary_by_patch_grid": summary_by_patch_grid,
        "samples": samples,
    }
    write_json_atomic(args.output, payload)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
