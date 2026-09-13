"""P0 input-conditioned Dual selector calibration and routing diagnostic.

The experiment has three disjoint splits: fit trains frozen selector weights,
meta-validation freezes per-layer fallback policy, and validation is read only
once for final reporting.  Dense Q/K/V is used only to construct teacher labels
and proxy metrics.  No production forward, mask code, or sparse kernel is
modified by this script.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import torch

from evaluation.analyze_anemoi_ragged_2d_p2 import (
    _dual_exact_selection,
    _extend_patch_scores,
    _selector_inputs,
    build_anemoi_physical_layout,
)
from evaluation.analyze_dual_teacher_calibration import (
    _oracle_pv_scores,
    _parse_categories,
)
from evaluation.analyze_ragged_2d_layout_oracle import (
    _aggregate,
    _exact_all_heads_safe_mask,
    _oracle_metrics,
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
from sparse_vggt.dynamic_dual_calibration import (
    allocate_dynamic_layer_budgets,
    dual_sample_context,
    fit_conditional_dual_calibrator,
    global_oracle_rank_target,
    selector_difficulty,
)
from sparse_vggt.effective_budget import (
    effective_token_pairs,
    match_effective_budget_by_pair_count,
)
from sparse_vggt.schedule import allocate_integer_removal_budget


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-root", type=Path, default=Path("/home/pzz/data/CO3Dv2_sample"))
    parser.add_argument("--anemoi-root", type=Path, default=Path("/home/pzz/anemoi-sparsevggt"))
    parser.add_argument("--fit-categories", required=True)
    parser.add_argument("--meta-categories", required=True)
    parser.add_argument("--validation-categories", required=True)
    parser.add_argument("--num-frames", type=int, default=10)
    parser.add_argument(
        "--fit-frames",
        default=None,
        help="Comma-separated fit frame counts; defaults to --num-frames.",
    )
    parser.add_argument(
        "--meta-frames",
        default=None,
        help="Comma-separated meta-validation frame counts; defaults to --num-frames.",
    )
    parser.add_argument(
        "--validation-frames",
        default=None,
        help="Comma-separated held-out frame counts; defaults to --num-frames.",
    )
    parser.add_argument("--layers", default="12,13,14,15")
    parser.add_argument("--heads", default="all")
    parser.add_argument("--sparse-ratio", type=float, default=0.5)
    parser.add_argument("--max-fit-blocks", type=int, default=1024)
    parser.add_argument(
        "--fit-cache-dir",
        type=Path,
        default=None,
        help="Optional cache for sampled fit features/targets; validation is never cached.",
    )
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--ood-thresholds", default="1.0,1.5,2.0,3.0")
    parser.add_argument("--layer-budget-amplitude", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--model-family", choices=("vggt", "pi3", "da3"), default="vggt")
    parser.add_argument("--checkpoint", default="facebook/VGGT-1B")
    parser.add_argument("--pi3-root", default="/home/pzz/sparse-vggt/external/Pi3")
    parser.add_argument("--da3-root", default="/home/pzz/external/depth-anything-3")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "results/dynamic_dual_selector_p0/dynamic_selector.json"
        ),
    )
    return parser.parse_args()


def _parse_thresholds(value: str) -> tuple[float, ...]:
    result = tuple(float(item.strip()) for item in value.split(",") if item.strip())
    if not result or any(item <= 0 or not math.isfinite(item) for item in result):
        raise ValueError("OOD thresholds must be finite and positive")
    return result


def _parse_frame_counts(value: str | None, *, fallback: int) -> tuple[int, ...]:
    """Parse an ordered, duplicate-free frame-count list.

    Keeping ``--num-frames`` as the fallback preserves the exact P0 command
    line and execution path.  The split-specific arguments are opt-in and are
    used by Stage 1 distribution-shift experiments only.
    """

    if value is None:
        result = (int(fallback),)
    else:
        result = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not result or any(item <= 0 for item in result) or len(set(result)) != len(result):
        raise ValueError("frame counts must be positive, non-empty, and unique")
    return result


def _sample_fit_blocks(
    features: torch.Tensor,
    per_head_target: torch.Tensor,
    global_target: torch.Tensor,
    eligible: torch.Tensor,
    *,
    maximum: int,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    positions = eligible.flatten().nonzero(as_tuple=False).flatten().cpu().tolist()
    if len(positions) > maximum:
        positions = stable_rng(seed, "dynamic-dual-fit-blocks").sample(
            positions, maximum
        )
    index = torch.tensor(sorted(positions), dtype=torch.long, device=features.device)
    batch, heads, query_blocks, key_blocks, feature_dim = features.shape
    sampled_features = features.reshape(
        batch, heads, query_blocks * key_blocks, feature_dim
    ).index_select(-2, index).unsqueeze(-3)
    sampled_per_head = per_head_target.reshape(
        batch, heads, query_blocks * key_blocks
    ).index_select(-1, index).unsqueeze(-2)
    sampled_global = global_target.reshape(
        batch, heads, query_blocks * key_blocks
    ).index_select(-1, index).unsqueeze(-2)
    sampled_eligible = torch.ones(1, index.numel(), dtype=torch.bool)
    return (
        sampled_features.cpu(),
        sampled_per_head.cpu(),
        sampled_global.cpu(),
        sampled_eligible,
    )


def _fit_cache_path(
    root: Path,
    *,
    category: str,
    frames: int,
    layer_ids: tuple[int, ...],
    head_ids: tuple[int, ...],
    maximum: int,
    seed: int,
) -> Path:
    layer_key = "-".join(str(value) for value in layer_ids)
    head_key = "-".join(str(value) for value in head_ids)
    return root / (
        f"{category}_f{frames}_l{layer_key}_h{head_key}_"
        f"n{maximum}_s{seed}.pt"
    )


def _load_fit_cache(
    path: Path,
    *,
    layer_ids: tuple[int, ...],
) -> dict[str, object] | None:
    if not path.is_file():
        return None
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("schema_version") != 1:
        raise RuntimeError(f"unsupported fit cache schema in {path}")
    if tuple(payload.get("layers", ())) != layer_ids:
        raise RuntimeError(f"fit cache layer mismatch in {path}")
    if set(payload.get("per_layer", {})) != {str(layer) for layer in layer_ids}:
        raise RuntimeError(f"fit cache is incomplete: {path}")
    return payload


def _write_fit_cache(path: Path, payload: dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _prepare_layer(
    tensors: dict[str, torch.Tensor],
    *,
    ragged_meta,
    layout,
    frames: int,
    grid_height: int,
    grid_width: int,
    device: torch.device,
) -> dict[str, object]:
    patch_q, patch_k = _selector_inputs(tensors, device=device)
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
    context = dual_sample_context(
        average,
        maximum,
        query_valid_counts=layout.q_counts,
        key_valid_counts=layout.k_counts,
        forced_k_blocks=layout.forced_k_blocks,
        frames=frames,
        grid_height=grid_height,
        grid_width=grid_width,
    )
    oracle = _oracle_pv_scores(tensors, layout, device=device)
    return {
        "average": average,
        "maximum": maximum,
        "features": features,
        "context": context,
        "oracle": oracle,
    }


def _physical_bounds(layout, heads: int) -> tuple[int, int]:
    active_rows = heads * int((layout.q_counts > 0).sum())
    forced = int(layout.forced_k_blocks.sum())
    selectable = int(((layout.k_counts > 0) & ~layout.forced_k_blocks).sum())
    return active_rows * (forced + 1), active_rows * (forced + selectable)


def _select_score(score: torch.Tensor, layout, target: int) -> torch.Tensor:
    return _exact_all_heads_safe_mask(
        score,
        active_q=layout.q_counts > 0,
        selectable_k=(layout.k_counts > 0) & ~layout.forced_k_blocks,
        forced_k=layout.forced_k_blocks,
        target_total_pairs=target,
    )


def _match_one_mask(selector, *, target_effective: int, layout, heads: int):
    minimum, maximum = _physical_bounds(layout, heads)
    return match_effective_budget_by_pair_count(
        selector,
        target_effective_pairs=target_effective,
        minimum_physical_pairs=minimum,
        maximum_physical_pairs=maximum,
        q_valid_counts=layout.q_counts,
        k_valid_counts=layout.k_counts,
    )


def _policy_uses_conditional(policy: str, ood: float) -> bool:
    if policy == "conditional":
        return True
    if policy.startswith("conditional_ood_"):
        threshold = float(policy.removeprefix("conditional_ood_"))
        return ood <= threshold
    if policy in ("current", "fixed_rank"):
        return False
    raise ValueError(f"unknown frozen policy {policy!r}")


def _choose_meta_policy(
    rows_by_layer: dict[int, list[dict[str, object]]],
    candidates: tuple[str, ...],
) -> dict[int, dict[str, object]]:
    chosen: dict[int, dict[str, object]] = {}
    for layer, rows in rows_by_layer.items():
        summaries = {mode: _aggregate(rows, mode) for mode in candidates}
        best = min(
            candidates,
            key=lambda mode: (
                summaries[mode]["global_sparse_output_relative_l2"],
                candidates.index(mode),
            ),
        )
        chosen[layer] = {"policy": best, "candidates": summaries}
    return chosen


def _match_dynamic_layer_masks(
    selectors: dict[int, object],
    *,
    layer_ids: tuple[int, ...],
    reference_budgets: list[int],
    difficulties: list[float],
    layout,
    heads: int,
    amplitude: float,
    target_effective: int,
) -> tuple[dict[int, torch.Tensor], dict[str, object]]:
    safe, capacity = _physical_bounds(layout, heads)
    minimums = [max(safe, math.floor(value * (1.0 - amplitude))) for value in reference_budgets]
    maximums = [min(capacity, math.ceil(value * (1.0 + amplitude))) for value in reference_budgets]
    low, high = sum(minimums), sum(maximums)
    best: tuple[int, int, dict[int, torch.Tensor], list[int], int] | None = None

    def consider(total: int) -> int:
        nonlocal best
        budgets = allocate_dynamic_layer_budgets(
            reference_budgets,
            difficulties,
            total_budget=total,
            amplitude=amplitude,
            minimums=minimums,
            maximums=maximums,
        )
        masks = {
            layer: selectors[layer](budget)
            for layer, budget in zip(layer_ids, budgets)
        }
        effective = sum(
            effective_token_pairs(mask, layout.q_counts, layout.k_counts)
            for mask in masks.values()
        )
        error = abs(effective - target_effective)
        candidate = (error, total, masks, budgets, effective)
        if best is None or candidate[:2] < best[:2]:
            best = candidate
        return effective

    left, right = low, high
    while left <= right:
        middle = (left + right) // 2
        effective = consider(middle)
        if effective < target_effective:
            left = middle + 1
        elif effective > target_effective:
            right = middle - 1
        else:
            break
    for total in range(max(low, right - 4), min(high, left + 4) + 1):
        consider(total)
    assert best is not None
    error, total, masks, budgets, effective = best
    return masks, {
        "target_effective_pairs": target_effective,
        "selected_effective_pairs": effective,
        "effective_budget_error": effective - target_effective,
        "absolute_effective_budget_error": error,
        "selected_total_physical_pairs": total,
        "per_layer_physical_pairs": {
            str(layer): budget for layer, budget in zip(layer_ids, budgets)
        },
        "difficulties": {
            str(layer): value for layer, value in zip(layer_ids, difficulties)
        },
    }


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.sparse_ratio < 1.0:
        raise ValueError("sparse_ratio must be in [0,1)")
    if not 0.0 <= args.layer_budget_amplitude < 1.0:
        raise ValueError("layer budget amplitude must be in [0,1)")
    fit_categories = _parse_categories(args.fit_categories)
    meta_categories = _parse_categories(args.meta_categories)
    validation_categories = _parse_categories(args.validation_categories)
    sets = [set(fit_categories), set(meta_categories), set(validation_categories)]
    if any(sets[i] & sets[j] for i in range(3) for j in range(i + 1, 3)):
        raise ValueError("fit, meta, and validation categories must be disjoint")
    thresholds = _parse_thresholds(args.ood_thresholds)
    layer_ids = _parse_ids(args.layers)
    fit_frames = _parse_frame_counts(args.fit_frames, fallback=args.num_frames)
    meta_frames = _parse_frame_counts(args.meta_frames, fallback=args.num_frames)
    validation_frames = _parse_frame_counts(
        args.validation_frames, fallback=args.num_frames
    )
    seed_everything(args.seed)
    runner = configure_camera_only(
        VGGTInferenceRunner(
            RunnerConfig(
                model_family=args.model_family,
                checkpoint=args.checkpoint,
                pi3_root=args.pi3_root,
                da3_root=args.da3_root,
                attention="dense",
                dtype="float16",
                device="cuda",
            )
        )
    )
    blocks = runner.global_blocks()
    if max(layer_ids) >= len(blocks):
        raise ValueError(
            f"Requested calibrator layer {max(layer_ids)}, but {args.model_family} "
            f"has only {len(blocks)} global layers"
        )
    head_ids = (
        tuple(range(blocks[0].attn.num_heads))
        if args.heads == "all"
        else _parse_ids(args.heads)
    )
    if max(head_ids) >= blocks[0].attn.num_heads:
        raise ValueError("Requested head id exceeds backbone head count")
    heads = len(head_ids)
    num_layers = len(blocks)

    fit_data = {
        layer: {
            "features": [],
            "contexts": [],
            "per_head_targets": [],
            "global_targets": [],
            "eligible": [],
        }
        for layer in layer_ids
    }
    fit_samples = []
    for category_index, category in enumerate(fit_categories):
        for frames in fit_frames:
            cache_path = None
            cache = None
            if args.fit_cache_dir is not None:
                cache_path = _fit_cache_path(
                    args.fit_cache_dir,
                    category=category,
                    frames=frames,
                    layer_ids=layer_ids,
                    head_ids=head_ids,
                    maximum=args.max_fit_blocks,
                    seed=args.seed,
                )
                cache = _load_fit_cache(cache_path, layer_ids=layer_ids)
            if cache is not None:
                for layer in layer_ids:
                    cached = cache["per_layer"][str(layer)]
                    fit_data[layer]["features"].append(cached["features"])
                    fit_data[layer]["contexts"].append(cached["context"])
                    fit_data[layer]["per_head_targets"].append(
                        cached["per_head_target"]
                    )
                    fit_data[layer]["global_targets"].append(
                        cached["global_target"]
                    )
                    fit_data[layer]["eligible"].append(cached["eligible"])
                fit_samples.append(
                    {
                        "category": category,
                        "sequence": cache["sequence"],
                        "frames": frames,
                        "patch_grid": cache["patch_grid"],
                        "fit_cache": str(cache_path),
                    }
                )
                print(
                    f"[dynamic-fit-cache] {category} F{frames} {cache_path}",
                    flush=True,
                )
                continue
            sequence, paths = _sample_paths(
                args.sample_root.resolve(), category, frames=frames, seed=args.seed
            )
            images = runner.load_images(paths)
            height, width = int(images.shape[-2] // 14), int(images.shape[-1] // 14)
            captured = _capture_qkv(
                runner, images, layer_ids=layer_ids, head_ids=head_ids
            )
            ragged = build_anemoi_ragged_2d_layout(
                frames=frames,
                grid_height=height,
                grid_width=width,
                device=runner.device,
                anemoi_root=args.anemoi_root,
            )
            layout = build_anemoi_physical_layout(
                ragged,
                special_tokens=int(captured[layer_ids[0]]["special_k"].shape[-2]),
                device=runner.device,
            )
            eligible = (layout.q_counts > 0).view(-1, 1) & (
                ((layout.k_counts > 0) & ~layout.forced_k_blocks).view(1, -1)
            )
            cache_layers = {}
            for layer in layer_ids:
                item = _prepare_layer(
                    captured[layer],
                    ragged_meta=ragged,
                    layout=layout,
                    frames=frames,
                    grid_height=height,
                    grid_width=width,
                    device=runner.device,
                )
                per_head = oracle_rank_target(item["oracle"]).unsqueeze(0)
                global_target = global_oracle_rank_target(
                    item["oracle"], eligible
                ).unsqueeze(0)
                sampled = _sample_fit_blocks(
                    item["features"],
                    per_head,
                    global_target,
                    eligible,
                    maximum=args.max_fit_blocks,
                    seed=(
                        args.seed * 1000000
                        + category_index * 10000
                        + frames * 100
                        + layer
                    ),
                )
                fit_data[layer]["features"].append(sampled[0])
                fit_data[layer]["contexts"].append(item["context"].cpu())
                fit_data[layer]["per_head_targets"].append(sampled[1])
                fit_data[layer]["global_targets"].append(sampled[2])
                fit_data[layer]["eligible"].append(sampled[3])
                cache_layers[str(layer)] = {
                    "features": sampled[0],
                    "context": item["context"].cpu(),
                    "per_head_target": sampled[1],
                    "global_target": sampled[2],
                    "eligible": sampled[3],
                }
                print(
                    f"[dynamic-fit] {category} F{frames} {height}x{width} "
                    f"L{layer:02d}",
                    flush=True,
                )
            if cache_path is not None:
                _write_fit_cache(
                    cache_path,
                    {
                        "schema_version": 1,
                        "category": category,
                        "sequence": sequence,
                        "frames": frames,
                        "patch_grid": [height, width],
                        "layers": layer_ids,
                        "heads": head_ids,
                        "max_fit_blocks": args.max_fit_blocks,
                        "seed": args.seed,
                        "per_layer": cache_layers,
                    },
                )
            fit_samples.append(
                {
                    "category": category,
                    "sequence": sequence,
                    "frames": frames,
                    "patch_grid": [height, width],
                }
            )

    fixed_models = {
        layer: fit_ridge_rank_calibrator(
            fit_data[layer]["features"],
            fit_data[layer]["per_head_targets"],
            fit_data[layer]["eligible"],
            ridge=args.ridge,
        )
        for layer in layer_ids
    }
    conditional_models = {
        layer: fit_conditional_dual_calibrator(
            fit_data[layer]["features"],
            fit_data[layer]["contexts"],
            fit_data[layer]["global_targets"],
            fit_data[layer]["eligible"],
            ridge=args.ridge,
        )
        for layer in layer_ids
    }

    meta_candidates = (
        "current",
        "fixed_rank",
        "conditional",
        *(f"conditional_ood_{value:g}" for value in thresholds),
    )
    meta_rows_by_layer = {layer: [] for layer in layer_ids}
    meta_samples = []
    for category in meta_categories:
        for frames in meta_frames:
            sequence, paths = _sample_paths(
                args.sample_root.resolve(), category, frames=frames, seed=args.seed
            )
            images = runner.load_images(paths)
            height, width = int(images.shape[-2] // 14), int(images.shape[-1] // 14)
            captured = _capture_qkv(
                runner, images, layer_ids=layer_ids, head_ids=head_ids
            )
            ragged = build_anemoi_ragged_2d_layout(
                frames=frames,
                grid_height=height,
                grid_width=width,
                device=runner.device,
                anemoi_root=args.anemoi_root,
            )
            layout = build_anemoi_physical_layout(
                ragged,
                special_tokens=int(captured[layer_ids[0]]["special_k"].shape[-2]),
                device=runner.device,
            )
            removals = allocate_integer_removal_budget(
                [args.sparse_ratio] * num_layers,
                total_blocks=layout.key_blocks,
                forced_blocks=int(layout.forced_k_blocks.sum()),
            )
            per_layer = {}
            for layer in layer_ids:
                base_pairs = heads * layout.query_blocks * (
                    layout.key_blocks - removals[layer]
                )
                item = _prepare_layer(
                    captured[layer],
                    ragged_meta=ragged,
                    layout=layout,
                    frames=frames,
                    grid_height=height,
                    grid_width=width,
                    device=runner.device,
                )
                current_selector = lambda count, item=item: _dual_exact_selection(
                    item["average"],
                    item["maximum"],
                    layout=layout,
                    target_total_pairs=count,
                )
                fixed_score = fixed_models[layer].predict(item["features"])[0]
                fixed_selector = lambda count, score=fixed_score: _select_score(
                    score, layout, count
                )
                conditional_score = conditional_models[layer].predict(
                    item["features"], item["context"]
                )[0]
                conditional_selector = lambda count, score=conditional_score: _select_score(
                    score, layout, count
                )
                current_mask = current_selector(base_pairs)
                target_effective = effective_token_pairs(
                    current_mask, layout.q_counts, layout.k_counts
                )
                fixed_mask, _ = _match_one_mask(
                    fixed_selector,
                    target_effective=target_effective,
                    layout=layout,
                    heads=heads,
                )
                conditional_mask, _ = _match_one_mask(
                    conditional_selector,
                    target_effective=target_effective,
                    layout=layout,
                    heads=heads,
                )
                ood = float(
                    conditional_models[layer].ood_distance(item["context"])[0]
                )
                selections = {
                    "current": current_mask,
                    "fixed_rank": fixed_mask,
                    "conditional": conditional_mask,
                }
                for threshold in thresholds:
                    selections[f"conditional_ood_{threshold:g}"] = (
                        conditional_mask if ood <= threshold else current_mask
                    )
                metrics = _oracle_metrics(
                    captured[layer],
                    layout,
                    target_total_pairs=base_pairs,
                    device=runner.device,
                    extra_selections=selections,
                    allow_variable_extra_physical_budget=True,
                )
                meta_rows_by_layer[layer].append(metrics)
                per_layer[str(layer)] = {"ood_distance": ood, "metrics": metrics}
                print(
                    f"[dynamic-meta] {category} F{frames} {height}x{width} "
                    f"L{layer:02d}",
                    flush=True,
                )
            meta_samples.append(
                {
                    "category": category,
                    "sequence": sequence,
                    "frames": frames,
                    "patch_grid": [height, width],
                    "per_layer": per_layer,
                }
            )

    frozen_policy = _choose_meta_policy(meta_rows_by_layer, meta_candidates)
    print("[dynamic-policy] " + json.dumps(frozen_policy, sort_keys=True), flush=True)

    validation_rows = []
    validation_rows_by_frame = {frames: [] for frames in validation_frames}
    validation_samples = []
    for category in validation_categories:
        for frames in validation_frames:
            sequence, paths = _sample_paths(
                args.sample_root.resolve(), category, frames=frames, seed=args.seed
            )
            images = runner.load_images(paths)
            height, width = int(images.shape[-2] // 14), int(images.shape[-1] // 14)
            captured = _capture_qkv(
                runner, images, layer_ids=layer_ids, head_ids=head_ids
            )
            ragged = build_anemoi_ragged_2d_layout(
                frames=frames,
                grid_height=height,
                grid_width=width,
                device=runner.device,
                anemoi_root=args.anemoi_root,
            )
            layout = build_anemoi_physical_layout(
                ragged,
                special_tokens=int(captured[layer_ids[0]]["special_k"].shape[-2]),
                device=runner.device,
            )
            removals = allocate_integer_removal_budget(
                [args.sparse_ratio] * num_layers,
                total_blocks=layout.key_blocks,
                forced_blocks=int(layout.forced_k_blocks.sum()),
            )
            base_budgets = []
            baseline_effective = 0
            selectors = {}
            fixed_masks = {}
            ood_values = {}
            difficulties = []
            for layer in layer_ids:
                base_pairs = heads * layout.query_blocks * (
                    layout.key_blocks - removals[layer]
                )
                base_budgets.append(base_pairs)
                item = _prepare_layer(
                    captured[layer],
                    ragged_meta=ragged,
                    layout=layout,
                    frames=frames,
                    grid_height=height,
                    grid_width=width,
                    device=runner.device,
                )
                current_selector = lambda count, item=item: _dual_exact_selection(
                    item["average"],
                    item["maximum"],
                    layout=layout,
                    target_total_pairs=count,
                )
                fixed_score = fixed_models[layer].predict(item["features"])[0]
                fixed_selector = lambda count, score=fixed_score: _select_score(
                    score, layout, count
                )
                conditional_score = conditional_models[layer].predict(
                    item["features"], item["context"]
                )[0]
                conditional_selector = lambda count, score=conditional_score: _select_score(
                    score, layout, count
                )
                ood = float(
                    conditional_models[layer].ood_distance(item["context"])[0]
                )
                ood_values[layer] = ood
                policy = str(frozen_policy[layer]["policy"])
                if policy == "fixed_rank":
                    selected_selector = fixed_selector
                elif _policy_uses_conditional(policy, ood):
                    selected_selector = conditional_selector
                else:
                    selected_selector = current_selector
                selectors[layer] = selected_selector
                current_mask = current_selector(base_pairs)
                layer_effective = effective_token_pairs(
                    current_mask, layout.q_counts, layout.k_counts
                )
                baseline_effective += layer_effective
                selected_mask, match = _match_one_mask(
                    selected_selector,
                    target_effective=layer_effective,
                    layout=layout,
                    heads=heads,
                )
                fixed_masks[layer] = {
                    "current": current_mask,
                    "fixed_rank": _match_one_mask(
                        fixed_selector,
                        target_effective=layer_effective,
                        layout=layout,
                        heads=heads,
                    )[0],
                    "conditional": _match_one_mask(
                        conditional_selector,
                        target_effective=layer_effective,
                        layout=layout,
                        heads=heads,
                    )[0],
                    "selected_policy_fixed": selected_mask,
                    "selected_match": match,
                }
                difficulties.append(
                    selector_difficulty(
                        item["context"],
                        ood_distance=conditional_models[layer].ood_distance(
                            item["context"]
                        ),
                    )
                )

            dynamic_masks, dynamic_match = _match_dynamic_layer_masks(
                selectors,
                layer_ids=layer_ids,
                reference_budgets=base_budgets,
                difficulties=difficulties,
                layout=layout,
                heads=heads,
                amplitude=args.layer_budget_amplitude,
                target_effective=baseline_effective,
            )
            per_layer = {}
            for layer, base_pairs in zip(layer_ids, base_budgets):
                selections = {
                    name: mask
                    for name, mask in fixed_masks[layer].items()
                    if name != "selected_match"
                }
                selections["selected_policy_dynamic_layer"] = dynamic_masks[layer]
                metrics = _oracle_metrics(
                    captured[layer],
                    layout,
                    target_total_pairs=base_pairs,
                    device=runner.device,
                    extra_selections=selections,
                    allow_variable_extra_physical_budget=True,
                )
                validation_rows.append(metrics)
                validation_rows_by_frame[frames].append(metrics)
                per_layer[str(layer)] = {
                    "policy": frozen_policy[layer]["policy"],
                    "ood_distance": ood_values[layer],
                    "difficulty": difficulties[layer_ids.index(layer)],
                    "selected_fixed_match": fixed_masks[layer]["selected_match"],
                    "head_physical_pairs": {
                        mode: [int(value) for value in mask.sum(dim=(-2, -1)).cpu()]
                        for mode, mask in selections.items()
                    },
                    "metrics": metrics,
                }
                print(
                    f"[dynamic-val] {category} F{frames} {height}x{width} "
                    f"L{layer:02d}",
                    flush=True,
                )
            validation_samples.append(
                {
                    "category": category,
                    "sequence": sequence,
                    "frames": frames,
                    "patch_grid": [height, width],
                    "baseline_total_effective_pairs": baseline_effective,
                    "dynamic_layer_match": dynamic_match,
                    "per_layer": per_layer,
                }
            )

    modes = (
        "current",
        "fixed_rank",
        "conditional",
        "selected_policy_fixed",
        "selected_policy_dynamic_layer",
        "oracle_pv",
    )
    summary = {mode: _aggregate(validation_rows, mode) for mode in modes}
    summary_by_validation_frame = {
        str(frames): {
            mode: _aggregate(validation_rows_by_frame[frames], mode)
            for mode in modes
        }
        for frames in validation_frames
    }
    payload = {
        "schema_version": 1,
        "experiment": "Input-conditioned Dual selector calibration P0",
        "model_family": args.model_family,
        "checkpoint": args.checkpoint,
        "diagnostic_only": True,
        "production_forward_modified": False,
        "oracle_available_during_validation_prediction": False,
        "budget_matching": "per-sample real-token-pairs; dynamic layer mode matches total across selected layers",
        "fit_categories": fit_categories,
        "meta_categories": meta_categories,
        "validation_categories": validation_categories,
        "layers": layer_ids,
        "heads": head_ids,
        "num_frames": args.num_frames,
        "fit_frames": fit_frames,
        "meta_frames": meta_frames,
        "validation_frames": validation_frames,
        "sparse_ratio": args.sparse_ratio,
        "ridge": args.ridge,
        "ood_thresholds": thresholds,
        "layer_budget_amplitude": args.layer_budget_amplitude,
        "frozen_policy": {str(layer): value for layer, value in frozen_policy.items()},
        "fixed_calibrators": {str(layer): fixed_models[layer].metadata() for layer in layer_ids},
        "conditional_calibrators": {
            str(layer): conditional_models[layer].metadata() for layer in layer_ids
        },
        "meta_summary": {
            str(layer): {
                mode: _aggregate(meta_rows_by_layer[layer], mode)
                for mode in meta_candidates
            }
            for layer in layer_ids
        },
        "summary": summary,
        "summary_by_validation_frame": summary_by_validation_frame,
        "fit_samples": fit_samples,
        "meta_samples": meta_samples,
        "validation_samples": validation_samples,
    }
    write_json_atomic(args.output, payload)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
