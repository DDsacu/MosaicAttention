"""Stage S0: training-free Dual-pooling score calibration on captured VGGT Q/K/V.

The model forward and production selector are not modified.  Every candidate
uses the same physical all-head budget and the same safe-row/forced-block
constraints.  Dense Q/K/V is read only by the evaluator to compute oracle
labels and PV-output error; candidate scores use pooled Q/K only.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import torch

from evaluation.analyze_anemoi_ragged_2d_p2 import (
    _anemoi_region_coupled_selection,
    _dual_exact_selection,
    _extend_patch_scores,
    _selector_inputs,
    build_anemoi_physical_layout,
)
from evaluation.analyze_ragged_2d_layout_oracle import (
    PhysicalLayout,
    _aggregate,
    _exact_all_heads_safe_mask,
    _oracle_metrics,
    build_production_1d_layout,
)
from evaluation.analyze_spatiotemporal_layout_oracle import (
    _capture_qkv,
    _parse_ids,
    _sample_paths,
)
from evaluation.common import seed_everything, write_json_atomic
from evaluation.model_runner import RunnerConfig, VGGTInferenceRunner
from evaluation.pose_inference import configure_camera_only
from sparse_vggt.anemoi_ragged_2d import (
    build_anemoi_ragged_2d_layout,
    predict_anemoi_ragged_dual_probabilities,
)
from sparse_vggt.dual_score_calibration import (
    SCORE_MODES,
    head_ecdf_score,
    row_percentile_rank,
    valid_area_probability,
)
from sparse_vggt.effective_budget import (
    effective_token_pairs,
    match_effective_budget_by_pair_count,
)
from sparse_vggt.schedule import allocate_integer_removal_budget
from sparse_vggt.selector import predict_dual_block_probabilities


def _calibrated_selection(
    average: torch.Tensor,
    maximum: torch.Tensor,
    *,
    layout: PhysicalLayout,
    target_total_pairs: int,
    mode: str,
) -> torch.Tensor:
    """Apply one score calibration and the common exact-safe allocator."""

    if mode == "current_consensus":
        return _dual_exact_selection(
            average,
            maximum,
            layout=layout,
            target_total_pairs=target_total_pairs,
        )
    if average.shape != maximum.shape or average.shape[0] != 1:
        raise ValueError("Dual maps must share shape [1,H,Q,K]")

    avg = average.float()
    max_ = maximum.float()
    if mode == "area_head_ecdf_consensus":
        avg = valid_area_probability(avg, layout.k_counts)
        max_ = valid_area_probability(max_, layout.k_counts)

    row_rank = (row_percentile_rank(avg) + row_percentile_rank(max_)) * 0.5
    if mode == "rank_fusion":
        priority = row_rank
    elif mode in ("head_ecdf_consensus", "area_head_ecdf_consensus"):
        active_q = layout.q_counts > 0
        selectable = (layout.k_counts > 0) & ~layout.forced_k_blocks
        average_mask = _exact_all_heads_safe_mask(
            head_ecdf_score(avg)[0],
            active_q=active_q,
            selectable_k=selectable,
            forced_k=layout.forced_k_blocks,
            target_total_pairs=target_total_pairs,
        )
        maximum_mask = _exact_all_heads_safe_mask(
            head_ecdf_score(max_)[0],
            active_q=active_q,
            selectable_k=selectable,
            forced_k=layout.forced_k_blocks,
            target_total_pairs=target_total_pairs,
        )
        priority = row_rank[0]
        priority = priority + 10.0 * average_mask + 10.0 * maximum_mask
        priority = priority.unsqueeze(0)
    else:
        raise ValueError(f"Unsupported score mode: {mode}")

    return _exact_all_heads_safe_mask(
        priority[0],
        active_q=layout.q_counts > 0,
        selectable_k=(layout.k_counts > 0) & ~layout.forced_k_blocks,
        forced_k=layout.forced_k_blocks,
        target_total_pairs=target_total_pairs,
    )


def _coupled_calibrated_selection(
    average_region: torch.Tensor,
    maximum_region: torch.Tensor,
    *,
    layout: PhysicalLayout,
    region_valid_counts: torch.Tensor,
    target_total_pairs: int,
    mode: str,
) -> torch.Tensor:
    """Score logical Q128 regions and lower each selected K region to K64x2."""

    if mode == "current_consensus":
        return _anemoi_region_coupled_selection(
            average_region,
            maximum_region,
            layout=layout,
            target_total_pairs=target_total_pairs,
        )
    heads, query_regions, key_regions = average_region.shape[1:]
    if query_regions != key_regions or 2 * key_regions > layout.key_blocks:
        raise ValueError("logical DraftMap does not match the lowered physical layout")
    forced_pairs = heads * query_regions * int(layout.forced_k_blocks.sum())
    remaining = target_total_pairs - forced_pairs
    if remaining < 0 or remaining % 2:
        raise ValueError("physical budget is not representable by coupled K64x2 regions")
    logical_target = remaining // 2
    avg = average_region.float()
    max_ = maximum_region.float()
    if mode == "area_head_ecdf_consensus":
        avg = valid_area_probability(avg, region_valid_counts)
        max_ = valid_area_probability(max_, region_valid_counts)
    row_rank = (row_percentile_rank(avg) + row_percentile_rank(max_)) * 0.5
    active = torch.ones(query_regions, dtype=torch.bool, device=avg.device)
    selectable = torch.ones(key_regions, dtype=torch.bool, device=avg.device)
    forced = torch.zeros_like(selectable)
    if mode == "rank_fusion":
        priority = row_rank[0]
    elif mode in ("head_ecdf_consensus", "area_head_ecdf_consensus"):
        avg_mask = _exact_all_heads_safe_mask(
            head_ecdf_score(avg)[0],
            active_q=active,
            selectable_k=selectable,
            forced_k=forced,
            target_total_pairs=logical_target,
        )
        max_mask = _exact_all_heads_safe_mask(
            head_ecdf_score(max_)[0],
            active_q=active,
            selectable_k=selectable,
            forced_k=forced,
            target_total_pairs=logical_target,
        )
        priority = row_rank[0] + 10.0 * avg_mask + 10.0 * max_mask
    else:
        raise ValueError(f"Unsupported score mode: {mode}")
    logical = _exact_all_heads_safe_mask(
        priority,
        active_q=active,
        selectable_k=selectable,
        forced_k=forced,
        target_total_pairs=logical_target,
    )
    physical = torch.zeros(
        (heads, query_regions, layout.key_blocks),
        dtype=torch.bool,
        device=average_region.device,
    )
    physical[..., : 2 * key_regions] = logical.repeat_interleave(2, dim=-1)
    physical |= layout.forced_k_blocks.view(1, 1, -1)
    if int(physical.sum()) != target_total_pairs:
        raise RuntimeError("coupled score calibration failed the physical budget")
    return physical


def _parse_modes(value: str) -> tuple[str, ...]:
    modes = tuple(item.strip() for item in value.split(",") if item.strip())
    if not modes or len(set(modes)) != len(modes):
        raise ValueError("score modes must be non-empty and unique")
    unknown = sorted(set(modes) - set(SCORE_MODES))
    if unknown:
        raise ValueError(f"unsupported score modes: {unknown}")
    return modes


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-root", type=Path, default=Path("/home/pzz/data/CO3Dv2_sample"))
    parser.add_argument("--anemoi-root", type=Path, default=Path("/home/pzz/anemoi-sparsevggt"))
    parser.add_argument("--categories", default="ball,apple,hydrant")
    parser.add_argument("--num-frames", type=int, default=10)
    parser.add_argument("--layers", default="12,13,14,15")
    parser.add_argument("--heads", default="all")
    parser.add_argument("--sparse-ratio", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--score-modes", default=",".join(SCORE_MODES))
    parser.add_argument(
        "--ragged-lowering",
        choices=("expanded_k64", "region_coupled"),
        default="expanded_k64",
    )
    parser.add_argument(
        "--budget-contract",
        choices=("physical_pairs", "match_current_effective_pairs"),
        default="physical_pairs",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/anemoi_ragged_2d_p2/dual_score_s0_3cat.json"),
    )
    return parser.parse_args()


def _overlap(rows: list[dict[str, object]], mode: str) -> dict[str, float]:
    values = [row["selection_overlap_with_oracle_pv"][mode] for row in rows]
    return {
        key: statistics.fmean(float(value[key]) for value in values)
        for key in ("recall", "precision", "iou")
    }


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.sparse_ratio < 1.0:
        raise ValueError("sparse_ratio must be in [0,1)")
    modes = _parse_modes(args.score_modes)
    categories = tuple(item.strip() for item in args.categories.split(",") if item.strip())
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
    layouts_rows: dict[str, list[dict[str, object]]] = {
        "production_frame_major_1d": [],
        "anemoi_ragged_2d_q128_region_k64x2": [],
    }
    samples: list[dict[str, object]] = []
    for category in categories:
        sequence, paths = _sample_paths(
            args.sample_root.resolve(), category, frames=args.num_frames, seed=args.seed
        )
        images = runner.load_images(paths)
        grid_height = int(images.shape[-2] // 14)
        grid_width = int(images.shape[-1] // 14)
        captured = _capture_qkv(runner, images, layer_ids=layer_ids, head_ids=head_ids)
        special_tokens = int(captured[layer_ids[0]]["special_k"].shape[-2])
        patch_tokens = args.num_frames * grid_height * grid_width
        stable = build_production_1d_layout(
            patch_tokens=patch_tokens,
            special_tokens=special_tokens,
            device=runner.device,
        )
        ragged_meta = build_anemoi_ragged_2d_layout(
            frames=args.num_frames,
            grid_height=grid_height,
            grid_width=grid_width,
            device=runner.device,
            anemoi_root=args.anemoi_root,
        )
        ragged = build_anemoi_physical_layout(
            ragged_meta, special_tokens=special_tokens, device=runner.device
        )
        removals = allocate_integer_removal_budget(
            [args.sparse_ratio] * 24,
            total_blocks=stable.key_blocks,
            forced_blocks=int(stable.forced_k_blocks.sum()),
        )
        per_layer = {}
        for layer_id in layer_ids:
            target = len(head_ids) * stable.query_blocks * (
                stable.key_blocks - removals[layer_id]
            )
            patch_q, patch_k = _selector_inputs(captured[layer_id], device=runner.device)
            stable_avg, stable_max = predict_dual_block_probabilities(patch_q, patch_k)
            stable_avg = _extend_patch_scores(stable_avg, key_blocks=stable.key_blocks)
            stable_max = _extend_patch_scores(stable_max, key_blocks=stable.key_blocks)
            region_avg, region_max = predict_anemoi_ragged_dual_probabilities(
                patch_q, patch_k, layout=ragged_meta
            )
            ragged_avg = _extend_patch_scores(
                region_avg.repeat_interleave(2, dim=-1), key_blocks=ragged.key_blocks
            )
            ragged_max = _extend_patch_scores(
                region_max.repeat_interleave(2, dim=-1), key_blocks=ragged.key_blocks
            )
            layer_entry = {}
            for layout, average, maximum in (
                (stable, stable_avg, stable_max),
                (ragged, ragged_avg, ragged_max),
            ):
                if (
                    args.budget_contract == "match_current_effective_pairs"
                    and args.ragged_lowering == "region_coupled"
                    and layout is ragged
                ):
                    raise ValueError(
                        "effective-budget search currently supports expanded_k64 only"
                    )
                if layout is ragged and args.ragged_lowering == "region_coupled":
                    selections = {
                        mode: _coupled_calibrated_selection(
                            region_avg,
                            region_max,
                            layout=ragged,
                            region_valid_counts=ragged_meta.valid_counts,
                            target_total_pairs=target,
                            mode=mode,
                        )
                        for mode in modes
                    }
                else:
                    selections = {
                        mode: _calibrated_selection(
                            average,
                            maximum,
                            layout=layout,
                            target_total_pairs=target,
                            mode=mode,
                        )
                        for mode in modes
                    }
                effective_reports = {}
                if args.budget_contract == "match_current_effective_pairs":
                    if "current_consensus" not in selections:
                        raise ValueError(
                            "effective matching requires current_consensus in score modes"
                        )
                    reference_effective = effective_token_pairs(
                        selections["current_consensus"], layout.q_counts, layout.k_counts
                    )
                    active_rows = len(head_ids) * int((layout.q_counts > 0).sum())
                    forced_count = int(layout.forced_k_blocks.sum())
                    selectable_count = int(
                        ((layout.k_counts > 0) & ~layout.forced_k_blocks).sum()
                    )
                    minimum = active_rows * (forced_count + 1)
                    maximum_pairs = active_rows * (forced_count + selectable_count)
                    for mode in modes:
                        if mode == "current_consensus":
                            effective_reports[mode] = {
                                "target_effective_pairs": reference_effective,
                                "selected_effective_pairs": reference_effective,
                                "effective_budget_error": 0,
                                "absolute_effective_budget_error": 0,
                                "selected_physical_pairs": int(selections[mode].sum()),
                            }
                            continue

                        def selector(pair_count: int, mode=mode):
                            return _calibrated_selection(
                                average,
                                maximum,
                                layout=layout,
                                target_total_pairs=pair_count,
                                mode=mode,
                            )

                        selections[mode], effective_reports[mode] = (
                            match_effective_budget_by_pair_count(
                                selector,
                                target_effective_pairs=reference_effective,
                                minimum_physical_pairs=minimum,
                                maximum_physical_pairs=maximum_pairs,
                                q_valid_counts=layout.q_counts,
                                k_valid_counts=layout.k_counts,
                            )
                        )
                metrics = _oracle_metrics(
                    captured[layer_id],
                    layout,
                    target_total_pairs=target,
                    device=runner.device,
                    extra_selections=selections,
                    allow_variable_extra_physical_budget=(
                        args.budget_contract == "match_current_effective_pairs"
                    ),
                )
                if effective_reports:
                    metrics["effective_budget_matching"] = effective_reports
                layouts_rows[layout.name].append(metrics)
                layer_entry[layout.name] = metrics
            per_layer[str(layer_id)] = layer_entry
            print(
                f"[dual-score-s0] {category} grid={grid_height}x{grid_width} "
                f"L{layer_id:02d} target={target}",
                flush=True,
            )
        samples.append(
            {
                "category": category,
                "sequence": sequence,
                "paths": paths,
                "input_shape": list(images.shape),
                "patch_grid": [grid_height, grid_width],
                "baseline_layout": stable.metadata(),
                "anemoi_layout": ragged.metadata(),
                "per_layer": per_layer,
            }
        )

    summary = {}
    for layout_name, rows in layouts_rows.items():
        summary[layout_name] = {}
        for mode in (*modes, "oracle_pv"):
            aggregate = _aggregate(rows, mode)
            if mode != "oracle_pv":
                aggregate["mean_overlap_with_oracle_pv"] = _overlap(rows, mode)
            summary[layout_name][mode] = aggregate
    payload = {
        "schema_version": 1,
        "experiment": "Dual pooling score optimization S0",
        "diagnostic_only": True,
        "model_forward_modified": False,
        "oracle_available_to_candidate": False,
        "budget_contract": args.budget_contract,
        "categories": categories,
        "layers": layer_ids,
        "heads": head_ids,
        "num_frames": args.num_frames,
        "sparse_ratio": args.sparse_ratio,
        "score_modes": modes,
        "ragged_lowering": args.ragged_lowering,
        "summary": summary,
        "samples": samples,
    }
    write_json_atomic(args.output, payload)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
