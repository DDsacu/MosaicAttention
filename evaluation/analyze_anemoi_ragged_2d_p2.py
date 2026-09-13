"""P2.0 gate for Anemoi-native ragged-2D pooling on captured VGGT Q/K/V.

This diagnostic never replaces the model forward.  It compares the stable
frame-major Q128/K64 dual selector with Anemoi's native Q128 spatial-region
DraftMap under a matched physical Q128xK64 pair budget.  Both Anemoi's native
region-coupled route and an exact-budget K64-adapted route are reported.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import torch

from evaluation.analyze_ragged_2d_layout_oracle import (
    K_BLOCK_SIZE,
    Q_BLOCK_SIZE,
    PhysicalLayout,
    _aggregate,
    _counts,
    _exact_all_heads_safe_mask,
    _oracle_metrics,
    _pad_indices,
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
    AnemoiRagged2DLayout,
    build_anemoi_ragged_2d_layout,
    predict_anemoi_ragged_dual_probabilities,
)
from sparse_vggt.mask import (
    _descending_rank_score,
    build_dual_patch_block_mask_with_total_keep,
)
from sparse_vggt.schedule import allocate_integer_removal_budget
from sparse_vggt.selector import predict_dual_block_probabilities


def build_anemoi_physical_layout(
    ragged: AnemoiRagged2DLayout,
    *,
    special_tokens: int,
    device: torch.device,
) -> PhysicalLayout:
    """Lower one Anemoi Q128 region into two physical K64 stages."""

    patch_tokens = ragged.original_tokens
    special = torch.arange(
        patch_tokens,
        patch_tokens + special_tokens,
        dtype=torch.long,
        device=device,
    )
    k_indices = _pad_indices(
        torch.cat((ragged.packed_to_original, special)), K_BLOCK_SIZE
    )
    blocked = k_indices.view(-1, K_BLOCK_SIZE)
    forced = (
        ((blocked >= patch_tokens) & (blocked < patch_tokens + special_tokens)).any(dim=-1)
        if special_tokens
        else torch.zeros(blocked.shape[0], dtype=torch.bool, device=device)
    )
    return PhysicalLayout(
        name="anemoi_ragged_2d_q128_region_k64x2",
        patch_tokens=patch_tokens,
        special_tokens=special_tokens,
        q_indices=ragged.packed_to_original,
        k_indices=k_indices,
        q_counts=ragged.valid_counts,
        k_counts=_counts(k_indices, K_BLOCK_SIZE),
        forced_k_blocks=forced,
        details={
            **ragged.metadata(),
            "draft_contract": (
                "Q/K pool on the same Q128 spatial regions; each logical K "
                "region materializes as two adjacent physical K64 stages"
            ),
        },
    )


def _extend_patch_scores(
    probability: torch.Tensor,
    *,
    key_blocks: int,
) -> torch.Tensor:
    """Append non-selectable special/padding columns to a patch DraftMap."""

    if probability.ndim != 4 or probability.shape[0] != 1:
        raise ValueError("Probability must have shape [1,H,Q,Kpatch]")
    if probability.shape[-1] > key_blocks:
        raise ValueError("Patch DraftMap has more columns than the physical layout")
    if probability.shape[-1] == key_blocks:
        return probability
    tail = probability.new_full(
        (*probability.shape[:-1], key_blocks - probability.shape[-1]),
        -torch.inf,
    )
    return torch.cat((probability, tail), dim=-1)


def _dual_exact_selection(
    average: torch.Tensor,
    maximum: torch.Tensor,
    *,
    layout: PhysicalLayout,
    target_total_pairs: int,
) -> torch.Tensor:
    """Mirror fused-rank dual consensus with forced blocks and exact budget."""

    if average.shape != maximum.shape or average.shape[0] != 1:
        raise ValueError("Dual maps must share shape [1,H,Q,K]")
    average = average[0]
    maximum = maximum[0]
    active_q = layout.q_counts > 0
    selectable = (layout.k_counts > 0) & ~layout.forced_k_blocks
    average_mask = _exact_all_heads_safe_mask(
        average,
        active_q=active_q,
        selectable_k=selectable,
        forced_k=layout.forced_k_blocks,
        target_total_pairs=target_total_pairs,
    )
    maximum_mask = _exact_all_heads_safe_mask(
        maximum,
        active_q=active_q,
        selectable_k=selectable,
        forced_k=layout.forced_k_blocks,
        target_total_pairs=target_total_pairs,
    )
    average_rank = _descending_rank_score(average.unsqueeze(0), compact=True)[0]
    maximum_rank = _descending_rank_score(maximum.unsqueeze(0), compact=True)[0]
    priority = (average_rank + maximum_rank) * 0.5
    priority.add_(average_mask, alpha=10.0)
    priority.add_(maximum_mask, alpha=10.0)
    return _exact_all_heads_safe_mask(
        priority,
        active_q=active_q,
        selectable_k=selectable,
        forced_k=layout.forced_k_blocks,
        target_total_pairs=target_total_pairs,
    )


def _anemoi_region_coupled_selection(
    average_region: torch.Tensor,
    maximum_region: torch.Tensor,
    *,
    layout: PhysicalLayout,
    target_total_pairs: int,
) -> torch.Tensor:
    """Select logical regions, then reproduce Anemoi's two-K64 lowering."""

    heads = average_region.shape[1]
    query_regions = average_region.shape[2]
    region_columns = average_region.shape[3]
    if query_regions * 2 > layout.key_blocks or query_regions != region_columns:
        raise ValueError("Anemoi region DraftMap does not match physical layout")
    forced_pairs = heads * query_regions * int(layout.forced_k_blocks.sum())
    remaining = target_total_pairs - forced_pairs
    if remaining < 0 or remaining % 2:
        raise ValueError(
            "Physical budget cannot be represented by coupled two-K64 regions"
        )
    logical_keep = remaining // 2
    logical = build_dual_patch_block_mask_with_total_keep(
        average_region,
        maximum_region,
        total_keep=logical_keep,
        selection_scope="all_heads_global_safe",
        global_topk_impl="threshold_safe",
    )[0]
    physical = torch.zeros(
        (heads, query_regions, layout.key_blocks),
        dtype=torch.bool,
        device=average_region.device,
    )
    physical[..., : 2 * region_columns] = logical.repeat_interleave(2, dim=-1)
    physical |= layout.forced_k_blocks.view(1, 1, -1)
    if int(physical.sum()) != target_total_pairs:
        raise RuntimeError("Coupled Anemoi route failed the physical budget")
    return physical


def _membership(
    indices: torch.Tensor,
    *,
    block_size: int,
    universe: int,
) -> torch.Tensor:
    blocks = indices.view(-1, block_size)
    output = torch.zeros(
        (blocks.shape[0], universe), dtype=torch.float32, device=indices.device
    )
    valid = blocks >= 0
    rows = torch.arange(blocks.shape[0], device=indices.device).view(-1, 1).expand_as(blocks)
    output[rows[valid], blocks[valid]] = 1.0
    return output


def _token_pair_iou(
    first_mask: torch.Tensor,
    first: PhysicalLayout,
    second_mask: torch.Tensor,
    second: PhysicalLayout,
) -> dict[str, float]:
    universe = max(
        first.patch_tokens + first.special_tokens,
        second.patch_tokens + second.special_tokens,
    )
    first_q = _membership(first.q_indices, block_size=Q_BLOCK_SIZE, universe=universe)
    second_q = _membership(second.q_indices, block_size=Q_BLOCK_SIZE, universe=universe)
    first_k = _membership(first.k_indices, block_size=K_BLOCK_SIZE, universe=universe)
    second_k = _membership(second.k_indices, block_size=K_BLOCK_SIZE, universe=universe)
    q_overlap = first_q @ second_q.transpose(0, 1)
    k_overlap = first_k @ second_k.transpose(0, 1)
    intersection = 0.0
    for head in range(first_mask.shape[0]):
        mapped = q_overlap.transpose(0, 1) @ first_mask[head].float() @ k_overlap
        intersection += float((mapped * second_mask[head].float()).sum())
    first_pairs = float(
        (
            first_mask.float()
            * first.q_counts.float().view(1, -1, 1)
            * first.k_counts.float().view(1, 1, -1)
        ).sum()
    )
    second_pairs = float(
        (
            second_mask.float()
            * second.q_counts.float().view(1, -1, 1)
            * second.k_counts.float().view(1, 1, -1)
        ).sum()
    )
    union = first_pairs + second_pairs - intersection
    return {
        "intersection_real_token_pairs": intersection,
        "union_real_token_pairs": union,
        "iou": intersection / max(union, 1.0),
        "first_recall": intersection / max(first_pairs, 1.0),
        "second_recall": intersection / max(second_pairs, 1.0),
    }


def _selector_inputs(
    tensors: dict[str, torch.Tensor],
    *,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    return tensors["patch_q"].to(device).float(), tensors["patch_k"].to(device).float()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-root", type=Path, default=Path("/home/pzz/data/CO3Dv2_sample"))
    parser.add_argument("--anemoi-root", type=Path, default=Path("/home/pzz/anemoi-sparsevggt"))
    parser.add_argument("--categories", default="ball,apple,hydrant")
    parser.add_argument("--num-frames", type=int, default=10)
    parser.add_argument("--layers", default="0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23")
    parser.add_argument("--heads", default="all")
    parser.add_argument("--sparse-ratio", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/anemoi_ragged_2d_p2/p2_gate_3cat_10f.json"),
    )
    return parser.parse_args()


def _mean_overlap(rows: list[dict[str, object]], name: str) -> dict[str, float]:
    values = [row["selection_overlap_with_oracle_pv"][name] for row in rows]
    return {
        key: statistics.fmean(float(value[key]) for value in values)
        for key in ("recall", "precision", "iou")
    }


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.sparse_ratio < 1.0:
        raise ValueError("sparse_ratio must be in [0,1)")
    seed_everything(args.seed)
    categories = tuple(item.strip() for item in args.categories.split(",") if item.strip())
    layer_ids = _parse_ids(args.layers)
    runner = configure_camera_only(
        VGGTInferenceRunner(RunnerConfig(attention="dense", dtype="float16", device="cuda"))
    )
    head_ids = (
        tuple(range(runner.model.aggregator.global_blocks[0].attn.num_heads))
        if args.heads == "all"
        else _parse_ids(args.heads)
    )
    rows: dict[str, list[dict[str, object]]] = {
        "production_frame_major_1d": [],
        "anemoi_ragged_2d_q128_region_k64x2": [],
    }
    comparisons: list[dict[str, object]] = []
    samples: list[dict[str, object]] = []
    for category in categories:
        sequence, paths = _sample_paths(
            args.sample_root.expanduser().resolve(), category, frames=args.num_frames, seed=args.seed
        )
        images = runner.load_images(paths)
        grid_height = int(images.shape[-2] // 14)
        grid_width = int(images.shape[-1] // 14)
        captured = _capture_qkv(runner, images, layer_ids=layer_ids, head_ids=head_ids)
        special_tokens = int(captured[layer_ids[0]]["special_k"].shape[-2])
        patch_tokens = args.num_frames * grid_height * grid_width
        baseline = build_production_1d_layout(
            patch_tokens=patch_tokens,
            special_tokens=special_tokens,
            device=runner.device,
        )
        ragged_metadata = build_anemoi_ragged_2d_layout(
            frames=args.num_frames,
            grid_height=grid_height,
            grid_width=grid_width,
            device=runner.device,
            anemoi_root=args.anemoi_root,
        )
        ragged = build_anemoi_physical_layout(
            ragged_metadata, special_tokens=special_tokens, device=runner.device
        )
        removals = allocate_integer_removal_budget(
            [args.sparse_ratio] * 24,
            total_blocks=baseline.key_blocks,
            forced_blocks=int(baseline.forced_k_blocks.sum()),
        )
        per_layer: dict[str, object] = {}
        for layer_id in layer_ids:
            selected_per_row = baseline.key_blocks - removals[layer_id]
            target = len(head_ids) * baseline.query_blocks * selected_per_row
            patch_q, patch_k = _selector_inputs(captured[layer_id], device=runner.device)
            stable_average, stable_maximum = predict_dual_block_probabilities(patch_q, patch_k)
            stable_average = _extend_patch_scores(stable_average, key_blocks=baseline.key_blocks)
            stable_maximum = _extend_patch_scores(stable_maximum, key_blocks=baseline.key_blocks)
            stable_selection = _dual_exact_selection(
                stable_average,
                stable_maximum,
                layout=baseline,
                target_total_pairs=target,
            )
            stable_metrics = _oracle_metrics(
                captured[layer_id],
                baseline,
                target_total_pairs=target,
                device=runner.device,
                extra_selections={"dual_draft": stable_selection},
            )

            region_average, region_maximum = predict_anemoi_ragged_dual_probabilities(
                patch_q, patch_k, layout=ragged_metadata
            )
            physical_average = _extend_patch_scores(
                region_average.repeat_interleave(2, dim=-1),
                key_blocks=ragged.key_blocks,
            )
            physical_maximum = _extend_patch_scores(
                region_maximum.repeat_interleave(2, dim=-1),
                key_blocks=ragged.key_blocks,
            )
            expanded_selection = _dual_exact_selection(
                physical_average,
                physical_maximum,
                layout=ragged,
                target_total_pairs=target,
            )
            coupled_selection = _anemoi_region_coupled_selection(
                region_average,
                region_maximum,
                layout=ragged,
                target_total_pairs=target,
            )
            ragged_metrics = _oracle_metrics(
                captured[layer_id],
                ragged,
                target_total_pairs=target,
                device=runner.device,
                extra_selections={
                    "dual_expanded_k64": expanded_selection,
                    "dual_region_coupled": coupled_selection,
                },
            )
            token_iou = {
                "expanded_k64_vs_stable": _token_pair_iou(
                    stable_selection, baseline, expanded_selection, ragged
                ),
                "region_coupled_vs_stable": _token_pair_iou(
                    stable_selection, baseline, coupled_selection, ragged
                ),
            }
            comparison = {
                "category": category,
                "layer": layer_id,
                "target_physical_pairs": target,
                "token_pair_overlap": token_iou,
            }
            comparisons.append(comparison)
            rows[baseline.name].append(stable_metrics)
            rows[ragged.name].append(ragged_metrics)
            per_layer[str(layer_id)] = {
                baseline.name: stable_metrics,
                ragged.name: ragged_metrics,
                "comparison": comparison,
            }
            print(
                f"[anemoi-ragged-p2] {category} L{layer_id:02d} "
                f"target={target} iou={token_iou['region_coupled_vs_stable']['iou']:.4f}",
                flush=True,
            )
        samples.append(
            {
                "category": category,
                "sequence": sequence,
                "paths": paths,
                "input_shape": list(images.shape),
                "patch_grid": [grid_height, grid_width],
                "baseline_layout": baseline.metadata(),
                "anemoi_layout": ragged.metadata(),
                "per_layer": per_layer,
            }
        )

    summary = {
        baseline.name: {
            mode: _aggregate(rows[baseline.name], mode)
            for mode in ("oracle_mass", "oracle_pv", "dual_draft")
        },
        ragged.name: {
            mode: _aggregate(rows[ragged.name], mode)
            for mode in (
                "oracle_mass",
                "oracle_pv",
                "dual_expanded_k64",
                "dual_region_coupled",
            )
        },
    }
    summary[baseline.name]["dual_draft"]["mean_block_overlap_with_oracle_pv"] = _mean_overlap(
        rows[baseline.name], "dual_draft"
    )
    for mode in ("dual_expanded_k64", "dual_region_coupled"):
        summary[ragged.name][mode]["mean_block_overlap_with_oracle_pv"] = _mean_overlap(
            rows[ragged.name], mode
        )
    summary["cross_layout_token_pair_overlap"] = {
        name: {
            key: statistics.fmean(
                float(row["token_pair_overlap"][name][key]) for row in comparisons
            )
            for key in ("iou", "first_recall", "second_recall")
        }
        for name in ("expanded_k64_vs_stable", "region_coupled_vs_stable")
    }
    stable_l2 = summary[baseline.name]["dual_draft"]["global_sparse_output_relative_l2"]
    expanded_l2 = summary[ragged.name]["dual_expanded_k64"]["global_sparse_output_relative_l2"]
    coupled_l2 = summary[ragged.name]["dual_region_coupled"]["global_sparse_output_relative_l2"]
    budget_ok = all(
        all(value == 0 for value in row["budget"]["budget_error"].values())
        for layout_rows in rows.values()
        for row in layout_rows
    )
    invariant_ok = all(
        row["full_mask_dense_invariant"]["relative_l2"] < 1e-5
        for layout_rows in rows.values()
        for row in layout_rows
    )
    gate = {
        "budget_exact": budget_ok,
        "full_mask_dense_invariant": invariant_ok,
        "anemoi_oracle_pv_l2_not_worse": (
            summary[ragged.name]["oracle_pv"]["global_sparse_output_relative_l2"]
            <= summary[baseline.name]["oracle_pv"]["global_sparse_output_relative_l2"]
        ),
        "expanded_k64_dual_l2_not_worse": expanded_l2 <= stable_l2,
        "native_region_coupled_dual_l2_not_worse": coupled_l2 <= stable_l2,
    }
    gate["pass"] = all(gate.values())
    payload = {
        "schema_version": 1,
        "experiment": "Anemoi-native ragged-2D DraftMap P2.0 compute-matched gate",
        "diagnostic_only": True,
        "model_forward_modified": False,
        "categories": categories,
        "layers": layer_ids,
        "heads": head_ids,
        "num_frames": args.num_frames,
        "sparse_ratio": args.sparse_ratio,
        "summary": summary,
        "gate": gate,
        "samples": samples,
    }
    write_json_atomic(args.output, payload)
    print(json.dumps({"summary": summary, "gate": gate}, indent=2), flush=True)
    print(f"Saved: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
