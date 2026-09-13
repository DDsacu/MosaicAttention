"""Compare dense-teacher targets for the Dynamic Dual block selector.

The driver is opt-in and diagnostic-only.  It trains three scorers with the
same inference-visible Dual features and evaluates them under the same
per-sample effective-token-pair budget:

* global PV-utility rank regression (the P0 target);
* oracle PV-mask membership with binary cross entropy;
* Seer-inspired dense-attention 2D-max teacher with sample-global KL.

The last objective intentionally uses a global, rather than per-row, KL domain
because SparseVGGT allocates one shared budget across heads/query rows.  It is
therefore Seer-inspired target construction, not an exact SeerAttention
training reproduction.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from evaluation.analyze_anemoi_ragged_2d_p2 import (
    _dual_exact_selection,
    build_anemoi_physical_layout,
)
from evaluation.analyze_dual_teacher_calibration import _parse_categories
from evaluation.analyze_dynamic_dual_selector import (
    _match_one_mask,
    _prepare_layer,
    _select_score,
)
from evaluation.analyze_ragged_2d_layout_oracle import (
    K_BLOCK_SIZE,
    Q_BLOCK_SIZE,
    _aggregate,
    _gather_padded,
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
from sparse_vggt.anemoi_ragged_2d import build_anemoi_ragged_2d_layout
from sparse_vggt.dynamic_dual_calibration import (
    fit_conditional_dual_calibrator,
    global_oracle_rank_target,
)
from sparse_vggt.dynamic_selector_targets import fit_conditional_dual_objective
from sparse_vggt.effective_budget import effective_token_pairs
from sparse_vggt.schedule import allocate_integer_removal_budget


MODES = ("current", "pv_rank", "pv_membership_bce", "seer_global_kl", "oracle_pv")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-root", type=Path, default=Path("/home/pzz/data/CO3Dv2_sample"))
    parser.add_argument("--anemoi-root", type=Path, default=Path("/home/pzz/anemoi-sparsevggt"))
    parser.add_argument("--fit-categories", required=True)
    parser.add_argument("--validation-categories", required=True)
    parser.add_argument("--num-frames", type=int, default=10)
    parser.add_argument("--layers", default="12,13,14,15")
    parser.add_argument("--heads", default="all")
    parser.add_argument("--sparse-ratio", type=float, default=0.5)
    parser.add_argument("--max-fit-query-rows", type=int, default=32)
    parser.add_argument("--ridge", type=float, default=1e-3)
    parser.add_argument("--optimizer-max-iter", type=int, default=80)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/dynamic_dual_selector_p0/stage3_targets/full_f10.json"),
    )
    return parser.parse_args()


def seer_2d_max_teacher(
    tensors: dict[str, torch.Tensor], layout, *, device: torch.device
) -> torch.Tensor:
    """Return max dense attention probability in every physical Q128xK64 tile."""

    patch_q = tensors["patch_q"].to(device).float()
    complete_k = torch.cat((tensors["patch_k"], tensors["special_k"]), dim=-2).to(
        device
    ).float()
    query = _gather_padded(patch_q, layout.q_indices)
    key = _gather_padded(complete_k, layout.k_indices)
    heads = query.shape[1]
    result = query.new_full(
        (heads, layout.query_blocks, layout.key_blocks), -torch.inf
    )
    k_lane_valid = layout.k_indices >= 0
    scale = query.shape[-1] ** -0.5
    for q_block in range(layout.query_blocks):
        start = q_block * Q_BLOCK_SIZE
        q_lane_valid = layout.q_indices[start : start + Q_BLOCK_SIZE] >= 0
        if not bool(q_lane_valid.any()):
            continue
        q = query[..., start : start + Q_BLOCK_SIZE, :]
        logits = torch.matmul(q, key.transpose(-1, -2)) * scale
        logits = logits.masked_fill(~k_lane_valid.view(1, 1, 1, -1), -torch.inf)
        probability = torch.softmax(logits, dim=-1).view(
            1, heads, Q_BLOCK_SIZE, layout.key_blocks, K_BLOCK_SIZE
        )
        valid = q_lane_valid.view(1, 1, Q_BLOCK_SIZE, 1, 1)
        valid = valid & k_lane_valid.view(
            1, 1, 1, layout.key_blocks, K_BLOCK_SIZE
        )
        pooled = probability.masked_fill(~valid, -torch.inf).amax(dim=(2, 4))
        result[:, q_block] = pooled.squeeze(0)
    return result


def _sample_query_rows(
    active: torch.Tensor, *, maximum: int, seed: int
) -> torch.Tensor:
    rows = active.nonzero(as_tuple=False).flatten().cpu().tolist()
    if len(rows) > maximum:
        rows = stable_rng(seed, "dynamic-target-query-rows").sample(rows, maximum)
    return torch.tensor(sorted(rows), dtype=torch.long, device=active.device)


def _append_training_sample(
    store: dict[str, dict[str, list[torch.Tensor]]],
    *,
    layer: int,
    item: dict[str, object],
    seer_target: torch.Tensor,
    oracle_membership: torch.Tensor,
    eligible: torch.Tensor,
    query_rows: torch.Tensor,
) -> None:
    features = item["features"].index_select(-3, query_rows).cpu()
    context = item["context"].cpu()
    row_eligible = eligible.index_select(0, query_rows).cpu()
    targets = {
        "pv_rank": global_oracle_rank_target(item["oracle"], eligible)
        .unsqueeze(0)
        .index_select(-2, query_rows)
        .cpu(),
        "pv_membership_bce": oracle_membership.unsqueeze(0)
        .index_select(-2, query_rows)
        .float()
        .cpu(),
        "seer_global_kl": seer_target.unsqueeze(0)
        .index_select(-2, query_rows)
        .masked_fill(
            ~row_eligible.to(seer_target.device).view(1, 1, *row_eligible.shape),
            0.0,
        )
        .cpu(),
    }
    for mode, target in targets.items():
        entry = store[mode][str(layer)]
        entry["features"].append(features)
        entry["contexts"].append(context)
        entry["targets"].append(target)
        entry["eligible"].append(row_eligible)


def main() -> None:
    args = parse_args()
    if not 0 <= args.sparse_ratio < 1:
        raise ValueError("sparse ratio must be in [0,1)")
    if args.num_frames <= 0 or args.max_fit_query_rows <= 0:
        raise ValueError("frame and fit-row counts must be positive")
    fit_categories = _parse_categories(args.fit_categories)
    validation_categories = _parse_categories(args.validation_categories)
    if set(fit_categories) & set(validation_categories):
        raise ValueError("fit and validation categories must be disjoint")
    layers = _parse_ids(args.layers)
    seed_everything(args.seed)
    runner = configure_camera_only(
        VGGTInferenceRunner(RunnerConfig(attention="dense", dtype="float16", device="cuda"))
    )
    head_ids = (
        tuple(range(runner.model.aggregator.global_blocks[0].attn.num_heads))
        if args.heads == "all"
        else _parse_ids(args.heads)
    )
    heads = len(head_ids)
    training = {
        mode: {
            str(layer): {"features": [], "contexts": [], "targets": [], "eligible": []}
            for layer in layers
        }
        for mode in ("pv_rank", "pv_membership_bce", "seer_global_kl")
    }
    fit_samples = []
    for category_index, category in enumerate(fit_categories):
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
        eligible = (layout.q_counts > 0).view(-1, 1) & (
            ((layout.k_counts > 0) & ~layout.forced_k_blocks).view(1, -1)
        )
        query_rows = _sample_query_rows(
            layout.q_counts > 0,
            maximum=args.max_fit_query_rows,
            seed=args.seed * 1000 + category_index,
        )
        removals = allocate_integer_removal_budget(
            [args.sparse_ratio] * 24,
            total_blocks=layout.key_blocks,
            forced_blocks=int(layout.forced_k_blocks.sum()),
        )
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
            base_pairs = heads * layout.query_blocks * (
                layout.key_blocks - removals[layer]
            )
            current_mask = _dual_exact_selection(
                item["average"], item["maximum"], layout=layout, target_total_pairs=base_pairs
            )
            reference_effective = effective_token_pairs(
                current_mask, layout.q_counts, layout.k_counts
            )
            oracle_membership, _ = _match_one_mask(
                lambda count, score=item["oracle"]: _select_score(score, layout, count),
                target_effective=reference_effective,
                layout=layout,
                heads=heads,
            )
            seer_target = seer_2d_max_teacher(
                captured[layer], layout, device=runner.device
            )
            _append_training_sample(
                training,
                layer=layer,
                item=item,
                seer_target=seer_target,
                oracle_membership=oracle_membership,
                eligible=eligible,
                query_rows=query_rows,
            )
            print(
                f"[target-fit] {category} F{args.num_frames} {height}x{width} "
                f"L{layer:02d} rows={query_rows.numel()}",
                flush=True,
            )
        fit_samples.append(
            {
                "category": category,
                "sequence": sequence,
                "frames": args.num_frames,
                "patch_grid": [height, width],
                "sampled_query_rows": query_rows.cpu().tolist(),
            }
        )

    models: dict[str, dict[int, object]] = {mode: {} for mode in training}
    for layer in layers:
        entry = training["pv_rank"][str(layer)]
        models["pv_rank"][layer] = fit_conditional_dual_calibrator(
            entry["features"],
            entry["contexts"],
            entry["targets"],
            entry["eligible"],
            ridge=args.ridge,
        )
        for mode, objective in (
            ("pv_membership_bce", "membership_bce"),
            ("seer_global_kl", "global_kl"),
        ):
            entry = training[mode][str(layer)]
            models[mode][layer] = fit_conditional_dual_objective(
                entry["features"],
                entry["contexts"],
                entry["targets"],
                entry["eligible"],
                objective=objective,
                ridge=args.ridge,
                max_iter=args.optimizer_max_iter,
            )
        print(f"[target-fit-model] L{layer:02d}", flush=True)

    validation_rows = []
    validation_samples = []
    max_budget_error_ppm = 0.0
    for category in validation_categories:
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
            base_pairs = heads * layout.query_blocks * (
                layout.key_blocks - removals[layer]
            )
            current_mask = _dual_exact_selection(
                item["average"], item["maximum"], layout=layout, target_total_pairs=base_pairs
            )
            reference_effective = effective_token_pairs(
                current_mask, layout.q_counts, layout.k_counts
            )
            selections = {"current": current_mask}
            matches = {}
            for mode in ("pv_rank", "pv_membership_bce", "seer_global_kl"):
                score = models[mode][layer].predict(
                    item["features"], item["context"]
                )[0]
                mask, match = _match_one_mask(
                    lambda count, score=score: _select_score(score, layout, count),
                    target_effective=reference_effective,
                    layout=layout,
                    heads=heads,
                )
                selections[mode] = mask
                matches[mode] = match
                max_budget_error_ppm = max(
                    max_budget_error_ppm,
                    abs(match["effective_budget_error"])
                    / max(match["target_effective_pairs"], 1)
                    * 1e6,
                )
            metrics = _oracle_metrics(
                captured[layer],
                layout,
                target_total_pairs=base_pairs,
                device=runner.device,
                extra_selections=selections,
                allow_variable_extra_physical_budget=True,
            )
            validation_rows.append(metrics)
            per_layer[str(layer)] = {"matches": matches, "metrics": metrics}
            print(
                f"[target-val] {category} F{args.num_frames} {height}x{width} "
                f"L{layer:02d}",
                flush=True,
            )
        validation_samples.append(
            {
                "category": category,
                "sequence": sequence,
                "frames": args.num_frames,
                "patch_grid": [height, width],
                "per_layer": per_layer,
            }
        )

    summary = {mode: _aggregate(validation_rows, mode) for mode in MODES}
    payload = {
        "schema_version": 1,
        "experiment": "Dynamic Dual dense-teacher target ablation",
        "diagnostic_only": True,
        "production_forward_modified": False,
        "oracle_available_during_validation_prediction": False,
        "teacher_definitions": {
            "pv_rank": "joint HxQxK rank of dense PV block-output utility",
            "pv_membership_bce": "binary membership in effective-budget-matched PV-oracle mask",
            "seer_global_kl": (
                "dense attention probability pooled by 2D max over Q128xK64; "
                "KL normalized jointly over all eligible HxQxK blocks per sample"
            ),
        },
        "seer_difference": (
            "SeerAttention uses row-wise KL and per-row TopK; this experiment uses "
            "global KL because the production candidate uses an all-head shared budget."
        ),
        "fit_categories": fit_categories,
        "validation_categories": validation_categories,
        "frames": args.num_frames,
        "layers": layers,
        "heads": head_ids,
        "sparse_ratio": args.sparse_ratio,
        "max_fit_query_rows": args.max_fit_query_rows,
        "ridge": args.ridge,
        "optimizer_max_iter": args.optimizer_max_iter,
        "budget_matching": "per-sample/per-layer effective real-token pairs against Current Dual",
        "max_validation_budget_error_ppm": max_budget_error_ppm,
        "calibrators": {
            mode: {str(layer): model.metadata() for layer, model in per_layer.items()}
            for mode, per_layer in models.items()
        },
        "fit_samples": fit_samples,
        "validation_samples": validation_samples,
        "summary": summary,
    }
    write_json_atomic(args.output, payload)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
