"""Compute-matched Stage-0 oracle for production 1-D versus ragged 2-D.

The diagnostic captures dense VGGT Q/K/V without modifying model execution.
It then evaluates two physical Q128 x K64 layouts under an exactly equal
all-head block-pair budget.  This file is opt-in and is not imported by the
stable SparseVGGT attention path.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path

import torch

from evaluation.analyze_spatiotemporal_layout_oracle import (
    _capture_qkv,
    _parse_ids,
    _sample_paths,
)
from evaluation.common import seed_everything, write_json_atomic
from evaluation.model_runner import RunnerConfig, VGGTInferenceRunner
from evaluation.pose_inference import configure_camera_only
from sparse_vggt.ragged_2d_layout import build_ragged_2d_layout
from sparse_vggt.schedule import allocate_integer_removal_budget

Q_BLOCK_SIZE = 128
K_BLOCK_SIZE = 64


@dataclass(frozen=True)
class PhysicalLayout:
    name: str
    patch_tokens: int
    special_tokens: int
    q_indices: torch.Tensor
    k_indices: torch.Tensor
    q_counts: torch.Tensor
    k_counts: torch.Tensor
    forced_k_blocks: torch.Tensor
    details: dict[str, object]

    @property
    def query_blocks(self) -> int:
        return self.q_indices.numel() // Q_BLOCK_SIZE

    @property
    def key_blocks(self) -> int:
        return self.k_indices.numel() // K_BLOCK_SIZE

    def metadata(self) -> dict[str, object]:
        return {
            "name": self.name,
            "query_blocks": self.query_blocks,
            "key_blocks": self.key_blocks,
            "active_query_blocks": int((self.q_counts > 0).sum()),
            "forced_key_blocks": int(self.forced_k_blocks.sum()),
            "q_lane_padding": int((self.q_indices < 0).sum()),
            "k_lane_padding": int((self.k_indices < 0).sum()),
            "q_lane_padding_ratio": float((self.q_indices < 0).float().mean()),
            "k_lane_padding_ratio": float((self.k_indices < 0).float().mean()),
            "details": self.details,
        }


def _pad_indices(indices: torch.Tensor, multiple: int) -> torch.Tensor:
    padding = (-indices.numel()) % multiple
    if padding:
        indices = torch.cat((indices, indices.new_full((padding,), -1)))
    return indices


def _counts(indices: torch.Tensor, block_size: int) -> torch.Tensor:
    return (indices.view(-1, block_size) >= 0).sum(dim=-1).to(torch.int32)


def build_production_1d_layout(
    *, patch_tokens: int, special_tokens: int, device: torch.device
) -> PhysicalLayout:
    """Represent the current stable patch/special sequence and block edges."""

    q_indices = _pad_indices(torch.arange(patch_tokens, device=device), Q_BLOCK_SIZE)
    complete_tokens = patch_tokens + special_tokens
    k_indices = _pad_indices(torch.arange(complete_tokens, device=device), K_BLOCK_SIZE)
    blocked = k_indices.view(-1, K_BLOCK_SIZE)
    forced = (
        ((blocked >= patch_tokens) & (blocked < complete_tokens)).any(dim=-1)
        if special_tokens
        else torch.zeros(blocked.shape[0], dtype=torch.bool, device=device)
    )
    return PhysicalLayout(
        name="production_frame_major_1d",
        patch_tokens=patch_tokens,
        special_tokens=special_tokens,
        q_indices=q_indices,
        k_indices=k_indices,
        q_counts=_counts(q_indices, Q_BLOCK_SIZE),
        k_counts=_counts(k_indices, K_BLOCK_SIZE),
        forced_k_blocks=forced,
        details={
            "baseline_semantics": (
                "unmodified patch Q; K=patch then special; a mixed patch/special "
                "K64 block is forced exactly as the stable mask builder"
            )
        },
    )


def build_ragged_physical_layout(
    *,
    frames: int,
    grid_height: int,
    grid_width: int,
    special_tokens: int,
    device: torch.device,
) -> PhysicalLayout:
    ragged = build_ragged_2d_layout(
        frames=frames,
        grid_height=grid_height,
        grid_width=grid_width,
        device=device,
    )
    patch_tokens = ragged.original_tokens
    special = torch.arange(
        patch_tokens, patch_tokens + special_tokens, dtype=torch.long, device=device
    )
    k_indices = _pad_indices(
        torch.cat((ragged.kv_packed_to_original, special)), K_BLOCK_SIZE
    )
    blocked = k_indices.view(-1, K_BLOCK_SIZE)
    forced = (
        ((blocked >= patch_tokens) & (blocked < patch_tokens + special_tokens)).any(dim=-1)
        if special_tokens
        else torch.zeros(blocked.shape[0], dtype=torch.bool, device=device)
    )
    return PhysicalLayout(
        name="ragged_2d_q128_k64",
        patch_tokens=patch_tokens,
        special_tokens=special_tokens,
        q_indices=ragged.q_packed_to_original,
        k_indices=k_indices,
        q_counts=ragged.q_counts,
        k_counts=_counts(k_indices, K_BLOCK_SIZE),
        forced_k_blocks=forced,
        details=ragged.metadata(),
    )


def _gather_padded(tensor: torch.Tensor, indices: torch.Tensor) -> torch.Tensor:
    output = tensor.new_zeros((*tensor.shape[:-2], indices.numel(), tensor.shape[-1]))
    valid = indices >= 0
    output[..., valid, :] = tensor.index_select(-2, indices[valid])
    return output


def _exact_all_heads_safe_mask(
    scores: torch.Tensor,
    *,
    active_q: torch.Tensor,
    selectable_k: torch.Tensor,
    forced_k: torch.Tensor,
    target_total_pairs: int,
) -> torch.Tensor:
    """Select an exact HxQxK budget, preserving one selectable block per row."""

    if scores.ndim != 3:
        raise ValueError("scores must have shape (heads, Q_blocks, K_blocks)")
    heads, query_blocks, key_blocks = scores.shape
    if active_q.shape != (query_blocks,) or selectable_k.shape != (key_blocks,):
        raise ValueError("active/selectable metadata does not match score shape")
    if forced_k.shape != (key_blocks,) or bool((forced_k & selectable_k).any()):
        raise ValueError("forced and selectable key blocks must be disjoint")
    active_rows = heads * int(active_q.sum())
    selectable_count = int(selectable_k.sum())
    forced_count = int(forced_k.sum())
    minimum = active_rows * (forced_count + (1 if selectable_count else 0))
    maximum = active_rows * (forced_count + selectable_count)
    if not minimum <= target_total_pairs <= maximum:
        raise ValueError(
            f"Exact budget {target_total_pairs} is infeasible; valid range is "
            f"[{minimum}, {maximum}]"
        )

    mask = torch.zeros_like(scores, dtype=torch.bool)
    active = active_q.view(1, query_blocks, 1).expand(heads, -1, key_blocks)
    if forced_count:
        mask |= active & forced_k.view(1, 1, key_blocks)
    if selectable_count:
        eligible_scores = scores.masked_fill(
            ~selectable_k.view(1, 1, key_blocks), -torch.inf
        )
        best = eligible_scores.argmax(dim=-1, keepdim=True)
        mandatory = torch.zeros_like(mask).scatter_(-1, best, True) & active
        mask |= mandatory

    remaining = target_total_pairs - int(mask.sum())
    if remaining:
        candidates = scores.masked_fill(~(active & selectable_k.view(1, 1, -1)), -torch.inf)
        candidates = candidates.masked_fill(mask, -torch.inf).flatten()
        finite_count = int(torch.isfinite(candidates).sum())
        if remaining > finite_count:
            raise ValueError("Exact budget exceeds remaining finite candidates")
        indices = candidates.topk(remaining).indices
        mask.view(-1)[indices] = True
    if int(mask.sum()) != target_total_pairs:
        raise RuntimeError("Exact all-head selector did not satisfy the physical budget")
    return mask


def _score_blocks(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    layout: PhysicalLayout,
) -> tuple[dict[str, torch.Tensor], torch.Tensor]:
    heads = query.shape[1]
    key_blocks = layout.key_blocks
    blocked_value = value.view(1, heads, key_blocks, K_BLOCK_SIZE, value.shape[-1])
    scores = {
        "oracle_mass": query.new_full((heads, layout.query_blocks, key_blocks), -torch.inf),
        "oracle_pv": query.new_full((heads, layout.query_blocks, key_blocks), -torch.inf),
    }
    scale = 1.0 / math.sqrt(query.shape[-1])
    k_valid = layout.k_indices >= 0
    for q_block in range(layout.query_blocks):
        q_start = q_block * Q_BLOCK_SIZE
        q_valid = layout.q_indices[q_start : q_start + Q_BLOCK_SIZE] >= 0
        if not bool(q_valid.any()):
            continue
        q = query[..., q_start : q_start + Q_BLOCK_SIZE, :]
        logits = torch.matmul(q, key.transpose(-1, -2)) * scale
        logits = logits.masked_fill(~k_valid.view(1, 1, 1, -1), -torch.inf)
        probability = torch.softmax(logits, dim=-1)
        blocked_probability = probability.view(
            1, heads, Q_BLOCK_SIZE, key_blocks, K_BLOCK_SIZE
        )
        q_weight = q_valid.view(1, 1, Q_BLOCK_SIZE, 1)
        denominator = q_valid.sum().clamp_min(1)
        mass = blocked_probability.sum(dim=-1)
        scores["oracle_mass"][:, q_block] = (
            (mass * q_weight).sum(dim=-2) / denominator
        ).squeeze(0)
        contribution = torch.einsum(
            "bhqmk,bhmkd->bhqmd", blocked_probability, blocked_value
        )
        scores["oracle_pv"][:, q_block] = (
            (contribution.norm(dim=-1) * q_weight).sum(dim=-2) / denominator
        ).squeeze(0)
    return scores, k_valid


def _oracle_metrics(
    tensors: dict[str, torch.Tensor],
    layout: PhysicalLayout,
    *,
    target_total_pairs: int,
    device: torch.device,
    extra_scores: dict[str, torch.Tensor] | None = None,
    extra_selections: dict[str, torch.Tensor] | None = None,
    allow_variable_extra_physical_budget: bool = False,
) -> dict[str, object]:
    patch_q = tensors["patch_q"].to(device).float()
    complete_k = torch.cat((tensors["patch_k"], tensors["special_k"]), dim=-2).to(device).float()
    complete_v = torch.cat((tensors["patch_v"], tensors["special_v"]), dim=-2).to(device).float()
    query = _gather_padded(patch_q, layout.q_indices)
    key = _gather_padded(complete_k, layout.k_indices)
    value = _gather_padded(complete_v, layout.k_indices)
    scores, k_valid = _score_blocks(query, key, value, layout=layout)
    if extra_scores:
        expected = (query.shape[1], layout.query_blocks, layout.key_blocks)
        for name, score in extra_scores.items():
            if name in scores:
                raise ValueError(f"Duplicate selector score name: {name}")
            if tuple(score.shape) != expected:
                raise ValueError(
                    f"Extra score {name!r} has shape {tuple(score.shape)}, "
                    f"expected {expected}"
                )
            scores[name] = score.to(device=device, dtype=query.dtype)
    active_q = layout.q_counts > 0
    selectable = (layout.k_counts > 0) & ~layout.forced_k_blocks
    selections = {
        mode: _exact_all_heads_safe_mask(
            score,
            active_q=active_q,
            selectable_k=selectable,
            forced_k=layout.forced_k_blocks,
            target_total_pairs=target_total_pairs,
        )
        for mode, score in scores.items()
    }
    if extra_selections:
        expected = (query.shape[1], layout.query_blocks, layout.key_blocks)
        for name, selection in extra_selections.items():
            if name in selections:
                raise ValueError(f"Duplicate selector mask name: {name}")
            if tuple(selection.shape) != expected:
                raise ValueError(
                    f"Extra selection {name!r} has shape {tuple(selection.shape)}, "
                    f"expected {expected}"
                )
            selection = selection.to(device=device, dtype=torch.bool)
            if (
                not allow_variable_extra_physical_budget
                and int(selection.sum()) != target_total_pairs
            ):
                raise ValueError(
                    f"Extra selection {name!r} keeps {int(selection.sum())} "
                    f"pairs, expected {target_total_pairs}"
                )
            selections[name] = selection

    heads = query.shape[1]
    scale = 1.0 / math.sqrt(query.shape[-1])
    # Keep the full-mask invariant streaming as well.  Materializing dense
    # [heads, FHW, FHW+special] probabilities exceeds 4090 memory at 10 frames.
    full_diff_sq = 0.0
    full_ref_sq = 0.0
    full_max_error = 0.0
    raw = {
        mode: {
            "diff_sq": 0.0,
            "ref_sq": 0.0,
            "cand_sq": 0.0,
            "dot": 0.0,
            "mass": 0.0,
            "queries": 0,
        }
        for mode in selections
    }
    useful_pairs = {mode: 0 for mode in selections}
    for q_block in range(layout.query_blocks):
        q_start = q_block * Q_BLOCK_SIZE
        q_valid = layout.q_indices[q_start : q_start + Q_BLOCK_SIZE] >= 0
        if not bool(q_valid.any()):
            continue
        q = query[..., q_start : q_start + Q_BLOCK_SIZE, :]
        logits = torch.matmul(q, key.transpose(-1, -2)) * scale
        logits = logits.masked_fill(~k_valid.view(1, 1, 1, -1), -torch.inf)
        probability = torch.softmax(logits, dim=-1)
        dense = torch.matmul(probability, value)
        original_query_indices = layout.q_indices[
            q_start : q_start + Q_BLOCK_SIZE
        ][q_valid]
        logical_query = patch_q.index_select(-2, original_query_indices)
        logical_dense = torch.matmul(
            torch.softmax(
                torch.matmul(logical_query, complete_k.transpose(-1, -2)) * scale,
                dim=-1,
            ),
            complete_v,
        )
        dense_difference = dense[..., q_valid, :] - logical_dense
        full_diff_sq += float(dense_difference.square().sum())
        full_ref_sq += float(logical_dense.square().sum())
        full_max_error = max(full_max_error, float(dense_difference.abs().max()))
        for mode, selection in selections.items():
            selected_blocks = selection[:, q_block]
            selected_keys = selected_blocks.repeat_interleave(K_BLOCK_SIZE, dim=-1)
            selected_keys &= k_valid.view(1, -1)
            sparse_probability = torch.softmax(
                logits.masked_fill(~selected_keys.view(1, heads, 1, -1), -torch.inf),
                dim=-1,
            )
            sparse = torch.matmul(sparse_probability, value)
            active_dense = dense[..., q_valid, :]
            active_sparse = sparse[..., q_valid, :]
            stats = raw[mode]
            stats["diff_sq"] += float((active_sparse - active_dense).square().sum())
            stats["ref_sq"] += float(active_dense.square().sum())
            stats["cand_sq"] += float(active_sparse.square().sum())
            stats["dot"] += float((active_sparse * active_dense).sum())
            retained = (probability * selected_keys.view(1, heads, 1, -1)).sum(dim=-1)
            stats["mass"] += float(retained[..., q_valid].sum())
            stats["queries"] += heads * int(q_valid.sum())
            q_count = int(layout.q_counts[q_block])
            useful_pairs[mode] += q_count * int(
                (selected_blocks.to(torch.int64) * layout.k_counts.view(1, -1)).sum()
            )

    selected_counts = {mode: int(mask.sum()) for mode, mask in selections.items()}
    result: dict[str, object] = {
        "layout": layout.metadata(),
        "budget": {
            "selection_scope": "all_heads_global_safe_exact",
            "target_physical_block_pairs": target_total_pairs,
            "selected_physical_block_pairs": {
                mode: selected_counts[mode] for mode in selections
            },
            "budget_error": {
                mode: int(mask.sum()) - target_total_pairs for mode, mask in selections.items()
            },
            "physical_mac_proxy": target_total_pairs * Q_BLOCK_SIZE * K_BLOCK_SIZE,
            "physical_mac_proxy_by_mode": {
                mode: selected_counts[mode] * Q_BLOCK_SIZE * K_BLOCK_SIZE
                for mode in selections
            },
            "forced_pairs": heads * int(active_q.sum()) * int(layout.forced_k_blocks.sum()),
            "actual_physical_sparsity": 1.0
            - target_total_pairs / (heads * int(active_q.sum()) * layout.key_blocks),
            "actual_physical_sparsity_by_mode": {
                mode: 1.0
                - selected_counts[mode]
                / (heads * int(active_q.sum()) * layout.key_blocks)
                for mode in selections
            },
        },
        "full_mask_dense_invariant": {
            "relative_l2": math.sqrt(full_diff_sq / max(full_ref_sq, 1e-20)),
            "max_absolute_error": full_max_error,
        },
    }
    if "oracle_pv" in selections:
        oracle_pv_selection = selections["oracle_pv"]
        oracle_count = int(oracle_pv_selection.sum())
        result["selection_overlap_with_oracle_pv"] = {}
        for mode, selection in selections.items():
            if mode == "oracle_pv":
                continue
            intersection = int((selection & oracle_pv_selection).sum())
            union = int((selection | oracle_pv_selection).sum())
            result["selection_overlap_with_oracle_pv"][mode] = {
                "intersection_blocks": intersection,
                "recall": intersection / max(oracle_count, 1),
                "precision": intersection / max(int(selection.sum()), 1),
                "iou": intersection / max(union, 1),
            }
    for mode, stats in raw.items():
        denominator = math.sqrt(max(stats["ref_sq"] * stats["cand_sq"], 1e-20))
        result[mode] = {
            "retained_dense_attention_mass": stats["mass"] / max(stats["queries"], 1),
            "sparse_output_relative_l2": math.sqrt(
                stats["diff_sq"] / max(stats["ref_sq"], 1e-20)
            ),
            "sparse_output_cosine": stats["dot"] / denominator,
            "real_token_pairs": useful_pairs[mode],
            "useful_lane_utilization": useful_pairs[mode]
            / (selected_counts[mode] * Q_BLOCK_SIZE * K_BLOCK_SIZE),
            "raw": stats,
        }
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-root", type=Path, default=Path("/home/pzz/data/CO3Dv2_sample"))
    parser.add_argument("--categories", default="ball,apple,hydrant")
    parser.add_argument("--num-frames", type=int, default=4)
    parser.add_argument("--layers", default="0,6,12,18,23")
    parser.add_argument("--heads", default="all")
    parser.add_argument("--sparse-ratio", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/ragged_2d_stage0/oracle_4f.json"),
    )
    return parser.parse_args()


def _aggregate(rows: list[dict[str, object]], mode: str) -> dict[str, float]:
    mode_rows = [row[mode] for row in rows]
    raw_rows = [item["raw"] for item in mode_rows]
    diff_sq = sum(float(item["diff_sq"]) for item in raw_rows)
    ref_sq = sum(float(item["ref_sq"]) for item in raw_rows)
    candidate_sq = sum(float(item["cand_sq"]) for item in raw_rows)
    dot = sum(float(item["dot"]) for item in raw_rows)
    return {
        "retained_dense_attention_mass": sum(float(item["mass"]) for item in raw_rows)
        / sum(int(item["queries"]) for item in raw_rows),
        "global_sparse_output_relative_l2": math.sqrt(diff_sq / max(ref_sq, 1e-20)),
        "global_sparse_output_cosine": dot / math.sqrt(max(ref_sq * candidate_sq, 1e-20)),
        "mean_useful_lane_utilization": statistics.fmean(
            float(item["useful_lane_utilization"]) for item in mode_rows
        ),
    }


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.sparse_ratio < 1.0:
        raise ValueError("sparse_ratio must be in [0, 1)")
    seed_everything(args.seed)
    categories = tuple(item.strip() for item in args.categories.split(",") if item.strip())
    layer_ids = _parse_ids(args.layers)
    root = args.sample_root.expanduser().resolve()
    runner = configure_camera_only(
        VGGTInferenceRunner(RunnerConfig(attention="dense", dtype="float16", device="cuda"))
    )
    head_ids = (
        tuple(range(runner.model.aggregator.global_blocks[0].attn.num_heads))
        if args.heads == "all"
        else _parse_ids(args.heads)
    )
    samples: list[dict[str, object]] = []
    all_rows: dict[str, list[dict[str, object]]] = {
        "production_frame_major_1d": [],
        "ragged_2d_q128_k64": [],
    }
    for category in categories:
        sequence, paths = _sample_paths(
            root, category, frames=args.num_frames, seed=args.seed
        )
        images = runner.load_images(paths)
        grid_height = int(images.shape[-2] // 14)
        grid_width = int(images.shape[-1] // 14)
        captured = _capture_qkv(
            runner, images, layer_ids=layer_ids, head_ids=head_ids
        )
        special_tokens = int(captured[layer_ids[0]]["special_k"].shape[-2])
        patch_tokens = args.num_frames * grid_height * grid_width
        baseline = build_production_1d_layout(
            patch_tokens=patch_tokens,
            special_tokens=special_tokens,
            device=runner.device,
        )
        ragged = build_ragged_physical_layout(
            frames=args.num_frames,
            grid_height=grid_height,
            grid_width=grid_width,
            special_tokens=special_tokens,
            device=runner.device,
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
            print(
                f"[ragged-oracle] {category} layer={layer_id} target_pairs={target}",
                flush=True,
            )
            layer_row = {}
            for layout in (baseline, ragged):
                metrics = _oracle_metrics(
                    captured[layer_id], layout, target_total_pairs=target, device=runner.device
                )
                layer_row[layout.name] = metrics
                all_rows[layout.name].append(metrics)
            per_layer[str(layer_id)] = layer_row
        samples.append(
            {
                "category": category,
                "sequence": sequence,
                "paths": paths,
                "num_frames": args.num_frames,
                "input_height": int(images.shape[-2]),
                "input_width": int(images.shape[-1]),
                "patch_grid": [grid_height, grid_width],
                "per_layer": per_layer,
            }
        )

    summary = {
        name: {
            mode: _aggregate(rows, mode) for mode in ("oracle_mass", "oracle_pv")
        }
        for name, rows in all_rows.items()
    }
    baseline_l2 = summary["production_frame_major_1d"]["oracle_mass"][
        "global_sparse_output_relative_l2"
    ]
    ragged_l2 = summary["ragged_2d_q128_k64"]["oracle_mass"][
        "global_sparse_output_relative_l2"
    ]
    budget_ok = all(
        all(value == 0 for value in row["budget"]["budget_error"].values())
        for rows in all_rows.values()
        for row in rows
    )
    invariant_ok = all(
        row["full_mask_dense_invariant"]["relative_l2"] < 1e-5
        for rows in all_rows.values()
        for row in rows
    )
    gate = {
        "budget_exact": budget_ok,
        "full_mask_dense_invariant": invariant_ok,
        "ragged_oracle_mass_l2_not_worse": ragged_l2 <= baseline_l2,
        "pass": budget_ok and invariant_ok and ragged_l2 <= baseline_l2,
    }
    payload = {
        "schema_version": 1,
        "experiment": "ragged 2-D compute-matched dense oracle",
        "diagnostic_only": True,
        "model_forward_modified": False,
        "baseline_semantics": "production patch+special K64 boundaries",
        "categories": categories,
        "layers": layer_ids,
        "heads": head_ids,
        "sparse_ratio": args.sparse_ratio,
        "samples": samples,
        "summary": summary,
        "gate": gate,
    }
    write_json_atomic(args.output, payload)
    print(json.dumps({"summary": summary, "gate": gate}, indent=2), flush=True)
    print(f"Saved: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
