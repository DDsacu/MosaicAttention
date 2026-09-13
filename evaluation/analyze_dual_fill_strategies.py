"""Stage-0 oracle study of how Dual pooling should fill disagreement blocks.

The production selector is not modified.  Dense VGGT Q/K/V tensors are captured
with temporary hooks, Avg/Max Top-K sets are reconstructed, and several simple
fill policies are compared at exactly the same per-row K.  Exact dense
attention-mass and block-PV scores are diagnostic teachers, not deployable
inference signals.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch

from evaluation.analyze_spatiotemporal_layout_oracle import _capture_qkv, _sample_paths
from evaluation.common import seed_everything, write_json_atomic
from evaluation.model_runner import RunnerConfig, VGGTInferenceRunner
from evaluation.pose_inference import configure_camera_only
from sparse_vggt.mask import build_dual_patch_block_mask, build_patch_block_mask_with_keep_count
from sparse_vggt.mask_selection import predict_oracle_block_scores
from sparse_vggt.selector import predict_dual_block_probabilities


DEFAULT_CATEGORIES = "ball,book,couch,frisbee,hotdog,kite,remote,sandwich,skateboard,suitcase"
DEPLOYABLE_POLICIES = (
    "avg_fill",
    "max_fill",
    "balanced_quota",
    "current_fused_rank",
    "topmass_quota",
    "entropy_quota",
    "margin_quota",
    "topmass_weighted_rank",
    "entropy_weighted_rank",
    "margin_weighted_rank",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-root", type=Path, default=Path("/home/pzz/data/CO3Dv2_sample"))
    parser.add_argument("--categories", default=DEFAULT_CATEGORIES)
    parser.add_argument("--num-frames", type=int, default=10)
    parser.add_argument("--layers", default="0,6,12,18,23")
    parser.add_argument("--heads", default="0,4,8,12")
    parser.add_argument("--ratios", default="0.5,0.8,0.9")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/dual_fill_strategy_stage0_20260828")
    )
    return parser.parse_args()


def parse_ids(value: str) -> tuple[int, ...]:
    result = tuple(int(item) for item in value.split(",") if item.strip())
    if not result or len(result) != len(set(result)):
        raise ValueError("IDs must be a non-empty unique comma-separated list")
    return result


def variable_topk(scores: torch.Tensor, candidates: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """Select a row-variable number of highest-score candidate entries."""
    if scores.shape != candidates.shape or counts.shape != scores.shape[:-1]:
        raise ValueError("Scores/candidates/counts shapes do not align")
    available = candidates.sum(-1)
    if bool(((counts < 0) | (counts > available)).any()):
        raise ValueError("Requested count exceeds a row's candidates")
    order = scores.masked_fill(~candidates, -torch.inf).argsort(dim=-1, descending=True)
    positions = torch.arange(scores.shape[-1], device=scores.device).view(1, 1, 1, -1)
    chosen_in_order = positions < counts.unsqueeze(-1)
    result = torch.zeros_like(candidates)
    return result.scatter_(-1, order, chosen_in_order)


def rank_score(values: torch.Tensor) -> torch.Tensor:
    order = values.argsort(dim=-1, descending=True)
    ranks = torch.empty_like(order)
    source = torch.arange(values.shape[-1], device=values.device).view(1, 1, 1, -1)
    ranks.scatter_(-1, order, source.expand_as(order))
    if values.shape[-1] == 1:
        return torch.ones_like(values)
    return 1.0 - ranks.to(values.dtype) / float(values.shape[-1] - 1)


def reliability(probability: torch.Tensor, keep_count: int, mode: str) -> torch.Tensor:
    """Dimensionless per-row confidence used only to split Avg/Max fill quota."""
    sorted_values = probability.sort(dim=-1, descending=True).values.float()
    blocks = probability.shape[-1]
    eps = 1e-8
    if mode == "topmass":
        observed = sorted_values[..., :keep_count].sum(-1)
        uniform = keep_count / blocks
        return ((observed - uniform) / max(1.0 - uniform, eps)).clamp_min(0.0)
    if mode == "entropy":
        entropy = -(probability.float().clamp_min(eps) * probability.float().clamp_min(eps).log()).sum(-1)
        return (1.0 - entropy / math.log(blocks)).clamp_min(0.0)
    if mode == "margin":
        if keep_count >= blocks:
            return torch.ones_like(sorted_values[..., 0])
        gap = sorted_values[..., keep_count - 1] - sorted_values[..., keep_count]
        span = sorted_values[..., 0] - sorted_values[..., -1]
        return (gap / span.clamp_min(eps)).clamp(0.0, 1.0)
    raise ValueError(f"Unknown reliability mode: {mode}")


def dual_sets(
    average: torch.Tensor, maximum: torch.Tensor, keep_count: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    avg_mask = build_patch_block_mask_with_keep_count(
        average, keep_count=keep_count, selection_scope="row"
    )
    max_mask = build_patch_block_mask_with_keep_count(
        maximum, keep_count=keep_count, selection_scope="row"
    )
    intersection = avg_mask & max_mask
    avg_only = avg_mask & ~max_mask
    max_only = max_mask & ~avg_mask
    return avg_mask, max_mask, intersection, avg_only, max_only


def policy_masks(
    average: torch.Tensor,
    maximum: torch.Tensor,
    *,
    keep_count: int,
    oracle_mass: torch.Tensor,
    oracle_pv: torch.Tensor,
) -> dict[str, torch.Tensor]:
    avg_mask, max_mask, intersection, avg_only, max_only = dual_sets(
        average, maximum, keep_count
    )
    disagreement = avg_only | max_only
    remaining = avg_only.sum(-1)
    masks: dict[str, torch.Tensor] = {
        "avg_fill": avg_mask,
        "max_fill": max_mask,
        "current_fused_rank": build_dual_patch_block_mask(
            average, maximum, mode="dual_budget", keep_count=keep_count,
            selection_scope="row",
        ),
    }
    balanced_avg = torch.div(remaining, 2, rounding_mode="floor")
    masks["balanced_quota"] = intersection | variable_topk(
        average, avg_only, balanced_avg
    ) | variable_topk(maximum, max_only, remaining - balanced_avg)

    for mode in ("topmass", "entropy", "margin"):
        avg_confidence = reliability(average, keep_count, mode)
        max_confidence = reliability(maximum, keep_count, mode)
        avg_fraction = avg_confidence / (avg_confidence + max_confidence).clamp_min(1e-8)
        both_zero = (avg_confidence + max_confidence) <= 1e-8
        avg_fraction = torch.where(both_zero, torch.full_like(avg_fraction, 0.5), avg_fraction)
        avg_count = (remaining.float() * avg_fraction).round().long().clamp_min(0)
        avg_count = torch.minimum(avg_count, remaining)
        masks[f"{mode}_quota"] = intersection | variable_topk(
            average, avg_only, avg_count
        ) | variable_topk(maximum, max_only, remaining - avg_count)

        weighted = avg_fraction.unsqueeze(-1) * rank_score(average) + (
            1.0 - avg_fraction.unsqueeze(-1)
        ) * rank_score(maximum)
        masks[f"{mode}_weighted_rank"] = intersection | variable_topk(
            weighted, disagreement, remaining
        )

    masks["oracle_union_mass"] = intersection | variable_topk(
        oracle_mass, disagreement, remaining
    )
    masks["oracle_union_pv"] = intersection | variable_topk(
        oracle_pv, disagreement, remaining
    )
    for name, mask in masks.items():
        if not bool((mask.sum(-1) == keep_count).all()):
            raise RuntimeError(f"{name} violated exact row budget")
        if not bool((intersection & ~mask).sum() == 0):
            raise RuntimeError(f"{name} dropped an intersection block")
    return masks


def policy_metrics(
    mask: torch.Tensor,
    *,
    avg_only: torch.Tensor,
    max_only: torch.Tensor,
    intersection: torch.Tensor,
    oracle_score: torch.Tensor,
    keep_count: int,
) -> dict[str, float]:
    disagreement = avg_only | max_only
    remaining = avg_only.sum(-1)
    oracle_fill = variable_topk(oracle_score, disagreement, remaining)
    constrained_oracle = intersection | oracle_fill
    unrestricted = variable_topk(
        oracle_score,
        torch.ones_like(mask),
        torch.full_like(remaining, keep_count),
    )
    selected_score = (mask * oracle_score).sum(-1).float()
    constrained_score = (constrained_oracle * oracle_score).sum(-1).float()
    unrestricted_score = (unrestricted * oracle_score).sum(-1).float()
    selected_fill = ((mask & disagreement) * oracle_score).sum(-1).float()
    oracle_fill_score = (oracle_fill * oracle_score).sum(-1).float()
    valid_fill = oracle_fill_score > 1e-12
    predicted_avg = (mask & avg_only).sum(-1).float() / remaining.clamp_min(1)
    oracle_avg = (oracle_fill & avg_only).sum(-1).float() / remaining.clamp_min(1)
    return {
        "constrained_oracle_efficiency": float(
            (selected_score / constrained_score.clamp_min(1e-12)).mean()
        ),
        "unrestricted_oracle_efficiency": float(
            (selected_score / unrestricted_score.clamp_min(1e-12)).mean()
        ),
        "disagreement_fill_efficiency": float(
            (selected_fill[valid_fill] / oracle_fill_score[valid_fill]).mean()
        ) if bool(valid_fill.any()) else 1.0,
        "avg_fill_share": float(predicted_avg.mean()),
        "oracle_avg_fill_share": float(oracle_avg.mean()),
        "avg_share_mae": float((predicted_avg - oracle_avg).abs().mean()),
    }


def aggregate(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    groups: defaultdict[tuple[float, str], list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        groups[(row["ratio"], row["policy"])].append(row)
    for (ratio, policy), values in groups.items():
        source_keys = (
                "pv_constrained_oracle_efficiency", "pv_unrestricted_oracle_efficiency",
                "pv_disagreement_fill_efficiency", "mass_constrained_oracle_efficiency",
                "mass_disagreement_fill_efficiency", "pv_avg_fill_share",
                "pv_oracle_avg_fill_share", "pv_avg_share_mae",
        )
        summary = {
            key: statistics.fmean(float(item[key]) for item in values)
            for key in source_keys
        }
        summary["avg_fill_share"] = summary.pop("pv_avg_fill_share")
        result.setdefault(str(ratio), {})[policy] = summary
    return result


def write_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# Dual disagreement-block fill：Stage-0 oracle report", "",
        "## 口径", "",
        "所有策略先无条件保留 Avg/Max intersection，再从 XOR disagreement 中补到完全相同的 row-local K。"
        "`oracle_union_pv`/`oracle_union_mass` 只在同一个 Avg/Max union 内选补充块，属于诊断上界。", "",
        "主指标 `PV fill efficiency` 是策略补充块的 exact dense block-PV score 相对 union 内 oracle 的比例。"
        "它比 attention mass 更接近输出贡献，但仍不是最终3D任务精度。", "",
    ]
    for ratio, strategies in sorted(payload["summary"].items(), key=lambda item: float(item[0])):
        lines += [
            f"## Sparsity {float(ratio):.0%}", "",
            "| Strategy | PV fill效率 | PV union-oracle效率 | Mass fill效率 | Avg补块占比 | Oracle Avg占比 | 配额MAE |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        ordered = sorted(
            strategies.items(),
            key=lambda item: item[1]["pv_disagreement_fill_efficiency"], reverse=True,
        )
        for name, row in ordered:
            lines.append(
                f"| {name} | {row['pv_disagreement_fill_efficiency']:.4f} | "
                f"{row['pv_constrained_oracle_efficiency']:.4f} | "
                f"{row['mass_disagreement_fill_efficiency']:.4f} | "
                f"{row['avg_fill_share']:.3f} | {row['pv_oracle_avg_fill_share']:.3f} | "
                f"{row['pv_avg_share_mae']:.3f} |"
            )
        lines.append("")
    lines += [
        "## 判定规则", "",
        "- 动态策略只有同时优于 `current_fused_rank` 的 PV fill efficiency，且不明显损害 mass，才进入 CO3D fast task gate。",
        "- Stage-0 使用 Dense teacher，同最终部署不可等同；完整 task evaluation 才能形成论文精度结论。",
        "- `avg_fill`/`max_fill` 是边界基线；`balanced_quota` 检验显式 50/50 是否优于当前隐式融合。",
        "- entropy/margin/topmass 均为无训练、逐 row、可解释的 reliability；quota 是显式配额，weighted-rank 让配额隐式产生。",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)
    categories = tuple(item.strip() for item in args.categories.split(",") if item.strip())
    layers, heads = parse_ids(args.layers), parse_ids(args.heads)
    ratios = tuple(float(item) for item in args.ratios.split(",") if item.strip())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    runner = configure_camera_only(
        VGGTInferenceRunner(RunnerConfig(attention="dense", dtype="float16", device="cuda"))
    )
    payload: dict[str, Any] = {
        "schema_version": 1, "experiment": "dual disagreement fill Stage-0 oracle",
        "diagnostic_only": True, "categories": categories, "layers": layers,
        "heads": heads, "ratios": ratios, "num_frames": args.num_frames,
        "rows": [], "failures": [],
    }
    for category in categories:
        try:
            sequence, paths = _sample_paths(
                args.sample_root, category, frames=args.num_frames, seed=args.seed
            )
            print(f"[{category}/{sequence}] dense QKV capture", flush=True)
            images = runner.load_images(paths)
            captured = _capture_qkv(runner, images, layer_ids=layers, head_ids=heads)
            for layer_id in layers:
                print(f"  layer {layer_id}: selector + exact teachers", flush=True)
                tensors = captured[layer_id]
                patch_q = tensors["patch_q"].to(runner.device)
                patch_k = tensors["patch_k"].to(runner.device)
                patch_v = tensors["patch_v"].to(runner.device)
                complete_k = torch.cat((patch_k, tensors["special_k"].to(runner.device)), dim=-2)
                complete_v = torch.cat((patch_v, tensors["special_v"].to(runner.device)), dim=-2)
                average, maximum = predict_dual_block_probabilities(patch_q, patch_k)
                oracle_mass = predict_oracle_block_scores(
                    patch_q, complete_k, complete_v, patch_key_len=patch_k.shape[-2],
                    mode="oracle_mass",
                ).float()
                oracle_pv = predict_oracle_block_scores(
                    patch_q, complete_k, complete_v, patch_key_len=patch_k.shape[-2],
                    mode="oracle_pv",
                ).float()
                for ratio in ratios:
                    keep_count = max(1, int(average.shape[-1] * (1.0 - ratio)))
                    avg_mask, max_mask, intersection, avg_only, max_only = dual_sets(
                        average, maximum, keep_count
                    )
                    masks = policy_masks(
                        average, maximum, keep_count=keep_count,
                        oracle_mass=oracle_mass, oracle_pv=oracle_pv,
                    )
                    for policy, mask in masks.items():
                        pv = policy_metrics(
                            mask, avg_only=avg_only, max_only=max_only,
                            intersection=intersection, oracle_score=oracle_pv,
                            keep_count=keep_count,
                        )
                        mass = policy_metrics(
                            mask, avg_only=avg_only, max_only=max_only,
                            intersection=intersection, oracle_score=oracle_mass,
                            keep_count=keep_count,
                        )
                        payload["rows"].append({
                            "category": category, "sequence": sequence, "layer": layer_id,
                            "ratio": ratio, "policy": policy, "keep_count": keep_count,
                            "intersection_coverage": float(
                                (intersection.sum(-1).float() / keep_count).mean()
                            ),
                            **{f"pv_{key}": value for key, value in pv.items()},
                            **{f"mass_{key}": value for key, value in mass.items()},
                        })
                del patch_q, patch_k, patch_v, complete_k, complete_v
                del average, maximum, oracle_mass, oracle_pv
                torch.cuda.empty_cache()
            write_json_atomic(args.output_dir / "raw.json", payload)
        except Exception as error:
            payload["failures"].append({
                "category": category, "type": type(error).__name__, "message": str(error)
            })
            write_json_atomic(args.output_dir / "raw.json", payload)
            print(f"FAILED {category}: {type(error).__name__}: {error}", flush=True)
    payload["summary"] = aggregate(payload["rows"])
    payload["completion"] = {
        "expected_categories": len(categories),
        "completed_categories": len(categories) - len(payload["failures"]),
        "failed_categories": len(payload["failures"]),
        "all_completed": not payload["failures"],
    }
    write_json_atomic(args.output_dir / "raw.json", payload)
    write_report(args.output_dir / "REPORT.md", payload)
    print(json.dumps({"completion": payload["completion"], "summary": payload["summary"]}, indent=2))


if __name__ == "__main__":
    main()
