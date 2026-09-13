"""Stage-0 oracle gate for padded 2D and spatio-temporal VGGT layouts.

This script is diagnostic only.  It runs an unmodified dense VGGT forward,
captures Q/K/V from selected global-attention layers with temporary pre-hooks,
and compares exact dense-attention block oracles under several reversible token
layouts.  No sparse forward or production kernel is patched.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import statistics
from pathlib import Path

import torch

from evaluation.common import seed_everything, stable_rng, write_json_atomic
from evaluation.model_runner import RunnerConfig, VGGTInferenceRunner
from evaluation.pose_inference import configure_camera_only
from sparse_vggt.spatiotemporal_layout import build_candidate_layouts
from sparse_vggt.tokens import get_patch_tokens, get_special_tokens


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-root", type=Path, default=Path("/home/pzz/data/CO3Dv2_sample"))
    parser.add_argument("--category", default="ball")
    parser.add_argument("--num-frames", type=int, default=4)
    parser.add_argument("--layers", default="0,6,12,18,23")
    parser.add_argument("--heads", default="0,4,8,12")
    parser.add_argument("--sparse-ratio", type=float, default=0.5)
    parser.add_argument(
        "--compute-matched",
        action="store_true",
        help=(
            "Match each candidate's selected QxK block pairs to the frame-major "
            "baseline instead of applying the same nominal row sparsity."
        ),
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/spatiotemporal_3d/stage0_oracle_small.json"),
    )
    return parser.parse_args()


def _parse_ids(value: str) -> tuple[int, ...]:
    result = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not result or len(set(result)) != len(result):
        raise ValueError("Layer/head ids must be a non-empty unique comma-separated list")
    return result


def _sample_paths(root: Path, category: str, *, frames: int, seed: int) -> tuple[str, list[str]]:
    annotation = root / category / "frame_annotations.jgz"
    if not annotation.is_file():
        raise FileNotFoundError(annotation)
    with gzip.open(annotation, "rt", encoding="utf-8") as handle:
        rows = json.load(handle)
    grouped: dict[str, list[dict]] = {}
    for row in rows.values() if isinstance(rows, dict) else rows:
        relative = row.get("image", {}).get("path")
        if relative and (root / relative).is_file():
            grouped.setdefault(row["sequence_name"], []).append(row)
    valid = [(name, values) for name, values in sorted(grouped.items()) if len(values) >= frames]
    if not valid:
        raise RuntimeError(f"No {category} sequence contains {frames} local frames")
    name, values = valid[0]
    values.sort(key=lambda row: int(row["frame_number"]))
    selected = stable_rng(seed, f"st3d-oracle/{category}/{name}").sample(range(len(values)), frames)
    selected.sort()
    return name, [str(root / values[index]["image"]["path"]) for index in selected]


def _capture_qkv(
    runner: VGGTInferenceRunner,
    images: torch.Tensor,
    *,
    layer_ids: tuple[int, ...],
    head_ids: tuple[int, ...],
) -> dict[int, dict[str, torch.Tensor]]:
    frames = int(images.shape[0])
    grid_height = int(images.shape[-2] // 14)
    grid_width = int(images.shape[-1] // 14)
    special_tokens = runner.special_tokens_per_frame
    tokens_per_frame = grid_height * grid_width + special_tokens
    captured: dict[int, dict[str, torch.Tensor]] = {}
    handles = []

    for layer_id in layer_ids:
        attention = runner.global_blocks()[layer_id].attn

        def hook(module, args, kwargs, layer_id=layer_id):
            x = args[0]
            pos = kwargs.get("pos", kwargs.get("xpos"))
            batch, total_tokens, hidden_dim = x.shape
            heads = module.num_heads
            head_dim = hidden_dim // heads
            qkv = module.qkv(x).reshape(batch, total_tokens, 3, heads, head_dim)
            query, key, value = qkv.permute(2, 0, 3, 1, 4).unbind(0)
            query, key = module.q_norm(query), module.k_norm(key)
            if module.rope is not None:
                query = module.rope(query, pos)
                key = module.rope(key, pos)
            selected_heads = torch.tensor(head_ids, dtype=torch.long, device=query.device)
            query = query.index_select(1, selected_heads)
            key = key.index_select(1, selected_heads)
            value = value.index_select(1, selected_heads)
            captured[layer_id] = {
                "patch_q": get_patch_tokens(
                    query, frames, tokens_per_frame, special_tokens
                ).detach().cpu(),
                "patch_k": get_patch_tokens(
                    key, frames, tokens_per_frame, special_tokens
                ).detach().cpu(),
                "patch_v": get_patch_tokens(
                    value, frames, tokens_per_frame, special_tokens
                ).detach().cpu(),
                "special_k": get_special_tokens(
                    key, frames, tokens_per_frame, special_tokens
                ).detach().cpu(),
                "special_v": get_special_tokens(
                    value, frames, tokens_per_frame, special_tokens
                ).detach().cpu(),
            }

        handles.append(attention.register_forward_pre_hook(hook, with_kwargs=True))

    try:
        runner.infer(images)
    finally:
        for handle in handles:
            handle.remove()
    missing = sorted(set(layer_ids) - set(captured))
    if missing:
        raise RuntimeError(f"Failed to capture global layers: {missing}")
    return captured


def _topk_mask(scores: torch.Tensor, eligible: torch.Tensor, keep_count: int) -> torch.Tensor:
    masked = scores.masked_fill(~eligible.view(1, -1), -torch.inf)
    indices = masked.topk(keep_count, dim=-1).indices
    result = torch.zeros_like(scores, dtype=torch.bool)
    return result.scatter_(-1, indices, True)


def _oracle_layout_metrics(
    tensors: dict[str, torch.Tensor],
    layout,
    *,
    sparse_ratio: float,
    device: torch.device,
    keep_key_blocks: int | None = None,
    target_physical_block_pairs: int | None = None,
) -> dict:
    patch_q = layout.pack(tensors["patch_q"].to(device)).float()
    patch_k = layout.pack(tensors["patch_k"].to(device)).float()
    patch_v = layout.pack(tensors["patch_v"].to(device)).float()
    special_k = tensors["special_k"].to(device).float()
    special_v = tensors["special_v"].to(device).float()
    complete_k = torch.cat((patch_k, special_k), dim=-2)
    complete_v = torch.cat((patch_v, special_v), dim=-2)
    patch_valid = layout.valid_mask.to(device)
    key_valid = torch.cat(
        (
            patch_valid,
            torch.ones(special_k.shape[-2], dtype=torch.bool, device=device),
        )
    )
    q_counts = layout.q_valid_counts.to(device)
    k_counts = layout.k_valid_counts.to(device)
    eligible_k = k_counts > 0
    eligible_count = int(eligible_k.sum())
    nominal_keep_count = max(1, int(eligible_count * (1.0 - sparse_ratio)))
    keep_count = nominal_keep_count if keep_key_blocks is None else int(keep_key_blocks)
    keep_count = max(1, min(keep_count, eligible_count))
    key_blocks = layout.packed_tokens // 64
    heads = patch_q.shape[1]
    scale = 1.0 / math.sqrt(patch_q.shape[-1])

    aggregate = {
        mode: {
            "difference_sq": 0.0,
            "reference_sq": 0.0,
            "dot": 0.0,
            "candidate_sq": 0.0,
            "retained_mass_sum": 0.0,
            "valid_queries": 0,
        }
        for mode in ("oracle_mass", "oracle_pv")
    }
    micro_ious: list[float] = []

    blocked_value = patch_v.view(1, heads, key_blocks, 64, patch_v.shape[-1])
    for q_block, q_start in enumerate(range(0, layout.packed_tokens, 128)):
        valid_query = patch_valid[q_start : q_start + 128]
        if not bool(valid_query.any()):
            continue
        query = patch_q[..., q_start : q_start + 128, :]
        logits = torch.matmul(query, complete_k.transpose(-1, -2)) * scale
        logits = logits.masked_fill(~key_valid.view(1, 1, 1, -1), -torch.inf)
        probability = torch.softmax(logits, dim=-1)
        patch_probability = probability[..., : layout.packed_tokens]
        blocked_probability = patch_probability.view(1, heads, 128, key_blocks, 64)
        per_query_mass = blocked_probability.sum(dim=-1)
        q_weight = valid_query.view(1, 1, 128, 1)
        denominator = valid_query.sum().clamp_min(1)
        mass_score = (per_query_mass * q_weight).sum(dim=-2) / denominator
        contribution = torch.einsum("bhqmk,bhmkd->bhqmd", blocked_probability, blocked_value)
        pv_score = (contribution.norm(dim=-1) * q_weight).sum(dim=-2) / denominator

        if bool(valid_query[:64].any()) and bool(valid_query[64:].any()):
            halves = []
            for start, end in ((0, 64), (64, 128)):
                half_valid = valid_query[start:end]
                half_score = (per_query_mass[..., start:end, :] * half_valid.view(1, 1, -1, 1)).sum(
                    dim=-2
                ) / half_valid.sum().clamp_min(1)
                halves.append(_topk_mask(half_score, eligible_k, keep_count))
            intersection = (halves[0] & halves[1]).sum(dim=-1).float()
            union = (halves[0] | halves[1]).sum(dim=-1).float().clamp_min(1)
            micro_ious.extend((intersection / union).flatten().tolist())

        dense_output = torch.matmul(probability, complete_v)
        for mode, score in (("oracle_mass", mass_score), ("oracle_pv", pv_score)):
            selected_blocks = _topk_mask(score.squeeze(0), eligible_k, keep_count)
            selected_patch_keys = selected_blocks.repeat_interleave(64, dim=-1)
            selected_keys = torch.cat(
                (
                    selected_patch_keys,
                    torch.ones(
                        heads,
                        special_k.shape[-2],
                        dtype=torch.bool,
                        device=device,
                    ),
                ),
                dim=-1,
            )
            sparse_logits = logits.masked_fill(~selected_keys.view(1, heads, 1, -1), -torch.inf)
            sparse_probability = torch.softmax(sparse_logits, dim=-1)
            sparse_output = torch.matmul(sparse_probability, complete_v)
            active_dense = dense_output[..., valid_query, :]
            active_sparse = sparse_output[..., valid_query, :]
            stats = aggregate[mode]
            stats["difference_sq"] += float((active_sparse - active_dense).square().sum())
            stats["reference_sq"] += float(active_dense.square().sum())
            stats["candidate_sq"] += float(active_sparse.square().sum())
            stats["dot"] += float((active_sparse * active_dense).sum())
            retained = (probability * selected_keys.view(1, heads, 1, -1)).sum(dim=-1)
            stats["retained_mass_sum"] += float(retained[..., valid_query].sum())
            stats["valid_queries"] += heads * int(valid_query.sum())

    result = {"layout": layout.metadata()}
    result["budget"] = {
        "requested_sparse_ratio": sparse_ratio,
        "budget_mode": "nominal" if keep_key_blocks is None else "compute_matched",
        "eligible_key_blocks": eligible_count,
        "nominal_keep_key_blocks_per_active_row": nominal_keep_count,
        "keep_key_blocks_per_active_row": keep_count,
        "actual_row_sparse_ratio": 1.0 - keep_count / eligible_count,
        "active_query_blocks": int((q_counts > 0).sum()),
        "selected_physical_block_pairs_per_head": int((q_counts > 0).sum()) * keep_count,
        "target_physical_block_pairs_per_head": target_physical_block_pairs,
    }
    result["micro_query_topk_iou"] = statistics.fmean(micro_ious) if micro_ious else None
    for mode, stats in aggregate.items():
        reference_sq = max(stats["reference_sq"], 1e-20)
        cosine_denominator = math.sqrt(max(stats["reference_sq"] * stats["candidate_sq"], 1e-20))
        result[mode] = {
            "retained_dense_attention_mass": stats["retained_mass_sum"]
            / max(stats["valid_queries"], 1),
            "sparse_output_relative_l2": math.sqrt(stats["difference_sq"] / reference_sq),
            "sparse_output_cosine": stats["dot"] / cosine_denominator,
        }
    return result


def _mean_rows(rows: list[dict], path: tuple[str, ...]) -> float:
    values = []
    for row in rows:
        value = row
        for key in path:
            value = value[key]
        values.append(float(value))
    return statistics.fmean(values)


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.sparse_ratio < 1.0:
        raise ValueError("sparse_ratio must be in [0, 1)")
    seed_everything(args.seed)
    layer_ids = _parse_ids(args.layers)
    head_ids = _parse_ids(args.heads)
    root = args.sample_root.expanduser().resolve()
    sequence, paths = _sample_paths(root, args.category, frames=args.num_frames, seed=args.seed)
    runner = configure_camera_only(
        VGGTInferenceRunner(RunnerConfig(attention="dense", dtype="float16", device="cuda"))
    )
    images = runner.load_images(paths)
    if max(layer_ids) >= len(runner.global_blocks()):
        raise ValueError("Requested layer id exceeds global layer count")
    if max(head_ids) >= runner.global_blocks()[0].attn.num_heads:
        raise ValueError("Requested head id exceeds head count")
    captured = _capture_qkv(
        runner,
        images,
        layer_ids=layer_ids,
        head_ids=head_ids,
    )
    grid_height = int(images.shape[-2] // 14)
    grid_width = int(images.shape[-1] // 14)
    layouts = build_candidate_layouts(
        frames=args.num_frames,
        grid_height=grid_height,
        grid_width=grid_width,
        device=runner.device,
    )
    baseline_layout = layouts["frame_major_1d"]
    baseline_active_queries = int((baseline_layout.q_valid_counts > 0).sum())
    baseline_eligible_keys = int((baseline_layout.k_valid_counts > 0).sum())
    baseline_keep_keys = max(1, int(baseline_eligible_keys * (1.0 - args.sparse_ratio)))
    target_physical_pairs = baseline_active_queries * baseline_keep_keys
    layer_results = {}
    for layer_id in layer_ids:
        print(f"[oracle] layer {layer_id}", flush=True)
        layer_results[str(layer_id)] = {}
        for name, layout in layouts.items():
            print(f"  {name}", flush=True)
            active_queries = int((layout.q_valid_counts > 0).sum())
            matched_keep_keys = None
            if args.compute_matched:
                matched_keep_keys = round(target_physical_pairs / max(active_queries, 1))
            layer_results[str(layer_id)][name] = _oracle_layout_metrics(
                captured[layer_id],
                layout,
                sparse_ratio=args.sparse_ratio,
                device=runner.device,
                keep_key_blocks=matched_keep_keys,
                target_physical_block_pairs=(
                    target_physical_pairs if args.compute_matched else None
                ),
            )
    summary = {}
    for name in layouts:
        rows = [layer_results[str(layer_id)][name] for layer_id in layer_ids]
        summary[name] = {
            "padding_ratio": rows[0]["layout"]["padding_ratio"],
            "micro_query_topk_iou": statistics.fmean(
                float(row["micro_query_topk_iou"])
                for row in rows
                if row["micro_query_topk_iou"] is not None
            ),
        }
        for mode in ("oracle_mass", "oracle_pv"):
            summary[name][mode] = {
                "retained_dense_attention_mass": _mean_rows(
                    rows, (mode, "retained_dense_attention_mass")
                ),
                "sparse_output_relative_l2": _mean_rows(rows, (mode, "sparse_output_relative_l2")),
                "sparse_output_cosine": _mean_rows(rows, (mode, "sparse_output_cosine")),
            }
    payload = {
        "schema_version": 1,
        "experiment": "spatio-temporal layout Stage-0 dense oracle",
        "diagnostic_only": True,
        "model_forward_modified": False,
        "sample": {
            "root": str(root),
            "category": args.category,
            "sequence": sequence,
            "num_frames": args.num_frames,
            "paths": paths,
            "input_height": int(images.shape[-2]),
            "input_width": int(images.shape[-1]),
            "patch_grid_height": grid_height,
            "patch_grid_width": grid_width,
            "seed": args.seed,
        },
        "layers": layer_ids,
        "heads": head_ids,
        "sparse_ratio": args.sparse_ratio,
        "budget_mode": "compute_matched" if args.compute_matched else "nominal",
        "target_physical_block_pairs_per_head": (
            target_physical_pairs if args.compute_matched else None
        ),
        "summary": summary,
        "per_layer": layer_results,
    }
    write_json_atomic(args.output, payload)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
