"""Validate overlap-conditioned VGGT frame-attention topology.

This is an opt-in diagnostic.  It keeps VGGT dense, observes selected global
attention Q/K tensors, builds a small spatially pooled frame-attention proxy,
and compares attention-only frame-edge pruning with an equal-budget
GT-pose-affinity spanning-tree safeguard.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from evaluation.common import seed_everything, write_json_atomic
from evaluation.model_runner import RunnerConfig, VGGTInferenceRunner
from evaluation.pose_inference import configure_camera_only
from evaluation.view_overlap import (
    fixed_budget_frame_masks,
    is_connected,
    load_local_sequences,
    maximum_spanning_tree_edges,
    pose_affinity,
    sequence_affinity_score,
    spearman_correlation,
    uniform_indices,
)
from sparse_vggt.tokens import get_patch_tokens


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-root", type=Path, default=Path("/home/pzz/data/CO3Dv2_sample"))
    parser.add_argument("--categories", default="auto")
    parser.add_argument("--max-sequences", type=int, default=8)
    parser.add_argument("--num-frames", type=int, default=10)
    parser.add_argument("--layers", default="0,6,12,18,23")
    parser.add_argument("--pool-grid", type=int, default=4)
    parser.add_argument("--frame-keep-ratio", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--checkpoint", default="facebook/VGGT-1B")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/overlap_topology/overlap_attention_topology.json"),
    )
    return parser.parse_args()


def _parse_ids(value: str) -> tuple[int, ...]:
    result = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not result or len(result) != len(set(result)):
        raise ValueError("Layer ids must be non-empty and unique")
    return result


def pooled_frame_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    *,
    frames: int,
    tokens_per_frame: int,
    grid_height: int,
    grid_width: int,
    pool_grid: int,
    scale: float,
) -> torch.Tensor:
    """Return [H,F,F] frame mass from spatially pooled patch Q/K."""
    patch_query = get_patch_tokens(query, frames, tokens_per_frame, 5)
    patch_key = get_patch_tokens(key, frames, tokens_per_frame, 5)
    batch, heads, _, channels = patch_query.shape

    def pool(tensor: torch.Tensor) -> torch.Tensor:
        tensor = tensor.view(batch, heads, frames, grid_height, grid_width, channels)
        tensor = tensor.permute(0, 1, 2, 5, 3, 4).reshape(
            batch * heads * frames, channels, grid_height, grid_width
        )
        tensor = F.adaptive_avg_pool2d(tensor.float(), (pool_grid, pool_grid))
        tiles = pool_grid * pool_grid
        return tensor.flatten(2).transpose(1, 2).view(batch, heads, frames, tiles, channels)

    pooled_query, pooled_key = pool(patch_query), pool(patch_key)
    tiles = pool_grid * pool_grid
    flat_query = pooled_query.flatten(2, 3)
    flat_key = pooled_key.flatten(2, 3)
    probability = torch.softmax(torch.matmul(flat_query, flat_key.transpose(-1, -2)) * scale, -1)
    frame_mass = probability.view(batch, heads, frames, tiles, frames, tiles).sum(-1).mean(3)
    return frame_mass.mean(0).detach().cpu()


def frame_matrix_metrics(matrix: np.ndarray, affinity: np.ndarray) -> dict:
    matrix = np.asarray(matrix, dtype=np.float64)
    matrix = matrix / np.clip(matrix.sum(axis=-1, keepdims=True), 1e-12, None)
    count = len(matrix)
    diagonal = float(np.trace(matrix) / count)
    entropy = float(
        np.mean(-np.sum(matrix * np.log(np.clip(matrix, 1e-12, None)), axis=-1))
        / max(math.log(count), 1.0)
    )
    off_diagonal = ~np.eye(count, dtype=bool)
    edge_correlation = spearman_correlation(matrix[off_diagonal], affinity[off_diagonal])
    return {
        "diagonal_mass": diagonal,
        "cross_frame_mass": 1.0 - diagonal,
        "normalized_frame_entropy": entropy,
        "edge_attention_affinity_spearman": edge_correlation,
    }


def graph_ablation(matrix: np.ndarray, affinity: np.ndarray, keep_ratio: float) -> dict:
    attention_mask, graph_mask = fixed_budget_frame_masks(matrix, affinity, keep_ratio=keep_ratio)
    tree = maximum_spanning_tree_edges(affinity)

    def summarize(mask: np.ndarray) -> dict:
        retained = float((matrix * mask).sum() / np.clip(matrix.sum(), 1e-12, None))
        tree_kept = sum(bool(mask[first, second] or mask[second, first]) for first, second in tree)
        return {
            "selected_directed_edges": int(mask.sum()),
            "retained_frame_attention_mass": retained,
            "connected": is_connected(mask),
            "pose_affinity_mst_edge_recall": tree_kept / max(len(tree), 1),
        }

    return {
        "attention_topk": summarize(attention_mask),
        "graph_preserving": summarize(graph_mask),
    }


def _summary(sequence_rows: list[dict], layer_ids: tuple[int, ...]) -> dict:
    result = {"num_sequences": len(sequence_rows), "layers": {}}
    overlap = np.asarray([row["sequence_affinity"] for row in sequence_rows])
    for layer_id in layer_ids:
        rows = [row["layers"][str(layer_id)] for row in sequence_rows]
        diagonal = np.asarray([row["mean_heads"]["diagonal_mass"] for row in rows])
        entropy = np.asarray([row["mean_heads"]["normalized_frame_entropy"] for row in rows])
        edge_correlations = [
            head["edge_attention_affinity_spearman"]
            for row in rows
            for head in row["heads"]
            if head["edge_attention_affinity_spearman"] is not None
        ]
        result["layers"][str(layer_id)] = {
            "sequence_affinity_vs_diagonal_mass_spearman": spearman_correlation(overlap, diagonal),
            "sequence_affinity_vs_frame_entropy_spearman": spearman_correlation(overlap, entropy),
            "mean_edge_attention_affinity_spearman": (
                statistics.fmean(edge_correlations) if edge_correlations else None
            ),
            "mean_diagonal_mass": float(diagonal.mean()),
            "mean_frame_entropy": float(entropy.mean()),
            "attention_topk_connectivity_rate": statistics.fmean(
                float(row["graph_ablation"]["attention_topk"]["connected"]) for row in rows
            ),
            "graph_preserving_connectivity_rate": statistics.fmean(
                float(row["graph_ablation"]["graph_preserving"]["connected"]) for row in rows
            ),
            "graph_mass_delta": statistics.fmean(
                row["graph_ablation"]["graph_preserving"]["retained_frame_attention_mass"]
                - row["graph_ablation"]["attention_topk"]["retained_frame_attention_mass"]
                for row in rows
            ),
        }
    return result


def main() -> None:
    args = parse_args()
    if args.num_frames < 2 or args.pool_grid <= 0:
        raise ValueError("num_frames must be >=2 and pool_grid must be positive")
    if not 0.0 < args.frame_keep_ratio <= 1.0:
        raise ValueError("frame_keep_ratio must be in (0,1]")
    seed_everything(args.seed)
    layer_ids = _parse_ids(args.layers)
    categories = (
        None
        if args.categories == "auto"
        else tuple(item.strip() for item in args.categories.split(",") if item.strip())
    )
    sequences = load_local_sequences(args.sample_root, categories)
    candidates = [item for item in sorted(sequences.items()) if len(item[1]) >= args.num_frames]
    if args.max_sequences > 0:
        candidates = candidates[: args.max_sequences]
    if not candidates:
        raise RuntimeError("No local sequence satisfies the requested frame count")

    runner = configure_camera_only(
        VGGTInferenceRunner(
            RunnerConfig(
                checkpoint=args.checkpoint,
                attention="dense",
                dtype="float16",
                device="cuda",
            )
        )
    )
    if max(layer_ids) >= len(runner.model.aggregator.global_blocks):
        raise ValueError("Requested global layer does not exist")
    payload = {
        "schema_version": 1,
        "experiment": "overlap-conditioned frame-attention topology",
        "attention_measurement": "spatially-pooled QK frame-attention proxy",
        "overlap_measurement": "CO3Dv2 GT pose affinity proxy (not depth overlap)",
        "frame_keep_ratio": args.frame_keep_ratio,
        "pool_grid": args.pool_grid,
        "num_frames": args.num_frames,
        "layers": layer_ids,
        "sequences": [],
    }

    for sequence_index, ((category, sequence), records) in enumerate(candidates):
        selected_indices = uniform_indices(len(records), args.num_frames)
        selected = [records[index] for index in selected_indices]
        images = runner.load_images([str(record.image_path) for record in selected])
        grid_height, grid_width = images.shape[-2] // 14, images.shape[-1] // 14
        tokens_per_frame = grid_height * grid_width + 5
        captured: dict[int, torch.Tensor] = {}
        for layer_id in layer_ids:
            attention = runner.model.aggregator.global_blocks[layer_id].attn

            def observe(
                q,
                k,
                scale,
                layer_id=layer_id,
                captured=captured,
                tokens_per_frame=tokens_per_frame,
                grid_height=grid_height,
                grid_width=grid_width,
            ):
                captured[layer_id] = pooled_frame_attention(
                    q,
                    k,
                    frames=args.num_frames,
                    tokens_per_frame=tokens_per_frame,
                    grid_height=grid_height,
                    grid_width=grid_width,
                    pool_grid=args.pool_grid,
                    scale=scale,
                )

            attention.attention_observer = observe
        runner.infer(images)
        for layer_id in layer_ids:
            runner.model.aggregator.global_blocks[layer_id].attn.attention_observer = None
        if len(captured) != len(layer_ids):
            raise RuntimeError(f"Captured {len(captured)}/{len(layer_ids)} layers")

        affinity = pose_affinity(selected)
        row = {
            "category": category,
            "sequence": sequence,
            "source_frame_count": len(records),
            "selected_record_indices": selected_indices,
            "selected_frame_numbers": [record.frame_number for record in selected],
            "sequence_affinity": sequence_affinity_score(affinity),
            "pose_affinity": affinity.tolist(),
            "layers": {},
        }
        for layer_id, head_matrices in captured.items():
            head_rows = [frame_matrix_metrics(matrix.numpy(), affinity) for matrix in head_matrices]
            mean_matrix = head_matrices.mean(0).numpy()
            row["layers"][str(layer_id)] = {
                "mean_frame_attention": mean_matrix.tolist(),
                "mean_heads": frame_matrix_metrics(mean_matrix, affinity),
                "heads": head_rows,
                "graph_ablation": graph_ablation(mean_matrix, affinity, args.frame_keep_ratio),
            }
        payload["sequences"].append(row)
        payload["summary"] = _summary(payload["sequences"], layer_ids)
        write_json_atomic(args.output, payload)
        print(
            f"[{sequence_index + 1}/{len(candidates)}] {category}/{sequence} "
            f"affinity={row['sequence_affinity']:.4f}",
            flush=True,
        )
    print(json.dumps(payload["summary"], indent=2), flush=True)
    print(f"Saved: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
