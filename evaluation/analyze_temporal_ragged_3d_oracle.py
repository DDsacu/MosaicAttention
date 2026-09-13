"""Stage-0 oracle for temporal-paired ragged 3-D Q128/K64 layouts.

This diagnostic compares production frame-major 1-D, per-frame ragged 2-D,
and temporal-paired ragged 3-D under the same exact all-head physical block
budget.  It captures an unmodified dense VGGT and never patches production
attention or sparse kernels.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from evaluation.analyze_ragged_2d_layout_oracle import (
    K_BLOCK_SIZE,
    PhysicalLayout,
    _aggregate,
    _counts,
    _oracle_metrics,
    _pad_indices,
    build_production_1d_layout,
    build_ragged_physical_layout,
)
from evaluation.analyze_spatiotemporal_layout_oracle import (
    _capture_qkv,
    _parse_ids,
    _sample_paths,
)
from evaluation.common import seed_everything, write_json_atomic
from evaluation.model_runner import RunnerConfig, VGGTInferenceRunner
from evaluation.pose_inference import configure_camera_only
from sparse_vggt.ragged_3d_layout import build_temporal_paired_ragged_3d_layout
from sparse_vggt.schedule import allocate_integer_removal_budget


def build_temporal_ragged_3d_physical_layout(
    *,
    frames: int,
    grid_height: int,
    grid_width: int,
    special_tokens: int,
    device: torch.device,
) -> PhysicalLayout:
    temporal = build_temporal_paired_ragged_3d_layout(
        frames=frames,
        grid_height=grid_height,
        grid_width=grid_width,
        device=device,
    )
    patch_tokens = temporal.original_tokens
    special = torch.arange(
        patch_tokens,
        patch_tokens + special_tokens,
        dtype=torch.long,
        device=device,
    )
    k_indices = _pad_indices(
        torch.cat((temporal.kv_packed_to_original, special)), K_BLOCK_SIZE
    )
    blocked = k_indices.view(-1, K_BLOCK_SIZE)
    forced = (
        (
            (blocked >= patch_tokens)
            & (blocked < patch_tokens + special_tokens)
        ).any(dim=-1)
        if special_tokens
        else torch.zeros(blocked.shape[0], dtype=torch.bool, device=device)
    )
    return PhysicalLayout(
        name="temporal_paired_ragged_3d_q2f_k1f",
        patch_tokens=patch_tokens,
        special_tokens=special_tokens,
        q_indices=temporal.q_packed_to_original,
        k_indices=k_indices,
        q_counts=temporal.q_counts,
        k_counts=_counts(k_indices, K_BLOCK_SIZE),
        forced_k_blocks=forced,
        details=temporal.metadata(),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--sample-root",
        type=Path,
        default=Path("/home/pzz/data/CO3Dv2_sample"),
    )
    parser.add_argument("--categories", default="ball,apple,hydrant")
    parser.add_argument("--num-frames", type=int, default=4)
    parser.add_argument(
        "--layers",
        default=",".join(str(layer) for layer in range(24)),
    )
    parser.add_argument("--heads", default="all")
    parser.add_argument("--sparse-ratio", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("results/temporal_ragged_3d_stage0/oracle_4f.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.sparse_ratio < 1.0:
        raise ValueError("sparse_ratio must be in [0, 1)")
    seed_everything(args.seed)
    categories = tuple(item.strip() for item in args.categories.split(",") if item.strip())
    layer_ids = _parse_ids(args.layers)
    root = args.sample_root.expanduser().resolve()
    runner = configure_camera_only(
        VGGTInferenceRunner(
            RunnerConfig(attention="dense", dtype="float16", device="cuda")
        )
    )
    head_ids = (
        tuple(range(runner.model.aggregator.global_blocks[0].attn.num_heads))
        if args.heads == "all"
        else _parse_ids(args.heads)
    )
    layout_names = (
        "production_frame_major_1d",
        "ragged_2d_q128_k64",
        "temporal_paired_ragged_3d_q2f_k1f",
    )
    all_rows: dict[str, list[dict[str, object]]] = {
        name: [] for name in layout_names
    }
    samples: list[dict[str, object]] = []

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
        ragged_2d = build_ragged_physical_layout(
            frames=args.num_frames,
            grid_height=grid_height,
            grid_width=grid_width,
            special_tokens=special_tokens,
            device=runner.device,
        )
        temporal_3d = build_temporal_ragged_3d_physical_layout(
            frames=args.num_frames,
            grid_height=grid_height,
            grid_width=grid_width,
            special_tokens=special_tokens,
            device=runner.device,
        )
        layouts = (baseline, ragged_2d, temporal_3d)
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
                f"[temporal-3d-oracle] {category} layer={layer_id} "
                f"target_pairs={target}",
                flush=True,
            )
            layer_row = {}
            for layout in layouts:
                metrics = _oracle_metrics(
                    captured[layer_id],
                    layout,
                    target_total_pairs=target,
                    device=runner.device,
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
    ragged_2d_l2 = summary["ragged_2d_q128_k64"]["oracle_mass"][
        "global_sparse_output_relative_l2"
    ]
    temporal_l2 = summary["temporal_paired_ragged_3d_q2f_k1f"]["oracle_mass"][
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
        "temporal_3d_better_than_ragged_2d": temporal_l2 <= ragged_2d_l2,
        "temporal_3d_not_worse_than_production_1d": temporal_l2 <= baseline_l2,
        "pass": budget_ok and invariant_ok and temporal_l2 <= baseline_l2,
    }
    payload = {
        "schema_version": 1,
        "experiment": "temporal-paired ragged 3-D compute-matched dense oracle",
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
