"""Accuracy-only FP8/FP4 precision-routing gate on captured VGGT Q/K/V.

The production sparse mask is fixed before precision assignment.  E4M3 and
E2M1 values are dequantized and evaluated by a slow PyTorch reference path;
therefore this script provides routing/numerical evidence, never latency or a
bit-exact NVFP4 kernel claim.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
from pathlib import Path

import torch

from evaluation.analyze_anemoi_ragged_2d_p2 import build_anemoi_physical_layout
from evaluation.analyze_dynamic_dual_selector import (
    _match_one_mask,
    _prepare_layer,
    _select_score,
)
from evaluation.analyze_dual_teacher_calibration import _parse_categories
from evaluation.analyze_ragged_2d_layout_oracle import (
    K_BLOCK_SIZE,
    Q_BLOCK_SIZE,
    _gather_padded,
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
from sparse_vggt.dynamic_dual_calibration import ConditionalDualCalibrator
from sparse_vggt.effective_budget import effective_token_pairs
from sparse_vggt.quantization import fake_quant_float
from sparse_vggt.precision_routing import split_fp8_fp4_routes
from sparse_vggt.schedule import allocate_integer_removal_budget


DEFAULT_LAYER_RATIOS = (
    0.49130434782608684, 0.3173913043478259, 0.5086956521739129,
    0.6478260869565217, 0.5956521739130434, 0.5782608695652173,
    0.6304347826086956, 0.6652173913043478, 0.5608695652173912,
    0.3695652173913042, 0.3869565217391303, 0.4739130434782608,
    0.526086956521739, 0.4043478260869564, 0.3347826086956521,
    0.4217391304347825, 0.4391304347826086, 0.45652173913043465,
    0.3521739130434781, 0.6826086956521739, 0.5434782608695651,
    0.3, 0.6130434782608695, 0.7,
)


def _parse_fractions(value: str) -> tuple[float, ...]:
    fractions = tuple(float(item) for item in value.split(",") if item.strip())
    if not fractions or any(not 0.0 <= item <= 1.0 for item in fractions):
        raise ValueError("fp8 fractions must lie in [0,1]")
    return fractions


def _formal_paths(
    root: Path,
    annotations: Path,
    category: str,
    *,
    frames: int,
    seed: int,
) -> tuple[str, list[str]]:
    with gzip.open(annotations / f"{category}_test.jgz", "rt", encoding="utf-8") as handle:
        sequences = json.load(handle)
    candidates = []
    for name, rows in sorted(sequences.items()):
        available = [row for row in rows if (root / row["filepath"]).is_file()]
        if len(available) >= frames:
            candidates.append((name, available))
    if not candidates:
        raise RuntimeError(f"no complete formal CO3D sequence for {category}")
    name, rows = candidates[0]
    selected = stable_rng(seed, f"{category}/{name}").sample(range(len(rows)), frames)
    selected.sort()
    return name, [str(root / rows[index]["filepath"]) for index in selected]


def _mixed_metrics(
    tensors: dict[str, torch.Tensor],
    layout,
    production_mask: torch.Tensor,
    routes: dict[str, tuple[torch.Tensor, torch.Tensor]],
    *,
    device: torch.device,
) -> dict[str, dict[str, float]]:
    patch_q = tensors["patch_q"].to(device).half()
    complete_k = torch.cat((tensors["patch_k"], tensors["special_k"]), dim=-2).to(device).half()
    complete_v = torch.cat((tensors["patch_v"], tensors["special_v"]), dim=-2).to(device).half()
    query = _gather_padded(patch_q, layout.q_indices)
    key = _gather_padded(complete_k, layout.k_indices)
    value = _gather_padded(complete_v, layout.k_indices)
    q8, _ = fake_quant_float(query, format="e4m3", group_size=32)
    k8, _ = fake_quant_float(key, format="e4m3", group_size=32)
    v8, _ = fake_quant_float(value, format="e4m3", group_size=32)
    q4, _ = fake_quant_float(query, format="e2m1", group_size=16)
    k4, _ = fake_quant_float(key, format="e2m1", group_size=16)
    v4, _ = fake_quant_float(value, format="e2m1", group_size=16)
    key_valid = layout.k_indices >= 0
    scale = query.shape[-1] ** -0.5
    raw = {
        name: {"diff_sq": 0.0, "ref_sq": 0.0, "cand_sq": 0.0, "dot": 0.0, "max": 0.0}
        for name in routes
    }
    for q_block in range(layout.query_blocks):
        start = q_block * Q_BLOCK_SIZE
        q_valid = layout.q_indices[start : start + Q_BLOCK_SIZE] >= 0
        if not bool(q_valid.any()):
            continue
        sl = slice(start, start + Q_BLOCK_SIZE)
        logits = torch.matmul(query[..., sl, :], key.transpose(-1, -2)) * scale
        selected = production_mask[:, q_block].repeat_interleave(K_BLOCK_SIZE, dim=-1)
        selected &= key_valid.view(1, -1)
        reference_probability = torch.softmax(
            logits.masked_fill(~selected.view(1, *selected.shape[:1], 1, -1), -torch.inf),
            dim=-1,
        )
        reference = torch.matmul(reference_probability, value)[..., q_valid, :]
        logits8 = torch.matmul(q8[..., sl, :], k8.transpose(-1, -2)) * scale
        logits4 = torch.matmul(q4[..., sl, :], k4.transpose(-1, -2)) * scale
        for name, (route8, route4) in routes.items():
            keys8 = route8[:, q_block].repeat_interleave(K_BLOCK_SIZE, dim=-1) & key_valid
            keys4 = route4[:, q_block].repeat_interleave(K_BLOCK_SIZE, dim=-1) & key_valid
            mixed_logits = torch.where(
                keys8.view(1, keys8.shape[0], 1, -1), logits8, logits4
            ).masked_fill(~(keys8 | keys4).view(1, keys8.shape[0], 1, -1), -torch.inf)
            probability = torch.softmax(mixed_logits, dim=-1)
            candidate = (
                torch.matmul(probability * keys8.view(1, keys8.shape[0], 1, -1), v8)
                + torch.matmul(probability * keys4.view(1, keys4.shape[0], 1, -1), v4)
            )[..., q_valid, :]
            candidate_float = candidate.float()
            reference_float = reference.float()
            difference = candidate_float - reference_float
            stats = raw[name]
            stats["diff_sq"] += float(difference.square().sum())
            stats["ref_sq"] += float(reference_float.square().sum())
            stats["cand_sq"] += float(candidate_float.square().sum())
            stats["dot"] += float((candidate_float * reference_float).sum())
            stats["max"] = max(stats["max"], float(difference.abs().max()))
    return {
        name: {
            "same_mask_sparse_fp16_relative_l2": math.sqrt(row["diff_sq"] / max(row["ref_sq"], 1e-20)),
            "same_mask_sparse_fp16_cosine": row["dot"] / math.sqrt(max(row["ref_sq"] * row["cand_sq"], 1e-20)),
            "max_absolute_error": row["max"],
            "raw": row,
        }
        for name, row in raw.items()
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="facebook/VGGT-1B")
    parser.add_argument("--calibration-json", type=Path, required=True)
    parser.add_argument("--sample-root", type=Path, default=Path("/home/pzz/data/CO3Dv2_sample"))
    parser.add_argument("--annotations", type=Path)
    parser.add_argument("--anemoi-root", type=Path, default=Path("/home/pzz/anemoi"))
    parser.add_argument("--categories", default="ball,apple,hydrant")
    parser.add_argument("--num-frames", type=int, default=10)
    parser.add_argument("--layers", default="12,13,14,15")
    parser.add_argument("--heads", default="all")
    parser.add_argument("--fp8-fractions", default="0,0.25,0.5,0.75,1")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", type=Path, default=Path("results/fake_fp8_fp4_routing/proxy.json"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    categories = _parse_categories(args.categories)
    layers = _parse_ids(args.layers)
    fractions = _parse_fractions(args.fp8_fractions)
    calibration = json.loads(args.calibration_json.read_text())
    metadata = calibration.get("conditional_calibrators", {})
    if set(map(str, layers)) - metadata.keys():
        raise ValueError("calibration JSON does not contain every requested layer")
    models = {layer: ConditionalDualCalibrator.from_metadata(metadata[str(layer)]) for layer in layers}
    seed_everything(args.seed)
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
    head_ids = (
        tuple(range(runner.model.aggregator.global_blocks[0].attn.num_heads))
        if args.heads == "all" else _parse_ids(args.heads)
    )
    rows: list[dict[str, object]] = []
    for category_index, category in enumerate(categories):
        sequence, paths = (
            _formal_paths(
                args.sample_root.resolve(), args.annotations.resolve(), category,
                frames=args.num_frames, seed=args.seed,
            )
            if args.annotations is not None
            else _sample_paths(
                args.sample_root.resolve(), category,
                frames=args.num_frames, seed=args.seed,
            )
        )
        images = runner.load_images(paths)
        height, width = int(images.shape[-2] // 14), int(images.shape[-1] // 14)
        captured = _capture_qkv(runner, images, layer_ids=layers, head_ids=head_ids)
        ragged = build_anemoi_ragged_2d_layout(
            frames=args.num_frames, grid_height=height, grid_width=width,
            device=runner.device, anemoi_root=args.anemoi_root,
        )
        layout = build_anemoi_physical_layout(
            ragged, special_tokens=int(captured[layers[0]]["special_k"].shape[-2]), device=runner.device
        )
        removals = allocate_integer_removal_budget(
            DEFAULT_LAYER_RATIOS, total_blocks=layout.key_blocks,
            forced_blocks=int(layout.forced_k_blocks.sum()),
        )
        for layer in layers:
            item = _prepare_layer(
                captured[layer], ragged_meta=ragged, layout=layout,
                frames=args.num_frames, grid_height=height, grid_width=width,
                device=runner.device,
            )
            score = models[layer].predict(item["features"], item["context"])[0]
            base_pairs = len(head_ids) * layout.query_blocks * (layout.key_blocks - removals[layer])
            # Match the same effective-token-pair budget as the uncalibrated
            # production Dual mask, exactly as the existing calibrator gate.
            from evaluation.analyze_anemoi_ragged_2d_p2 import _dual_exact_selection
            current = _dual_exact_selection(
                item["average"], item["maximum"], layout=layout,
                target_total_pairs=base_pairs,
            )
            reference_effective = effective_token_pairs(current, layout.q_counts, layout.k_counts)
            production, match = _match_one_mask(
                lambda count: _select_score(score, layout, count),
                target_effective=reference_effective, layout=layout, heads=len(head_ids),
            )
            routes = {}
            route_metadata = {}
            for fraction in fractions:
                policies = ("score",) if fraction in (0.0, 1.0) else ("score", "random", "reverse")
                for policy in policies:
                    name = f"fp8_{fraction:g}_{policy}"
                    route8, route4, route_meta = split_fp8_fp4_routes(
                        production, score, forced_k_blocks=layout.forced_k_blocks,
                        fp8_fraction=fraction, policy=policy,
                        seed=args.seed * 10000 + category_index * 100 + layer,
                    )
                    routes[name] = (route8, route4)
                    route_meta["fp8_effective_token_pairs"] = effective_token_pairs(
                        route8, layout.q_counts, layout.k_counts
                    )
                    route_meta["fp4_effective_token_pairs"] = effective_token_pairs(
                        route4, layout.q_counts, layout.k_counts
                    )
                    route_metadata[name] = route_meta
            metrics = _mixed_metrics(captured[layer], layout, production, routes, device=runner.device)
            for name, values in metrics.items():
                values["route"] = route_metadata[name]
            rows.append({
                "category": category, "sequence": sequence, "layer": layer,
                "frames": args.num_frames, "patch_grid": [height, width],
                "production_budget": match, "metrics": metrics,
            })
            print(f"[fake-fp-routing] {category} L{layer:02d}", flush=True)

    modes = sorted({name for row in rows for name in row["metrics"]})
    summary = {}
    for name in modes:
        raw = [row["metrics"][name]["raw"] for row in rows if name in row["metrics"]]
        diff = sum(item["diff_sq"] for item in raw)
        ref = sum(item["ref_sq"] for item in raw)
        cand = sum(item["cand_sq"] for item in raw)
        dot = sum(item["dot"] for item in raw)
        summary[name] = {
            "global_same_mask_sparse_fp16_relative_l2": math.sqrt(diff / max(ref, 1e-20)),
            "global_same_mask_sparse_fp16_cosine": dot / math.sqrt(max(ref * cand, 1e-20)),
            "max_absolute_error": max(item["max"] for item in raw),
        }
    payload = {
        "schema_version": 1,
        "experiment": "accuracy-only score-aware FP8/FP4 routing proxy",
        "claims": {
            "task_accuracy": False, "kernel_latency": False, "bit_exact_nvfp4": False,
            "same_mask_attention_output_accuracy": True,
        },
        "quantization": {
            "fp8": "E4M3 dequant proxy, per-token channel-group-32 scale",
            "fp4": "E2M1 dequant proxy, per-token channel-group-16 scale",
        },
        "categories": categories, "layers": layers, "heads": head_ids,
        "layer_sparse_ratios": DEFAULT_LAYER_RATIOS,
        "fp8_fractions": fractions, "samples": rows, "summary": summary,
    }
    write_json_atomic(args.output, payload)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"Saved: {args.output.resolve()}", flush=True)


if __name__ == "__main__":
    main()
