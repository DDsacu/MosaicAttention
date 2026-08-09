#!/usr/bin/env python3
"""Visualize all frame/global attention blocks in VGGT's Aggregator.

The full global attention tensor is prohibitively large. This script keeps the
exact normalized and RoPE-applied Q/K vectors, samples one representative query
per spatial bin, and sums attention probability over all keys in each bin.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from functools import partial
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

from vggt.models.aggregator import Aggregator
from vggt.utils.load_fn import load_and_preprocess_images


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Create per-layer heat maps for VGGT Aggregator frame/global attention."
    )
    parser.add_argument(
        "inputs",
        nargs="+",
        type=Path,
        help="One or more image directories. The model is loaded only once.",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path.home() / ".cache/torch/hub/checkpoints/model.pt",
        help="Local VGGT-1B model.pt.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/attention_viz"),
        help="Root directory for generated sample folders.",
    )
    parser.add_argument("--max-frames", type=int, default=8, help="Uniformly sample at most this many frames.")
    parser.add_argument(
        "--frame-indices",
        type=str,
        default=None,
        help="Comma-separated indices. Only valid when one input directory is supplied.",
    )
    parser.add_argument(
        "--grid-size",
        type=int,
        default=8,
        help="Spatial bins per axis. Each frame has 5 special-token bins plus grid_size^2 patch bins.",
    )
    parser.add_argument(
        "--query-chunk-size",
        type=int,
        default=64,
        help="Number of representative queries processed together.",
    )
    parser.add_argument("--device", default="cuda", help="Torch device, e.g. cuda, cuda:0, or cpu.")
    parser.add_argument(
        "--dtype",
        choices=("bfloat16", "float16", "float32"),
        default="bfloat16",
        help="Aggregator inference dtype used under autocast.",
    )
    return parser.parse_args()


def sample_name(image_dir: Path) -> str:
    resolved = image_dir.resolve()
    return resolved.parent.name if resolved.name.lower() == "images" else resolved.name


def list_images(image_dir: Path) -> list[Path]:
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Image directory does not exist: {image_dir}")
    paths = sorted(path for path in image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise ValueError(f"No supported images found in: {image_dir}")
    return paths


def select_images(paths: list[Path], max_frames: int, explicit_indices: list[int] | None) -> tuple[list[Path], list[int]]:
    if explicit_indices is not None:
        if not explicit_indices:
            raise ValueError("--frame-indices must contain at least one index")
        invalid = [idx for idx in explicit_indices if idx < 0 or idx >= len(paths)]
        if invalid:
            raise IndexError(f"Frame indices out of range for {len(paths)} images: {invalid}")
        indices = explicit_indices
    elif len(paths) <= max_frames:
        indices = list(range(len(paths)))
    else:
        indices = np.linspace(0, len(paths) - 1, max_frames).round().astype(int).tolist()
    return [paths[idx] for idx in indices], indices


def load_aggregator(checkpoint: Path, device: torch.device) -> Aggregator:
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    print(f"Loading checkpoint: {checkpoint}", flush=True)
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "state_dict" in state:
        state = state["state_dict"]
    prefix = "aggregator."
    aggregator_state = {key[len(prefix) :]: value for key, value in state.items() if key.startswith(prefix)}
    if not aggregator_state:
        raise KeyError("Checkpoint contains no 'aggregator.' parameters")
    model = Aggregator()
    model.load_state_dict(aggregator_state, strict=True)
    del state, aggregator_state
    model.eval().to(device)
    return model


def build_token_bins(
    patch_height: int, patch_width: int, patch_start: int, grid_size: int
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    if grid_size < 1 or grid_size > min(patch_height, patch_width):
        raise ValueError(
            f"--grid-size must be between 1 and min(patch grid)={min(patch_height, patch_width)}, got {grid_size}"
        )

    patch_count = patch_height * patch_width
    token_count = patch_start + patch_count
    group_count = patch_start + grid_size * grid_size
    token_groups = np.empty(token_count, dtype=np.int64)
    token_groups[:patch_start] = np.arange(patch_start)

    rows, cols = np.divmod(np.arange(patch_count), patch_width)
    bin_rows = np.minimum(rows * grid_size // patch_height, grid_size - 1)
    bin_cols = np.minimum(cols * grid_size // patch_width, grid_size - 1)
    patch_groups = patch_start + bin_rows * grid_size + bin_cols
    token_groups[patch_start:] = patch_groups

    query_indices = list(range(patch_start))
    for group in range(patch_start, group_count):
        candidates = np.flatnonzero(patch_groups == group)
        if candidates.size == 0:
            raise RuntimeError(f"Spatial group {group} has no patch tokens")
        group_row = (group - patch_start) // grid_size
        group_col = (group - patch_start) % grid_size
        target_row = (group_row + 0.5) * patch_height / grid_size - 0.5
        target_col = (group_col + 0.5) * patch_width / grid_size - 0.5
        distances = (rows[candidates] - target_row) ** 2 + (cols[candidates] - target_col) ** 2
        query_indices.append(patch_start + int(candidates[np.argmin(distances)]))

    labels = ["camera"] + [f"register_{idx}" for idx in range(patch_start - 1)]
    labels.extend(f"patch_{row}_{col}" for row in range(grid_size) for col in range(grid_size))
    return token_groups, np.asarray(query_indices, dtype=np.int64), labels


def normalized_entropy(matrix: np.ndarray) -> float:
    probabilities = np.clip(matrix.astype(np.float64), 1e-12, 1.0)
    entropy = -(probabilities * np.log(probabilities)).sum(axis=-1)
    return float(entropy.mean() / math.log(matrix.shape[-1]))


class AttentionCollector:
    def __init__(
        self,
        frame_count: int,
        patch_height: int,
        patch_width: int,
        patch_start: int,
        grid_size: int,
        query_chunk_size: int,
    ) -> None:
        self.frame_count = frame_count
        self.patch_height = patch_height
        self.patch_width = patch_width
        self.patch_start = patch_start
        self.grid_size = grid_size
        self.query_chunk_size = query_chunk_size
        self.local_token_groups, self.local_query_indices, self.local_labels = build_token_bins(
            patch_height, patch_width, patch_start, grid_size
        )
        self.tokens_per_frame = len(self.local_token_groups)
        self.groups_per_frame = len(self.local_labels)
        self.results: dict[tuple[str, int], dict[str, Any]] = {}

    def callback(self, attention_type: str, layer: int, *, q: torch.Tensor, k: torch.Tensor, scale: float) -> None:
        start_time = time.perf_counter()
        result = self._capture_frame(q, k, scale) if attention_type == "frame" else self._capture_global(q, k, scale)
        result["attention_type"] = attention_type
        result["layer"] = layer
        result["capture_seconds"] = time.perf_counter() - start_time
        self.results[(attention_type, layer)] = result
        print(
            f"  captured layer {layer:02d} {attention_type:6s} "
            f"({result['capture_seconds']:.2f}s, matrix={result['attention'].shape})",
            flush=True,
        )

    def _group_probabilities(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        scale: float,
        query_indices: np.ndarray,
        key_groups: np.ndarray,
        group_count: int,
    ):
        query_indices_gpu = torch.as_tensor(query_indices, device=q.device, dtype=torch.long)
        key_groups_gpu = torch.as_tensor(key_groups, device=q.device, dtype=torch.long)
        q_selected = q.index_select(2, query_indices_gpu).float()
        k_float = k.float()

        for start in range(0, len(query_indices), self.query_chunk_size):
            end = min(start + self.query_chunk_size, len(query_indices))
            logits = torch.matmul(q_selected[:, :, start:end], k_float.transpose(-2, -1))
            probabilities = torch.softmax(logits.mul_(scale), dim=-1)
            grouped = torch.zeros(
                probabilities.shape[:-1] + (group_count,), device=q.device, dtype=torch.float32
            )
            grouped.scatter_add_(
                -1,
                key_groups_gpu.view(1, 1, 1, -1).expand_as(probabilities),
                probabilities,
            )
            yield start, end, grouped
            del logits, probabilities, grouped

    def _capture_frame(self, q: torch.Tensor, k: torch.Tensor, scale: float) -> dict[str, Any]:
        batch, heads, token_count, _ = q.shape
        if batch != self.frame_count or token_count != self.tokens_per_frame:
            raise ValueError(
                f"Unexpected frame-attention shape {tuple(q.shape)}; expected batch={self.frame_count}, "
                f"tokens={self.tokens_per_frame}"
            )
        group_count = self.groups_per_frame
        per_frame = torch.empty((batch, group_count, group_count), dtype=torch.float32)
        per_head = torch.empty((heads, group_count, group_count), dtype=torch.float32)

        with torch.autocast(device_type=q.device.type, enabled=False):
            for start, end, grouped in self._group_probabilities(
                q,
                k,
                scale,
                self.local_query_indices,
                self.local_token_groups,
                group_count,
            ):
                per_frame[:, start:end] = grouped.mean(dim=1).cpu()
                per_head[:, start:end] = grouped.mean(dim=0).cpu()

        attention = per_frame.mean(dim=0).numpy()
        per_frame_np = per_frame.numpy()
        per_head_np = per_head.numpy()
        patch = slice(self.patch_start, None)
        metrics = {
            "entropy": normalized_entropy(attention),
            "special_key_mass": float(attention[patch, : self.patch_start].sum(axis=-1).mean()),
            "same_spatial_bin_mass": float(np.diag(attention[patch, patch]).mean()),
        }
        return {
            "attention": attention,
            "attention_per_frame": per_frame_np,
            "attention_heads": per_head_np,
            "metrics": metrics,
        }

    def _capture_global(self, q: torch.Tensor, k: torch.Tensor, scale: float) -> dict[str, Any]:
        batch, heads, token_count, _ = q.shape
        expected_tokens = self.frame_count * self.tokens_per_frame
        if batch != 1 or token_count != expected_tokens:
            raise ValueError(
                f"Unexpected global-attention shape {tuple(q.shape)}; expected batch=1, tokens={expected_tokens}"
            )

        group_count = self.frame_count * self.groups_per_frame
        query_indices = np.concatenate(
            [self.local_query_indices + frame * self.tokens_per_frame for frame in range(self.frame_count)]
        )
        key_groups = np.concatenate(
            [self.local_token_groups + frame * self.groups_per_frame for frame in range(self.frame_count)]
        )
        attention = torch.empty((group_count, group_count), dtype=torch.float32)
        frame_heads = torch.zeros((heads, self.frame_count, self.frame_count), dtype=torch.float32)
        frame_query_counts = torch.zeros(self.frame_count, dtype=torch.float32)

        with torch.autocast(device_type=q.device.type, enabled=False):
            for start, end, grouped in self._group_probabilities(
                q, k, scale, query_indices, key_groups, group_count
            ):
                grouped_cpu = grouped[0].cpu()
                attention[start:end] = grouped_cpu.mean(dim=0)
                frame_mass = grouped_cpu.view(heads, end - start, self.frame_count, self.groups_per_frame).sum(-1)
                for local_row, global_group in enumerate(range(start, end)):
                    source_frame, source_group = divmod(global_group, self.groups_per_frame)
                    if source_group >= self.patch_start:
                        frame_heads[:, source_frame] += frame_mass[:, local_row]
                        frame_query_counts[source_frame] += 1

        frame_heads /= frame_query_counts.view(1, -1, 1)
        attention_np = attention.numpy()
        frame_heads_np = frame_heads.numpy()
        frame_attention = frame_heads_np.mean(axis=0)

        patch_rows = np.asarray(
            [
                frame * self.groups_per_frame + group
                for frame in range(self.frame_count)
                for group in range(self.patch_start, self.groups_per_frame)
            ]
        )
        special_cols = np.asarray(
            [
                frame * self.groups_per_frame + group
                for frame in range(self.frame_count)
                for group in range(self.patch_start)
            ]
        )
        metrics = {
            "entropy": normalized_entropy(attention_np),
            "same_frame_mass": float(np.diag(frame_attention).mean()),
            "cross_frame_mass": float(1.0 - np.diag(frame_attention).mean()),
            "first_frame_key_mass": float(frame_attention[:, 0].mean()),
            "special_key_mass": float(attention_np[np.ix_(patch_rows, special_cols)].sum(axis=-1).mean()),
        }
        return {
            "attention": attention_np,
            "frame_attention": frame_attention,
            "frame_attention_heads": frame_heads_np,
            "metrics": metrics,
        }


def attach_collectors(model: Aggregator, collector: AttentionCollector) -> None:
    for layer, block in enumerate(model.frame_blocks):
        block.attn.attention_observer = partial(collector.callback, "frame", layer)
    for layer, block in enumerate(model.global_blocks):
        block.attn.attention_observer = partial(collector.callback, "global", layer)


def detach_collectors(model: Aggregator) -> None:
    for block in list(model.frame_blocks) + list(model.global_blocks):
        block.attn.attention_observer = None


def robust_vmax(matrix: np.ndarray) -> float:
    positive = matrix[matrix > 0]
    return float(np.percentile(positive, 99.5)) if positive.size else 1.0


def save_input_montage(image_paths: list[Path], output_path: Path) -> None:
    columns = min(4, len(image_paths))
    rows = math.ceil(len(image_paths) / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(3.2 * columns, 3.0 * rows), squeeze=False)
    for index, axis in enumerate(axes.flat):
        axis.axis("off")
        if index < len(image_paths):
            with Image.open(image_paths[index]) as image:
                axis.imshow(image.convert("RGB"))
            axis.set_title(f"F{index}: {image_paths[index].name}", fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def draw_frame_boundaries(axis: plt.Axes, frame_count: int, groups_per_frame: int) -> None:
    for frame in range(1, frame_count):
        location = frame * groups_per_frame - 0.5
        axis.axhline(location, color="cyan", linewidth=0.35, alpha=0.8)
        axis.axvline(location, color="cyan", linewidth=0.35, alpha=0.8)
    centers = (np.arange(frame_count) + 0.5) * groups_per_frame - 0.5
    labels = [f"F{idx}" for idx in range(frame_count)]
    axis.set_xticks(centers, labels, rotation=0, fontsize=7)
    axis.set_yticks(centers, labels, fontsize=7)


def save_layer_figure(
    result: dict[str, Any],
    output_path: Path,
    frame_count: int,
    patch_start: int,
    groups_per_frame: int,
    grid_size: int,
) -> None:
    attention_type = result["attention_type"]
    layer = result["layer"]
    metrics = result["metrics"]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.4), gridspec_kw={"width_ratios": [1.2, 1.0]})

    matrix = result["attention"]
    image = axes[0].imshow(matrix, cmap="magma", vmin=0, vmax=robust_vmax(matrix), interpolation="nearest")
    fig.colorbar(image, ax=axes[0], fraction=0.046, pad=0.04)
    axes[0].set_xlabel("Key bins")
    axes[0].set_ylabel("Representative query bins")

    if attention_type == "global":
        axes[0].set_title(f"Layer {layer:02d} global: binned token attention")
        draw_frame_boundaries(axes[0], frame_count, groups_per_frame)
        frame_attention = result["frame_attention"]
        image = axes[1].imshow(
            frame_attention,
            cmap="magma",
            vmin=0,
            vmax=robust_vmax(frame_attention),
            interpolation="nearest",
        )
        for row in range(frame_count):
            for col in range(frame_count):
                axes[1].text(col, row, f"{frame_attention[row, col]:.2f}", ha="center", va="center", fontsize=7)
        axes[1].set_xticks(range(frame_count), [f"F{i}" for i in range(frame_count)])
        axes[1].set_yticks(range(frame_count), [f"F{i}" for i in range(frame_count)])
        axes[1].set_xlabel("Key frame")
        axes[1].set_ylabel("Patch-query frame")
        axes[1].set_title("Frame-to-frame attention mass")
        fig.colorbar(image, ax=axes[1], fraction=0.046, pad=0.04)
    else:
        axes[0].set_title(f"Layer {layer:02d} frame: mean binned attention")
        boundary = patch_start - 0.5
        axes[0].axhline(boundary, color="cyan", linewidth=0.7)
        axes[0].axvline(boundary, color="cyan", linewidth=0.7)
        per_frame = result["attention_per_frame"]
        spatial_maps = []
        patch = slice(patch_start, None)
        for frame in range(frame_count):
            spatial = per_frame[frame, patch, patch].mean(axis=0).reshape(grid_size, grid_size)
            spatial_maps.append(spatial)
        stacked = np.concatenate(spatial_maps, axis=0)
        image = axes[1].imshow(stacked, cmap="magma", vmin=0, vmax=robust_vmax(stacked), interpolation="nearest")
        for frame in range(1, frame_count):
            axes[1].axhline(frame * grid_size - 0.5, color="cyan", linewidth=0.7)
        axes[1].set_yticks(
            (np.arange(frame_count) + 0.5) * grid_size - 0.5,
            [f"F{i}" for i in range(frame_count)],
        )
        axes[1].set_xticks([])
        axes[1].set_xlabel(f"{grid_size}×{grid_size} patch-key bins")
        axes[1].set_ylabel("Input frame")
        axes[1].set_title("Spatial key mass (patch queries)")
        fig.colorbar(image, ax=axes[1], fraction=0.046, pad=0.04)

    metric_text = "  ".join(f"{key}={value:.3f}" for key, value in metrics.items())
    fig.suptitle(metric_text, fontsize=9, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output_path, dpi=170)
    plt.close(fig)


def save_summary(
    results: dict[tuple[str, int], dict[str, Any]],
    attention_type: str,
    depth: int,
    output_path: Path,
) -> None:
    columns = 6
    rows = math.ceil(depth / columns)
    fig, axes = plt.subplots(rows, columns, figsize=(2.8 * columns, 2.8 * rows), squeeze=False)
    for layer, axis in enumerate(axes.flat):
        if layer >= depth:
            axis.axis("off")
            continue
        result = results[(attention_type, layer)]
        matrix = result["frame_attention"] if attention_type == "global" else result["attention"]
        axis.imshow(matrix, cmap="magma", vmin=0, vmax=robust_vmax(matrix), interpolation="nearest")
        axis.set_title(f"L{layer:02d}", fontsize=9)
        axis.set_xticks([])
        axis.set_yticks([])
    title = "Global blocks: frame-to-frame attention" if attention_type == "global" else "Frame blocks: binned attention"
    fig.suptitle(title, fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def save_metrics(
    results: dict[tuple[str, int], dict[str, Any]], depth: int, output_dir: Path
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for layer in range(depth):
        for attention_type in ("frame", "global"):
            result = results[(attention_type, layer)]
            rows.append(
                {
                    "layer": layer,
                    "attention_type": attention_type,
                    "capture_seconds": result["capture_seconds"],
                    **result["metrics"],
                }
            )
    fieldnames = sorted({key for row in rows for key in row}, key=lambda key: (key not in ("layer", "attention_type"), key))
    with (output_dir / "metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    layers = np.arange(depth)
    frame_rows = [results[("frame", layer)]["metrics"] for layer in layers]
    global_rows = [results[("global", layer)]["metrics"] for layer in layers]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    for key in ("entropy", "special_key_mass", "same_spatial_bin_mass"):
        axes[0].plot(layers, [row[key] for row in frame_rows], marker=".", label=key)
    axes[0].set_title("Frame-block metrics")
    axes[0].set_xlabel("Layer")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)
    for key in ("same_frame_mass", "cross_frame_mass", "first_frame_key_mass", "special_key_mass", "entropy"):
        axes[1].plot(layers, [row[key] for row in global_rows], marker=".", label=key)
    axes[1].set_title("Global-block metrics")
    axes[1].set_xlabel("Layer")
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_dir / "layer_metrics.png", dpi=170)
    plt.close(fig)
    return rows


def save_results(
    collector: AttentionCollector,
    output_dir: Path,
    image_paths: list[Path],
    source_indices: list[int],
    input_shape: tuple[int, ...],
    inference_seconds: float,
    checkpoint: Path,
    dtype_name: str,
    device: torch.device,
    depth: int,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    save_input_montage(image_paths, output_dir / "inputs.png")

    expected = {(kind, layer) for kind in ("frame", "global") for layer in range(depth)}
    missing = sorted(expected - set(collector.results))
    if missing:
        raise RuntimeError(f"Missing attention captures: {missing}")

    for layer in range(depth):
        for attention_type in ("frame", "global"):
            result = collector.results[(attention_type, layer)]
            stem = f"layer_{layer:02d}_{attention_type}"
            arrays = {key: value for key, value in result.items() if isinstance(value, np.ndarray)}
            np.savez_compressed(output_dir / f"{stem}.npz", **arrays)
            save_layer_figure(
                result,
                output_dir / f"{stem}.png",
                collector.frame_count,
                collector.patch_start,
                collector.groups_per_frame,
                collector.grid_size,
            )

    save_summary(collector.results, "frame", depth, output_dir / "summary_frame.png")
    save_summary(collector.results, "global", depth, output_dir / "summary_global.png")
    metric_rows = save_metrics(collector.results, depth, output_dir)
    metadata = {
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_bytes": checkpoint.stat().st_size,
        "device": str(device),
        "dtype": dtype_name,
        "input_shape": list(input_shape),
        "image_paths": [str(path.resolve()) for path in image_paths],
        "source_indices": source_indices,
        "frame_count": collector.frame_count,
        "patch_grid": [collector.patch_height, collector.patch_width],
        "tokens_per_frame": collector.tokens_per_frame,
        "special_tokens": collector.patch_start,
        "spatial_bin_grid": [collector.grid_size, collector.grid_size],
        "groups_per_frame": collector.groups_per_frame,
        "local_group_labels": collector.local_labels,
        "query_policy": "all 5 special tokens plus the patch nearest each spatial-bin center",
        "key_policy": "all keys; attention probability is summed within each spatial bin",
        "probability_precision": "QK logits and softmax recomputed in float32 from normalized, RoPE-applied Q/K",
        "inference_seconds": inference_seconds,
        "metrics": metric_rows,
    }
    with (output_dir / "metadata.json").open("w") as handle:
        json.dump(metadata, handle, indent=2)


def main() -> None:
    args = parse_args()
    if args.max_frames < 1:
        raise ValueError("--max-frames must be positive")
    if args.query_chunk_size < 1:
        raise ValueError("--query-chunk-size must be positive")
    if args.frame_indices is not None and len(args.inputs) != 1:
        raise ValueError("--frame-indices can only be used with one input directory")

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[args.dtype]
    explicit_indices = (
        [int(value.strip()) for value in args.frame_indices.split(",") if value.strip()]
        if args.frame_indices
        else None
    )

    aggregator = load_aggregator(args.checkpoint, device)
    depth = aggregator.depth
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for input_dir in args.inputs:
        all_paths = list_images(input_dir)
        image_paths, indices = select_images(all_paths, args.max_frames, explicit_indices)
        print(
            f"\nSample {sample_name(input_dir)}: selected {len(image_paths)}/{len(all_paths)} frames "
            f"(indices={indices})",
            flush=True,
        )
        images = load_and_preprocess_images([str(path) for path in image_paths])
        _, height, width = images.shape[-3:]
        collector = AttentionCollector(
            frame_count=len(image_paths),
            patch_height=height // aggregator.patch_size,
            patch_width=width // aggregator.patch_size,
            patch_start=aggregator.patch_start_idx,
            grid_size=args.grid_size,
            query_chunk_size=args.query_chunk_size,
        )
        attach_collectors(aggregator, collector)
        images = images.unsqueeze(0).to(device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        start_time = time.perf_counter()
        try:
            with torch.inference_mode(), torch.autocast(
                device_type=device.type,
                dtype=dtype,
                enabled=dtype != torch.float32,
            ):
                outputs, _ = aggregator(images)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            inference_seconds = time.perf_counter() - start_time
        finally:
            detach_collectors(aggregator)
        del outputs, images

        output_dir = args.output_dir / sample_name(input_dir)
        save_results(
            collector,
            output_dir,
            image_paths,
            indices,
            tuple([len(image_paths), 3, height, width]),
            inference_seconds,
            args.checkpoint,
            args.dtype,
            device,
            depth,
        )
        peak = (
            f", peak CUDA={torch.cuda.max_memory_allocated(device) / 2**30:.2f} GiB"
            if device.type == "cuda"
            else ""
        )
        print(f"Saved {output_dir} (inference+capture={inference_seconds:.2f}s{peak})", flush=True)


if __name__ == "__main__":
    main()
