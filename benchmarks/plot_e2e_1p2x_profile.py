#!/usr/bin/env python3
"""Generate the compact figures used by the E2E 1.2x profiling report.

This script only consumes already-recorded JSON artifacts.  It deliberately
keeps clean E2E timing (hooks disabled) separate from the CUDA-event component
breakdown (hooks enabled).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def load(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def merge_points(*records: dict) -> dict:
    """Merge split sweep artifacts for one method without changing metadata."""
    merged = dict(records[0])
    merged["points"] = {}
    for record in records:
        if record["method"] != merged["method"]:
            raise ValueError("Cannot merge different methods")
        merged["points"].update(record["points"])
    return merged


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("results/e2e_1p2x_profiling"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/e2e_1p2x_profiling"),
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    files = {
        "Ours (Sparge)": (
            "ours_int8_fp16_local4090_32_64.json",
            "ours_int8_fp16_local4090_96_128.json",
        ),
        "Sparse-VGGT": (
            "sparse_vggt_local4090_32_64.json",
            "sparse_vggt_local4090_96_128.json",
        ),
        "FastVGGT": (
            "fast_vggt_local4090_32_64.json",
            "fast_vggt_local4090_96_128.json",
        ),
    }
    records = {
        name: merge_points(*(load(args.input_dir / filename) for filename in filenames))
        for name, filenames in files.items()
    }

    frames = [32, 64, 96]
    x = np.arange(len(frames))
    width = 0.24
    fig, ax = plt.subplots(figsize=(8.2, 4.8))
    colors = ["#2f6bff", "#ef7d32", "#46a36f"]
    for offset, ((name, record), color) in enumerate(zip(records.items(), colors)):
        values = [record["points"][str(frame)]["clean_e2e_ms"]["mean"] for frame in frames]
        bars = ax.bar(x + (offset - 1) * width, values, width, label=name, color=color)
        ax.bar_label(bars, fmt="%.0f", padding=3, fontsize=9)
    targets = [
        min(records["Sparse-VGGT"]["points"][str(frame)]["clean_e2e_ms"]["mean"],
            records["FastVGGT"]["points"][str(frame)]["clean_e2e_ms"]["mean"]) / 1.2
        for frame in frames
    ]
    ax.plot(x, targets, color="#b51f2e", marker="D", linestyle="--", label="1.2x target vs fastest baseline")
    ax.set_xticks(x, [str(frame) for frame in frames])
    ax.set_xlabel("Input frames (model input: 518 x 518)")
    ax.set_ylabel("Clean E2E latency (ms, lower is better)")
    ax.set_title("Matched E2E latency on the local RTX 4090")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(args.output_dir / "e2e_latency_comparison_local4090.png", dpi=180)
    plt.close(fig)

    optimized_records = {
        "Legacy ours": records["Ours (Sparge)"],
        "P0 same-mask Sparge": load(
            args.input_dir / "ours_p0_final_local4090_32_96.json"
        ),
        "P0 + EVG P1 FP8": load(
            args.input_dir / "ours_evg_p1_final_local4090_32_96.json"
        ),
        "P2 glue + EVG FP8": load(
            args.input_dir / "ours_p2_final_local4090_32_128.json"
        ),
        "Sparse-VGGT": records["Sparse-VGGT"],
        "FastVGGT": records["FastVGGT"],
    }
    fig, ax = plt.subplots(figsize=(8.8, 5.0))
    optimized_colors = [
        "#777777",
        "#2f6bff",
        "#9b51e0",
        "#c63d96",
        "#ef7d32",
        "#46a36f",
    ]
    optimized_styles = ["--", "-", "-", "-", ":", ":"]
    for (name, record), color, style in zip(
        optimized_records.items(), optimized_colors, optimized_styles
    ):
        values = [record["points"][str(frame)]["clean_e2e_ms"]["mean"] for frame in frames]
        ax.plot(
            frames,
            values,
            marker="o",
            linewidth=2.2,
            linestyle=style,
            color=color,
            label=name,
        )
    ax.plot(
        frames,
        targets,
        color="#b51f2e",
        marker="D",
        linestyle="--",
        label="1.2x target vs fastest baseline",
    )
    ax.set_xticks(frames)
    ax.set_xlabel("Input frames (model input: 518 x 518)")
    ax.set_ylabel("Clean E2E latency (ms, lower is better)")
    ax.set_title("P0/P1/P2 E2E progress on the local RTX 4090")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=2, fontsize=8.5)
    fig.tight_layout()
    fig.savefig(args.output_dir / "p0_p2_e2e_local4090.png", dpi=180)
    plt.close(fig)

    p1 = optimized_records["P0 + EVG P1 FP8"]["points"]
    p2 = optimized_records["P2 glue + EVG FP8"]["points"]
    p2_frames = [32, 64, 96]
    component_keys = [
        ("Global attention", "global_attention_ms"),
        ("Global-attn other", "global_attention_other_ms"),
        ("Backend total", "backend_total"),
    ]
    fig, axes = plt.subplots(1, len(component_keys), figsize=(11.0, 3.7))
    for axis, (label, key) in zip(axes, component_keys):
        if key == "backend_total":
            before = [
                p1[str(frame)]["components_ms"]["runtime_stages_ms"][key]
                for frame in p2_frames
            ]
            after = [
                p2[str(frame)]["components_ms"]["runtime_stages_ms"][key]
                for frame in p2_frames
            ]
        else:
            before = [p1[str(frame)]["components_ms"][key] for frame in p2_frames]
            after = [p2[str(frame)]["components_ms"][key] for frame in p2_frames]
        positions = np.arange(len(p2_frames))
        axis.bar(positions - 0.18, before, 0.36, label="P1", color="#9b51e0")
        axis.bar(positions + 0.18, after, 0.36, label="P2", color="#c63d96")
        axis.set_xticks(positions, p2_frames)
        axis.set_title(label)
        axis.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Profiled CUDA time (ms)")
    axes[0].legend(frameon=False)
    fig.supxlabel("Input frames")
    fig.suptitle("P2 attention-glue impact (same selector, mask, and EVG backend)")
    fig.tight_layout()
    fig.savefig(args.output_dir / "p2_component_ablation_local4090.png", dpi=180)
    plt.close(fig)

    ours = records["Ours (Sparge)"]["points"]["96"]["components_ms"]
    full = ours["full_model_cuda_ms"]
    component_names = [
        "Sparse backend",
        "Mask",
        "Selector",
        "Global QKV/norm/proj",
        "Global-attn other",
        "Global MLP/block other",
        "Frame blocks",
        "Patch embed",
        "Prediction heads",
        "Remainder",
    ]
    runtime = ours["runtime_stages_ms"]
    values = [
        runtime["backend_total"],
        runtime["mask"],
        runtime["selector"],
        ours["global_qkv_ms"] + ours["global_q_norm_ms"] + ours["global_k_norm_ms"] + ours["global_output_proj_ms"],
        ours["global_attention_other_ms"],
        ours["global_mlp_ms"] + ours["global_block_other_ms"],
        ours["frame_blocks_ms"],
        ours["patch_embed_ms"],
        ours["heads_ms"],
    ]
    values.append(max(0.0, full - sum(values)))
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    left = 0.0
    palette = plt.get_cmap("tab20").colors
    for index, (name, value) in enumerate(zip(component_names, values)):
        ax.barh([0], [value], left=left, color=palette[index], label=f"{name}: {value:.0f} ms ({100*value/full:.1f}%)")
        if value / full >= 0.055:
            ax.text(left + value / 2, 0, f"{100*value/full:.1f}%", ha="center", va="center", fontsize=9)
        left += value
    ax.set_xlim(0, full)
    ax.set_yticks([])
    ax.set_xlabel("Profiled CUDA time (ms)")
    ax.set_title("Ours, 96 frames: mutually exclusive E2E component breakdown")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.20), frameon=False, ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(args.output_dir / "ours_96f_component_breakdown.png", dpi=180, bbox_inches="tight")
    plt.close(fig)

    ours_points = records["Ours (Sparge)"]["points"]
    c32 = ours_points["32"]["components_ms"]
    scale_series = {
        "Mask": [],
        "Sparse backend": [],
        "Global attention": [],
        "Full E2E": [],
    }
    for frame in frames:
        component = ours_points[str(frame)]["components_ms"]
        stage = component["runtime_stages_ms"]
        scale_series["Mask"].append(stage["mask"] / c32["runtime_stages_ms"]["mask"])
        scale_series["Sparse backend"].append(
            stage["backend_total"] / c32["runtime_stages_ms"]["backend_total"]
        )
        scale_series["Global attention"].append(
            component["global_attention_ms"] / c32["global_attention_ms"]
        )
        scale_series["Full E2E"].append(
            component["full_model_cuda_ms"] / c32["full_model_cuda_ms"]
        )
    fig, ax = plt.subplots(figsize=(8.8, 4.8))
    scale_colors = ["#d9534f", "#ef9b44", "#5478c5", "#555555"]
    for (name, values), color in zip(scale_series.items(), scale_colors):
        ax.plot(frames, values, marker="o", linewidth=2, label=name, color=color)
    normalized_frames = np.asarray(frames, dtype=float) / frames[0]
    ax.plot(frames, normalized_frames, color="black", linestyle="--", label="Linear reference")
    ax.plot(frames, normalized_frames**2, color="black", linestyle=":", label="Quadratic reference")
    ax.set_xticks(frames)
    ax.set_xlabel("Input frames")
    ax.set_ylabel("Latency normalized to 32 frames")
    ax.set_title("Scaling diagnosis: mask exceeds quadratic growth")
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=2)
    fig.tight_layout()
    fig.savefig(args.output_dir / "ours_component_scaling_32_96.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
