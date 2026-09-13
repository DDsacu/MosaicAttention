"""Measure whether Avg/Max Top-K intersection fills Dual pooling's row budget.

This diagnostic is opt-in and does not modify the production selector.  It runs
the current ``dual_budget`` path, observes the exact Q/K tensors seen by every
global layer, reconstructs Avg and Max selector maps, and reports how much of
the fixed row-local budget is already covered by their intersection.
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from evaluation.common import write_json_atomic
from evaluation.run_visual_inference import forward_once, load_model, resolve_dtype
from evaluation.run_visual_sample_suite import select_images
from sparse_vggt.mask import build_patch_block_mask_with_keep_count
from sparse_vggt.selector import predict_dual_block_probabilities
from sparse_vggt.tokens import get_patch_tokens


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--suite",
        type=Path,
        default=Path("evaluation/sample_suites/pooling_contrast_v1.json"),
    )
    parser.add_argument("--ratios", default="0.5,0.8,0.9")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--checkpoint", default="facebook/VGGT-1B")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("auto", "float16", "bfloat16"), default="float16")
    parser.add_argument("--preprocess-mode", default="crop")
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/dual_intersection_budget_20260828")
    )
    return parser.parse_args()


def intersection_row_values(
    average: torch.Tensor, maximum: torch.Tensor, *, keep_count: int
) -> dict[str, np.ndarray]:
    """Return row-level intersection metrics for two equally-sized Top-K masks."""
    if average.shape != maximum.shape or average.ndim != 4:
        raise ValueError("Avg/Max score tensors must have the same [B,H,Q,K] shape")
    if not 0 < keep_count <= average.shape[-1]:
        raise ValueError("keep_count must be in [1, key_blocks]")
    avg_mask = build_patch_block_mask_with_keep_count(
        average, keep_count=keep_count, selection_scope="row"
    )
    max_mask = build_patch_block_mask_with_keep_count(
        maximum, keep_count=keep_count, selection_scope="row"
    )
    intersection = (avg_mask & max_mask).sum(-1).float()
    union = (avg_mask | max_mask).sum(-1).float()
    return {
        "intersection_count": intersection.detach().cpu().numpy().reshape(-1),
        "coverage": (intersection / keep_count).detach().cpu().numpy().reshape(-1),
        "jaccard": (intersection / union.clamp_min(1)).detach().cpu().numpy().reshape(-1),
    }


def summarize_values(coverage: np.ndarray, jaccard: np.ndarray) -> dict[str, Any]:
    coverage = np.asarray(coverage, dtype=np.float64)
    jaccard = np.asarray(jaccard, dtype=np.float64)
    if coverage.size == 0 or coverage.shape != jaccard.shape:
        raise ValueError("Coverage and Jaccard arrays must be non-empty and aligned")
    percentiles = np.percentile(coverage, [10, 25, 50, 75, 90])
    return {
        "rows": int(coverage.size),
        "exact_sufficient_rows": int(np.count_nonzero(np.isclose(coverage, 1.0))),
        "exact_sufficient_rate": float(np.mean(np.isclose(coverage, 1.0))),
        "mean_intersection_coverage": float(coverage.mean()),
        "mean_required_fill_fraction": float(1.0 - coverage.mean()),
        "mean_jaccard": float(jaccard.mean()),
        "coverage_p10": float(percentiles[0]),
        "coverage_p25": float(percentiles[1]),
        "coverage_p50": float(percentiles[2]),
        "coverage_p75": float(percentiles[3]),
        "coverage_p90": float(percentiles[4]),
        "coverage_min": float(coverage.min()),
        "coverage_max": float(coverage.max()),
    }


def combine_records(records: list[dict[str, Any]]) -> dict[str, Any]:
    coverage = np.concatenate([np.asarray(row.pop("_coverage")) for row in records])
    jaccard = np.concatenate([np.asarray(row.pop("_jaccard")) for row in records])
    return summarize_values(coverage, jaccard)


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    fields = [
        "scope", "sample", "ratio", "layer", "frames", "key_blocks", "keep_count",
        "rows", "exact_sufficient_rate", "mean_intersection_coverage",
        "mean_required_fill_fraction", "mean_jaccard", "coverage_p10", "coverage_p50",
        "coverage_p90", "actual_global_sparsity", "elapsed_s",
    ]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def pct(value: float) -> str:
    return f"{100.0 * value:.2f}%"


def write_report(path: Path, payload: dict[str, Any]) -> None:
    lines = [
        "# Dual Pooling Intersection Budget 统计报告",
        "",
        "## 结论",
        "",
    ]
    overall = payload["summary"]["by_ratio"]
    for ratio in sorted(overall, key=float):
        row = overall[ratio]
        lines.append(
            f"- {float(ratio):.0%} sparsity：intersection 单独满足 K 的 row 比例为 "
            f"**{pct(row['exact_sufficient_rate'])}**；平均覆盖 budget "
            f"**{pct(row['mean_intersection_coverage'])}**，因此平均仍需从 disagreement "
            f"补 **{pct(row['mean_required_fill_fraction'])}**。"
        )
    lines += [
        "",
        "> 严格地说，Avg 与 Max 各自都选 K 个 block，因此 intersection 能满足 K "
        "当且仅当两者 Top-K 集合完全相同。`exact_sufficient_rate` 就是这种 row 的比例。",
        "",
        "## 总体结果（所有 sample / layer / head / query row 加权）",
        "",
        "| Requested sparsity | Rows | Intersection足额率 | 平均budget覆盖 | 中位数覆盖 | P10-P90 | 需补块比例 | Jaccard |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ratio in sorted(overall, key=float):
        row = overall[ratio]
        lines.append(
            f"| {float(ratio):.0%} | {row['rows']:,} | {pct(row['exact_sufficient_rate'])} | "
            f"{pct(row['mean_intersection_coverage'])} | {pct(row['coverage_p50'])} | "
            f"{pct(row['coverage_p10'])}–{pct(row['coverage_p90'])} | "
            f"{pct(row['mean_required_fill_fraction'])} | {row['mean_jaccard']:.4f} |"
        )
    lines += [
        "",
        "## 分 sample 结果",
        "",
        "| Sample | Frames | Sparsity | 足额率 | 平均覆盖 | 中位数覆盖 | 需补块比例 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in payload["summary"]["by_sample_ratio"]:
        lines.append(
            f"| {row['sample']} | {row['frames']} | {row['ratio']:.0%} | "
            f"{pct(row['exact_sufficient_rate'])} | {pct(row['mean_intersection_coverage'])} | "
            f"{pct(row['coverage_p50'])} | {pct(row['mean_required_fill_fraction'])} |"
        )
    lines += [
        "",
        "## 统计口径与实现含义",
        "",
        "- 每次运行当前 `dual_budget` 推理，在每个 global-attention layer 的 observer 中读取该层实际 Q/K。",
        "- 对 patch Q/K 分别生成 Avg 与 Max draft map，并按当前 row-local 规则各取 Top-K。",
        "- `intersection coverage = |AvgTopK ∩ MaxTopK| / K`；`required fill = 1 - coverage`。",
        "- 当前实现不是固定 `R_avg/R_max` 配额：intersection 优先，剩余 disagreement block 按 Avg/Max 融合 rank 决胜。",
        "- 结果按 row 加权；长序列产生更多 query row，因此同时保留了逐 sample 明细，避免只看总体均值。",
        "",
        "## Forced special-block 说明",
        "",
        "这里回答的是 Dual selector 的 patch draft budget。特殊 token 对应的物理 block 会在 Top-K 后强制保留，"
        "不计入 `|I|/K`；因此该统计衡量的是 intersection 对**可学习选择预算**的贡献，不是最终 kernel mask 的物理 sparsity。",
        "",
        "## 完整性",
        "",
        f"- 计划运行：{payload['completion']['expected_runs']} 个 sample-ratio 组合",
        f"- 成功：{payload['completion']['completed_runs']}；失败：{payload['completion']['failed_runs']}",
        f"- 完整：{'是' if payload['completion']['all_completed'] else '否'}",
        f"- 配置：FP16，row-local，frame_major_1d，Q block 128 / K block 64，24 个 global layers。",
        "",
        "原始逐层数据见 `raw.json`，可复算表格见 `summary.csv`。",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    ratios = tuple(float(value) for value in args.ratios.split(","))
    if not ratios or any(not 0.0 < value < 1.0 for value in ratios):
        raise ValueError("Ratios must be comma-separated values in (0,1)")
    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    samples = suite["samples"][: args.max_samples or None]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    from sparse_vggt import SparseAttentionConfig, disable_sparse_global_attention, enable_sparse_global_attention
    from vggt.utils.load_fn import load_and_preprocess_images

    dtype = resolve_dtype(args.dtype, args.device)
    model = load_model(args.checkpoint, args.device)
    blocks = model.aggregator.global_blocks
    payload: dict[str, Any] = {
        "schema_version": 1,
        "experiment": "dual_pooling_intersection_budget",
        "suite": str(args.suite),
        "ratios": ratios,
        "config": {
            "checkpoint": args.checkpoint, "dtype": args.dtype, "device": args.device,
            "selection_scope": "row", "token_layout": "frame_major_1d",
            "pool_mode": "dual_budget", "q_block_size": 128, "k_block_size": 64,
        },
        "runs": [], "failures": [],
    }

    for sample_index, sample in enumerate(samples):
        image_paths = select_images(sample)
        images = load_and_preprocess_images(
            [str(path) for path in image_paths], mode=args.preprocess_mode
        ).to(args.device)
        frames = int(images.shape[0])
        height, width = int(images.shape[-2]), int(images.shape[-1])
        tokens_per_frame = (height // 14) * (width // 14) + 5
        for ratio in ratios:
            print(f"[{sample_index + 1}/{len(samples)}] {sample['id']} s={ratio:.2f}", flush=True)
            run: dict[str, Any] = {
                "sample": sample["id"], "title": sample.get("title", sample["id"]),
                "frames": frames, "ratio": ratio, "image_paths": [str(path) for path in image_paths],
                "layers": [],
            }
            try:
                disable_sparse_global_attention(model)
                runtime = enable_sparse_global_attention(
                    model,
                    SparseAttentionConfig(
                        sparse_ratio=ratio, pool_mode="dual_budget", task_policy="none",
                        selection_scope="row", token_layout="frame_major_1d",
                        backend="fp16_sparse", mask_mode="compute", keep_special_blocks=True,
                    ),
                )

                for layer_id, block in enumerate(blocks):
                    def observe(*, q, k, scale, layer_id=layer_id):
                        patch_q = get_patch_tokens(q, frames, tokens_per_frame, 5)
                        patch_k = get_patch_tokens(k, frames, tokens_per_frame, 5)
                        average, maximum = predict_dual_block_probabilities(
                            patch_q, patch_k, q_block_size=128, k_block_size=64
                        )
                        keep_count = int(average.shape[-1] * (1.0 - ratio))
                        values = intersection_row_values(
                            average, maximum, keep_count=keep_count
                        )
                        summary = summarize_values(values["coverage"], values["jaccard"])
                        run["layers"].append({
                            "layer": layer_id,
                            "query_blocks": int(average.shape[-2]),
                            "key_blocks": int(average.shape[-1]),
                            "keep_count": keep_count,
                            **summary,
                            "coverage_values": values["coverage"].tolist(),
                            "jaccard_values": values["jaccard"].tolist(),
                        })

                    block.attn.attention_observer = observe
                start = time.perf_counter()
                prediction = forward_once(model, images, device=args.device, dtype=dtype)
                torch.cuda.synchronize(args.device)
                run["elapsed_s"] = time.perf_counter() - start
                del prediction
                run["actual_global_sparsity"] = runtime.actual_global_sparsity()
                if len(run["layers"]) != len(blocks):
                    raise RuntimeError(f"Observed {len(run['layers'])}/{len(blocks)} global layers")
                payload["runs"].append(run)
            except Exception as error:
                payload["failures"].append({
                    "sample": sample["id"], "ratio": ratio,
                    "type": type(error).__name__, "message": str(error),
                })
                print(f"FAILED: {type(error).__name__}: {error}", flush=True)
            finally:
                for block in blocks:
                    block.attn.attention_observer = None
                disable_sparse_global_attention(model)
                torch.cuda.empty_cache()
                write_json_atomic(args.output_dir / "raw.json", payload)

    flat_rows: list[dict[str, Any]] = []
    ratio_values: defaultdict[float, list[dict[str, Any]]] = defaultdict(list)
    sample_ratio_values: defaultdict[tuple[str, float], list[dict[str, Any]]] = defaultdict(list)
    layer_ratio_values: defaultdict[tuple[int, float], list[dict[str, Any]]] = defaultdict(list)
    run_lookup = {(run["sample"], run["ratio"]): run for run in payload["runs"]}
    for run in payload["runs"]:
        for layer in run["layers"]:
            record = {
                "_coverage": layer.pop("coverage_values"),
                "_jaccard": layer.pop("jaccard_values"),
            }
            ratio_values[run["ratio"]].append(dict(record))
            sample_ratio_values[(run["sample"], run["ratio"])].append(dict(record))
            layer_ratio_values[(layer["layer"], run["ratio"])].append(dict(record))

    by_ratio = {str(ratio): combine_records(rows) for ratio, rows in ratio_values.items()}
    by_sample_ratio = []
    for (sample, ratio), rows in sorted(sample_ratio_values.items()):
        run = run_lookup[(sample, ratio)]
        summary = combine_records(rows)
        row = {"scope": "sample", "sample": sample, "ratio": ratio, "layer": "all",
               "frames": run["frames"], "key_blocks": "varies", "keep_count": "varies",
               "actual_global_sparsity": run["actual_global_sparsity"],
               "elapsed_s": run["elapsed_s"], **summary}
        by_sample_ratio.append(row)
        flat_rows.append(row)
    by_layer_ratio = []
    for (layer, ratio), rows in sorted(layer_ratio_values.items()):
        summary = combine_records(rows)
        row = {"scope": "layer", "sample": "all", "ratio": ratio, "layer": layer,
               "frames": "varies", "key_blocks": "varies", "keep_count": "varies",
               "actual_global_sparsity": "", "elapsed_s": "", **summary}
        by_layer_ratio.append(row)
        flat_rows.append(row)
    payload["summary"] = {
        "by_ratio": by_ratio,
        "by_sample_ratio": by_sample_ratio,
        "by_layer_ratio": by_layer_ratio,
    }
    expected = len(samples) * len(ratios)
    payload["completion"] = {
        "expected_runs": expected, "completed_runs": len(payload["runs"]),
        "failed_runs": len(payload["failures"]),
        "all_completed": len(payload["runs"]) == expected and not payload["failures"],
    }
    write_json_atomic(args.output_dir / "raw.json", payload)
    write_csv(args.output_dir / "summary.csv", flat_rows)
    write_report(args.output_dir / "REPORT.md", payload)
    print(json.dumps({"summary": by_ratio, "completion": payload["completion"]}, indent=2))


if __name__ == "__main__":
    main()
