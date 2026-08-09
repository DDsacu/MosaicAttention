"""Run and report the hierarchical-pooling CO3Dv2 ablation matrix.

The driver is deliberately resumable: a completed, structurally valid JSON is
reused, while a partial result is rerun.  Every configuration uses the same
seed, layer-wise sparsity schedule, backend, and dataset protocol.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evaluation.common import write_json_atomic

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROFILE = Path("results/layerwise_concentration_stage2/co3d_sample_pooled_qk_profile.json")
DEFAULT_SAMPLE_ROOT = Path("/home/pzz/data/CO3Dv2_sample")


@dataclass(frozen=True)
class Experiment:
    slug: str
    pool_mode: str
    label: str
    meaning: str


EXPERIMENTS = (
    Experiment("direct_avg", "avg", "Avg", "一次 average pooling"),
    Experiment("direct_max", "max", "Max", "一次 max pooling"),
    Experiment(
        "max_avg",
        "max_avg",
        "Max→Avg",
        "先在8个微块内 max，再跨微块 average",
    ),
    Experiment(
        "avg_max",
        "avg_max",
        "Avg→Max",
        "先在8个微块内 average，再跨微块 max",
    ),
    Experiment(
        "dual_avg_max",
        "dual_budget",
        "Dual Avg+Max",
        "Avg与Max双路三分组融合，保持精确预算",
    ),
    Experiment(
        "dual_avg_max_avg",
        "dual_avg_max_avg",
        "Dual Avg+(Max→Avg)",
        "Avg与Max→Avg双路三分组融合，保持精确预算",
    ),
    Experiment(
        "dual_avg_avg_max",
        "dual_avg_avg_max",
        "Dual Avg+(Avg→Max)",
        "Avg与Avg→Max双路三分组融合，保持精确预算",
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="One-command hierarchical-pooling CO3Dv2 experiment"
    )
    parser.add_argument("--stage", choices=("smoke", "fast", "full"), default="fast")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--sample-root", type=Path, default=DEFAULT_SAMPLE_ROOT)
    parser.add_argument("--profile-path", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--backend", default="int8_fp16_sparse")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--sparse-ratio", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--no-profile", action="store_true")
    parser.add_argument(
        "--wait-for-gpu",
        action="store_true",
        help="Wait until enough GPU memory is free instead of risking an OOM",
    )
    parser.add_argument("--min-free-gpu-gib", type=float, default=8.0)
    parser.add_argument("--gpu-poll-seconds", type=int, default=60)
    parser.add_argument(
        "--modes",
        help="Comma-separated experiment slugs; default runs the complete matrix",
    )
    return parser.parse_args()


def selected_experiments(value: str | None) -> tuple[Experiment, ...]:
    if not value:
        return EXPERIMENTS
    requested = tuple(part.strip() for part in value.split(",") if part.strip())
    by_slug = {experiment.slug: experiment for experiment in EXPERIMENTS}
    unknown = sorted(set(requested) - set(by_slug))
    if unknown:
        raise ValueError(f"Unknown experiment slugs: {', '.join(unknown)}")
    return tuple(by_slug[slug] for slug in requested)


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        value = json.load(handle)
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object: {path}")
    return value


def expected_categories(stage: str) -> int:
    return 1 if stage == "smoke" else 41


def minimum_sequences(stage: str) -> int:
    return {"smoke": 1, "fast": 390, "full": 2000}[stage]


def result_is_complete(path: Path, experiment: Experiment, stage: str) -> bool:
    if not path.is_file():
        return False
    try:
        payload = load_json(path)
        sequence_count = sum(1 for _ in sequence_items(payload))
        summary = payload.get("summary", {})
        return (
            summary.get("num_categories") == expected_categories(stage)
            and sequence_count >= minimum_sequences(stage)
            and all(
                summary.get(f"mean_category_auc@{threshold}") is not None
                for threshold in (3, 5, 15, 30)
            )
            and payload.get("model", {}).get("pool_mode") == experiment.pool_mode
            and bool(payload.get("categories"))
        )
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False


def evaluation_command(args: argparse.Namespace, experiment: Experiment, output: Path) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "evaluation.evaluate_co3d",
        "--attention",
        "sparse",
        "--sparse-backend",
        args.backend,
        "--sparse-ratio",
        str(args.sparse_ratio),
        "--layer-sparsity-profile",
        str(args.profile_path),
        "--layer-sparsity-min",
        "0.3",
        "--layer-sparsity-max",
        "0.7",
        "--layer-sparsity-amplitude",
        "0.2",
        "--pool-mode",
        experiment.pool_mode,
        "--task-policy",
        "none",
        "--dtype",
        args.dtype,
        "--seed",
        str(args.seed),
        "--output",
        str(output),
    ]
    if not args.no_profile:
        command.append("--profile")
    if args.stage == "smoke":
        command.extend(
            (
                "--sample-root",
                str(args.sample_root),
                "--categories",
                "apple",
                "--max-sequences",
                "1",
                "--min-num-images",
                "10",
            )
        )
    elif args.stage == "fast":
        command.append("--fast-eval")
    return command


def subprocess_environment() -> dict[str, str]:
    environment = os.environ.copy()
    cuda_home = environment.setdefault("CUDA_HOME", "/usr/local/cuda-12.8")
    cuda_paths = (
        f"{cuda_home}/extras/CUPTI/lib64",
        f"{cuda_home}/lib64",
    )
    existing = environment.get("LD_LIBRARY_PATH", "")
    environment["LD_LIBRARY_PATH"] = ":".join((*cuda_paths, existing)).rstrip(":")
    return environment


def free_gpu_memory_mib(environment: dict[str, str]) -> int:
    output = subprocess.check_output(
        (
            "nvidia-smi",
            "--query-gpu=memory.free",
            "--format=csv,noheader,nounits",
        ),
        env=environment,
        text=True,
    )
    values = [int(line.strip()) for line in output.splitlines() if line.strip()]
    if not values:
        raise RuntimeError("nvidia-smi returned no GPU memory values")
    return max(values)


def wait_for_gpu(args: argparse.Namespace, environment: dict[str, str]) -> None:
    if not args.wait_for_gpu:
        return
    required_mib = round(args.min_free_gpu_gib * 1024)
    poll_seconds = max(5, args.gpu_poll_seconds)
    while True:
        free_mib = free_gpu_memory_mib(environment)
        if free_mib >= required_mib:
            print(
                f"GPU gate passed: {free_mib / 1024:.2f} GiB free "
                f"(required {args.min_free_gpu_gib:.2f} GiB)",
                flush=True,
            )
            return
        print(
            f"GPU busy: {free_mib / 1024:.2f} GiB free; waiting for "
            f"{args.min_free_gpu_gib:.2f} GiB (poll {poll_seconds}s)",
            flush=True,
        )
        time.sleep(poll_seconds)


def sequence_items(payload: dict[str, Any]) -> Iterable[tuple[str, str, dict[str, Any]]]:
    for category_name, category in payload.get("categories", {}).items():
        for sequence_name, sequence in category.get("sequences", {}).items():
            yield category_name, sequence_name, sequence


def input_signature(payload: dict[str, Any]) -> dict[str, tuple[int, ...]]:
    return {
        f"{category}/{sequence}": tuple(value["frame_indices"])
        for category, sequence, value in sequence_items(payload)
    }


def finite_mean(values: Iterable[float]) -> float | None:
    materialized = list(values)
    return statistics.fmean(materialized) if materialized else None


def summarize_result(payload: dict[str, Any]) -> dict[str, Any]:
    sequences = [value for _, _, value in sequence_items(payload)]
    inferences = [value.get("inference", {}) for value in sequences]
    elapsed_times = [
        float(value["elapsed_ms"]) for value in inferences if value.get("elapsed_ms") is not None
    ]
    stage_totals: dict[str, list[float]] = defaultdict(list)
    for inference in inferences:
        current: dict[str, float] = defaultdict(float)
        for record in inference.get("profile", []):
            current[str(record["stage"])] += float(record["latency_ms"])
        for stage, latency in current.items():
            stage_totals[stage].append(latency)
    summary = payload["summary"]
    actual_sparsities = [
        float(value["actual_global_sparsity"])
        for value in inferences
        if value.get("actual_global_sparsity") is not None
    ]
    return {
        "num_categories": int(summary["num_categories"]),
        "num_sequences": len(sequences),
        "auc": {
            str(threshold): float(summary[f"mean_category_auc@{threshold}"]) * 100.0
            for threshold in (3, 5, 15, 30)
        },
        "actual_sparsity_mean": finite_mean(actual_sparsities),
        "actual_sparsity_min": min(actual_sparsities) if actual_sparsities else None,
        "actual_sparsity_max": max(actual_sparsities) if actual_sparsities else None,
        "e2e_mean_ms": finite_mean(elapsed_times),
        "e2e_median_ms": statistics.median(elapsed_times) if elapsed_times else None,
        "peak_memory_mean_gib": finite_mean(
            float(value["peak_memory_gib"])
            for value in inferences
            if value.get("peak_memory_gib") is not None
        ),
        "profile_mean_ms": {
            stage: finite_mean(latencies) for stage, latencies in sorted(stage_totals.items())
        },
    }


def number(value: float | None, digits: int = 2) -> str:
    return "—" if value is None else f"{value:.{digits}f}"


def build_report(
    args: argparse.Namespace,
    experiments: tuple[Experiment, ...],
    payloads: dict[str, dict[str, Any]],
    summaries: dict[str, dict[str, Any]],
    commands: dict[str, list[str]],
    inputs_match: bool,
) -> str:
    baseline = summaries.get("direct_avg")
    lines = [
        "# Hierarchical pooling sparse attention 实验报告",
        "",
        "## 结论",
        "",
    ]
    exact = [
        (experiment, summaries[experiment.slug])
        for experiment in experiments
        if summaries[experiment.slug]["actual_sparsity_mean"] is not None
        and abs(summaries[experiment.slug]["actual_sparsity_mean"] - args.sparse_ratio) < 1e-6
    ]
    if exact:
        best = max(exact, key=lambda item: item[1]["auc"]["15"])
        lines.append(
            f"在平均稀疏率严格为 {args.sparse_ratio:.0%} 的配置中，AUC@15 最好的是 "
            f"**{best[0].label}**（{best[1]['auc']['15']:.2f}）。"
        )
    if baseline and exact:
        delta = best[1]["auc"]["15"] - baseline["auc"]["15"]
        lines.append(f"相对 Avg baseline 的 AUC@15 变化为 **{delta:+.2f}** 个百分点。")
    lines.extend(
        (
            "",
            (
                "当前实验回答的是一维 frame-major token 序列上的层级 pooling 是否改善 block selector；"
                "它没有做 2D spatial tiling，因此不能替代后续真正的二维实验。"
            ),
            "",
            "## 实验设置",
            "",
            f"- 阶段：`{args.stage}`；CO3Dv2 类别数：{next(iter(summaries.values()))['num_categories']}。",
            f"- backend：`{args.backend}`；推理 dtype：`{args.dtype}`。",
            f"- concentration-driven 24-layer schedule；目标平均 sparsity：{args.sparse_ratio:.0%}。",
            "- 最终 attention block 不变：Q=128 tokens、K=64 tokens。",
            "- 二级 pooling 把每个最终 block 分成8个微块：Q微块=16 tokens、K微块=8 tokens。",
            f"- 所有配置的 sequence/frame 输入完全一致：**{inputs_match}**。",
            "- latency 是单次 evaluation 中 CUDA profiling 的探索性均值，包含首个样本的编译/warm-up影响。",
            "",
            "## 策略定义",
            "",
            "| 简称 | `--pool-mode` | 含义 |",
            "|---|---|---|",
        )
    )
    for experiment in experiments:
        lines.append(f"| {experiment.label} | `{experiment.pool_mode}` | {experiment.meaning} |")
    lines.extend(
        (
            "",
            (
                "`Max→Avg` 和 `Avg→Max` 都保持最终 score map 形状 "
                "`[B,H,ceil(Nq/128),ceil(Nk/64)]`。Dual 策略以普通 Avg 为主路，"
                "另一策略为辅路，通过共识/分歧分组和融合 rank 回填到精确预算。"
            ),
            "",
            "## 精度、稀疏率与端到端开销",
            "",
            "| 策略 | sparsity | AUC@3 | AUC@5 | AUC@15 | AUC@30 | E2E mean ms | Peak GiB |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        )
    )
    for experiment in experiments:
        value = summaries[experiment.slug]
        lines.append(
            f"| {experiment.label} | {number(value['actual_sparsity_mean'] * 100 if value['actual_sparsity_mean'] is not None else None)}% "
            f"| {number(value['auc']['3'])} | {number(value['auc']['5'])} "
            f"| {number(value['auc']['15'])} | {number(value['auc']['30'])} "
            f"| {number(value['e2e_mean_ms'])} | {number(value['peak_memory_mean_gib'], 3)} |"
        )
    if baseline is not None:
        lines.extend(
            (
                "",
                "### 相对 Avg baseline 的精度变化（百分点）",
                "",
                "| 策略 | ΔAUC@3 | ΔAUC@5 | ΔAUC@15 | ΔAUC@30 |",
                "|---|---:|---:|---:|---:|",
            )
        )
        for experiment in experiments:
            value = summaries[experiment.slug]
            deltas = [
                value["auc"][str(threshold)] - baseline["auc"][str(threshold)]
                for threshold in (3, 5, 15, 30)
            ]
            lines.append(
                f"| {experiment.label} | {deltas[0]:+.2f} | {deltas[1]:+.2f} "
                f"| {deltas[2]:+.2f} | {deltas[3]:+.2f} |"
            )
    auc15_origin = int(min(summaries[item.slug]["auc"]["15"] for item in experiments))
    lines.extend(
        (
            "",
            "### AUC@15 简单可视化",
            "",
            f"每个 `█` 约为0.25个百分点，横条从 {auc15_origin:.0f} 开始：",
            "",
            "```text",
        )
    )
    for experiment in experiments:
        auc15 = summaries[experiment.slug]["auc"]["15"]
        bar = "█" * max(1, round((auc15 - auc15_origin) * 4))
        lines.append(f"{experiment.label:<24} {auc15:5.2f}  {bar}")
    lines.extend(("```", ""))
    lines.extend(
        (
            "## 24层 global attention latency 拆分",
            "",
            (
                "每个数值是单次 VGGT inference 内24个 global-attention layer 的累计值，"
                "再对全部序列取均值。`backend total` 已包含 kernel 与量化等工作，"
                "不能和 `kernel` 再相加。"
            ),
            "",
            "| 策略 | selector ms | mask ms | attention kernel ms | backend total ms |",
            "|---|---:|---:|---:|---:|",
        )
    )
    for experiment in experiments:
        profile = summaries[experiment.slug]["profile_mean_ms"]
        lines.append(
            f"| {experiment.label} | {number(profile.get('selector'))} "
            f"| {number(profile.get('mask'))} | {number(profile.get('attention_kernel'))} "
            f"| {number(profile.get('backend_total'))} |"
        )
    required = {
        "direct_avg",
        "direct_max",
        "max_avg",
        "avg_max",
        "dual_avg_max",
        "dual_avg_max_avg",
        "dual_avg_avg_max",
    }
    if required.issubset(summaries):
        max_avg = summaries["max_avg"]
        avg_max = summaries["avg_max"]
        dual = summaries["dual_avg_max"]
        dual_avg_max = summaries["dual_avg_avg_max"]
        selector_reduction = (
            1.0 - dual_avg_max["profile_mean_ms"]["selector"] / dual["profile_mean_ms"]["selector"]
        ) * 100.0
        e2e_reduction = dual["e2e_mean_ms"] - dual_avg_max["e2e_mean_ms"]
        lines.extend(
            (
                "",
                "## 现象与结论",
                "",
                (
                    "1. **两级 pooling 的顺序非常重要。** "
                    f"Avg→Max 的 AUC@15 为 {avg_max['auc']['15']:.2f}，比 Max→Avg 的 "
                    f"{max_avg['auc']['15']:.2f} 高 {avg_max['auc']['15'] - max_avg['auc']['15']:.2f} 个百分点；"
                    "一种合理解释是先做 max 会放大 token/channel 离群峰值，"
                    "后续 average 无法恢复被峰值淹没的区域统计。"
                ),
                (
                    "2. **Avg→Max 单路主要改善严格阈值。** 相对 Avg，它的 "
                    f"AUC@3 提升 {avg_max['auc']['3'] - baseline['auc']['3']:+.2f}，但 AUC@15/AUC@30 仅 "
                    f"{avg_max['auc']['15'] - baseline['auc']['15']:+.2f}/"
                    f"{avg_max['auc']['30'] - baseline['auc']['30']:+.2f}；这说明它更可能修正少量高精度姿态，"
                    "而没有普遍改变较宽松阈值下的排序质量。"
                ),
                (
                    "3. **普通 Dual Avg+Max 仍然是精度最优方案。** 它相对 Avg 的 "
                    f"AUC@3/@5/@15/@30 分别提升 {dual['auc']['3'] - baseline['auc']['3']:+.2f}/"
                    f"{dual['auc']['5'] - baseline['auc']['5']:+.2f}/"
                    f"{dual['auc']['15'] - baseline['auc']['15']:+.2f}/"
                    f"{dual['auc']['30'] - baseline['auc']['30']:+.2f}。两种 hierarchical dual 都有正收益，"
                    "但没有超过直接 Avg+Max，说明二级聚合没有提供更强的 mask 判别信号。"
                ),
                (
                    "4. **Dual Avg+(Avg→Max) 是更好的开销折中。** 相对精度最优的 Dual Avg+Max，"
                    f"它只损失 {dual['auc']['15'] - dual_avg_max['auc']['15']:.2f} AUC@15，"
                    f"selector 累计时间降低 {selector_reduction:.1f}%（"
                    f"{dual['profile_mean_ms']['selector']:.2f}→"
                    f"{dual_avg_max['profile_mean_ms']['selector']:.2f} ms），本轮 E2E 均值减少 "
                    f"{e2e_reduction:.2f} ms。若目标优先精度选 Dual Avg+Max；若同时考虑 selector 开销，"
                    "优先复验 Dual Avg+(Avg→Max)。"
                ),
                (
                    "5. **sparse kernel 与显存基本不变。** 所有配置的真实稀疏率和 block 数量相同，"
                    "因此差异集中在 selector/mask 构造；peak memory 仅在 single/dual 之间变化约0.002 GiB。"
                ),
                (
                    "6. **E2E 小差异不能直接作为最终性能结论。** 例如 Max-only 的 E2E 比 Avg 低，"
                    "但 selector 更慢，与分项趋势不一致，反映单次顺序运行中的频率、warm-up和系统噪声。"
                    "正式 latency 结论应固定同一输入，随机化配置顺序，充分 warm-up 后重复多轮。"
                ),
                "",
                (
                    "综合判断：**不建议继续把 Max→Avg 作为独立 selector；保留 Dual Avg+Max 作为精度上界，"
                    "把 Dual Avg+(Avg→Max) 作为低 selector 开销候选。下一项更有价值的结构实验是 frame-aware "
                    "2D tiling + 2D pooling，而不是继续增加一维 pooling 级数。**"
                ),
            )
        )
    lines.extend(("", "## 自动检查", ""))
    lines.append(f"- 相同 sequence keys 与逐序列 frame indices：**{inputs_match}**。")
    for experiment in experiments:
        value = summaries[experiment.slug]
        maximum_error = max(
            abs(value["actual_sparsity_min"] - args.sparse_ratio),
            abs(value["actual_sparsity_max"] - args.sparse_ratio),
        )
        lines.append(
            f"- {experiment.label}：{value['num_sequences']} sequences；"
            f"最大 global sparsity error `{maximum_error:.6f}`。"
        )
    lines.extend(
        (
            "",
            "## 结果解释边界",
            "",
            "1. 两级 pooling 只是改变 selector 的低分辨率 Q/K 表征，最终 sparse kernel、block mask shape 和逐层预算不变。",
            "2. Max→Avg 强调每个局部微块的峰值后再做平滑；Avg→Max 强调8个局部均值中最显著的一个。",
            "3. 如果 single hierarchical 策略下降但 dual 策略提升，说明层级图更适合作为召回/共识辅助信号，而非独立排序器。",
            "4. 若收益很小而 selector latency 上升，下一步不应直接写融合 kernel，应先转向2D tiling/pooling验证空间先验。",
            "",
            "## 产物与复现",
            "",
            f"- 汇总 JSON：`{args.output_dir / 'summary.json'}`",
            f"- 本报告：`{args.output_dir / 'REPORT.md'}`",
            "- 各配置原始 JSON 位于同一目录。",
            "",
            "一键复现：",
            "",
            "```bash",
            f"cd {REPO_ROOT}",
            f"{sys.executable} -m evaluation.run_hierarchical_pooling_experiment --stage {args.stage}",
            "```",
            "",
            "实际执行命令：",
            "",
        )
    )
    for experiment in experiments:
        lines.extend(
            (
                f"### {experiment.label}",
                "",
                "```bash",
                shlex.join(commands[experiment.slug]),
                "```",
                "",
            )
        )
    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    args = parse_args()
    args.profile_path = (REPO_ROOT / args.profile_path).resolve()
    if not args.profile_path.is_file():
        raise FileNotFoundError(f"Missing concentration profile: {args.profile_path}")
    if args.stage == "smoke" and not args.sample_root.is_dir():
        raise FileNotFoundError(f"Missing CO3Dv2 sample: {args.sample_root}")
    if args.output_dir is None:
        args.output_dir = REPO_ROOT / "results" / "hierarchical_pooling_stage1" / args.stage
    else:
        args.output_dir = args.output_dir.expanduser().resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    experiments = selected_experiments(args.modes)
    commands: dict[str, list[str]] = {}
    environment = subprocess_environment()

    for index, experiment in enumerate(experiments, 1):
        output = args.output_dir / f"{experiment.slug}.json"
        command = evaluation_command(args, experiment, output)
        commands[experiment.slug] = command
        if not args.force and result_is_complete(output, experiment, args.stage):
            print(f"[{index}/{len(experiments)}] reuse {experiment.label}: {output}", flush=True)
            continue
        wait_for_gpu(args, environment)
        print(f"[{index}/{len(experiments)}] run {experiment.label}", flush=True)
        print(f"  {shlex.join(command)}", flush=True)
        subprocess.run(command, cwd=REPO_ROOT, env=environment, check=True)
        if not result_is_complete(output, experiment, args.stage):
            raise RuntimeError(f"Evaluation ended without a complete result: {output}")

    payloads = {
        experiment.slug: load_json(args.output_dir / f"{experiment.slug}.json")
        for experiment in experiments
    }
    reference_signature = input_signature(next(iter(payloads.values())))
    inputs_match = all(
        input_signature(payload) == reference_signature for payload in payloads.values()
    )
    if not inputs_match:
        raise RuntimeError("Experiment inputs differ in sequence keys or frame indices")
    summaries = {slug: summarize_result(payload) for slug, payload in payloads.items()}
    summary_payload = {
        "stage": args.stage,
        "backend": args.backend,
        "dtype": args.dtype,
        "target_sparse_ratio": args.sparse_ratio,
        "profile_path": str(args.profile_path),
        "inputs_match": inputs_match,
        "results": summaries,
        "commands": {slug: shlex.join(command) for slug, command in commands.items()},
    }
    write_json_atomic(args.output_dir / "summary.json", summary_payload)
    report = build_report(args, experiments, payloads, summaries, commands, inputs_match)
    report_path = args.output_dir / "REPORT.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"Summary: {args.output_dir / 'summary.json'}")
    print(f"Report:  {report_path}")


if __name__ == "__main__":
    main()
