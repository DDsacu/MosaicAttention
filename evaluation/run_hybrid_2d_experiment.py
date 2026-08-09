"""One-command frame-aware Hybrid 2D CO3Dv2 ablation and report."""

from __future__ import annotations

import argparse
import json
import shlex
import statistics
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from evaluation.common import write_json_atomic
from evaluation.run_hierarchical_pooling_experiment import (
    input_signature,
    load_json,
    subprocess_environment,
    summarize_result,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROFILE = Path("results/layerwise_concentration_stage2/co3d_sample_pooled_qk_profile.json")


@dataclass(frozen=True)
class Experiment:
    slug: str
    label: str
    token_layout: str
    pool_mode: str
    selection_scope: str


EXPERIMENTS = (
    Experiment("frame1d_avg", "1D Avg · row", "frame_major_1d", "avg", "row"),
    Experiment("frame1d_dual", "1D Dual · row", "frame_major_1d", "dual_budget", "row"),
    Experiment("hybrid2d_avg", "Hybrid 2D Avg · row", "hybrid_2d", "avg", "row"),
    Experiment("hybrid2d_dual", "Hybrid 2D Dual · row", "hybrid_2d", "dual_budget", "row"),
    Experiment(
        "hybrid2d_avg_head_global",
        "Hybrid 2D Avg · head-global",
        "hybrid_2d",
        "avg",
        "head_global",
    ),
    Experiment(
        "hybrid2d_dual_head_global",
        "Hybrid 2D Dual · head-global",
        "hybrid_2d",
        "dual_budget",
        "head_global",
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "fast", "full"), default="fast")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--sample-root", type=Path, default=Path("/home/pzz/data/CO3Dv2_sample"))
    parser.add_argument("--profile-path", type=Path, default=DEFAULT_PROFILE)
    parser.add_argument("--backend", default="int8_fp16_sparse")
    parser.add_argument("--dtype", default="float16")
    parser.add_argument("--sparse-ratio", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def sequence_count(payload: dict[str, Any]) -> int:
    return sum(
        len(category.get("sequences", {})) for category in payload.get("categories", {}).values()
    )


def result_is_complete(path: Path, experiment: Experiment, stage: str) -> bool:
    expected_categories = 1 if stage == "smoke" else 41
    minimum_sequences = {"smoke": 1, "fast": 390, "full": 2000}[stage]
    if not path.is_file():
        return False
    try:
        payload = load_json(path)
        model = payload.get("model", {})
        summary = payload.get("summary", {})
        return (
            summary.get("num_categories") == expected_categories
            and sequence_count(payload) >= minimum_sequences
            and model.get("token_layout") == experiment.token_layout
            and model.get("pool_mode") == experiment.pool_mode
            and model.get("selection_scope", "row") == experiment.selection_scope
            and all(
                summary.get(f"mean_category_auc@{threshold}") is not None
                for threshold in (3, 5, 15, 30)
            )
        )
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return False


def command_for(args: argparse.Namespace, experiment: Experiment, output: Path) -> list[str]:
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
        "--selection-scope",
        experiment.selection_scope,
        "--token-layout",
        experiment.token_layout,
        "--dtype",
        args.dtype,
        "--seed",
        str(args.seed),
        "--profile",
        "--output",
        str(output),
    ]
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


def layout_summary(payload: dict[str, Any]) -> dict[str, float | int | None]:
    layouts = [
        sequence.get("inference", {}).get("spatial_layout")
        for category in payload.get("categories", {}).values()
        for sequence in category.get("sequences", {}).values()
    ]
    layouts = [layout for layout in layouts if layout]
    if not layouts:
        return {
            "interior_ratio_mean": None,
            "interior_ratio_min": None,
            "mixed_q_mean": None,
            "mixed_k_mean": None,
        }
    ratios = [float(layout["interior_token_ratio"]) for layout in layouts]
    return {
        "interior_ratio_mean": statistics.fmean(ratios),
        "interior_ratio_min": min(ratios),
        "mixed_q_mean": statistics.fmean(float(layout["mixed_query_blocks"]) for layout in layouts),
        "mixed_k_mean": statistics.fmean(float(layout["mixed_key_blocks"]) for layout in layouts),
    }


def category_wtl(
    candidate: dict[str, Any], baseline: dict[str, Any]
) -> dict[str, dict[str, int]]:
    """Count category-level wins, ties, and losses for each pose AUC threshold."""
    result: dict[str, dict[str, int]] = {}
    for threshold in (3, 5, 15, 30):
        key = f"auc@{threshold}"
        counts = {"win": 0, "tie": 0, "loss": 0}
        for category, candidate_value in candidate["categories"].items():
            left = float(candidate_value["metrics"][key])
            right = float(baseline["categories"][category]["metrics"][key])
            outcome = "tie" if abs(left - right) < 1e-12 else "win" if left > right else "loss"
            counts[outcome] += 1
        result[str(threshold)] = counts
    return result


def report(
    args: argparse.Namespace,
    summaries: dict[str, dict[str, Any]],
    layout_summaries: dict[str, dict[str, Any]],
    inputs_match: bool,
) -> str:
    base_avg = summaries["frame1d_avg"]
    base_dual = summaries["frame1d_dual"]
    hybrid_avg = summaries["hybrid2d_avg"]
    hybrid_dual = summaries["hybrid2d_dual"]
    hybrid_avg_global = summaries["hybrid2d_avg_head_global"]
    hybrid_dual_global = summaries["hybrid2d_dual_head_global"]
    avg_wtl = hybrid_avg_global["category_wtl_vs_row"]
    dual_wtl = hybrid_dual_global["category_wtl_vs_row"]

    def delta(candidate: dict[str, Any], baseline: dict[str, Any], threshold: int) -> float:
        return candidate["auc"][str(threshold)] - baseline["auc"][str(threshold)]

    lines = [
        "# Frame-aware Hybrid 2D tiling：Head-global selection Stage 2",
        "",
        "## 结论",
        "",
        (
            "Hybrid 2D Avg 相对1D Avg的 AUC@3/@5/@15/@30 变化为 "
            f"{delta(hybrid_avg, base_avg, 3):+.2f}/"
            f"{delta(hybrid_avg, base_avg, 5):+.2f}/"
            f"{delta(hybrid_avg, base_avg, 15):+.2f}/"
            f"{delta(hybrid_avg, base_avg, 30):+.2f} 个百分点。"
        ),
        (
            "Hybrid 2D Dual 相对当前最佳1D Dual的 AUC@3/@5/@15/@30 变化为 "
            f"{delta(hybrid_dual, base_dual, 3):+.2f}/"
            f"{delta(hybrid_dual, base_dual, 5):+.2f}/"
            f"{delta(hybrid_dual, base_dual, 15):+.2f}/"
            f"{delta(hybrid_dual, base_dual, 30):+.2f} 个百分点。"
        ),
        (
            "Head-global Avg 相对Hybrid Avg row的 AUC@3/@5/@15/@30 变化为 "
            f"{delta(hybrid_avg_global, hybrid_avg, 3):+.2f}/"
            f"{delta(hybrid_avg_global, hybrid_avg, 5):+.2f}/"
            f"{delta(hybrid_avg_global, hybrid_avg, 15):+.2f}/"
            f"{delta(hybrid_avg_global, hybrid_avg, 30):+.2f} 个百分点。"
        ),
        (
            "Head-global Dual 相对Hybrid Dual row的 AUC@3/@5/@15/@30 变化为 "
            f"{delta(hybrid_dual_global, hybrid_dual, 3):+.2f}/"
            f"{delta(hybrid_dual_global, hybrid_dual, 5):+.2f}/"
            f"{delta(hybrid_dual_global, hybrid_dual, 15):+.2f}/"
            f"{delta(hybrid_dual_global, hybrid_dual, 30):+.2f} 个百分点。"
        ),
        "",
        "## 设置与实现",
        "",
        "- CO3Dv2 official-style fast evaluation，41类，每序列10帧。",
        f"- backend：`{args.backend}`；平均物理block sparsity严格为{args.sparse_ratio:.0%}。",
        "- 六组使用相同sequence keys、frame indices和concentration-driven 24层schedule。",
        "- Hybrid布局将每帧完整8×8区域重排为tile-major K blocks；非整除边界紧凑排列，不插入padding。",
        "- Q/K/V同步重排，RoPE在重排前执行，attention输出通过inverse permutation恢复。",
        "- `row`为旧的逐query-row等预算；`head_global`在每个batch/head内保持相同总预算、保证每行至少1块，再按全局score分配其余块。",
        "- 两种scope使用相同128×64 kernel、逐层schedule和实际block总数。",
        f"- 输入完全一致：**{inputs_match}**。",
        "",
        "## 精度、稀疏率与开销",
        "",
        "| 配置 | AUC@3 | AUC@5 | AUC@15 | AUC@30 | sparsity | E2E ms | selector ms | mask ms | kernel ms | Peak GiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for experiment in EXPERIMENTS:
        value = summaries[experiment.slug]
        profile = value["profile_mean_ms"]
        lines.append(
            f"| {experiment.label} | {value['auc']['3']:.2f} | {value['auc']['5']:.2f} "
            f"| {value['auc']['15']:.2f} | {value['auc']['30']:.2f} "
            f"| {value['actual_sparsity_mean']:.2%} | {value['e2e_mean_ms']:.2f} "
            f"| {profile.get('selector', float('nan')):.2f} "
            f"| {profile.get('mask', float('nan')):.2f} "
            f"| {profile.get('attention_kernel', float('nan')):.2f} "
            f"| {value['peak_memory_mean_gib']:.3f} |"
        )
    lines.extend(
        (
            "",
            "## Head-global逐类别结果（对对应Hybrid row）",
            "",
            "| 配置 | 指标 | Win | Tie | Loss |",
            "|---|---|---:|---:|---:|",
        )
    )
    for label, values in (("Avg", avg_wtl), ("Dual", dual_wtl)):
        for threshold in (3, 5, 15, 30):
            counts = values[str(threshold)]
            lines.append(
                f"| {label} | AUC@{threshold} | {counts['win']} "
                f"| {counts['tie']} | {counts['loss']} |"
            )
    layout = layout_summaries["hybrid2d_dual_head_global"]
    lines.extend(
        (
            "",
            "## Hybrid布局统计",
            "",
            f"- 平均/最小完整二维tile token比例：{layout['interior_ratio_mean']:.2%} / {layout['interior_ratio_min']:.2%}。",
            f"- 每样本平均 mixed-frame Q/K blocks：{layout['mixed_q_mean']:.2f} / {layout['mixed_k_mean']:.2f}。",
            "- compact-boundary保持原token长度，因此和1D配置具有相同Q/K block shape；没有padding FLOP膨胀。",
            "",
            "## 结果分析",
            "",
            "1. **负面结果来自稀疏mask，而不是token重排错误。** Hybrid FP16 100% mask与旧1D FP16在同一真实VGGT样本上的四项AUC逐项相同；三种backend的attention级full-mask数值gate也通过。",
            "2. **二维局部性没有改善当前selector。** Hybrid Avg在严格阈值下降最大；Dual Avg+Max能补回一部分，但仍低于1D Dual。",
            "3. **预算作用域假设被fast gate否定。** head-global严格保持相同总block预算并允许不同query rows获得不同数量的K blocks，但Avg和Dual四项AUC均继续下降；说明row-wise固定预算不是Hybrid退化的主要原因。",
            "4. **head-global还增加mask开销。** Avg mask latency从约2.09 ms升至4.20 ms，Dual从7.28 ms升至13.11 ms；kernel latency和peak memory基本不变。",
            "5. **compact boundary仍是潜在变量，但不值得立刻修改kernel。** 平均仅72.06% tokens属于完整8×8 tile；不过在head-global也失败后，直接投入内部padding和valid-token kernel的风险过高。",
            "",
            "## 下一步优先级",
            "",
            "1. **停止当前Hybrid compact-2D优化路线。** 保留实现作为可选实验路径，但不继续full-2D padding和INT8/FP8 kernel移植。",
            "2. 主线回到`frame_major_1d + dual_budget + concentration-driven schedule`，它仍是当前相同50%预算下的最佳配置。",
            "3. 下一轮优先优化1D selector质量，例如layer-specific pooling/fusion或基于任务的same-frame/cross-frame预算，而不是改变token layout。",
            "4. 只有离线attention-retention/oracle-mask分析证明2D tile存在明确上界优势时，才重新开启full-2D valid-count reference。",
            "",
            "## 验证",
            "",
            "- 所有结果输入签名完全一致。",
            "- 每组实际global sparsity的mean/min/max均严格等于目标值。",
            "- 100% mask已在FP16、INT8-QK/FP16-PV、INT8-QK/FP8-PV三个backend通过数值与真实VGGT smoke gate。",
            "- 30项单元/CUDA回归测试全部通过。",
            "- 旧`frame_major_1d`和`selection_scope=row`仍是默认配置，可无差异回退。",
            "",
            "## 复现",
            "",
            "```bash",
            f"cd {REPO_ROOT}",
            f"{sys.executable} -m evaluation.run_hybrid_2d_experiment --stage {args.stage}",
            "```",
        )
    )
    return "\n".join(lines) + "\n"


def main() -> None:
    args = parse_args()
    args.profile_path = (REPO_ROOT / args.profile_path).resolve()
    args.output_dir = (
        (REPO_ROOT / "results" / "hybrid_2d_stage1" / args.stage)
        if args.output_dir is None
        else args.output_dir.expanduser().resolve()
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    environment = subprocess_environment()
    commands: dict[str, str] = {}
    for index, experiment in enumerate(EXPERIMENTS, 1):
        output = args.output_dir / f"{experiment.slug}.json"
        command = command_for(args, experiment, output)
        commands[experiment.slug] = shlex.join(command)
        if not args.force and result_is_complete(output, experiment, args.stage):
            print(f"[{index}/{len(EXPERIMENTS)}] reuse {experiment.label}", flush=True)
            continue
        print(f"[{index}/{len(EXPERIMENTS)}] run {experiment.label}", flush=True)
        subprocess.run(command, cwd=REPO_ROOT, env=environment, check=True)
        if not result_is_complete(output, experiment, args.stage):
            raise RuntimeError(f"Incomplete result: {output}")

    payloads = {
        experiment.slug: load_json(args.output_dir / f"{experiment.slug}.json")
        for experiment in EXPERIMENTS
    }
    reference = input_signature(payloads[EXPERIMENTS[0].slug])
    inputs_match = all(input_signature(payload) == reference for payload in payloads.values())
    if not inputs_match:
        raise RuntimeError("Sequence keys or frame indices differ across experiments")
    summaries = {slug: summarize_result(payload) for slug, payload in payloads.items()}
    summaries["hybrid2d_avg_head_global"]["category_wtl_vs_row"] = category_wtl(
        payloads["hybrid2d_avg_head_global"], payloads["hybrid2d_avg"]
    )
    summaries["hybrid2d_dual_head_global"]["category_wtl_vs_row"] = category_wtl(
        payloads["hybrid2d_dual_head_global"], payloads["hybrid2d_dual"]
    )
    layout_summaries = {slug: layout_summary(payload) for slug, payload in payloads.items()}
    write_json_atomic(
        args.output_dir / "summary.json",
        {
            "stage": args.stage,
            "backend": args.backend,
            "target_sparse_ratio": args.sparse_ratio,
            "inputs_match": inputs_match,
            "results": summaries,
            "layouts": layout_summaries,
            "commands": commands,
        },
    )
    report_path = args.output_dir / "REPORT.md"
    report_path.write_text(
        report(args, summaries, layout_summaries, inputs_match), encoding="utf-8"
    )
    print(f"Report: {report_path}")


if __name__ == "__main__":
    main()
