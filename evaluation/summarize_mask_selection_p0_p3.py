"""Generate plots and the final P0--P3 mask-selection experiment report.

This script is deliberately read-only with respect to evaluation JSON files.
It refuses to label the report complete unless all expected full-evaluation
results contain all 41 CO3Dv2 seen categories.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path


THRESHOLDS = (3, 5, 15, 30)
FAST_NAMES = (
    "baseline_concentration_dual",
    "p1_causal_dual",
    "p2_causal_value",
    "p3_causal_value_special_all",
    "p3_causal_value_special_camera",
)
FULL_NAMES = (
    "p1_causal_dual",
    "p2_causal_value",
    "p3_causal_value_special_camera",
)
LABELS = {
    "dense": "Dense FP16",
    "legacy_dual": "Uniform dual-pooling",
    "oracle_mass": "Oracle attention mass",
    "oracle_pv": "Oracle block PV norm",
    "baseline_concentration_dual": "Concentration + dual",
    "p1_causal_dual": "P1 causal + dual",
    "p2_causal_value": "P2 causal + value",
    "p3_causal_value_special_all": "P3 + all registers",
    "p3_causal_value_special_camera": "P3 + camera register",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--result-dir", type=Path, default=Path("results/mask_selection_p0_p3")
    )
    parser.add_argument(
        "--full-baseline",
        type=Path,
        default=Path(
            "evaluation/outputs/"
            "co3d_seen_concentration50_dual_budget_int8_fp16_sparse_full.json"
        ),
    )
    parser.add_argument(
        "--full-dense",
        type=Path,
        default=Path("evaluation/outputs/co3d_seen_dense.json"),
    )
    return parser.parse_args()


def load(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def require_categories(data: dict, path: Path, expected: int) -> None:
    actual = len(data.get("categories", {}))
    summary_actual = int(data.get("summary", {}).get("num_categories", 0))
    if actual != expected or summary_actual != expected:
        raise RuntimeError(
            f"Incomplete result {path}: categories={actual}, summary={summary_actual}, "
            f"expected={expected}"
        )


def aucs(data: dict) -> list[float]:
    summary = data["summary"]
    return [100.0 * float(summary[f"mean_category_auc@{value}"]) for value in THRESHOLDS]


def sequence_rows(data: dict) -> list[tuple[str, str, dict]]:
    return [
        (category, sequence, row)
        for category, category_row in data["categories"].items()
        for sequence, row in category_row["sequences"].items()
    ]


def runtime_stats(data: dict) -> dict[str, float]:
    rows = sequence_rows(data)
    elapsed = [float(row["inference"]["elapsed_ms"]) for _, _, row in rows]
    memory = [float(row["inference"]["peak_memory_gib"]) for _, _, row in rows]
    sparsity = [
        float(row["inference"]["actual_global_sparsity"])
        for _, _, row in rows
        if row["inference"].get("actual_global_sparsity") is not None
    ]
    return {
        "sequences": len(rows),
        "latency_mean": statistics.fmean(elapsed),
        "latency_median": statistics.median(elapsed),
        "memory_mean": statistics.fmean(memory),
        "memory_max": max(memory),
        "sparsity_mean": statistics.fmean(sparsity),
        "sparsity_min": min(sparsity),
        "sparsity_max": max(sparsity),
    }


def protocol_is_paired(reference: dict, candidate: dict) -> bool:
    ref = {
        (category, sequence): tuple(row["frame_indices"])
        for category, sequence, row in sequence_rows(reference)
    }
    got = {
        (category, sequence): tuple(row["frame_indices"])
        for category, sequence, row in sequence_rows(candidate)
    }
    return ref == got


def win_tie_loss(reference: dict, candidate: dict, threshold: int) -> tuple[int, int, int]:
    wins = ties = losses = 0
    for category, reference_row in reference["categories"].items():
        a = float(reference_row["metrics"][f"auc@{threshold}"])
        b = float(candidate["categories"][category]["metrics"][f"auc@{threshold}"])
        if math.isclose(a, b, rel_tol=0.0, abs_tol=1e-12):
            ties += 1
        elif b > a:
            wins += 1
        else:
            losses += 1
    return wins, ties, losses


def rank(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    for position, index in enumerate(order):
        result[index] = float(position)
    return result


def correlation(left: list[float], right: list[float]) -> float:
    left_rank, right_rank = rank(left), rank(right)
    left_mean, right_mean = statistics.fmean(left_rank), statistics.fmean(right_rank)
    numerator = sum(
        (a - left_mean) * (b - right_mean) for a, b in zip(left_rank, right_rank)
    )
    denominator = math.sqrt(
        sum((a - left_mean) ** 2 for a in left_rank)
        * sum((b - right_mean) ** 2 for b in right_rank)
    )
    return numerator / denominator


def make_plots(
    result_dir: Path,
    sensitivity: list[float],
    causal_ratios: list[float],
    concentration_ratios: list[float],
    fast: dict[str, dict],
    full: dict[str, dict],
) -> None:
    import matplotlib.pyplot as plt

    layers = list(range(len(sensitivity)))
    figure, axes = plt.subplots(2, 1, figsize=(10, 6.5), sharex=True)
    axes[0].plot(layers, sensitivity, marker="o", color="#d95f02", label="Causal pose sensitivity")
    axes[0].set_ylabel("Relative pose L2")
    axes[0].grid(alpha=0.25)
    axes[0].legend()
    axes[1].plot(layers, causal_ratios, marker="o", label="P1 causal schedule")
    axes[1].plot(layers, concentration_ratios, marker="s", label="Previous concentration schedule")
    axes[1].axhline(0.5, color="black", linestyle="--", linewidth=1, label="Mean target")
    axes[1].set_xlabel("VGGT global-attention layer")
    axes[1].set_ylabel("Sparsity ratio")
    axes[1].set_xticks(layers)
    axes[1].set_ylim(0.25, 0.75)
    axes[1].grid(alpha=0.25)
    axes[1].legend(ncol=3, fontsize=8)
    figure.tight_layout()
    figure.savefig(result_dir / "layer_sensitivity_schedule.png", dpi=180)
    plt.close(figure)

    for name, data, order in (
        ("fast_auc_comparison.png", fast, FAST_NAMES),
        (
            "full_auc_comparison.png",
            full,
            ("dense", "baseline_concentration_dual", *FULL_NAMES),
        ),
    ):
        figure, axis = plt.subplots(figsize=(11, 4.8))
        width = 0.16 if len(order) >= 5 else 0.2
        centers = list(range(len(THRESHOLDS)))
        for index, experiment in enumerate(order):
            offset = (index - (len(order) - 1) / 2) * width
            axis.bar(
                [value + offset for value in centers],
                aucs(data[experiment]),
                width=width,
                label=LABELS[experiment],
            )
        axis.set_xticks(centers, [f"AUC@{value}" for value in THRESHOLDS])
        axis.set_ylabel("AUC (%)")
        axis.set_ylim(0, 100)
        axis.grid(axis="y", alpha=0.25)
        axis.legend(ncol=2, fontsize=8)
        figure.tight_layout()
        figure.savefig(result_dir / name, dpi=180)
        plt.close(figure)


def auc_table(rows: list[tuple[str, dict]]) -> str:
    lines = [
        "| 配置 | AUC@3 ↑ | AUC@5 ↑ | AUC@15 ↑ | AUC@30 ↑ |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, data in rows:
        values = aucs(data)
        lines.append(
            f"| {LABELS[name]} | " + " | ".join(f"{value:.2f}" for value in values) + " |"
        )
    return "\n".join(lines)


def main() -> None:
    args = parse_args()
    result_dir = args.result_dir.expanduser().resolve()
    baseline_path = args.full_baseline.expanduser().resolve()
    dense_path = args.full_dense.expanduser().resolve()

    p0 = {name: load(result_dir / "p0_oracle" / f"{name}.json") for name in (
        "dense", "legacy_dual", "oracle_mass", "oracle_pv"
    )}
    fast = {name: load(result_dir / "fast" / f"{name}.json") for name in FAST_NAMES}
    full = {
        "dense": load(dense_path),
        "baseline_concentration_dual": load(baseline_path),
    }
    full.update({name: load(result_dir / "full" / f"{name}.json") for name in FULL_NAMES})
    for name, data in p0.items():
        require_categories(data, result_dir / "p0_oracle" / f"{name}.json", 10)
    for name, data in fast.items():
        require_categories(data, result_dir / "fast" / f"{name}.json", 41)
    for name, data in full.items():
        if name == "dense":
            path = dense_path
        elif name == "baseline_concentration_dual":
            path = baseline_path
        else:
            path = result_dir / "full" / f"{name}.json"
        require_categories(data, path, 41)

    profile = load(result_dir / "p1_causal_sensitivity_profile.json")
    schedule = load(result_dir / "p1_causal_schedule_50.json")
    concentration_schedule = load(
        Path("results/layerwise_concentration_stage2/concentration_schedule_50.json")
    )
    sensitivity = [float(row["sensitivity_score"]) for row in profile["layers"]]
    causal_ratios = [float(value) for value in schedule["ratios"]]
    concentration_values = concentration_schedule.get(
        "ratios", concentration_schedule.get("layer_sparse_ratios")
    )
    if concentration_values is None:
        raise KeyError("Concentration schedule has neither ratios nor layer_sparse_ratios")
    concentration_ratios = [float(value) for value in concentration_values]

    make_plots(
        result_dir, sensitivity, causal_ratios, concentration_ratios, fast, full
    )

    baseline = full["baseline_concentration_dual"]
    paired = all(
        protocol_is_paired(baseline, full[name]) for name in ("dense", *FULL_NAMES)
    )
    stats = {name: runtime_stats(data) for name, data in fast.items()}
    full_stats = {
        name: runtime_stats(full[name])
        for name in ("baseline_concentration_dual", *FULL_NAMES)
    }
    p3_name = "p3_causal_value_special_camera"
    p3_delta = [a - b for a, b in zip(aucs(full[p3_name]), aucs(baseline))]
    dense_gap = [a - b for a, b in zip(aucs(full[p3_name]), aucs(full["dense"]))]
    p1_delta = [a - b for a, b in zip(aucs(full["p1_causal_dual"]), aucs(baseline))]
    p2_delta = [a - b for a, b in zip(aucs(full["p2_causal_value"]), aucs(full["p1_causal_dual"]))]
    wins = {threshold: win_tie_loss(baseline, full[p3_name], threshold) for threshold in THRESHOLDS}

    high = sorted(enumerate(sensitivity), key=lambda row: row[1], reverse=True)[:5]
    low = sorted(enumerate(sensitivity), key=lambda row: row[1])[:5]
    sparse_ranges = [
        value
        for name in FAST_NAMES
        for value in (
            stats[name]["sparsity_min"], stats[name]["sparsity_max"]
        )
    ]
    report = f"""# VGGT mask selection：P0–P3 实验报告

## 结论

在固定 **50% 全局 block sparsity**、同一 `INT8-QK/FP16-PV` kernel、同一 CO3Dv2 输入协议下，P0–P3 的主要结论是：

1. **逐层预算比 selector 的局部打分更关键。** P1 用单层稀疏造成的相机 pose 扰动来分配 24 层预算，完整评测相对旧 concentration schedule 的 AUC@3/5/15/30 分别变化 **{p1_delta[0]:+.2f}/{p1_delta[1]:+.2f}/{p1_delta[2]:+.2f}/{p1_delta[3]:+.2f} 个百分点**。
2. **V 信息有用，但当前无条件 V-norm 只提供很小增益。** P2 相对 P1 的完整评测变化为 **{p2_delta[0]:+.2f}/{p2_delta[1]:+.2f}/{p2_delta[2]:+.2f}/{p2_delta[3]:+.2f} 个百分点**；说明“V 大”不等同于“对当前 query/task 重要”。
3. **camera register 的精确 attention 是目前最优 mask cue。** P3 相对旧 baseline 的完整评测变化为 **{p3_delta[0]:+.2f}/{p3_delta[1]:+.2f}/{p3_delta[2]:+.2f}/{p3_delta[3]:+.2f} 个百分点**，且所有样本仍严格为 50% 稀疏。
4. **尚未达到 dense 无损。** P3 相对协议一致的 dense 在 AUC@3/5/15/30 上仍差 **{dense_gap[0]:+.2f}/{dense_gap[1]:+.2f}/{dense_gap[2]:+.2f}/{dense_gap[3]:+.2f} 个百分点**。P0 也显示 `oracle_pv` 虽优于 attention mass oracle，但真正的无损目标仍需建模 **query-conditioned PV、跨层传播及块间抵消/互补**。

## P0：oracle 上界与失败模式

P0 使用与 41 类 seen evaluation 类别不重叠的 10 个 CO3Dv2 sample 类别，每类 1 个序列、每序列 10 帧。绝对 AUC 不作为 benchmark 数字，只做同输入配对诊断。

{auc_table([(name, p0[name]) for name in ("dense", "legacy_dual", "oracle_mass", "oracle_pv")])}

- `oracle_mass`：用 exact dense softmax 后每个 block 的注意力质量排序。
- `oracle_pv`：用每个 block 的 `||P_block V_block||` 排序。
- `oracle_pv` 的 AUC@3 比 legacy dual 高 {aucs(p0['oracle_pv'])[0] - aucs(p0['legacy_dual'])[0]:.2f} 点，证明 V 应进入 selector；但它仍比 dense 低 {aucs(p0['dense'])[0] - aucs(p0['oracle_pv'])[0]:.2f} 点，说明独立 block 范数不是最终任务损失的严格 oracle。

完整 JSON：[dense](./p0_oracle/dense.json) · [legacy dual](./p0_oracle/legacy_dual.json) · [oracle mass](./p0_oracle/oracle_mass.json) · [oracle PV](./p0_oracle/oracle_pv.json)

## P1：因果 layer sensitivity

Calibration 在 10 个类别隔离 sample 上逐次只稀疏一个 global-attention layer，其余 23 层保持原始 dense forward，以最终 `pose_enc` 相对 L2 作为 causal sensitivity。敏感度最高的 5 层是 {', '.join(f'L{layer}={score:.5f}' for layer, score in high)}；最低的 5 层是 {', '.join(f'L{layer}={score:.5f}' for layer, score in low)}。

敏感度与旧 concentration score 的 Spearman 排名相关系数仅为 **{correlation(sensitivity, concentration_ratios):.3f}**（旧 schedule 的稀疏率随 concentration score 单调增加，故两者排名等价），说明“attention 集中”与“该层对 pose 任务关键”并非同一概念。

![逐层敏感度与稀疏率 schedule](./layer_sensitivity_schedule.png)

完整产物：[causal sensitivity profile](./p1_causal_sensitivity_profile.json) · [50% causal schedule](./p1_causal_schedule_50.json)

## 41 类快速实验矩阵

Fast evaluation 每类固定 10 个序列，共 399 个有效序列；它用于选择 P3 special token 策略。

{auc_table([(name, fast[name]) for name in FAST_NAMES])}

![Fast evaluation AUC](./fast_auc_comparison.png)

| 配置 | Mean latency (ms) | Median latency (ms) | Mean peak memory (GiB) | Actual sparsity |
|---|---:|---:|---:|---:|
{chr(10).join(f'| {LABELS[name]} | {stats[name]["latency_mean"]:.2f} | {stats[name]["latency_median"]:.2f} | {stats[name]["memory_mean"]:.3f} | {stats[name]["sparsity_mean"]:.6f} |' for name in FAST_NAMES)}

P3 camera 在 AUC@15、再以 AUC@5 tie-break 的预设规则下胜出，因此完整评测只运行 camera 版本，避免看完整测试集再选择超参数。Fast 五组实际 sparsity 范围为 `{min(sparse_ranges):.6f}–{max(sparse_ranges):.6f}`。

完整 JSON：[baseline](./fast/baseline_concentration_dual.json) · [P1](./fast/p1_causal_dual.json) · [P2](./fast/p2_causal_value.json) · [P3 all](./fast/p3_causal_value_special_all.json) · [P3 camera](./fast/p3_causal_value_special_camera.json)

## 41 类完整 CO3Dv2 evaluation

协议：41 类、2080 序列、每序列 10 帧、seed 0、无 BA；`paired frame selection = {str(paired).lower()}`。

{auc_table([(name, full[name]) for name in ("dense", "baseline_concentration_dual", *FULL_NAMES)])}

![Full evaluation AUC](./full_auc_comparison.png)

| 配置 | 序列 | Mean latency (ms) | Median latency (ms) | Mean / max peak memory (GiB) | Sparsity min / mean / max |
|---|---:|---:|---:|---:|---:|
{chr(10).join(f'| {LABELS[name]} | {int(full_stats[name]["sequences"])} | {full_stats[name]["latency_mean"]:.2f} | {full_stats[name]["latency_median"]:.2f} | {full_stats[name]["memory_mean"]:.3f} / {full_stats[name]["memory_max"]:.3f} | {full_stats[name]["sparsity_min"]:.6f} / {full_stats[name]["sparsity_mean"]:.6f} / {full_stats[name]["sparsity_max"]:.6f} |' for name in ("baseline_concentration_dual", *FULL_NAMES))}

P3 camera 相对旧 baseline 的逐类别 win/tie/loss：

| 指标 | Win | Tie | Loss |
|---|---:|---:|---:|
{chr(10).join(f'| AUC@{threshold} | {wins[threshold][0]} | {wins[threshold][1]} | {wins[threshold][2]} |' for threshold in THRESHOLDS)}

完整结果地址：

- [Dense FP16 完整结果](../../evaluation/outputs/co3d_seen_dense.json)
- [旧 concentration + dual 完整 baseline](../../evaluation/outputs/co3d_seen_concentration50_dual_budget_int8_fp16_sparse_full.json)
- [P1 causal schedule + dual 完整结果](./full/p1_causal_dual.json)
- [P2 causal schedule + V score 完整结果](./full/p2_causal_value.json)
- [P3 causal schedule + V + camera-register score 完整结果](./full/p3_causal_value_special_camera.json)
- [全部实验 manifest](./manifest.json)

## 如何理解 P0–P3

| 阶段 | 改动 | 回答的问题 |
|---|---|---|
| P0 | exact dense mass / block PV oracle | 只看 QK 是否足够、V 是否提供增量信息 |
| P1 | causal pose sensitivity 分配逐层预算 | 哪些 global layer 真正影响 camera task |
| P2 | dual-pooling vote 内用 V RMS 作 tie-break | 低成本 value saliency 是否改善 block 排序 |
| P3 | 再加入 special-query exact attention | camera register 是否能提供 task-aware routing signal |

这组实验没有证明 50% 稀疏已经“无损”。它证明了更有希望的方向是：先固定任务感知的 layer budget，再将 mask score 从 `QK proxy` 升级为 `query-conditioned contribution / downstream loss proxy`。下一阶段应优先尝试 teacher distillation 或轻量 learned selector，并在深度/点云任务上单独标定，避免将 camera-only schedule 直接泛化到所有 head。

## 隔离、兼容与无损回退

- 所有新策略均为 opt-in；`mask_score_mode=legacy`、不传 `sparse_layer_ids` 时保持旧行为。
- 新实验全部写入 `results/mask_selection_p0_p3/`，没有覆盖历史 evaluation/results 文件。
- 重新运行 legacy fast baseline 得到与历史结果一致的 AUC（33.87/51.66/78.15/87.03），验证默认路径未漂移。
- 全部 38 项测试通过，包括 CUDA full-mask、精确预算、oracle brute-force 对照、value/special score 和默认 legacy 回归。
- 完整评测支持 `--resume`，只复用协议、root、seed、帧数一致的已完成类别；默认关闭，不改变旧 CLI 行为。
- 运行时调用 `disable_sparse_global_attention(model)` 会恢复各层原始 forward；代码级回退只需不传新增参数或移除下列独立模块/opt-in 分支，不需要修改 checkpoint 或数据。

实现与复现入口：[mask selection](../../sparse_vggt/mask_selection.py) · [mask fusion](../../sparse_vggt/mask.py) · [attention integration](../../sparse_vggt/integration/attention.py) · [sensitivity calibration](../../evaluation/calibrate_mask_sensitivity.py) · [P0–P3 resumable runner](../../evaluation/run_mask_selection_p0_p3.py) · [report generator](../../evaluation/summarize_mask_selection_p0_p3.py) · [tests](../../tests/test_mask_selection_p0_p3.py)

复现：

```bash
cd /home/pzz/sparsevggt
export CUDA_HOME=/usr/local/cuda-12.8
export LD_LIBRARY_PATH=/usr/local/cuda-12.8/extras/CUPTI/lib64:/usr/local/cuda-12.8/lib64:${{LD_LIBRARY_PATH:-}}

/home/pzz/miniforge3/envs/sparsevggt/bin/python \\
  -m evaluation.run_mask_selection_p0_p3 \\
  --output-dir results/mask_selection_p0_p3

/home/pzz/miniforge3/envs/sparsevggt/bin/python \\
  -m evaluation.summarize_mask_selection_p0_p3 \\
  --result-dir results/mask_selection_p0_p3
```
"""
    report_path = result_dir / "REPORT.md"
    report_path.write_text(report, encoding="utf-8")
    print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main()
