"""Run the isolated P0--P3 mask-selection experiment suite end to end.

The script is resumable: a result with a finite summary is reused unless
``--force`` is supplied.  It never overwrites historical SparseVGGT results;
all generated artifacts live below the requested output directory.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from evaluation.common import write_json_atomic


DISJOINT_CATEGORIES = "ball,book,couch,frisbee,hotdog,kite,remote,sandwich,skateboard,suitcase"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir", type=Path, default=Path("results/mask_selection_p0_p3")
    )
    parser.add_argument(
        "--sample-root", type=Path, default=Path("/home/pzz/data/CO3Dv2_sample")
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--skip-full", action="store_true")
    return parser.parse_args()


def _valid_result(path: Path, *, expected_categories: int) -> bool:
    if not path.is_file():
        return False
    try:
        summary = json.loads(path.read_text(encoding="utf-8")).get("summary", {})
        return int(summary.get("num_categories", 0)) == expected_categories and all(
            summary.get(f"mean_category_auc@{threshold}") is not None
            for threshold in (3, 5, 15, 30)
        )
    except (OSError, ValueError, TypeError):
        return False


def _run(
    command: list[str],
    *,
    result: Path | None,
    force: bool,
    expected_categories: int | None = None,
) -> None:
    if (
        result is not None
        and expected_categories is not None
        and not force
        and _valid_result(result, expected_categories=expected_categories)
    ):
        print(f"[reuse] {result}", flush=True)
        return
    print("[run] " + " ".join(command), flush=True)
    subprocess.run(command, check=True, env=os.environ.copy())


def _evaluate_command(output: Path, common: list[str], extra: list[str]) -> list[str]:
    return [
        sys.executable,
        "-m",
        "evaluation.evaluate_co3d",
        *common,
        *extra,
        "--output",
        str(output),
    ]


def _summary(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))["summary"]


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    p0_dir = output_dir / "p0_oracle"
    fast_dir = output_dir / "fast"
    full_dir = output_dir / "full"
    for directory in (output_dir, p0_dir, fast_dir, full_dir):
        directory.mkdir(parents=True, exist_ok=True)

    profile = output_dir / "p1_causal_sensitivity_profile.json"
    schedule = output_dir / "p1_causal_schedule_50.json"
    if args.force or not profile.is_file() or not schedule.is_file():
        _run(
            [
                sys.executable,
                "-m",
                "evaluation.calibrate_mask_sensitivity",
                "--sample-root",
                str(args.sample_root),
                "--seed",
                str(args.seed),
                "--output",
                str(profile),
                "--schedule-output",
                str(schedule),
            ],
            result=None,
            force=args.force,
        )
    ratios = json.loads(schedule.read_text(encoding="utf-8"))["ratios"]
    ratio_csv = ",".join(f"{float(value):.12g}" for value in ratios)
    uniform_csv = ",".join(["0.5"] * 24)

    base = ["--dtype", "float16", "--seed", str(args.seed), "--num-frames", "10"]
    p0_common = [
        *base,
        "--sample-root",
        str(args.sample_root),
        "--categories",
        DISJOINT_CATEGORIES,
        "--min-num-images",
        "10",
        "--max-sequences",
        "1",
    ]
    p0_experiments = {
        "dense": ["--attention", "dense"],
        "legacy_dual": [
            "--attention", "sparse", "--sparse-backend", "int8_fp16_sparse",
            "--sparse-ratio", "0.5", "--layer-sparse-ratios", uniform_csv,
            "--pool-mode", "dual_budget", "--mask-score-mode", "legacy",
        ],
        "oracle_mass": [
            "--attention", "sparse", "--sparse-backend", "int8_fp16_sparse",
            "--sparse-ratio", "0.5", "--layer-sparse-ratios", uniform_csv,
            "--pool-mode", "avg", "--mask-score-mode", "oracle_mass",
        ],
        "oracle_pv": [
            "--attention", "sparse", "--sparse-backend", "int8_fp16_sparse",
            "--sparse-ratio", "0.5", "--layer-sparse-ratios", uniform_csv,
            "--pool-mode", "avg", "--mask-score-mode", "oracle_pv",
        ],
    }
    for name, extra in p0_experiments.items():
        path = p0_dir / f"{name}.json"
        _run(
            _evaluate_command(path, p0_common, extra),
            result=path,
            force=args.force,
            expected_categories=10,
        )

    concentration_profile = Path(
        "results/layerwise_concentration_stage2/co3d_sample_pooled_qk_profile.json"
    ).resolve()
    fast_common = [*base, "--fast-eval"]
    shared_sparse = [
        "--attention", "sparse", "--sparse-backend", "int8_fp16_sparse",
        "--sparse-ratio", "0.5", "--pool-mode", "dual_budget", "--task-policy", "none",
    ]
    fast_experiments = {
        "baseline_concentration_dual": [
            *shared_sparse,
            "--layer-sparsity-profile", str(concentration_profile),
            "--layer-sparsity-min", "0.3", "--layer-sparsity-max", "0.7",
            "--layer-sparsity-amplitude", "0.2", "--mask-score-mode", "legacy",
        ],
        "p1_causal_dual": [
            *shared_sparse, "--layer-sparse-ratios", ratio_csv,
            "--mask-score-mode", "legacy",
        ],
        "p2_causal_value": [
            *shared_sparse, "--layer-sparse-ratios", ratio_csv,
            "--mask-score-mode", "value", "--value-score-weight", "1.0",
        ],
        "p3_causal_value_special_all": [
            *shared_sparse, "--layer-sparse-ratios", ratio_csv,
            "--mask-score-mode", "value_special", "--value-score-weight", "1.0",
            "--special-score-weight", "1.0", "--special-score-tokens", "all",
        ],
        "p3_causal_value_special_camera": [
            *shared_sparse, "--layer-sparse-ratios", ratio_csv,
            "--mask-score-mode", "value_special", "--value-score-weight", "1.0",
            "--special-score-weight", "1.0", "--special-score-tokens", "camera",
        ],
    }
    for name, extra in fast_experiments.items():
        path = fast_dir / f"{name}.json"
        _run(
            _evaluate_command(path, fast_common, extra),
            result=path,
            force=args.force,
            expected_categories=41,
        )

    p3_candidates = (
        "p3_causal_value_special_all",
        "p3_causal_value_special_camera",
    )
    selected_p3 = max(
        p3_candidates,
        key=lambda name: (
            _summary(fast_dir / f"{name}.json")["mean_category_auc@15"],
            _summary(fast_dir / f"{name}.json")["mean_category_auc@5"],
        ),
    )

    full_experiments = {
        "p1_causal_dual": fast_experiments["p1_causal_dual"],
        "p2_causal_value": fast_experiments["p2_causal_value"],
        selected_p3: fast_experiments[selected_p3],
    }
    if not args.skip_full:
        for name, extra in full_experiments.items():
            path = full_dir / f"{name}.json"
            _run(
                _evaluate_command(path, [*base, "--resume"], extra),
                result=path,
                force=args.force,
                expected_categories=41,
            )

    manifest = {
        "schema_version": 1,
        "experiment": "P0--P3 mask selection",
        "seed": args.seed,
        "sparsity": 0.5,
        "p0": {name: str((p0_dir / f"{name}.json").resolve()) for name in p0_experiments},
        "calibration_profile": str(profile),
        "causal_schedule": str(schedule),
        "fast": {name: str((fast_dir / f"{name}.json").resolve()) for name in fast_experiments},
        "selected_p3": selected_p3,
        "full": {name: str((full_dir / f"{name}.json").resolve()) for name in full_experiments},
    }
    write_json_atomic(output_dir / "manifest.json", manifest)
    print(f"Saved manifest: {(output_dir / 'manifest.json').resolve()}")


if __name__ == "__main__":
    main()
