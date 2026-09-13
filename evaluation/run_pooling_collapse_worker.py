"""Run one pooling column of the multi-task 80%/90% collapse matrix."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

METHODS = {"avg": "avg", "max": "max", "dual": "dual_budget"}
GEOMETRY_DATASETS = ("seven_scenes", "nrgbd", "dtu")


def run(command: list[str]) -> None:
    print("+", " ".join(command), flush=True)
    subprocess.run(command, check=True)


def geometry_command(
    *,
    dataset: str,
    output: Path,
    attention: str,
    pool_mode: str | None = None,
    sparse_ratio: float | None = None,
) -> list[str]:
    command = [
        sys.executable,
        "-m",
        "evaluation.evaluate_geometry",
        "--dataset",
        dataset,
        "--attention",
        attention,
        "--max-frames",
        "10",
        "--max-metric-points",
        "50000",
        "--skip-normal-metrics",
        "--metric-workers",
        "4",
        "--seed",
        "42",
        "--output",
        str(output),
        "--resume",
    ]
    if dataset == "dtu":
        command.extend(("--dtype", "float32"))
    if attention == "sparse":
        assert pool_mode is not None and sparse_ratio is not None
        command.extend(
            (
                "--sparse-backend",
                "fp16_sparse",
                "--pool-mode",
                pool_mode,
                "--sparse-ratio",
                str(sparse_ratio),
                "--selection-scope",
                "row",
                "--task-policy",
                "none",
                "--token-layout",
                "frame_major_1d",
            )
        )
    return command


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=tuple(METHODS), required=True)
    parser.add_argument("--dense-dataset", choices=GEOMETRY_DATASETS, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evaluation/outputs/pooling_collapse_multitask_80_90"),
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pool_mode = METHODS[args.method]

    run(
        geometry_command(
            dataset=args.dense_dataset,
            output=args.output_dir / f"geometry_{args.dense_dataset}_dense.json",
            attention="dense",
        )
    )

    for sparsity, suffix in ((0.8, "s80"), (0.9, "s90")):
        run(
            [
                sys.executable,
                "-m",
                "evaluation.evaluate_co3d",
                "--attention",
                "sparse",
                "--sparse-backend",
                "fp16_sparse",
                "--pool-mode",
                pool_mode,
                "--sparse-ratio",
                str(sparsity),
                "--selection-scope",
                "row",
                "--task-policy",
                "none",
                "--token-layout",
                "frame_major_1d",
                "--categories",
                "seen",
                "--num-frames",
                "10",
                "--seed",
                "0",
                "--output",
                str(args.output_dir / f"camera_co3d_{args.method}_{suffix}.json"),
                "--resume",
            ]
        )
        run(
            [
                sys.executable,
                "-m",
                "evaluation.evaluate_re10k",
                "--attention",
                "sparse",
                "--sparse-backend",
                "fp16_sparse",
                "--pool-mode",
                pool_mode,
                "--sparse-ratio",
                str(sparsity),
                "--selection-scope",
                "row",
                "--task-policy",
                "none",
                "--token-layout",
                "frame_major_1d",
                "--num-frames",
                "10",
                "--seed",
                "0",
                "--output",
                str(args.output_dir / f"camera_re10k_{args.method}_{suffix}.json"),
                "--resume",
            ]
        )
        for dataset in GEOMETRY_DATASETS:
            run(
                geometry_command(
                    dataset=dataset,
                    output=args.output_dir
                    / f"geometry_{dataset}_{args.method}_{suffix}.json",
                    attention="sparse",
                    pool_mode=pool_mode,
                    sparse_ratio=sparsity,
                )
            )
    print(f"Worker {args.method} complete", flush=True)


if __name__ == "__main__":
    main()
