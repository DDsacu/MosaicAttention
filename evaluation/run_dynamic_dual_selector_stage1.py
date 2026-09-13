"""Run opt-in multi-frame distribution gates for the Dynamic Dual selector.

Each leave-one-frame-count-out (LOFO) fold fits and meta-selects only on the
remaining frame counts, then evaluates the held-out count.  This runner never
patches the production attention path; it only orchestrates the diagnostic
``analyze_dynamic_dual_selector`` entrypoint and validates its artifacts.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

from evaluation.run_dynamic_dual_selector_p0 import (
    FIT_FULL,
    META_FULL,
    VALIDATION_FULL,
)


DEFAULT_FRAMES = (4, 8, 10, 16, 32)


def _parse_frames(value: str) -> tuple[int, ...]:
    frames = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not frames or any(item <= 0 for item in frames) or len(set(frames)) != len(frames):
        raise ValueError("--frames must contain unique positive integers")
    return frames


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "lofo", "all"), default="all")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument(
        "--sample-root", type=Path, default=Path("/home/pzz/data/CO3Dv2_sample")
    )
    parser.add_argument(
        "--anemoi-root", type=Path, default=Path("/home/pzz/anemoi-sparsevggt")
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("results/dynamic_dual_selector_p0/stage1_multiframe"),
    )
    parser.add_argument(
        "--frames", default=",".join(str(value) for value in DEFAULT_FRAMES)
    )
    parser.add_argument(
        "--held-out-frames",
        default=None,
        help="Optional subset of --frames to evaluate as LOFO folds.",
    )
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def _run_command(command: list[str], *, output: Path, log: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    print("[dynamic-stage1] " + " ".join(command), flush=True)
    with log.open("w", encoding="utf-8") as handle:
        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=os.environ.copy(),
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            handle.write(line)
            handle.flush()
        return_code = process.wait()
    if return_code:
        raise RuntimeError(f"experiment failed with exit code {return_code}; see {log}")
    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError(f"experiment returned success without non-empty {output}")
    payload = json.loads(output.read_text(encoding="utf-8"))
    if not payload.get("validation_samples"):
        raise RuntimeError(f"experiment wrote {output} without validation samples")


def _base_command(args: argparse.Namespace) -> list[str]:
    return [
        args.python,
        "-m",
        "evaluation.analyze_dynamic_dual_selector",
        "--sample-root",
        str(args.sample_root),
        "--anemoi-root",
        str(args.anemoi_root),
        "--seed",
        str(args.seed),
        "--fit-cache-dir",
        str(args.output_dir / "fit_cache"),
    ]


def _smoke(args: argparse.Namespace) -> None:
    output = args.output_dir / "smoke_f4_f8_to_f10.json"
    command = _base_command(args) + [
        "--fit-categories",
        "banana,baseballbat,apple",
        "--meta-categories",
        "suitcase,plant",
        "--validation-categories",
        "motorcycle,bench,backpack",
        "--fit-frames",
        "4,8",
        "--meta-frames",
        "4,8",
        "--validation-frames",
        "10",
        "--layers",
        "12,14",
        "--max-fit-blocks",
        "256",
        "--output",
        str(output),
    ]
    _run_command(command, output=output, log=output.with_suffix(".log"))


def _lofo(args: argparse.Namespace) -> None:
    frames = _parse_frames(args.frames)
    held_out = frames if args.held_out_frames is None else _parse_frames(args.held_out_frames)
    if any(value not in frames for value in held_out):
        raise ValueError("--held-out-frames must be a subset of --frames")
    if len(frames) < 2:
        raise ValueError("LOFO requires at least two frame counts")
    for validation_frame in held_out:
        train_frames = tuple(value for value in frames if value != validation_frame)
        output = args.output_dir / f"lofo_f{validation_frame}.json"
        command = _base_command(args) + [
            "--fit-categories",
            FIT_FULL,
            "--meta-categories",
            META_FULL,
            "--validation-categories",
            VALIDATION_FULL,
            "--fit-frames",
            ",".join(str(value) for value in train_frames),
            "--meta-frames",
            ",".join(str(value) for value in train_frames),
            "--validation-frames",
            str(validation_frame),
            "--layers",
            "12,13,14,15",
            "--max-fit-blocks",
            "1024",
            "--output",
            str(output),
        ]
        _run_command(command, output=output, log=output.with_suffix(".log"))


def main() -> None:
    args = parse_args()
    if args.stage in ("smoke", "all"):
        _smoke(args)
    if args.stage in ("lofo", "all"):
        _lofo(args)


if __name__ == "__main__":
    main()
