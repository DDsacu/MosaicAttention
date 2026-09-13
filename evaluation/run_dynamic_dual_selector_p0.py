"""Run the staged dynamic Dual-selector P0 experiment with one command."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


FIT_FULL = (
    "banana,baseballbat,broccoli,car,handbag,kite,"
    "apple,ball,bicycle,bottle,carrot,chair,donut,hairdryer,hydrant,mouse,parkingmeter"
)
META_FULL = "suitcase,toyplane,umbrella,plant,sandwich,toilet,toytrain,wineglass"
VALIDATION_FULL = (
    "motorcycle,bench,cake,couch,keyboard,skateboard,teddybear,toytruck,"
    "backpack,baseballglove,book,bowl,cellphone,cup,frisbee,hotdog,laptop,"
    "orange,pizza,remote,toaster,toybus,vase"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("smoke", "full", "all"), default="all")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--sample-root", type=Path, default=Path("/home/pzz/data/CO3Dv2_sample"))
    parser.add_argument("--anemoi-root", type=Path, default=Path("/home/pzz/anemoi-sparsevggt"))
    parser.add_argument("--output-dir", type=Path, default=Path("results/dynamic_dual_selector_p0"))
    parser.add_argument("--num-frames", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args()


def _run(args: argparse.Namespace, stage: str) -> None:
    if stage == "smoke":
        fit = "banana,baseballbat,apple"
        meta = "suitcase,plant"
        validation = "motorcycle,bench,backpack"
        layers = "12,14"
        max_blocks = "256"
    else:
        fit = FIT_FULL
        meta = META_FULL
        validation = VALIDATION_FULL
        layers = "12,13,14,15"
        max_blocks = "1024"
    output = args.output_dir / f"{stage}.json"
    log = args.output_dir / f"{stage}.log"
    command = [
        args.python,
        "-m",
        "evaluation.analyze_dynamic_dual_selector",
        "--sample-root",
        str(args.sample_root),
        "--anemoi-root",
        str(args.anemoi_root),
        "--fit-categories",
        fit,
        "--meta-categories",
        meta,
        "--validation-categories",
        validation,
        "--layers",
        layers,
        "--num-frames",
        str(args.num_frames),
        "--max-fit-blocks",
        max_blocks,
        "--seed",
        str(args.seed),
        "--output",
        str(output),
    ]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print("[dynamic-run] " + " ".join(command), flush=True)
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
        raise SystemExit(f"{stage} failed with exit code {return_code}; see {log}")
    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError(f"{stage} returned success but did not write {output}")


def main() -> None:
    args = parse_args()
    stages = ("smoke", "full") if args.stage == "all" else (args.stage,)
    for stage in stages:
        _run(args, stage)


if __name__ == "__main__":
    main()
