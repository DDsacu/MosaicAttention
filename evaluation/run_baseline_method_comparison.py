"""Automate Sparse-VGGT, FastVGGT, current-best and dense comparisons.

The driver is resumable and runs one GPU process at a time.  It waits for an
exclusive-enough GPU before each process, preventing the latency sweep from
silently mixing with an unrelated workload.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path

from evaluation.common import write_json_atomic


ROOT = Path("/home/pzz/sparsevggt")
DEFAULT_OUTPUT = ROOT / "results/baseline_method_comparison"
DEFAULT_CHECKPOINT = Path(
    "/home/pzz/.cache/huggingface/hub/models--facebook--VGGT-1B/"
    "snapshots/860abec7937da0a4c03c41d3c269c366e82abdf9"
)
DEFAULT_SCHEDULE = ROOT / "results/mask_selection_p0_p3/p1_causal_schedule_50.json"
DEFAULT_IMAGES = Path(
    "/home/pzz/data/CO3Dv2_sample/wineglass/"
    "589_88409_176220/images"
)
METHODS = ("dense_vggt", "sparse_vggt", "fast_vggt", "ours")
DATASETS = ("seven_scenes", "nrgbd", "dtu")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("latency", "multitask", "all"), default="all")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--schedule", type=Path, default=DEFAULT_SCHEDULE)
    parser.add_argument("--images-dir", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--frames", default="4,8,16,32,64")
    parser.add_argument("--latency-warmup", type=int, default=2)
    parser.add_argument("--latency-runs", type=int, default=5)
    parser.add_argument("--methods", default=",".join(METHODS))
    parser.add_argument("--config", default="evaluation/configs/datasets.local.yaml")
    parser.add_argument("--metric-workers", type=int, default=8)
    parser.add_argument("--min-free-mib", type=int, default=22000)
    parser.add_argument("--gpu-poll-seconds", type=int, default=30)
    parser.add_argument("--no-wait-for-gpu", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def command_env() -> dict[str, str]:
    env = os.environ.copy()
    cuda_home = "/usr/local/cuda-12.8"
    cupti = f"{cuda_home}/extras/CUPTI/lib64"
    cuda_lib = f"{cuda_home}/lib64"
    old_ld = env.get("LD_LIBRARY_PATH", "")
    env["CUDA_HOME"] = cuda_home
    env["LD_LIBRARY_PATH"] = ":".join(
        value for value in (cupti, cuda_lib, old_ld) if value
    )
    env["HF_HUB_OFFLINE"] = "1"
    env["PYTHONPATH"] = str(ROOT)
    return env


def gpu_status() -> tuple[int, list[str]]:
    query = subprocess.run(
        [
            "nvidia-smi",
            "--query-gpu=memory.free",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    free_mib = int(query.stdout.strip().splitlines()[0])
    apps = subprocess.run(
        [
            "nvidia-smi",
            "--query-compute-apps=pid,process_name,used_memory",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    rows = [line.strip() for line in apps.stdout.splitlines() if line.strip()]
    return free_mib, rows


def wait_for_gpu(args) -> None:
    while True:
        free_mib, apps = gpu_status()
        if free_mib >= args.min_free_mib and not apps:
            print(f"GPU gate PASS: free={free_mib} MiB, compute_apps=0", flush=True)
            return
        message = f"GPU gate WAIT: free={free_mib} MiB, apps={apps}"
        if args.no_wait_for_gpu:
            raise RuntimeError(message)
        print(message, flush=True)
        time.sleep(args.gpu_poll_seconds)


def run_logged(command: list[str], log_path: Path, args) -> None:
    if not args.no_wait_for_gpu:
        wait_for_gpu(args)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"RUN: {shlex.join(command)}", flush=True)
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\nRUN: {shlex.join(command)}\n")
        log.flush()
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=command_env(),
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        return_code = process.wait()
    if return_code:
        raise subprocess.CalledProcessError(return_code, command)


def layer_ratios(schedule_path: Path) -> str:
    payload = json.loads(schedule_path.read_text(encoding="utf-8"))
    ratios = payload.get("ratios")
    if not isinstance(ratios, list) or len(ratios) != 24:
        raise ValueError(f"Expected 24 ratios in {schedule_path}")
    return ",".join(str(float(value)) for value in ratios)


def is_latency_complete(path: Path, requested_frames: str) -> bool:
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001
        return False
    expected = len(requested_frames.split(","))
    return payload.get("completion", {}).get("completed_points") == expected


def run_latency(args, methods: tuple[str, ...], manifest: dict) -> None:
    output_dir = args.output_root / "latency"
    for method in methods:
        output = output_dir / f"{method}.json"
        if not args.force and is_latency_complete(output, args.frames):
            print(f"SKIP complete latency: {output}", flush=True)
            manifest["jobs"][f"latency:{method}"] = "complete"
            continue
        command = [
            sys.executable,
            "-m",
            "evaluation.benchmark_method_e2e",
            "--method",
            method,
            "--images-dir",
            str(args.images_dir),
            "--frames",
            args.frames,
            "--checkpoint",
            str(args.checkpoint),
            "--schedule",
            str(args.schedule),
            "--warmup",
            str(args.latency_warmup),
            "--runs",
            str(args.latency_runs),
            "--output",
            str(output),
        ]
        run_logged(command, output_dir / f"{method}.log", args)
        manifest["jobs"][f"latency:{method}"] = "complete"
        write_json_atomic(args.output_root / "completion.json", manifest)


def method_runner_prefix(method: str, target: str) -> list[str]:
    if method in {"sparse_vggt", "fast_vggt"}:
        return [
            sys.executable,
            "-m",
            "evaluation.run_external_baseline",
            "--method",
            method,
            "--target",
            target,
        ]
    module = {
        "co3d": "evaluation.evaluate_co3d",
        "geometry": "evaluation.evaluate_geometry",
    }[target]
    return [sys.executable, "-m", module]


def method_model_args(method: str, args) -> list[str]:
    common = ["--checkpoint", str(args.checkpoint)]
    if method == "dense_vggt":
        return [*common, "--attention", "dense", "--dtype", "float16"]
    if method == "sparse_vggt":
        return [
            *common,
            "--attention",
            "sparse",
            "--dtype",
            "float16",
            "--sparse-ratio",
            "0.5",
            "--cdf-threshold",
            "0.7",
            "--sparse-backend",
            "int8_fp16_sparse",
            "--pool-mode",
            "avg",
        ]
    if method == "fast_vggt":
        return [*common, "--attention", "dense", "--dtype", "bfloat16"]
    return [
        *common,
        "--attention",
        "sparse",
        "--dtype",
        "float16",
        "--sparse-ratio",
        "0.5",
        "--layer-sparse-ratios",
        layer_ratios(args.schedule),
        "--sparse-backend",
        "int8_fp16_sparse",
        "--pool-mode",
        "dual_budget",
        "--selection-scope",
        "all_heads_global_safe",
        "--token-layout",
        "frame_major_1d",
    ]


def co3d_complete(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        sequences = sum(
            len(category.get("sequences", {}))
            for category in payload.get("categories", {}).values()
        )
        return (
            payload.get("summary", {}).get("num_categories") == 41
            and sequences == 2080
            and not payload.get("skipped")
        )
    except Exception:  # noqa: BLE001
        return False


def geometry_complete(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return bool(payload.get("scenes")) and not payload.get("failures")
    except Exception:  # noqa: BLE001
        return False


def run_multitask(args, methods: tuple[str, ...], manifest: dict) -> None:
    output_dir = args.output_root / "multitask"
    for method in methods:
        camera_output = output_dir / f"camera_co3d_{method}.json"
        camera_key = f"multitask:camera:co3d:{method}"
        if not args.force and co3d_complete(camera_output):
            print(f"SKIP complete CO3D: {camera_output}", flush=True)
            manifest["jobs"][camera_key] = "complete"
        else:
            command = [
                *method_runner_prefix(method, "co3d"),
                "--config",
                args.config,
                "--categories",
                "seen",
                *method_model_args(method, args),
                "--output",
                str(camera_output),
                "--resume",
            ]
            run_logged(command, output_dir / f"camera_co3d_{method}.log", args)
            if not co3d_complete(camera_output):
                raise RuntimeError(f"CO3D completion gate failed: {camera_output}")
            manifest["jobs"][camera_key] = "complete"
            write_json_atomic(args.output_root / "completion.json", manifest)

        for dataset in DATASETS:
            geometry_output = output_dir / f"geometry_{dataset}_{method}.json"
            geometry_key = f"multitask:geometry:{dataset}:{method}"
            if not args.force and geometry_complete(geometry_output):
                print(f"SKIP complete geometry: {geometry_output}", flush=True)
                manifest["jobs"][geometry_key] = "complete"
                continue
            command = [
                *method_runner_prefix(method, "geometry"),
                "--config",
                args.config,
                "--dataset",
                dataset,
                "--max-frames",
                "0",
                "--max-scenes",
                "0",
                "--max-metric-points",
                "0",
                "--metric-workers",
                str(args.metric_workers),
                *method_model_args(method, args),
                "--output",
                str(geometry_output),
                "--resume",
            ]
            run_logged(
                command,
                output_dir / f"geometry_{dataset}_{method}.log",
                args,
            )
            if not geometry_complete(geometry_output):
                raise RuntimeError(
                    f"Geometry completion gate failed: {geometry_output}"
                )
            manifest["jobs"][geometry_key] = "complete"
            write_json_atomic(args.output_root / "completion.json", manifest)


def main() -> None:
    args = parse_args()
    methods = tuple(value.strip() for value in args.methods.split(",") if value.strip())
    unknown = sorted(set(methods) - set(METHODS))
    if unknown:
        raise ValueError(f"Unknown methods: {unknown}")
    args.output_root = args.output_root.expanduser().resolve()
    args.output_root.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_root / "completion.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest = {
            "schema_version": 1,
            "phase": args.phase,
            "methods": list(methods),
            "frames": args.frames,
            "checkpoint": str(args.checkpoint.resolve()),
            "schedule": str(args.schedule.resolve()),
            "jobs": {},
        }
    write_json_atomic(manifest_path, manifest)

    if args.phase in {"latency", "all"}:
        run_latency(args, methods, manifest)
    if args.phase in {"multitask", "all"}:
        run_multitask(args, methods, manifest)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "evaluation.summarize_baseline_method_comparison",
            "--root",
            str(args.output_root),
            "--methods",
            ",".join(methods),
        ],
        check=True,
        cwd=ROOT,
        env=command_env(),
    )
    manifest["all_requested_jobs_complete"] = all(
        value == "complete" for value in manifest["jobs"].values()
    )
    write_json_atomic(manifest_path, manifest)
    print(f"All requested jobs completed. Manifest: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
