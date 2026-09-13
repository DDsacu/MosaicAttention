"""Resumable multi-GPU scheduler for the full baseline comparison.

The scheduler only launches on a GPU that is stably empty.  If an unrelated
CUDA process later appears on that GPU, our child is terminated and requeued;
this protects both latency validity and other users' jobs on a shared server.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

from evaluation.common import write_json_atomic
from evaluation.run_baseline_method_comparison import (
    DATASETS,
    DEFAULT_CHECKPOINT,
    DEFAULT_IMAGES,
    DEFAULT_OUTPUT,
    DEFAULT_SCHEDULE,
    METHODS,
    co3d_complete,
    command_env,
    geometry_complete,
    is_latency_complete,
    method_model_args,
    method_runner_prefix,
)


ROOT = Path("/home/pzz/sparsevggt")


@dataclass(frozen=True)
class Job:
    key: str
    command: tuple[str, ...]
    output: Path
    log: Path
    completion_kind: str


@dataclass
class ActiveJob:
    job: Job
    process: subprocess.Popen
    log_handle: object
    started_at: float
    foreign_checks: int = 0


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
    parser.add_argument("--gpu-indices", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--config", default="evaluation/configs/datasets.local.yaml")
    parser.add_argument("--metric-workers", type=int, default=8)
    parser.add_argument("--min-free-mib", type=int, default=23000)
    parser.add_argument("--stable-checks", type=int, default=2)
    parser.add_argument("--poll-seconds", type=int, default=20)
    parser.add_argument("--max-attempts", type=int, default=3)
    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=8,
        help="Maximum number of comparison workers launched at once.",
    )
    parser.add_argument(
        "--allow-shared-gpus",
        action="store_true",
        help=(
            "Allow launch beside existing CUDA processes when min-free-mib is met. "
            "Shared-GPU latency must be treated as provisional."
        ),
    )
    parser.add_argument(
        "--accept-latency-oom",
        action="store_true",
        help="Treat a recorded OOM as a successful terminal boundary result.",
    )
    return parser.parse_args()


def build_jobs(args, methods: tuple[str, ...]) -> list[Job]:
    jobs: list[Job] = []
    latency_dir = args.output_root / "latency"
    multitask_dir = args.output_root / "multitask"
    if args.phase in {"latency", "all"}:
        for method in methods:
            output = latency_dir / f"{method}.json"
            command = (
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
                "--resume",
                "--output",
                str(output),
            )
            jobs.append(Job(f"latency:{method}", command, output, latency_dir / f"{method}.log", "latency"))

    runner_args = SimpleNamespace(checkpoint=args.checkpoint, schedule=args.schedule)
    # Put the large geometry jobs before camera so newly available GPUs begin
    # the longest independent work while a shared-GPU camera run may progress.
    if args.phase in {"multitask", "all"}:
        for dataset in DATASETS:
            for method in methods:
                output = multitask_dir / f"geometry_{dataset}_{method}.json"
                command = (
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
                    *method_model_args(method, runner_args),
                    "--output",
                    str(output),
                    "--resume",
                )
                jobs.append(
                    Job(
                        f"geometry:{dataset}:{method}",
                        command,
                        output,
                        multitask_dir / f"geometry_{dataset}_{method}.log",
                        "geometry",
                    )
                )
        for method in methods:
            output = multitask_dir / f"camera_co3d_{method}.json"
            command = (
                *method_runner_prefix(method, "co3d"),
                "--config",
                args.config,
                "--categories",
                "seen",
                *method_model_args(method, runner_args),
                "--output",
                str(output),
                "--resume",
            )
            jobs.append(
                Job(
                    f"camera:co3d:{method}",
                    command,
                    output,
                    multitask_dir / f"camera_co3d_{method}.log",
                    "camera",
                )
            )
    return jobs


def complete(job: Job, frames: str, *, accept_latency_oom: bool = False) -> bool:
    if job.completion_kind == "latency":
        if is_latency_complete(job.output, frames):
            return True
        if accept_latency_oom and job.output.is_file():
            try:
                payload = json.loads(job.output.read_text(encoding="utf-8"))
                return payload.get("completion", {}).get("terminal_status") == "oom"
            except (OSError, TypeError, ValueError, json.JSONDecodeError):
                return False
        return False
    if job.completion_kind == "camera":
        return co3d_complete(job.output)
    return geometry_complete(job.output)


def gpu_status(index: int) -> tuple[int, set[int]]:
    memory = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            str(index),
            "--query-gpu=memory.free",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    apps = subprocess.run(
        [
            "nvidia-smi",
            "-i",
            str(index),
            "--query-compute-apps=pid",
            "--format=csv,noheader,nounits",
        ],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    pids = {int(line.strip()) for line in apps.stdout.splitlines() if line.strip()}
    return int(memory.stdout.strip()), pids


def process_command_lines() -> str:
    result = subprocess.run(
        ["ps", "-eo", "args="],
        check=True,
        text=True,
        stdout=subprocess.PIPE,
    )
    return result.stdout


def summarize(args, methods: tuple[str, ...]) -> None:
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
        cwd=ROOT,
        env=command_env(),
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )


def main() -> None:
    args = parse_args()
    if args.max_concurrent < 1:
        raise ValueError("max-concurrent must be positive")
    args.output_root = args.output_root.expanduser().resolve()
    args.output_root.mkdir(parents=True, exist_ok=True)
    lock_handle = (args.output_root / "multigpu_scheduler.lock").open("w", encoding="utf-8")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as error:
        raise RuntimeError("Another comparison scheduler already holds the lock") from error
    lock_handle.write(str(os.getpid()))
    lock_handle.flush()
    methods = tuple(value.strip() for value in args.methods.split(",") if value.strip())
    unknown = set(methods) - set(METHODS)
    if unknown:
        raise ValueError(f"Unknown methods: {sorted(unknown)}")
    gpu_indices = tuple(int(value) for value in args.gpu_indices.split(",") if value.strip())
    jobs = build_jobs(args, methods)
    attempts = {job.key: 0 for job in jobs}
    active: dict[int, ActiveJob] = {}
    stable_free = {index: 0 for index in gpu_indices}
    state_path = args.output_root / "multigpu_state.json"

    while True:
        completed = {
            job.key
            for job in jobs
            if complete(job, args.frames, accept_latency_oom=args.accept_latency_oom)
        }
        active_keys = {row.job.key for row in active.values()}
        process_lines = process_command_lines()
        externally_running = {
            job.key
            for job in jobs
            if (
                str(job.output) in process_lines
                or str(job.output.relative_to(ROOT)) in process_lines
            )
            and job.key not in active_keys
        }

        for gpu, row in list(active.items()):
            return_code = row.process.poll()
            if return_code is not None:
                row.log_handle.write(
                    f"\nScheduler observed worker exit code={return_code}\n"
                )
                row.log_handle.flush()
                del active[gpu]
                externally_preempted = args.allow_shared_gpus and return_code == -15
                if externally_preempted:
                    row.log_handle.write(
                        "Scheduler will retry external SIGTERM without consuming "
                        "the failure budget.\n"
                    )
                    row.log_handle.flush()
                elif return_code or not complete(
                    row.job,
                    args.frames,
                    accept_latency_oom=args.accept_latency_oom,
                ):
                    attempts[row.job.key] += 1
                row.log_handle.close()
                summarize(args, methods)
                continue
            _, pids = gpu_status(gpu)
            foreign = pids - {row.process.pid}
            row.foreign_checks = row.foreign_checks + 1 if foreign else 0
            if not args.allow_shared_gpus and row.foreign_checks >= 2:
                row.log_handle.write(
                    f"\nScheduler requeue: foreign CUDA processes appeared: {sorted(foreign)}\n"
                )
                row.log_handle.flush()
                row.process.terminate()
                try:
                    row.process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    row.process.kill()
                    row.process.wait()
                row.log_handle.close()
                attempts[row.job.key] += 1
                del active[gpu]

        completed = {
            job.key
            for job in jobs
            if complete(job, args.frames, accept_latency_oom=args.accept_latency_oom)
        }
        failed = {key for key, count in attempts.items() if count >= args.max_attempts}
        if len(completed | failed) == len(jobs):
            summarize(args, methods)
            write_json_atomic(
                state_path,
                {
                    "completed": sorted(completed),
                    "failed": sorted(failed),
                    "attempts": attempts,
                    "active": {},
                    "finished": True,
                },
            )
            if failed:
                raise RuntimeError(f"Jobs failed after retries: {sorted(failed)}")
            return

        for gpu in gpu_indices:
            if len(active) >= args.max_concurrent:
                break
            if gpu in active:
                continue
            free_mib, pids = gpu_status(gpu)
            can_share = args.allow_shared_gpus or not pids
            stable_free[gpu] = (
                stable_free[gpu] + 1
                if can_share and free_mib >= args.min_free_mib
                else 0
            )
            if stable_free[gpu] < args.stable_checks:
                continue
            pending = [
                job
                for job in jobs
                if job.key not in completed
                and job.key not in failed
                and job.key not in active_keys
                and job.key not in externally_running
            ]
            if not pending:
                continue
            job = pending[0]
            job.log.parent.mkdir(parents=True, exist_ok=True)
            log_handle = job.log.open("a", encoding="utf-8")
            log_handle.write(
                f"\nScheduler launch {time.strftime('%F %T')} physical_gpu={gpu} "
                f"attempt={attempts[job.key] + 1}\n{' '.join(job.command)}\n"
            )
            log_handle.flush()
            env = command_env()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            process = subprocess.Popen(
                job.command,
                cwd=ROOT,
                env=env,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            active[gpu] = ActiveJob(job, process, log_handle, time.time())
            active_keys.add(job.key)
            stable_free[gpu] = 0

        write_json_atomic(
            state_path,
            {
                "completed": sorted(completed),
                "failed": sorted(failed),
                "attempts": attempts,
                "externally_running": sorted(externally_running),
                "active": {
                    str(gpu): {
                        "job": row.job.key,
                        "pid": row.process.pid,
                        "started_at": row.started_at,
                    }
                    for gpu, row in active.items()
                },
                "finished": False,
                "allow_shared_gpus": args.allow_shared_gpus,
                "max_concurrent": args.max_concurrent,
            },
        )
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
