"""Extract timestamp-named RealEstate10K frames with yt-dlp and ffmpeg.

Only the requested Fast3R split and sampled evaluation timestamps are fetched.
Unavailable/deleted YouTube videos are logged and skipped.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import shutil
import subprocess
from pathlib import Path

from tqdm import tqdm

from evaluation.common import stable_rng, write_json_atomic


def run(command: list[str]) -> None:
    subprocess.run(command, check=True)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--metadata-test", type=Path, required=True)
    parser.add_argument("--frames-test", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--num-frames", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument(
        "--report", type=Path, default=Path("evaluation/outputs/re10k_download.json")
    )
    return parser.parse_args()


def resolve_video_url(source_url: str) -> str:
    urls = subprocess.check_output(
        [
            "yt-dlp",
            "--no-playlist",
            "--format",
            "best[height<=480][ext=mp4]/best[height<=480]/worst[ext=mp4]",
            "--get-url",
            source_url,
        ],
        text=True,
    ).splitlines()
    if not urls:
        raise RuntimeError("yt-dlp produced no direct video URL")
    return urls[0].strip()


def extract_scene(
    scene_name: str,
    metadata_test: Path,
    frames_test: Path,
    num_frames: int,
    seed: int,
    retries: int,
) -> tuple[str, list[str] | None, str | None]:
    metadata_path = metadata_test / f"{scene_name}.txt"
    if not metadata_path.is_file():
        return scene_name, None, "metadata missing"
    lines = metadata_path.read_text(encoding="utf-8").splitlines()
    candidates = [line.split()[0] for line in lines[1:] if len(line.split()) >= 19]
    if len(candidates) < num_frames:
        return scene_name, None, "too few metadata frames"
    timestamps = stable_rng(seed, scene_name).sample(candidates, num_frames)
    timestamps.sort(key=int)
    output_dir = frames_test / scene_name
    output_dir.mkdir(parents=True, exist_ok=True)
    missing = [ts for ts in timestamps if not (output_dir / f"{ts}.jpg").is_file()]
    if not missing:
        return scene_name, timestamps, None

    # The proxy frequently truncates ffmpeg's remote random seeks. yt-dlp's
    # chunked retries are slower but reliable; only the final JPEGs are retained.
    video_path = output_dir / f".video-{scene_name}.mp4"
    last_error: Exception | None = None
    try:
        for _ in range(retries):
            try:
                run(
                    [
                        "yt-dlp",
                        "--no-playlist",
                        "--quiet",
                        "--no-warnings",
                        "--format",
                        "best[height<=480][ext=mp4]/best[height<=480]/worst[ext=mp4]",
                        "--http-chunk-size",
                        "5M",
                        "--retries",
                        "20",
                        "--fragment-retries",
                        "20",
                        "--retry-sleep",
                        "http:linear=1::5",
                        "--output",
                        str(video_path),
                        lines[0].strip(),
                    ]
                )
                for timestamp in missing:
                    output_path = output_dir / f"{timestamp}.jpg"
                    partial_path = output_dir / f"{timestamp}.part.jpg"
                    run(
                        [
                            "ffmpeg",
                            "-loglevel",
                            "error",
                            "-ss",
                            f"{int(timestamp) / 1_000_000:.6f}",
                            "-i",
                            str(video_path),
                            "-frames:v",
                            "1",
                            "-q:v",
                            "2",
                            "-y",
                            str(partial_path),
                        ]
                    )
                    if not partial_path.is_file() or partial_path.stat().st_size == 0:
                        raise RuntimeError(f"empty extracted frame: {timestamp}")
                    partial_path.replace(output_path)
                return scene_name, timestamps, None
            except Exception as error:  # noqa: BLE001
                last_error = error
                video_path.unlink(missing_ok=True)
        assert last_error is not None
        return scene_name, None, f"{type(last_error).__name__}: {last_error}"
    finally:
        video_path.unlink(missing_ok=True)


def main() -> None:
    args = parse_args()
    for executable in ("yt-dlp", "ffmpeg"):
        if shutil.which(executable) is None:
            raise RuntimeError(f"Required executable not found: {executable}")
    scene_names = [line.strip() for line in args.split.read_text().splitlines() if line.strip()]
    if args.limit > 0:
        scene_names = scene_names[: args.limit]
    args.frames_test.mkdir(parents=True, exist_ok=True)
    if args.report.is_file():
        report = json.loads(args.report.read_text(encoding="utf-8"))
        report.setdefault("completed", {})
        report.setdefault("failed", {})
    else:
        report = {"completed": {}, "failed": {}}
    jobs = (
        (name, args.metadata_test, args.frames_test, args.num_frames, args.seed, args.retries)
        for name in scene_names
    )
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = [executor.submit(extract_scene, *job) for job in jobs]
        for future in tqdm(
            concurrent.futures.as_completed(futures),
            total=len(futures),
            desc="RealEstate10K frames",
        ):
            scene_name, timestamps, error = future.result()
            if error is None:
                report["completed"][scene_name] = timestamps
                report["failed"].pop(scene_name, None)
            else:
                report["failed"][scene_name] = error
            write_json_atomic(args.report, report)
    print(json.dumps({key: len(value) for key, value in report.items()}, indent=2))


if __name__ == "__main__":
    main()
