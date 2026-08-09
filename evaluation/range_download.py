"""Concurrent HTTP Range downloader for large, range-capable dataset archives."""

from __future__ import annotations

import argparse
import errno
import os
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from tqdm import tqdm


def remote_size(url: str, retries: int) -> int:
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, method="HEAD")
            with urllib.request.urlopen(request, timeout=60) as response:
                size = response.headers.get("Content-Length")
                if size is None:
                    raise RuntimeError(f"Server did not provide Content-Length for {url}")
                if response.headers.get("Accept-Ranges", "").lower() != "bytes":
                    raise RuntimeError(f"Server does not advertise byte ranges: {url}")
                return int(size)
        except Exception:
            if attempt + 1 == retries:
                raise
            time.sleep(min(2 ** (attempt + 1), 30))
    raise AssertionError("unreachable")


def sparse_missing_ranges(descriptor: int, size: int) -> list[tuple[int, int]]:
    """Return missing byte ranges, expanding holes to cover partial boundary blocks."""
    block_size = os.fstatvfs(descriptor).f_frsize
    holes = []
    cursor = 0
    while cursor < size:
        try:
            data_start = os.lseek(descriptor, cursor, os.SEEK_DATA)
        except OSError as error:
            if error.errno != errno.ENXIO:
                raise
            data_start = size
        if data_start > cursor:
            holes.append(
                (
                    max(0, cursor - block_size),
                    min(size - 1, data_start + block_size - 1),
                )
            )
        if data_start >= size:
            break
        cursor = os.lseek(descriptor, data_start, os.SEEK_HOLE)

    merged = []
    for start, end in holes:
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def split_ranges(ranges: list[tuple[int, int]], connections: int) -> list[tuple[int, int]]:
    total = sum(end - start + 1 for start, end in ranges)
    if total == 0:
        return []
    target_size = max(4 * 1024 * 1024, (total + connections - 1) // connections)
    split = []
    for start, end in ranges:
        for piece_start in range(start, end + 1, target_size):
            split.append((piece_start, min(piece_start + target_size - 1, end)))
    return split


def download_range(
    url: str,
    descriptor: int,
    start: int,
    end: int,
    progress: tqdm,
    lock: threading.Lock,
    retries: int,
) -> None:
    expected = end - start + 1
    written = 0
    attempt = 0
    while written < expected:
        try:
            position = start + written
            request = urllib.request.Request(url, headers={"Range": f"bytes={position}-{end}"})
            with urllib.request.urlopen(request, timeout=120) as response:
                if response.status != 206:
                    raise RuntimeError(f"Expected HTTP 206, got {response.status}")
                while written < expected:
                    chunk = response.read(min(4 * 1024 * 1024, expected - written))
                    if not chunk:
                        break
                    os.pwrite(descriptor, chunk, start + written)
                    written += len(chunk)
                    with lock:
                        progress.update(len(chunk))
            if written < expected:
                raise RuntimeError(f"Short range: expected {expected}, got {written}")
        except Exception:
            attempt += 1
            if attempt == retries:
                raise
            time.sleep(min(2**attempt, 30))


def download(url: str, output: Path, connections: int, retries: int) -> None:
    size = remote_size(url, retries)
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.is_file():
        if output.stat().st_size != size:
            raise RuntimeError(f"Existing output has wrong size: {output}")
        print(f"Already downloaded {size} bytes to {output}")
        return
    temporary = output.with_suffix(output.suffix + ".part")
    descriptor = os.open(temporary, os.O_CREAT | os.O_RDWR, 0o664)
    os.ftruncate(descriptor, size)
    ranges = split_ranges(sparse_missing_ranges(descriptor, size), connections)
    missing_size = sum(end - start + 1 for start, end in ranges)
    lock = threading.Lock()
    try:
        with (
            tqdm(
                total=size,
                initial=size - missing_size,
                unit="B",
                unit_scale=True,
                desc=output.name,
            ) as progress,
            ThreadPoolExecutor(max_workers=connections) as executor,
        ):
            futures = [
                executor.submit(
                    download_range,
                    url,
                    descriptor,
                    start,
                    end,
                    progress,
                    lock,
                    retries,
                )
                for start, end in ranges
            ]
            for future in futures:
                future.result()
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    if temporary.stat().st_size != size:
        raise RuntimeError(f"Size mismatch for {temporary}")
    temporary.replace(output)
    print(f"Downloaded {size} bytes to {output}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("url")
    parser.add_argument("output", type=Path)
    parser.add_argument("--connections", type=int, default=8)
    parser.add_argument("--retries", type=int, default=5)
    args = parser.parse_args()
    if args.connections < 1:
        raise ValueError("--connections must be positive")
    download(args.url, args.output, args.connections, args.retries)


if __name__ == "__main__":
    main()
