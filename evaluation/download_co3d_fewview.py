"""Download the minimal CO3Dv2 payload required by the VGGT few-view pose protocol."""

from __future__ import annotations

import argparse
import gzip
import json
import struct
import time
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from remotezip import RemoteZip
from tqdm import tqdm

from evaluation.common import stable_rng, write_json_atomic
from evaluation.prepare import safe_extract_zip
from evaluation.preprocess_co3d import process_category

SEEN_CATEGORIES = (
    "apple",
    "backpack",
    "banana",
    "baseballbat",
    "baseballglove",
    "bench",
    "bicycle",
    "bottle",
    "bowl",
    "broccoli",
    "cake",
    "car",
    "carrot",
    "cellphone",
    "chair",
    "cup",
    "donut",
    "hairdryer",
    "handbag",
    "hydrant",
    "keyboard",
    "laptop",
    "microwave",
    "motorcycle",
    "mouse",
    "orange",
    "parkingmeter",
    "pizza",
    "plant",
    "stopsign",
    "teddybear",
    "toaster",
    "toilet",
    "toybus",
    "toyplane",
    "toytrain",
    "toytruck",
    "tv",
    "umbrella",
    "vase",
    "wineglass",
)


def valid_zip(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with zipfile.ZipFile(path) as archive:
            return archive.testzip() is None
    except zipfile.BadZipFile:
        return False


def download_with_resume(url: str, output: Path, retries: int = 8) -> Path:
    if valid_zip(output):
        return output
    output.parent.mkdir(parents=True, exist_ok=True)
    partial = output.with_suffix(output.suffix + ".part")
    for attempt in range(retries):
        offset = partial.stat().st_size if partial.is_file() else 0
        headers = {"Range": f"bytes={offset}-"} if offset else {}
        try:
            with requests.get(
                url,
                headers=headers,
                stream=True,
                timeout=(30, 180),
            ) as response:
                if offset and response.status_code != 206:
                    partial.unlink(missing_ok=True)
                    raise RuntimeError(
                        f"Server ignored Range for {url}: HTTP {response.status_code}"
                    )
                response.raise_for_status()
                mode = "ab" if offset else "wb"
                with partial.open(mode) as handle:
                    for chunk in response.iter_content(chunk_size=4 * 1024 * 1024):
                        if chunk:
                            handle.write(chunk)
            partial.replace(output)
            if not valid_zip(output):
                output.unlink(missing_ok=True)
                raise RuntimeError(f"Downloaded metadata zip failed CRC: {output}")
            return output
        except Exception:
            if attempt + 1 == retries:
                raise
            time.sleep(min(2 ** (attempt + 1), 30))
    raise AssertionError("unreachable")


def parse_categories(value: str) -> tuple[str, ...]:
    if value == "seen":
        return SEEN_CATEGORIES
    return tuple(part.strip() for part in value.split(",") if part.strip())


def load_links(path: Path) -> dict[str, list[str]]:
    payload = json.loads(path.read_text())
    links = payload.get("full")
    if not isinstance(links, dict):
        raise TypeError(f"Expected a CO3Dv2 full link map in {path}")
    return links


def prepare_metadata(
    links: dict[str, list[str]],
    categories: tuple[str, ...],
    archive_root: Path,
    dataset_root: Path,
    workers: int,
) -> None:
    futures = {}
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for category in categories:
            urls = links.get(category)
            if not urls:
                raise KeyError(f"CO3Dv2 links missing category: {category}")
            metadata_url = urls[0]
            if not metadata_url.endswith("_000.zip"):
                raise ValueError(f"Expected metadata as first archive: {metadata_url}")
            output = archive_root / Path(metadata_url).name
            futures[executor.submit(download_with_resume, metadata_url, output)] = category
        completed = {}
        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="CO3D metadata",
        ):
            completed[futures[future]] = future.result()

    for category in categories:
        archive = completed[category]
        print(f"Extracting {archive.name} -> {dataset_root}")
        safe_extract_zip(archive, dataset_root)


def generate_annotations(
    dataset_root: Path,
    annotations_root: Path,
    categories: tuple[str, ...],
    min_quality: float,
) -> None:
    annotations_root.mkdir(parents=True, exist_ok=True)
    for category in tqdm(categories, desc="CO3D annotations"):
        process_category(
            dataset_root,
            annotations_root,
            category,
            min_quality,
            "set_lists_fewview_dev.json",
        )


def selected_test_images(
    annotations_root: Path,
    category: str,
    seed: int,
    num_frames: int,
    min_num_images: int,
) -> set[str]:
    with gzip.open(
        annotations_root / f"{category}_test.jgz",
        "rt",
        encoding="utf-8",
    ) as handle:
        annotation = json.load(handle)
    selected = set()
    for sequence_name, frames in sorted(annotation.items()):
        if len(frames) < max(min_num_images, num_frames):
            continue
        indices = stable_rng(seed, f"{category}/{sequence_name}").sample(
            range(len(frames)),
            num_frames,
        )
        selected.update(frames[index]["filepath"] for index in indices)
    return selected


LOCAL_FILE_HEADER = struct.Struct("<4s5H3I2H")


def extract_member_range(
    url: str,
    info: zipfile.ZipInfo,
    root: Path,
    retries: int = 8,
) -> str:
    member = info.filename
    target = (root / member).resolve()
    root_resolved = root.resolve()
    if root_resolved not in target.parents:
        raise ValueError(f"Unsafe remote zip member: {member}")
    if target.is_file():
        return member

    encoding = "utf-8" if info.flag_bits & 0x800 else "cp437"
    approximate_header = 30 + len(member.encode(encoding)) + len(info.extra)
    start = info.header_offset
    end = start + approximate_header + info.compress_size + 4096 - 1
    for attempt in range(retries):
        try:
            response = requests.get(
                url,
                headers={"Range": f"bytes={start}-{end}"},
                timeout=(30, 180),
            )
            if response.status_code != 206:
                raise RuntimeError(f"Expected HTTP 206 for {member}, got {response.status_code}")
            payload = response.content
            if len(payload) < LOCAL_FILE_HEADER.size:
                raise RuntimeError(f"Short local header for {member}")
            fields = LOCAL_FILE_HEADER.unpack_from(payload)
            if fields[0] != b"PK\x03\x04":
                raise RuntimeError(f"Invalid local header signature for {member}")
            name_length, extra_length = fields[-2:]
            data_start = LOCAL_FILE_HEADER.size + name_length + extra_length
            data_end = data_start + info.compress_size
            compressed = payload[data_start:data_end]
            if len(compressed) != info.compress_size:
                raise RuntimeError(
                    f"Short compressed member {member}: {len(compressed)} != {info.compress_size}"
                )
            if info.compress_type == zipfile.ZIP_STORED:
                raw = compressed
            elif info.compress_type == zipfile.ZIP_DEFLATED:
                raw = zlib.decompress(compressed, -zlib.MAX_WBITS)
            else:
                raise NotImplementedError(
                    f"Unsupported ZIP compression {info.compress_type} for {member}"
                )
            if len(raw) != info.file_size:
                raise RuntimeError(f"Size mismatch for {member}: {len(raw)} != {info.file_size}")
            if zlib.crc32(raw) & 0xFFFFFFFF != info.CRC:
                raise RuntimeError(f"CRC mismatch for {member}")

            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(target.suffix + ".part")
            temporary.write_bytes(raw)
            temporary.replace(target)
            return member
        except Exception:
            if attempt + 1 == retries:
                raise
            time.sleep(min(2 ** (attempt + 1), 30))
    raise AssertionError("unreachable")


def download_category_images(
    category: str,
    urls: list[str],
    requested: set[str],
    dataset_root: Path,
    image_workers: int,
) -> dict[str, object]:
    remaining = {member for member in requested if not (dataset_root / member).is_file()}
    already_present = len(requested) - len(remaining)
    downloaded = 0
    scanned = []
    for url in urls[1:]:
        if not remaining:
            break
        matched = None
        for attempt in range(8):
            try:
                with RemoteZip(url) as archive:
                    matched = [info for info in archive.infolist() if info.filename in remaining]
                break
            except Exception:
                if attempt == 7:
                    raise
                time.sleep(min(2 ** (attempt + 1), 30))
        if matched is None:
            raise AssertionError("unreachable")
        scanned.append({"archive": Path(url).name, "matched": len(matched)})
        with ThreadPoolExecutor(max_workers=image_workers) as executor:
            futures = {
                executor.submit(
                    extract_member_range,
                    url,
                    info,
                    dataset_root,
                ): info.filename
                for info in matched
            }
            for future in tqdm(
                as_completed(futures),
                total=len(futures),
                desc=f"{category}/{Path(url).name}",
                leave=False,
            ):
                member = future.result()
                remaining.remove(member)
                downloaded += 1
    return {
        "requested": len(requested),
        "already_present": already_present,
        "downloaded": downloaded,
        "missing": sorted(remaining),
        "scanned_archives": scanned,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download only deterministic VGGT CO3Dv2 few-view evaluation frames"
    )
    parser.add_argument(
        "--links",
        type=Path,
        default=Path("/home/pzz/repos/co3d/co3d/links.json"),
    )
    parser.add_argument(
        "--dataset-root",
        type=Path,
        default=Path("/home/pzz/data/CO3Dv2_fewview"),
    )
    parser.add_argument(
        "--archive-root",
        type=Path,
        default=Path("/home/pzz/data/CO3Dv2_fewview_archives"),
    )
    parser.add_argument(
        "--annotations-root",
        type=Path,
        default=Path("/home/pzz/data/CO3Dv2_fewview_annotations"),
    )
    parser.add_argument("--categories", default="seen")
    parser.add_argument("--metadata-workers", type=int, default=12)
    parser.add_argument("--category-workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--image-workers", type=int, default=8)
    parser.add_argument("--num-frames", type=int, default=10)
    parser.add_argument("--min-num-images", type=int, default=50)
    parser.add_argument("--min-quality", type=float, default=0.5)
    parser.add_argument("--metadata-only", action="store_true")
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("evaluation/outputs/co3d_fewview_download.json"),
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    categories = parse_categories(args.categories)
    links = load_links(args.links.expanduser().resolve())
    dataset_root = args.dataset_root.expanduser().resolve()
    archive_root = args.archive_root.expanduser().resolve()
    annotations_root = args.annotations_root.expanduser().resolve()
    dataset_root.mkdir(parents=True, exist_ok=True)
    archive_root.mkdir(parents=True, exist_ok=True)

    prepare_metadata(
        links,
        categories,
        archive_root,
        dataset_root,
        args.metadata_workers,
    )
    generate_annotations(
        dataset_root,
        annotations_root,
        categories,
        args.min_quality,
    )
    if args.metadata_only:
        return

    report = {
        "protocol": "VGGT CO3Dv2 fewview_dev deterministic minimal payload",
        "seed": args.seed,
        "num_frames": args.num_frames,
        "min_num_images": args.min_num_images,
        "categories": {},
    }

    def download_one(category: str) -> dict[str, object]:
        requested = selected_test_images(
            annotations_root,
            category,
            args.seed,
            args.num_frames,
            args.min_num_images,
        )
        return download_category_images(
            category,
            links[category],
            requested,
            dataset_root,
            args.image_workers,
        )

    with ThreadPoolExecutor(max_workers=args.category_workers) as executor:
        futures = {executor.submit(download_one, category): category for category in categories}
        for future in tqdm(
            as_completed(futures),
            total=len(futures),
            desc="CO3D image categories",
        ):
            category = futures[future]
            result = future.result()
            report["categories"][category] = result
            write_json_atomic(args.report, report)
            if result["missing"]:
                raise RuntimeError(
                    f"{category}: {len(result['missing'])} selected images not found"
                )
    print(
        json.dumps(
            {category: value["requested"] for category, value in report["categories"].items()},
            indent=2,
        )
    )
    print(f"CO3Dv2 few-view payload ready under {dataset_root}")


if __name__ == "__main__":
    main()
