from __future__ import annotations

import argparse
import hashlib
import json
import urllib.request
import zipfile
from pathlib import Path

from evaluation.common import dataset_config, load_yaml, resolved_path

FAST3R_COMMIT = "33104d4b5b8df43795ecded236194958bbdac572"
RE10K_SPLIT_URL = (
    f"https://raw.githubusercontent.com/facebookresearch/fast3r/{FAST3R_COMMIT}/"
    "scripts/re10k_test_1800.txt"
)
RE10K_SPLIT_SHA256 = "6d55e2006523c2388f40f3d6a2a6bb2ef062790edb5dde9a10c1bf90f18c4796"
RE10K_METADATA_URL = (
    "https://storage.googleapis.com/realestate10k-public-files/RealEstate10K.tar.gz"
)
NRGBD_URL = "http://kaldir.vc.in.tum.de/neural_rgbd/neural_rgbd_data.zip"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".part")
    print(f"Downloading {url}\n  -> {output}")
    urllib.request.urlretrieve(url, temporary)
    temporary.replace(output)


def safe_extract_zip(path: Path, destination: Path) -> None:
    destination.mkdir(parents=True, exist_ok=True)
    destination_resolved = destination.resolve()
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            target = (destination / member.filename).resolve()
            if destination_resolved not in target.parents and target != destination_resolved:
                raise ValueError(f"Unsafe zip member: {member.filename}")
        archive.extractall(destination)


def fetch_assets(config: dict) -> None:
    split = resolved_path(dataset_config(config, "realestate10k")["split"])
    if not split.is_file() or sha256(split) != RE10K_SPLIT_SHA256:
        download(RE10K_SPLIT_URL, split)
    actual = sha256(split)
    if actual != RE10K_SPLIT_SHA256:
        raise RuntimeError(f"Fast3R split checksum mismatch: {actual}")
    print(f"Fast3R split ready: {split} ({sum(1 for _ in split.open())} scenes)")


def extract_co3d(config: dict, categories: str, destination: Path | None) -> None:
    co3d = dataset_config(config, "co3d")
    archives = resolved_path(co3d["archives"])
    destination = destination or resolved_path(co3d["root"])
    selected = (
        sorted(path.stem.removesuffix("_000") for path in archives.glob("*_000.zip"))
        if categories == "all"
        else [value.strip() for value in categories.split(",") if value.strip()]
    )
    for category in selected:
        parts = sorted(archives.glob(f"{category}_*.zip"))
        if not parts:
            print(f"Skipping {category}: no completed archives")
            continue
        for archive in parts:
            print(f"Extracting {archive.name} -> {destination}")
            safe_extract_zip(archive, destination)


def status(config: dict) -> None:
    result = {}
    co3d = dataset_config(config, "co3d")
    co3d_root = resolved_path(co3d["root"])
    archive_root = resolved_path(co3d["archives"])
    result["co3d"] = {
        "root": str(co3d_root),
        "exists": co3d_root.is_dir(),
        "official_fewview_ready": (
            co3d_root / "apple/set_lists/set_lists_fewview_dev.json"
        ).is_file(),
        "completed_archives": len(list(archive_root.glob("*.zip"))) if archive_root.is_dir() else 0,
        "in_progress_archives": len(list((archive_root / "_in_progress").glob("*.zip")))
        if archive_root.is_dir()
        else 0,
    }
    re10k = dataset_config(config, "realestate10k")
    metadata = resolved_path(re10k["metadata_test"])
    frames = resolved_path(re10k["frames_test"])
    split = resolved_path(re10k["split"])
    result["realestate10k"] = {
        "metadata_test": str(metadata),
        "metadata_scenes": len(list(metadata.glob("*.txt"))) if metadata.is_dir() else 0,
        "frames_test": str(frames),
        "frame_scenes": len([path for path in frames.iterdir() if path.is_dir()])
        if frames.is_dir()
        else 0,
        "split_ready": split.is_file(),
    }
    for name in ("seven_scenes", "nrgbd", "dtu"):
        root = resolved_path(dataset_config(config, name)["root"])
        result[name] = {
            "root": str(root),
            "exists": root.is_dir(),
            "top_level_directories": len([path for path in root.iterdir() if path.is_dir()])
            if root.is_dir()
            else 0,
        }
    print(json.dumps(result, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and validate Sparse-VGGT evaluation data")
    parser.add_argument("--config", default="evaluation/configs/datasets.local.yaml")
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("status")
    subparsers.add_parser("fetch-assets")
    co3d_parser = subparsers.add_parser("extract-co3d")
    co3d_parser.add_argument("--categories", default="all")
    co3d_parser.add_argument("--destination", type=Path)
    subparsers.add_parser("download-nrgbd")
    metadata_parser = subparsers.add_parser("download-re10k-metadata")
    metadata_parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    config = load_yaml(args.config)
    if args.command == "status":
        status(config)
    elif args.command == "fetch-assets":
        fetch_assets(config)
    elif args.command == "extract-co3d":
        extract_co3d(config, args.categories, args.destination)
    elif args.command == "download-nrgbd":
        root = resolved_path(dataset_config(config, "nrgbd")["root"])
        archive = root.parent / "neural_rgbd_data.zip"
        if not archive.is_file():
            download(NRGBD_URL, archive)
        safe_extract_zip(archive, root)
        print(f"Neural RGB-D extracted under {root}")
    elif args.command == "download-re10k-metadata":
        output = args.output or Path(config.get("data_root", "data")) / "RealEstate10K.tar.gz"
        download(RE10K_METADATA_URL, output.expanduser().resolve())
        print("Metadata downloaded. Extract it and point metadata_test at its test/ directory.")


if __name__ == "__main__":
    main()
