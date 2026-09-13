"""Build a deterministic CO3D calibration split with zero test-sequence overlap."""

from __future__ import annotations

import argparse
import gzip
import json
from collections import Counter
from pathlib import Path

import numpy as np
from PIL import Image

from evaluation.common import write_json_atomic
from evaluation.view_overlap import (
    load_local_sequences,
    pose_affinity,
    sequence_affinity_score,
    uniform_indices,
)


SPLIT_SIZES = {"fit": 24, "meta": 8, "validation": 16}


def _test_sequences(root: Path) -> set[tuple[str, str]]:
    result = set()
    for path in sorted(root.glob("*_test.jgz")):
        category = path.name.removesuffix("_test.jgz")
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            result.update((category, sequence) for sequence in json.load(handle))
    return result


def _patch_grid(path: Path) -> tuple[int, int]:
    with Image.open(path) as image:
        width, height = image.size
    grid_height = min(round(height * 518 / width / 14), 37)
    return max(grid_height, 1), 37


def _geometry_bin(grid: tuple[int, int]) -> str:
    ratio = grid[0] / grid[1]
    return "square" if ratio >= 0.8 else "landscape" if ratio >= 0.5 else "wide"


def _choose_per_category(candidates: list[dict]) -> list[dict]:
    selected, cell_counts = [], Counter()
    categories = sorted({row["category"] for row in candidates})
    for category in sorted(categories, key=lambda name: sum(r["category"] == name for r in candidates)):
        options = [row for row in candidates if row["category"] == category]
        choice = min(
            options,
            key=lambda row: (
                cell_counts[(row["overlap_bin"], row["geometry_bin"])],
                abs(row["overlap_percentile"] - 0.5),
                row["sequence"],
            ),
        )
        selected.append(choice)
        cell_counts[(choice["overlap_bin"], choice["geometry_bin"])] += 1
    return selected


def assign_splits(rows: list[dict], sizes: dict[str, int] = SPLIT_SIZES) -> dict[str, list[dict]]:
    if sum(sizes.values()) != len(rows):
        raise ValueError("split sizes must consume every selected category")
    result = {name: [] for name in sizes}
    pair_count = Counter((row["overlap_bin"], row["geometry_bin"]) for row in rows)
    ordered = sorted(
        rows,
        key=lambda row: (
            pair_count[(row["overlap_bin"], row["geometry_bin"])],
            row["overlap_bin"],
            row["geometry_bin"],
            row["category"],
        ),
    )
    for row in ordered:
        choices = [name for name in sizes if len(result[name]) < sizes[name]]

        def score(name: str) -> tuple[float, float, str]:
            overlap = sum(item["overlap_bin"] == row["overlap_bin"] for item in result[name])
            geometry = sum(item["geometry_bin"] == row["geometry_bin"] for item in result[name])
            fill = len(result[name]) / sizes[name]
            return (overlap / sizes[name] + geometry / sizes[name] + fill, fill, name)

        result[min(choices, key=score)].append(row)
    return result


def _write_compat_root(root: Path, sample_root: Path, splits: dict[str, list[dict]]) -> None:
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty calibration root: {root}")
    root.mkdir(parents=True, exist_ok=True)
    records = load_local_sequences(sample_root)
    for row in (item for values in splits.values() for item in values):
        category, sequence = row["category"], row["sequence"]
        category_root = root / category
        category_root.mkdir()
        (category_root / sequence).symlink_to(sample_root / category / sequence)
        payload = []
        for record in records[(category, sequence)]:
            payload.append(
                {
                    "sequence_name": sequence,
                    "frame_number": record.frame_number,
                    "image": {"path": str(record.image_path.relative_to(sample_root))},
                    "viewpoint": {
                        "R": record.rotation.tolist(),
                        "T": record.translation.tolist(),
                    },
                }
            )
        with gzip.open(category_root / "frame_annotations.jgz", "wt", encoding="utf-8") as handle:
            json.dump(payload, handle)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-root", type=Path, default=Path("/home/pzz/data/CO3Dv2_sample"))
    parser.add_argument(
        "--test-annotations",
        type=Path,
        default=Path("/home/pzz/data/CO3Dv2_fewview_annotations"),
    )
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-frames", type=int, default=16)
    parser.add_argument("--fit-size", type=int, default=SPLIT_SIZES["fit"])
    parser.add_argument("--meta-size", type=int, default=SPLIT_SIZES["meta"])
    parser.add_argument("--validation-size", type=int, default=SPLIT_SIZES["validation"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sizes = {
        "fit": args.fit_size,
        "meta": args.meta_size,
        "validation": args.validation_size,
    }
    if min(sizes.values()) < 3:
        raise ValueError("each split needs at least three sequences to cover overlap bins")
    sample_root = args.sample_root.resolve()
    test = _test_sequences(args.test_annotations.resolve())
    candidates = []
    for (category, sequence), records in load_local_sequences(sample_root).items():
        if len(records) < args.min_frames or (category, sequence) in test:
            continue
        sampled = [records[index] for index in uniform_indices(len(records), args.min_frames)]
        grid = _patch_grid(sampled[0].image_path)
        candidates.append(
            {
                "category": category,
                "sequence": sequence,
                "available_frames": len(records),
                "patch_grid": list(grid),
                "geometry_bin": _geometry_bin(grid),
                "pose_affinity": sequence_affinity_score(pose_affinity(sampled)),
            }
        )
    if len({row["category"] for row in candidates}) != sum(sizes.values()):
        raise RuntimeError(
            "usable test-disjoint categories must equal the requested split total"
        )

    affinity = np.asarray([row["pose_affinity"] for row in candidates])
    low, high = (float(value) for value in np.quantile(affinity, (1 / 3, 2 / 3)))
    order = np.argsort(affinity, kind="stable")
    percentiles = np.empty(len(candidates), dtype=np.float64)
    percentiles[order] = np.linspace(0.0, 1.0, len(candidates))
    for row, percentile in zip(candidates, percentiles):
        value = row["pose_affinity"]
        row["overlap_bin"] = "low" if value <= low else "mid" if value <= high else "high"
        row["overlap_percentile"] = float(percentile)

    splits = assign_splits(_choose_per_category(candidates), sizes)
    chosen = [row for values in splits.values() for row in values]
    overlap = {(row["category"], row["sequence"]) for row in chosen} & test
    if overlap:
        raise RuntimeError(f"Calibration/test sequence overlap: {sorted(overlap)}")
    for name, rows in splits.items():
        if {row["overlap_bin"] for row in rows} != {"low", "mid", "high"}:
            raise RuntimeError(f"{name} does not cover all overlap bins")
        if len({row["geometry_bin"] for row in rows}) < 2:
            raise RuntimeError(f"{name} does not cover multiple geometry bins")

    _write_compat_root(args.output_root.resolve(), sample_root, splits)
    payload = {
        "schema_version": 1,
        "source": str(sample_root),
        "formal_test_annotations": str(args.test_annotations.resolve()),
        "formal_test_sequence_overlap": [],
        "overlap_measurement": "CO3Dv2 GT-pose affinity proxy, not depth-visible overlap",
        "overlap_quantiles": {"low_mid": low, "mid_high": high},
        "frame_counts": [4, 8, 10, 16],
        "splits": splits,
        "summary": {
            name: {
                "sequences": len(rows),
                "overlap_bins": dict(Counter(row["overlap_bin"] for row in rows)),
                "geometry_bins": dict(Counter(row["geometry_bin"] for row in rows)),
                "patch_grids": dict(Counter("x".join(map(str, row["patch_grid"])) for row in rows)),
            }
            for name, rows in splits.items()
        },
    }
    write_json_atomic(args.output, payload)
    print(json.dumps(payload["summary"], indent=2, sort_keys=True))
    print(f"Saved: {args.output.resolve()}")


if __name__ == "__main__":
    main()
