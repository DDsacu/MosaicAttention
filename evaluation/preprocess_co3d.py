"""Prepare CO3Dv2 camera annotations for the official VGGT pose protocol.

Adapted from facebookresearch/vggt@4b8be14, evaluation/preprocess_co3d.py.
"""

from __future__ import annotations

import argparse
import gzip
import json
from pathlib import Path

from tqdm import tqdm

CATEGORIES = (
    "apple",
    "backpack",
    "ball",
    "banana",
    "baseballbat",
    "baseballglove",
    "bench",
    "bicycle",
    "book",
    "bottle",
    "bowl",
    "broccoli",
    "cake",
    "car",
    "carrot",
    "cellphone",
    "chair",
    "couch",
    "cup",
    "donut",
    "frisbee",
    "hairdryer",
    "handbag",
    "hotdog",
    "hydrant",
    "keyboard",
    "kite",
    "laptop",
    "microwave",
    "motorcycle",
    "mouse",
    "orange",
    "parkingmeter",
    "pizza",
    "plant",
    "remote",
    "sandwich",
    "skateboard",
    "stopsign",
    "suitcase",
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


def read_jgz(path: Path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle)


def process_category(
    root: Path,
    output: Path,
    category: str,
    min_quality: float,
    set_list_name: str,
) -> None:
    category_dir = root / category
    set_list_path = category_dir / "set_lists" / set_list_name
    required = (
        category_dir / "frame_annotations.jgz",
        category_dir / "sequence_annotations.jgz",
        set_list_path,
    )
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing CO3D files:\n" + "\n".join(missing))

    set_list = json.loads(set_list_path.read_text(encoding="utf-8"))
    frames = read_jgz(required[0])
    sequences = read_jgz(required[1])
    frames_by_sequence: dict[str, dict[int, dict]] = {}
    for frame in frames:
        frames_by_sequence.setdefault(frame["sequence_name"], {})[int(frame["frame_number"])] = (
            frame
        )
    good_sequences = {
        sequence["sequence_name"]
        for sequence in sequences
        if (sequence.get("viewpoint_quality_score") or 0.0) > min_quality
    }

    for subset in ("train", "test"):
        processed: dict[str, list[dict]] = {}
        for sequence_name, frame_number, filepath in set_list.get(subset, []):
            if sequence_name not in good_sequences:
                continue
            frame = frames_by_sequence.get(sequence_name, {}).get(int(frame_number))
            if frame is None or frame.get("viewpoint") is None:
                continue
            viewpoint = frame["viewpoint"]
            processed.setdefault(sequence_name, []).append(
                {
                    "filepath": filepath,
                    "R": viewpoint["R"],
                    "T": viewpoint["T"],
                    "focal_length": viewpoint["focal_length"],
                    "principal_point": viewpoint["principal_point"],
                }
            )
        with gzip.open(output / f"{category}_{subset}.jgz", "wt", encoding="utf-8") as handle:
            json.dump(processed, handle)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--co3d-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--categories", default="all")
    parser.add_argument("--min-quality", type=float, default=0.5)
    parser.add_argument(
        "--set-list-name",
        default="set_lists_fewview_dev.json",
        help="Official VGGT protocol. Use manyview_test_0 only for a non-comparable sample smoke test.",
    )
    parser.add_argument("--allow-missing", action="store_true")
    args = parser.parse_args()
    root = args.co3d_root.expanduser().resolve()
    output = args.output.expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    categories = CATEGORIES if args.categories == "all" else tuple(args.categories.split(","))
    failures = {}
    for category in tqdm(categories, desc="CO3D annotations"):
        try:
            process_category(root, output, category, args.min_quality, args.set_list_name)
        except FileNotFoundError as error:
            if not args.allow_missing:
                raise
            failures[category] = str(error)
    print(f"Wrote annotations for {len(categories) - len(failures)} categories to {output}")
    if failures:
        print(f"Skipped {len(failures)} missing categories: {', '.join(failures)}")


if __name__ == "__main__":
    main()
