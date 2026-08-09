"""Register raw 7Scenes depth to RGB, following SimpleRecon's public script."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm

SCENES = ("chess", "fire", "heads", "office", "pumpkin", "redkitchen", "stairs")
DEPTH_FOCAL = 585.0
RGB_FOCAL = 525.0
WIDTH, HEIGHT = 640, 480
DEPTH_TO_RGB = np.array(
    [
        [0.9999651801256764, 0.002676512646895034, -0.00790410123130009, -0.025558943178152542],
        [-0.00274093112813167, 0.999963028030276, -0.008150452077801328, 0.00010109636268051706],
        [0.007881994213543833, 0.008171832877189013, 0.9999355455801404, 0.0020318321729489],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)


def sequence_names(scene_dir: Path, split_file: str) -> list[str]:
    names = []
    for line in (scene_dir / split_file).read_text(encoding="utf-8").splitlines():
        digits = "".join(character for character in line if character.isdigit())
        if digits:
            names.append(f"seq-{int(digits):02d}")
    return names


def register_depth(depth_mm: np.ndarray) -> np.ndarray:
    depth = depth_mm.astype(np.float64) / 1000.0
    height, width = depth.shape
    u, v = np.meshgrid(np.arange(width) + 0.5, np.arange(height) + 0.5)
    valid = (depth > 0.0) & (depth < 100.0)
    z = depth[valid]
    points = np.stack(
        (
            (u[valid] - width / 2) * z / DEPTH_FOCAL,
            (v[valid] - height / 2) * z / DEPTH_FOCAL,
            z,
            np.ones_like(z),
        )
    )
    points = DEPTH_TO_RGB @ points
    positive = points[2] > 1e-8
    points = points[:, positive]
    x = np.rint(points[0] / points[2] * RGB_FOCAL + WIDTH / 2).astype(int)
    y = np.rint(points[1] / points[2] * RGB_FOCAL + HEIGHT / 2).astype(int)
    z = points[2]
    inside = (x >= 0) & (x < WIDTH) & (y >= 0) & (y < HEIGHT)
    registered = np.full((HEIGHT, WIDTH), np.inf, dtype=np.float64)
    np.minimum.at(registered, (y[inside], x[inside]), z[inside])
    registered[~np.isfinite(registered)] = 0.0
    return np.clip(registered * 1000.0, 0, np.iinfo(np.uint16).max).astype(np.uint16)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--splits", choices=("test", "train", "all"), default="test")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    split_files = {
        "test": ("TestSplit.txt",),
        "train": ("TrainSplit.txt",),
        "all": ("TrainSplit.txt", "TestSplit.txt"),
    }[args.splits]
    for scene in SCENES:
        scene_dir = args.root / scene
        if not scene_dir.is_dir():
            print(f"Skipping missing scene: {scene_dir}")
            continue
        for split_file in split_files:
            for sequence_name in sequence_names(scene_dir, split_file):
                sequence_dir = scene_dir / sequence_name
                raw_depths = sorted(sequence_dir.glob("frame-*.depth.png"))
                for raw_depth in tqdm(raw_depths, desc=f"{scene}/{sequence_name}"):
                    output = raw_depth.with_name(
                        raw_depth.name.replace(".depth.png", ".depth.proj.png")
                    )
                    if output.is_file() and not args.overwrite:
                        continue
                    depth = cv2.imread(str(raw_depth), cv2.IMREAD_UNCHANGED)
                    if depth is None:
                        raise FileNotFoundError(raw_depth)
                    if not cv2.imwrite(str(output), register_depth(depth)):
                        raise RuntimeError(f"Failed to write {output}")


if __name__ == "__main__":
    main()
