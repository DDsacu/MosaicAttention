from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from evaluation.preprocessing import FrameRecord


def _numeric_key(path: Path) -> tuple[int, str]:
    matches = re.findall(r"\d+", path.stem)
    return (int(matches[-1]) if matches else -1, path.name)


def _subsample(records: list[FrameRecord], stride: int, max_frames: int) -> list[FrameRecord]:
    selected = records[::stride]
    if max_frames > 0 and len(selected) > max_frames:
        indices = np.linspace(0, len(selected) - 1, max_frames, dtype=int)
        selected = [selected[index] for index in indices]
    return selected


def _seven_scenes_sequence_names(scene_dir: Path) -> list[str]:
    split_file = scene_dir / "TestSplit.txt"
    if not split_file.is_file():
        return []
    names = []
    for line in split_file.read_text(encoding="utf-8").splitlines():
        digits = "".join(character for character in line if character.isdigit())
        if digits:
            names.append(f"seq-{int(digits):02d}")
    return names


def seven_scenes(root: Path, stride: int = 20, max_frames: int = 0):
    intrinsic = np.array([[525.0, 0.0, 320.0], [0.0, 525.0, 240.0], [0, 0, 1]])
    for scene_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        for sequence_name in _seven_scenes_sequence_names(scene_dir):
            sequence_dir = scene_dir / sequence_name
            records = []
            for image_path in sorted(sequence_dir.glob("frame-*.color.png"), key=_numeric_key):
                prefix = image_path.name.removesuffix(".color.png")
                projected_depth = sequence_dir / f"{prefix}.depth.proj.png"
                if not projected_depth.is_file():
                    raise FileNotFoundError(
                        f"{projected_depth} is missing. Run prepare_7scenes.py first."
                    )
                pose_path = sequence_dir / f"{prefix}.pose.txt"
                records.append(
                    FrameRecord(
                        image=image_path,
                        depth=projected_depth,
                        c2w=np.loadtxt(pose_path, dtype=np.float32),
                        intrinsic=intrinsic,
                        label=f"{scene_dir.name}/{sequence_name}/{prefix}",
                    )
                )
            selected = _subsample(records, stride, max_frames)
            if len(selected) >= 2:
                yield f"{scene_dir.name}/{sequence_name}", selected


def _load_nrgbd_poses(path: Path) -> list[np.ndarray | None]:
    lines = path.read_text(encoding="utf-8").splitlines()
    poses: list[np.ndarray | None] = []
    for index in range(0, len(lines), 4):
        block = lines[index : index + 4]
        if len(block) < 4 or any("nan" in line.lower() for line in block):
            poses.append(None)
            continue
        pose = np.array([[float(value) for value in line.split()] for line in block])
        # Neural RGB-D distributes OpenGL c2w; VGGT geometry uses OpenCV axes.
        pose[:, 1:3] *= -1.0
        poses.append(pose.astype(np.float32))
    return poses


def nrgbd(root: Path, stride: int = 40, max_frames: int = 0):
    intrinsic = np.array(
        [[554.2562584220408, 0.0, 320.0], [0.0, 554.2562584220408, 240.0], [0, 0, 1]]
    )
    for scene_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        pose_path = scene_dir / "poses.txt"
        if not pose_path.is_file():
            continue
        poses = _load_nrgbd_poses(pose_path)
        records = []
        for image_path in sorted((scene_dir / "images").glob("img*.png"), key=_numeric_key):
            index = _numeric_key(image_path)[0]
            if index < 0 or index >= len(poses) or poses[index] is None:
                continue
            depth_path = scene_dir / "depth" / f"depth{index}.png"
            if not depth_path.is_file():
                continue
            records.append(
                FrameRecord(
                    image=image_path,
                    depth=depth_path,
                    c2w=poses[index],
                    intrinsic=intrinsic,
                    label=f"{scene_dir.name}/{index}",
                )
            )
        selected = _subsample(records, stride, max_frames)
        if len(selected) >= 2:
            yield scene_dir.name, selected


def _load_mvsnet_camera(path: Path) -> tuple[np.ndarray, np.ndarray]:
    words = path.read_text(encoding="utf-8").split()
    if len(words) < 27:
        raise ValueError(f"Malformed MVSNet camera file: {path}")
    w2c = np.array(words[1:17], dtype=np.float32).reshape(4, 4)
    intrinsic = np.array(words[18:27], dtype=np.float32).reshape(3, 3)
    c2w = np.linalg.inv(w2c).astype(np.float32)
    c2w[:3, 3] /= 1000.0
    return intrinsic, c2w


def dtu(root: Path, stride: int = 5, max_frames: int = 0):
    for scene_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        image_dir = scene_dir / "images"
        depth_dir = scene_dir / "depths"
        mask_dir = scene_dir / "binary_masks"
        camera_dir = scene_dir / "cams"
        if not all(path.is_dir() for path in (image_dir, depth_dir, mask_dir, camera_dir)):
            continue
        records = []
        for image_path in sorted(image_dir.glob("*.jpg"), key=_numeric_key):
            depth_path = depth_dir / f"{image_path.stem}.npy"
            mask_path = mask_dir / f"{image_path.stem}.png"
            camera_path = camera_dir / f"{image_path.stem}_cam.txt"
            if not all(path.is_file() for path in (depth_path, mask_path, camera_path)):
                continue
            intrinsic, c2w = _load_mvsnet_camera(camera_path)
            records.append(
                FrameRecord(
                    image=image_path,
                    depth=depth_path,
                    mask=mask_path,
                    c2w=c2w,
                    intrinsic=intrinsic,
                    label=f"{scene_dir.name}/{image_path.stem}",
                )
            )
        selected = _subsample(records, stride, max_frames)
        if len(selected) >= 2:
            yield scene_dir.name, selected


def iter_dataset(name: str, root: Path, stride: int, max_frames: int):
    loaders = {"seven_scenes": seven_scenes, "nrgbd": nrgbd, "dtu": dtu}
    if name not in loaders:
        raise ValueError(f"Unsupported RGB-D dataset: {name}")
    yield from loaders[name](root, stride=stride, max_frames=max_frames)
