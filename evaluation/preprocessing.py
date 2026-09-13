from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.transforms.functional import pil_to_tensor


@dataclass(frozen=True)
class FrameRecord:
    image: Path
    c2w: np.ndarray
    intrinsic: np.ndarray
    label: str
    depth: Path | None = None
    mask: Path | None = None


@dataclass
class PreparedRGBD:
    images: torch.Tensor
    depths: np.ndarray
    intrinsics: np.ndarray
    c2w: np.ndarray
    labels: list[str]


def _read_depth(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".npy":
        depth = np.load(path).astype(np.float32) / 1000.0
    else:
        depth = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if depth is None:
            raise FileNotFoundError(path)
        if np.issubdtype(depth.dtype, np.integer):
            depth = depth.astype(np.float32) / 1000.0
    return np.nan_to_num(depth.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def _read_mask(path: Path | None, shape: tuple[int, int]) -> np.ndarray:
    if path is None:
        return np.ones(shape, dtype=bool)
    mask = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if mask is None:
        raise FileNotFoundError(path)
    if mask.ndim == 3:
        mask = mask[..., 0]
    if mask.shape != shape:
        mask = cv2.resize(mask, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST)
    return mask > 127


def prepare_rgbd_frames(
    records: list[FrameRecord],
    target_size: int = 518,
    patch_size: int = 14,
    balanced: bool = False,
) -> PreparedRGBD:
    """Apply the same resize/center-crop geometry as VGGT's crop preprocessing."""
    if not records:
        raise ValueError("At least one frame is required")
    image_tensors: list[torch.Tensor] = []
    depths: list[np.ndarray] = []
    intrinsics: list[np.ndarray] = []
    poses: list[np.ndarray] = []
    labels: list[str] = []

    for record in records:
        if record.depth is None:
            raise ValueError(f"Missing depth path for {record.label}")
        rgb = Image.open(record.image).convert("RGB")
        depth = _read_depth(record.depth)
        mask = _read_mask(record.mask, depth.shape)
        depth[(depth <= 1e-3) | (depth > 10.0) | ~mask] = 0.0

        source_height, source_width = depth.shape
        if rgb.size != (source_width, source_height):
            rgb = rgb.resize((source_width, source_height), Image.Resampling.BICUBIC)

        if balanced:
            aspect = source_height / source_width
            token_number = (target_size // patch_size) ** 2
            width_patches = max(1, round((token_number / aspect) ** 0.5))
            height_patches = max(1, round(token_number / width_patches))
            new_width = width_patches * patch_size
            new_height = height_patches * patch_size
        else:
            new_width = target_size
            new_height = round(source_height * (new_width / source_width) / patch_size) * patch_size
        rgb = rgb.resize((new_width, new_height), Image.Resampling.BICUBIC)
        depth = cv2.resize(depth, (new_width, new_height), interpolation=cv2.INTER_NEAREST)

        intrinsic = np.asarray(record.intrinsic, dtype=np.float32).copy()
        intrinsic[0] *= new_width / source_width
        intrinsic[1] *= new_height / source_height
        if not balanced and new_height > target_size:
            start_y = (new_height - target_size) // 2
            rgb = rgb.crop((0, start_y, new_width, start_y + target_size))
            depth = depth[start_y : start_y + target_size]
            intrinsic[1, 2] -= start_y

        image_tensors.append(pil_to_tensor(rgb).float().div_(255.0))
        depths.append(np.ascontiguousarray(depth, dtype=np.float32))
        intrinsics.append(intrinsic)
        poses.append(np.asarray(record.c2w, dtype=np.float32))
        labels.append(record.label)

    shapes = {tuple(image.shape) for image in image_tensors}
    if len(shapes) != 1:
        raise ValueError(f"Frames in one scene must share a shape after preprocessing: {shapes}")
    return PreparedRGBD(
        images=torch.stack(image_tensors),
        depths=np.stack(depths),
        intrinsics=np.stack(intrinsics),
        c2w=np.stack(poses),
        labels=labels,
    )
