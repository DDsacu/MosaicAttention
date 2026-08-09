"""Pairwise pose metrics used by VGGT, PoseDiffusion, and Fast3R.

The implementation follows the public VGGT evaluation branch but uses direct
rotation-matrix formulas so it has no PyTorch3D dependency.
"""

from __future__ import annotations

import numpy as np


def _as_se3(poses: np.ndarray) -> np.ndarray:
    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[1:] not in ((3, 4), (4, 4)):
        raise ValueError(f"Expected (N,3,4) or (N,4,4), got {poses.shape}")
    if poses.shape[1:] == (4, 4):
        return poses
    output = np.broadcast_to(np.eye(4, dtype=np.float64), (len(poses), 4, 4)).copy()
    output[:, :3] = poses
    return output


def pairwise_pose_errors(
    predicted_w2c: np.ndarray, ground_truth_w2c: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    predicted = _as_se3(predicted_w2c)
    ground_truth = _as_se3(ground_truth_w2c)
    if len(predicted) != len(ground_truth):
        raise ValueError("Predicted and GT pose counts differ")
    first, second = np.triu_indices(len(predicted), k=1)
    if len(first) == 0:
        return np.empty(0), np.empty(0)

    gt_relative = ground_truth[first] @ np.linalg.inv(ground_truth[second])
    pred_relative = predicted[first] @ np.linalg.inv(predicted[second])

    rotation_delta = gt_relative[:, :3, :3] @ np.transpose(pred_relative[:, :3, :3], (0, 2, 1))
    rotation_cosine = np.clip((np.trace(rotation_delta, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)
    rotation_error = np.degrees(np.arccos(rotation_cosine))

    gt_translation = gt_relative[:, :3, 3]
    pred_translation = pred_relative[:, :3, 3]
    gt_norm = np.linalg.norm(gt_translation, axis=1)
    pred_norm = np.linalg.norm(pred_translation, axis=1)
    denominator = gt_norm * pred_norm
    cosine = np.zeros_like(denominator)
    valid = denominator > 1e-15
    cosine[valid] = (
        np.sum(gt_translation[valid] * pred_translation[valid], axis=1) / denominator[valid]
    )
    # VGGT treats translation direction as sign-ambiguous.
    translation_error = np.degrees(np.arccos(np.clip(np.abs(cosine), 0.0, 1.0)))
    translation_error[~valid] = 90.0
    return rotation_error, translation_error


def auc_at_threshold(
    rotation_error: np.ndarray, translation_error: np.ndarray, threshold: int
) -> float:
    maximum = np.maximum(rotation_error, translation_error)
    if maximum.size == 0:
        return float("nan")
    bins = np.arange(threshold + 1)
    histogram, _ = np.histogram(maximum, bins=bins)
    return float(np.mean(np.cumsum(histogram.astype(np.float64) / maximum.size)))


def summarize_pose_errors(
    rotation_error: np.ndarray,
    translation_error: np.ndarray,
    thresholds: tuple[int, ...] = (3, 5, 15, 30),
) -> dict[str, float | int]:
    result: dict[str, float | int] = {"num_pairs": len(rotation_error)}
    for threshold in thresholds:
        result[f"auc@{threshold}"] = auc_at_threshold(rotation_error, translation_error, threshold)
        result[f"rotation_accuracy@{threshold}"] = float(np.mean(rotation_error < threshold))
        result[f"translation_accuracy@{threshold}"] = float(np.mean(translation_error < threshold))
    return result
