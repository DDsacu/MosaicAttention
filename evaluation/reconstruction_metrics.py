"""VGGT reconstruction protocol adapted from the public Fast3R/Spann3R code."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.spatial import cKDTree


def depth_to_world(depth: np.ndarray, intrinsic: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    height, width = depth.shape
    u, v = np.meshgrid(np.arange(width), np.arange(height))
    x = (u - intrinsic[0, 2]) * depth / intrinsic[0, 0]
    y = (v - intrinsic[1, 2]) * depth / intrinsic[1, 1]
    camera_points = np.stack((x, y, depth), axis=-1).astype(np.float64)
    return camera_points @ c2w[:3, :3].T + c2w[:3, 3]


def fit_similarity(source: np.ndarray, target: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Umeyama Sim(3): target ~= scale * source @ rotation.T + translation."""
    if len(source) < 3 or source.shape != target.shape or source.shape[1] != 3:
        raise ValueError("Similarity alignment requires matching Nx3 arrays with N >= 3")
    source_mean = source.mean(axis=0)
    target_mean = target.mean(axis=0)
    source_centered = source - source_mean
    target_centered = target - target_mean
    covariance = target_centered.T @ source_centered / len(source)
    left, singular_values, right_t = np.linalg.svd(covariance)
    sign = np.ones(3)
    if np.linalg.det(left @ right_t) < 0:
        sign[-1] = -1
    rotation = left @ np.diag(sign) @ right_t
    variance = np.mean(np.sum(source_centered**2, axis=1))
    if variance <= 1e-15:
        raise ValueError("Degenerate source points for similarity alignment")
    scale = float(np.sum(singular_values * sign) / variance)
    translation = target_mean - scale * (rotation @ source_mean)
    return scale, rotation, translation


def _finite_points(points: np.ndarray) -> np.ndarray:
    return points[np.isfinite(points).all(axis=1)]


def _cap_points(points: np.ndarray, maximum: int, seed: int) -> np.ndarray:
    if maximum <= 0 or len(points) <= maximum:
        return points
    rng = np.random.default_rng(seed)
    return points[rng.choice(len(points), maximum, replace=False)]


def _estimate_normals(points: np.ndarray) -> np.ndarray | None:
    try:
        import open3d as o3d
    except ImportError:
        return None
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    cloud.estimate_normals()
    return np.asarray(cloud.normals)


def evaluate_reconstruction(
    predicted_points: np.ndarray,
    confidence: np.ndarray,
    depths: np.ndarray,
    intrinsics: np.ndarray,
    c2w: np.ndarray,
    *,
    alignment_percentile: float = 85.0,
    metric_percentile: float = 0.0,
    max_metric_points: int = 0,
    seed: int = 0,
    compute_normals: bool = True,
    workers: int = -1,
) -> dict[str, Any]:
    predicted_points = np.asarray(predicted_points, dtype=np.float64)
    confidence = np.asarray(confidence, dtype=np.float64)
    if predicted_points.shape[:3] != depths.shape or confidence.shape != depths.shape:
        raise ValueError(
            f"Prediction/GT shape mismatch: points={predicted_points.shape}, "
            f"confidence={confidence.shape}, depth={depths.shape}"
        )

    alignment_source = []
    alignment_target = []
    metric_predicted = []
    metric_ground_truth = []
    for index in range(len(depths)):
        gt_world = depth_to_world(depths[index], intrinsics[index], c2w[index])
        valid = depths[index] > 1e-3
        valid &= np.isfinite(predicted_points[index]).all(axis=-1)
        valid &= np.isfinite(confidence[index])
        if not np.any(valid):
            continue
        valid_confidence = confidence[index][valid]
        align_threshold = np.percentile(valid_confidence, alignment_percentile)
        metric_threshold = np.percentile(valid_confidence, metric_percentile)
        align_mask = valid & (confidence[index] >= align_threshold)
        metric_mask = valid & (confidence[index] >= metric_threshold)
        alignment_source.append(predicted_points[index][align_mask])
        alignment_target.append(gt_world[align_mask])
        metric_predicted.append(predicted_points[index][metric_mask])
        metric_ground_truth.append(gt_world[valid])

    if not alignment_source or not metric_predicted:
        raise ValueError("No valid RGB-D correspondences")
    source = _finite_points(np.concatenate(alignment_source))
    target = _finite_points(np.concatenate(alignment_target))
    scale, rotation, translation = fit_similarity(source, target)

    reconstructed = _finite_points(np.concatenate(metric_predicted))
    reconstructed = scale * (reconstructed @ rotation.T) + translation
    ground_truth = _finite_points(np.concatenate(metric_ground_truth))
    reconstructed = _cap_points(reconstructed, max_metric_points, seed)
    ground_truth = _cap_points(ground_truth, max_metric_points, seed + 1)
    if not len(reconstructed) or not len(ground_truth):
        raise ValueError("Empty point cloud after filtering")

    gt_tree = cKDTree(ground_truth)
    accuracy_distance, accuracy_index = gt_tree.query(reconstructed, workers=workers)
    reconstructed_tree = cKDTree(reconstructed)
    completion_distance, completion_index = reconstructed_tree.query(
        ground_truth, workers=workers
    )
    result: dict[str, Any] = {
        "accuracy": float(np.mean(accuracy_distance)),
        "accuracy_median": float(np.median(accuracy_distance)),
        "completion": float(np.mean(completion_distance)),
        "completion_median": float(np.median(completion_distance)),
        "chamfer": float((np.mean(accuracy_distance) + np.mean(completion_distance)) / 2),
        "completion_ratio@0.05": float(np.mean(completion_distance < 0.05)),
        "num_predicted_points": len(reconstructed),
        "num_ground_truth_points": len(ground_truth),
        "alignment": {
            "scale": scale,
            "rotation": rotation.tolist(),
            "translation": translation.tolist(),
            "num_correspondences": len(source),
            "percentile": alignment_percentile,
        },
    }

    predicted_normals = _estimate_normals(reconstructed) if compute_normals else None
    ground_truth_normals = _estimate_normals(ground_truth) if compute_normals else None
    if predicted_normals is not None and ground_truth_normals is not None:
        normal_accuracy = np.abs(
            np.sum(ground_truth_normals[accuracy_index] * predicted_normals, axis=1)
        )
        normal_completion = np.abs(
            np.sum(ground_truth_normals * predicted_normals[completion_index], axis=1)
        )
        result.update(
            {
                "normal_accuracy": float(np.mean(normal_accuracy)),
                "normal_accuracy_median": float(np.median(normal_accuracy)),
                "normal_completion": float(np.mean(normal_completion)),
                "normal_completion_median": float(np.median(normal_completion)),
            }
        )
    else:
        result["normal_metrics"] = (
            "disabled by protocol"
            if not compute_normals
            else "not computed (install open3d)"
        )
    return result
