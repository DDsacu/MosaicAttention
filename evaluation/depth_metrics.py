"""Scale-aligned multi-view depth metrics and collapse diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np


def _edge_statistics(
    predicted: np.ndarray,
    target: np.ndarray,
    valid: np.ndarray,
    *,
    edge_relative_threshold: float,
) -> dict[str, float | int]:
    log_predicted = np.log(predicted.clip(min=1e-6))
    log_target = np.log(target.clip(min=1e-6))
    gradient_error_sum = 0.0
    gradient_count = 0
    true_positive = false_positive = false_negative = 0
    edge_threshold = np.log1p(edge_relative_threshold)

    for axis in (-1, -2):
        leading = [slice(None)] * valid.ndim
        trailing = [slice(None)] * valid.ndim
        leading[axis] = slice(None, -1)
        trailing[axis] = slice(1, None)
        pair_valid = valid[tuple(leading)] & valid[tuple(trailing)]
        pred_gradient = log_predicted[tuple(trailing)] - log_predicted[tuple(leading)]
        target_gradient = log_target[tuple(trailing)] - log_target[tuple(leading)]
        gradient_error_sum += float(
            np.abs(pred_gradient[pair_valid] - target_gradient[pair_valid]).sum()
        )
        gradient_count += int(pair_valid.sum())
        predicted_edge = np.abs(pred_gradient) >= edge_threshold
        target_edge = np.abs(target_gradient) >= edge_threshold
        true_positive += int((pair_valid & predicted_edge & target_edge).sum())
        false_positive += int((pair_valid & predicted_edge & ~target_edge).sum())
        false_negative += int((pair_valid & ~predicted_edge & target_edge).sum())

    precision_denominator = true_positive + false_positive
    recall_denominator = true_positive + false_negative
    precision = true_positive / precision_denominator if precision_denominator else 0.0
    recall = true_positive / recall_denominator if recall_denominator else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "log_gradient_l1": gradient_error_sum / max(gradient_count, 1),
        "edge_precision": precision,
        "edge_recall": recall,
        "edge_f1": f1,
        "edge_true_positive": true_positive,
        "edge_false_positive": false_positive,
        "edge_false_negative": false_negative,
    }


def evaluate_depth(
    predicted_depth: np.ndarray,
    target_depth: np.ndarray,
    *,
    min_depth: float = 1e-3,
    max_depth: float = 10.0,
    edge_relative_threshold: float = 0.05,
) -> dict[str, Any]:
    """Use one median scale for the whole scene, preserving frame-scale drift."""
    predicted = np.asarray(predicted_depth, dtype=np.float64).squeeze(-1)
    target = np.asarray(target_depth, dtype=np.float64)
    if predicted.shape != target.shape or predicted.ndim != 3:
        raise ValueError(
            f"Expected matching [frames,height,width] depth arrays, got "
            f"predicted={predicted.shape}, target={target.shape}"
        )
    valid = (
        np.isfinite(predicted)
        & np.isfinite(target)
        & (predicted > min_depth)
        & (target > min_depth)
        & (target <= max_depth)
    )
    if not np.any(valid):
        raise ValueError("No valid depth pixels")

    scale = float(np.median(target[valid] / predicted[valid]))
    predicted = predicted * scale
    absolute_relative = np.abs(predicted[valid] - target[valid]) / target[valid]
    squared_relative = (predicted[valid] - target[valid]) ** 2 / target[valid]
    log_difference = np.log(predicted[valid]) - np.log(target[valid])
    ratio = np.maximum(predicted[valid] / target[valid], target[valid] / predicted[valid])

    frame_scales = []
    for frame in range(len(target)):
        frame_valid = valid[frame]
        if np.any(frame_valid):
            frame_scales.append(
                float(np.median(target[frame][frame_valid] / predicted_depth[frame].squeeze(-1)[frame_valid]))
            )
    log_frame_scales = np.log(np.asarray(frame_scales, dtype=np.float64))
    result: dict[str, Any] = {
        "scale": scale,
        "abs_rel": float(absolute_relative.mean()),
        "sq_rel": float(squared_relative.mean()),
        "rmse": float(np.sqrt(np.mean((predicted[valid] - target[valid]) ** 2))),
        "rmse_log": float(np.sqrt(np.mean(log_difference**2))),
        "silog": float(
            100.0
            * np.sqrt(max(float(np.mean(log_difference**2) - np.mean(log_difference) ** 2), 0.0))
        ),
        "delta1": float(np.mean(ratio < 1.25)),
        "delta2": float(np.mean(ratio < 1.25**2)),
        "delta3": float(np.mean(ratio < 1.25**3)),
        "frame_scale_log_std": float(log_frame_scales.std()) if len(frame_scales) > 1 else 0.0,
        "num_frames": len(target),
        "num_valid_pixels": int(valid.sum()),
        "alignment": "single scene-global median scale",
    }
    result.update(
        _edge_statistics(
            predicted,
            target,
            valid,
            edge_relative_threshold=edge_relative_threshold,
        )
    )
    return result
