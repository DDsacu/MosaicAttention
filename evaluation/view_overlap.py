"""Shared view-overlap utilities for opt-in SparseVGGT experiments."""

from __future__ import annotations

import gzip
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ViewRecord:
    category: str
    sequence: str
    frame_number: int
    image_path: Path
    rotation: np.ndarray
    translation: np.ndarray


def uniform_indices(length: int, count: int) -> tuple[int, ...]:
    """Return deterministic, endpoint-preserving uniform indices."""
    if count <= 0 or count > length:
        raise ValueError(f"count must be in [1, {length}], got {count}")
    if count == 1:
        return (length // 2,)
    indices = np.rint(np.linspace(0, length - 1, count)).astype(np.int64)
    if len(np.unique(indices)) != count:
        raise RuntimeError("Uniform sampling unexpectedly produced duplicate indices")
    return tuple(int(value) for value in indices)


def load_local_sequences(root: str | Path, categories: tuple[str, ...] | None = None):
    """Load only annotation frames whose images are present below ``root``."""
    root = Path(root).expanduser().resolve()
    if categories is None:
        categories = tuple(sorted(path.name for path in root.iterdir() if path.is_dir()))
    result: dict[tuple[str, str], list[ViewRecord]] = {}
    for category in categories:
        annotation = root / category / "frame_annotations.jgz"
        if not annotation.is_file():
            continue
        with gzip.open(annotation, "rt", encoding="utf-8") as handle:
            payload = json.load(handle)
        if (
            isinstance(payload, dict)
            and payload
            and all(isinstance(value, list) for value in payload.values())
        ):
            rows = []
            for sequence, values in payload.items():
                for value in values:
                    row = dict(value)
                    row.setdefault("sequence_name", sequence)
                    rows.append(row)
        else:
            rows = list(payload.values()) if isinstance(payload, dict) else list(payload)
        for row in rows:
            sequence = row.get("sequence_name")
            relative = row.get("filepath") or row.get("image", {}).get("path")
            viewpoint = row.get("viewpoint") or row
            rotation = viewpoint.get("R")
            translation = viewpoint.get("T")
            if not sequence or not relative or rotation is None or translation is None:
                continue
            image_path = root / relative
            if not image_path.is_file():
                continue
            frame_number = row.get("frame_number")
            if frame_number is None:
                digits = "".join(character for character in image_path.stem if character.isdigit())
                frame_number = int(digits) if digits else 0
            result.setdefault((category, sequence), []).append(
                ViewRecord(
                    category=category,
                    sequence=sequence,
                    frame_number=int(frame_number),
                    image_path=image_path,
                    rotation=np.asarray(rotation, dtype=np.float64),
                    translation=np.asarray(translation, dtype=np.float64),
                )
            )
    for records in result.values():
        records.sort(key=lambda record: record.frame_number)
    return result


def pt3d_to_opencv(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    """Match the CO3Dv2 conversion used by the official-style evaluator."""
    rotation = np.asarray(rotation, dtype=np.float64).copy()
    translation = np.asarray(translation, dtype=np.float64).copy()
    translation[:2] *= -1
    rotation[:, :2] *= -1
    return np.hstack((rotation.T, translation[:, None]))


def ground_truth_w2c(records: list[ViewRecord]) -> np.ndarray:
    return np.stack([pt3d_to_opencv(record.rotation, record.translation) for record in records])


def pose_affinity(
    records: list[ViewRecord],
    *,
    angle_sigma_degrees: float = 25.0,
    baseline_sigma: float = 0.35,
) -> np.ndarray:
    """Build a symmetric GT-pose view-affinity proxy in [0, 1].

    CO3Dv2 few-view annotations do not include local depth maps.  This proxy is
    deliberately named affinity rather than geometric overlap: it combines
    relative camera rotation with baseline normalized by the scene camera
    radius.  It is suitable for correlation/oracle analysis, not deployment.
    """
    if len(records) < 2:
        return np.ones((len(records), len(records)), dtype=np.float64)
    extrinsics = ground_truth_w2c(records)
    rotations = extrinsics[:, :3, :3]
    translations = extrinsics[:, :3, 3]
    centers = -np.einsum("nij,nj->ni", np.transpose(rotations, (0, 2, 1)), translations)
    center_reference = np.median(centers, axis=0)
    radius = np.median(np.linalg.norm(centers - center_reference, axis=1))
    radius = max(float(radius), 1e-8)
    count = len(records)
    affinity = np.eye(count, dtype=np.float64)
    angle_sigma = math.radians(angle_sigma_degrees)
    for first in range(count):
        for second in range(first + 1, count):
            relative = rotations[first] @ rotations[second].T
            cosine = np.clip((np.trace(relative) - 1.0) / 2.0, -1.0, 1.0)
            angle = math.acos(float(cosine))
            baseline = float(np.linalg.norm(centers[first] - centers[second]) / radius)
            score = math.exp(
                -0.5 * (angle / angle_sigma) ** 2 - 0.5 * (baseline / baseline_sigma) ** 2
            )
            affinity[first, second] = affinity[second, first] = score
    return affinity


def sequence_affinity_score(affinity: np.ndarray, neighbors: int = 2) -> float:
    if affinity.shape[0] < 2:
        return 1.0
    off_diagonal = affinity.copy()
    np.fill_diagonal(off_diagonal, -np.inf)
    keep = min(neighbors, affinity.shape[0] - 1)
    nearest = np.partition(off_diagonal, -keep, axis=1)[:, -keep:]
    return float(np.mean(nearest))


def spearman_correlation(first: np.ndarray, second: np.ndarray) -> float | None:
    first = np.asarray(first, dtype=np.float64).reshape(-1)
    second = np.asarray(second, dtype=np.float64).reshape(-1)
    finite = np.isfinite(first) & np.isfinite(second)
    first, second = first[finite], second[finite]
    if len(first) < 2 or np.ptp(first) == 0.0 or np.ptp(second) == 0.0:
        return None

    def ranks(values: np.ndarray) -> np.ndarray:
        order = np.argsort(values, kind="mergesort")
        result = np.empty(len(values), dtype=np.float64)
        start = 0
        while start < len(values):
            end = start + 1
            while end < len(values) and values[order[end]] == values[order[start]]:
                end += 1
            result[order[start:end]] = 0.5 * (start + end - 1)
            start = end
        return result

    return float(np.corrcoef(ranks(first), ranks(second))[0, 1])


def maximum_spanning_tree_edges(affinity: np.ndarray) -> tuple[tuple[int, int], ...]:
    """Deterministic Prim maximum spanning tree for a dense affinity matrix."""
    count = affinity.shape[0]
    if affinity.shape != (count, count):
        raise ValueError("Affinity must be square")
    if count <= 1:
        return ()
    selected = {0}
    edges: list[tuple[int, int]] = []
    while len(selected) < count:
        candidate = None
        for first in sorted(selected):
            for second in range(count):
                if second in selected:
                    continue
                key = (float(affinity[first, second]), -first, -second)
                if candidate is None or key > candidate[0]:
                    candidate = (key, first, second)
        if candidate is None:
            raise RuntimeError("Could not construct a spanning tree")
        _, first, second = candidate
        selected.add(second)
        edges.append((first, second))
    return tuple(edges)


def fixed_budget_frame_masks(
    attention: np.ndarray,
    affinity: np.ndarray,
    *,
    keep_ratio: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return equal-budget attention-only and graph-preserving directed masks."""
    attention = np.asarray(attention, dtype=np.float64)
    if attention.ndim != 2 or attention.shape[0] != attention.shape[1]:
        raise ValueError("Attention must be a square frame matrix")
    count = attention.shape[0]
    total_budget = max(count, round(keep_ratio * count * count))
    tree = maximum_spanning_tree_edges(affinity)
    forced_graph = np.eye(count, dtype=bool)
    for first, second in tree:
        forced_graph[first, second] = True
        forced_graph[second, first] = True
    total_budget = max(total_budget, int(forced_graph.sum()))
    total_budget = min(total_budget, count * count)

    def fill(forced: np.ndarray) -> np.ndarray:
        mask = forced.copy()
        remaining = total_budget - int(mask.sum())
        if remaining:
            candidates = attention.copy()
            candidates[mask] = -np.inf
            indices = np.argpartition(candidates.reshape(-1), -remaining)[-remaining:]
            mask.reshape(-1)[indices] = True
        return mask

    return fill(np.eye(count, dtype=bool)), fill(forced_graph)


def is_connected(mask: np.ndarray) -> bool:
    undirected = np.asarray(mask, dtype=bool) | np.asarray(mask, dtype=bool).T
    if len(undirected) <= 1:
        return True
    visited = {0}
    frontier = [0]
    while frontier:
        node = frontier.pop()
        for neighbor in np.flatnonzero(undirected[node]):
            neighbor = int(neighbor)
            if neighbor not in visited:
                visited.add(neighbor)
                frontier.append(neighbor)
    return len(visited) == len(undirected)
