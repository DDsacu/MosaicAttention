"""Attach scene-level geometry metrics from completed evaluation JSONs to a viewer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from evaluation.common import write_json_atomic
from evaluation.run_visual_collapse_suite import write_viewer

METHOD_FILES = {
    "avg": ("avg", "avg"),
    "max": ("max", "max"),
    "dual_budget": ("dual", "dual_budget"),
}


def load_scene_metrics(
    path: Path,
    *,
    dataset: str,
    scene: str,
    frame_count: int,
    expected_attention: str,
    expected_pool_mode: str | None = None,
    expected_ratio: float | None = None,
) -> tuple[dict[str, float], dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("dataset") != dataset:
        raise ValueError(f"Dataset mismatch in {path}")
    if payload.get("max_frames") != frame_count:
        raise ValueError(f"Frame-count protocol mismatch in {path}")
    record = payload.get("scenes", {}).get(scene)
    if not record or record.get("num_frames") != frame_count:
        raise ValueError(f"Scene {scene!r} is missing or incomplete in {path}")
    model = payload.get("model", {})
    if model.get("attention") != expected_attention:
        raise ValueError(f"Attention mismatch in {path}")
    if expected_pool_mode is not None and model.get("pool_mode") != expected_pool_mode:
        raise ValueError(f"Pooling mismatch in {path}")
    if expected_ratio is not None and abs(model.get("sparse_ratio", -1) - expected_ratio) > 1e-8:
        raise ValueError(f"Sparse-ratio mismatch in {path}")
    metrics = {
        "depth_abs_rel": float(record["depth"]["abs_rel"]),
        "completion": float(record["reconstruction"]["completion"]),
        "chamfer": float(record["reconstruction"]["chamfer"]),
    }
    signature = {
        "dataset": payload["dataset"],
        "stride": payload["stride"],
        "max_frames": payload["max_frames"],
        "seed": payload["seed"],
        "checkpoint": model.get("checkpoint"),
    }
    return metrics, signature


def enrich_manifest(
    manifest: dict[str, Any],
    *,
    evaluation_dir: Path,
    sample_id: str,
) -> None:
    sample = next((item for item in manifest["samples"] if item["id"] == sample_id), None)
    if sample is None:
        raise ValueError(f"Viewer sample {sample_id!r} was not found")
    dataset = sample["dataset"]
    scene = sample["scene"]
    frames = sample["frame_count"]
    prefix = f"geometry_{dataset}"
    dense_metrics, reference_signature = load_scene_metrics(
        evaluation_dir / f"{prefix}_dense.json",
        dataset=dataset,
        scene=scene,
        frame_count=frames,
        expected_attention="dense",
    )
    sample["dense"]["geometry_metrics"] = dense_metrics
    sources = [f"{prefix}_dense.json"]
    for ratio_key, comparison in sample["comparisons"].items():
        ratio = float(comparison["requested_sparsity"])
        for code, (file_code, pool_mode) in METHOD_FILES.items():
            name = f"{prefix}_{file_code}_{ratio_key}.json"
            metrics, signature = load_scene_metrics(
                evaluation_dir / name,
                dataset=dataset,
                scene=scene,
                frame_count=frames,
                expected_attention="sparse",
                expected_pool_mode=pool_mode,
                expected_ratio=ratio,
            )
            if signature != reference_signature:
                raise ValueError(f"Evaluation signature mismatch in {name}")
            comparison["methods"][code]["geometry_metrics"] = metrics
            sources.append(name)
    sample["geometry_metric_sources"] = sources
    sample["geometry_metric_signature"] = reference_signature
    manifest["geometry_metric_note"] = (
        "Green Room GT metrics use the same NRGBD stride=40, 10-frame protocol. "
        "Depth is scene-median-scale AbsRel; completion is GT-to-prediction mean "
        "distance; Chamfer is symmetric mean distance. All three are lower-is-better."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--result-dir", type=Path, required=True)
    parser.add_argument("--evaluation-dir", type=Path, required=True)
    parser.add_argument("--sample-id", required=True)
    args = parser.parse_args()
    manifest_path = args.result_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    enrich_manifest(
        manifest,
        evaluation_dir=args.evaluation_dir,
        sample_id=args.sample_id,
    )
    write_json_atomic(manifest_path, manifest)
    write_viewer(args.result_dir / "index.html", manifest)
    print(f"Updated: {(args.result_dir / 'index.html').resolve()}")


if __name__ == "__main__":
    main()
