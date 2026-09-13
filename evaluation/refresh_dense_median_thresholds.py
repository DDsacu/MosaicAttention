"""Refresh shared GLBs using each scene's median valid dense confidence.

Existing ``all`` GLBs and their recorded latency/peak-memory measurements are
preserved. Each method is rerun only to obtain confidence values and rebuild
its ``shared`` GLB with the same scene-specific absolute threshold.
"""

from __future__ import annotations

import argparse
import fcntl
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from evaluation.run_visual_inference import (
    benchmark_method,
    configure_method,
    export_glb,
    load_model,
    predictions_to_numpy,
    resolve_dtype,
    resolve_methods,
)
from evaluation.run_visual_sample_suite import (
    annotate_contrast_gaps,
    apply_shared_threshold,
    confidence_key,
    confidence_stats,
    dense_median_confidence_threshold,
    write_findings,
    write_report,
    write_viewer,
)

CONFIDENCE_NOTE = (
    "Each scene uses the median valid dense confidence as one absolute "
    "threshold for Dense/Avg/Max/Dual."
)


def persist(output_dir: Path, manifest: dict[str, Any]) -> None:
    annotate_contrast_gaps(manifest)
    manifest.pop("shared_confidence_percentile", None)
    manifest["shared_confidence_threshold_strategy"] = (
        "per_scene_dense_valid_median"
    )
    manifest["confidence_note"] = CONFIDENCE_NOTE
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_report(output_dir / "report.txt", manifest)
    write_findings(output_dir / "findings.txt", manifest)
    write_viewer(output_dir / "index.html", manifest)


def persist_sample(
    output_dir: Path, sample: dict[str, Any]
) -> dict[str, Any]:
    """Merge one sample under a file lock so disjoint GPU workers are safe."""
    lock_path = output_dir / ".threshold_refresh.lock"
    with lock_path.open("a", encoding="utf-8") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        manifest_path = output_dir / "manifest.json"
        current = json.loads(manifest_path.read_text(encoding="utf-8"))
        index = next(
            index
            for index, existing in enumerate(current["samples"])
            if existing["id"] == sample["id"]
        )
        current["samples"][index] = sample
        persist(output_dir, current)
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    return current


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", default="facebook/VGGT-1B")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--dtype",
        choices=("auto", "float32", "float16", "bfloat16"),
        default="auto",
    )
    parser.add_argument(
        "--backend",
        choices=("fp16_sparse", "int8_fp16_sparse", "int8_fp8_sparse"),
        default="fp16_sparse",
    )
    parser.add_argument("--sparse-ratio", type=float, default=0.5)
    parser.add_argument(
        "--selection-scope",
        choices=(
            "row",
            "head_global",
            "head_global_pure",
            "all_heads_global",
            "all_heads_global_safe",
        ),
        default="row",
    )
    parser.add_argument("--task-policy", choices=("none", "camera", "point"), default="none")
    parser.add_argument(
        "--token-layout", choices=("frame_major_1d", "hybrid_2d"), default="frame_major_1d"
    )
    parser.add_argument("--preprocess-mode", choices=("crop", "pad"), default="crop")
    parser.add_argument(
        "--prediction-mode", choices=("pointmap", "depth"), default="pointmap"
    )
    parser.add_argument("--max-points", type=int, default=250_000)
    parser.add_argument("--hide-cameras", action="store_true")
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--sample-id", nargs="*")
    parser.add_argument("--retry-oom", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_dir = args.output_dir.resolve()
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    selected = set(args.sample_id or ())
    samples = [
        sample
        for sample in manifest["samples"]
        if not selected or sample["id"] in selected
    ]
    unknown = selected - {sample["id"] for sample in samples}
    if unknown:
        raise ValueError(f"Unknown --sample-id values: {', '.join(sorted(unknown))}")

    import torch

    from vggt.utils.load_fn import load_and_preprocess_images

    dtype = resolve_dtype(args.dtype, args.device)
    model = load_model(args.checkpoint, args.device)
    methods = resolve_methods(["dense", "avg", "max", "dual"])
    key = confidence_key(args.prediction_mode)
    args.confidence = 0.0

    for sample in samples:
        if (
            sample.get("threshold_refresh_status", {}).get("status") == "complete"
            and sample.get("shared_confidence_threshold_source") == "dense_valid_median"
        ):
            print(f"[{sample['id']}] already refreshed; skipping", flush=True)
            continue
        if (
            sample.get("threshold_refresh_status", {}).get("status") == "oom"
            and not args.retry_oom
        ):
            print(f"[{sample['id']}] previous OOM; skipping", flush=True)
            continue

        sample_dir = output_dir / sample["directory"]
        inputs_path = sample_dir / "inputs.txt"
        image_paths = [
            Path(line).expanduser()
            for line in inputs_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        temp_paths: list[tuple[Path, Path]] = []
        method_confidence: dict[str, dict[str, float]] = {}
        images = prediction = converted = None
        threshold: float | None = None
        success = False
        try:
            images = load_and_preprocess_images(
                [str(path) for path in image_paths], mode=args.preprocess_mode
            ).to(args.device)
            for method in methods:
                print(f"[{sample['id']}/{method.code}] refreshing shared GLB", flush=True)
                configure_method(model, method, args)
                prediction, _ = benchmark_method(
                    model,
                    images,
                    device=args.device,
                    dtype=dtype,
                    warmup=args.warmup,
                    repeats=args.repeats,
                )
                converted = predictions_to_numpy(
                    prediction,
                    tuple(images.shape[-2:]),
                    include_depth_points=args.prediction_mode == "depth",
                )
                prediction = None
                if method.is_dense:
                    threshold = dense_median_confidence_threshold(converted, key)
                assert threshold is not None
                temporary = sample_dir / f".{method.code}_shared.tmp.glb"
                final = sample_dir / f"{method.code}_shared.glb"
                export_glb(apply_shared_threshold(converted, key, threshold), temporary, args)
                temp_paths.append((temporary, final))
                method_confidence[method.code] = confidence_stats(converted[key], threshold)
                converted = None

            for temporary, final in temp_paths:
                temporary.replace(final)
            by_code = {method["code"]: method for method in sample["methods"]}
            for method in methods:
                by_code[method.code]["confidence"] = method_confidence[method.code]
                by_code[method.code]["glb"]["shared"] = f"{method.code}_shared.glb"
            sample["shared_confidence_threshold"] = threshold
            sample["shared_confidence_threshold_source"] = "dense_valid_median"
            sample["threshold_refresh_status"] = {
                "status": "complete",
                "updated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
            }
            manifest = persist_sample(output_dir, sample)
            success = True
            print(f"[{sample['id']}] threshold={threshold:.6f} complete", flush=True)
        except torch.OutOfMemoryError:
            images = prediction = converted = None
            torch.cuda.empty_cache()
            sample["threshold_refresh_status"] = {
                "status": "oom",
                "message": "Threshold refresh OOM; previous shared GLBs were preserved.",
            }
            manifest = persist_sample(output_dir, sample)
            print(f"[{sample['id']}] OOM; previous GLBs preserved", flush=True)
        finally:
            images = prediction = converted = None
            if not success:
                for temporary, _ in temp_paths:
                    temporary.unlink(missing_ok=True)
            if torch.device(args.device).type == "cuda":
                torch.cuda.empty_cache()

    print(f"Viewer: {output_dir / 'index.html'}", flush=True)


if __name__ == "__main__":
    main()
