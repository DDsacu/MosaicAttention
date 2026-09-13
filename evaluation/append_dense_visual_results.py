"""Append dense VGGT inference to an existing pooling-contrast sample suite.

The existing avg/max/dual GLBs are reused. Dense points are filtered with the
same absolute confidence threshold that was previously pooled from those three
sparse methods, so the four columns remain directly comparable.
"""

from __future__ import annotations

import argparse
import json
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
    write_findings,
    write_report,
    write_viewer,
)

CONFIDENCE_NOTE = (
    "One absolute threshold pooled from avg/max/dual is applied unchanged to "
    "all four methods, including dense."
)


def dense_result_is_complete(output_dir: Path, sample: dict[str, Any]) -> bool:
    sample_dir = output_dir / sample.get("directory", "")
    dense = next(
        (method for method in sample.get("methods", []) if method.get("code") == "dense"),
        None,
    )
    if dense is None or set(dense.get("glb", {})) != {"all", "shared"}:
        return False
    return all((sample_dir / name).is_file() for name in dense["glb"].values())


def upsert_dense_result(sample: dict[str, Any], result: dict[str, Any]) -> None:
    sample["methods"] = [
        result,
        *(method for method in sample.get("methods", []) if method.get("code") != "dense"),
    ]
    sample.pop("dense_status", None)


def persist(output_dir: Path, manifest: dict[str, Any]) -> None:
    annotate_contrast_gaps(manifest)
    manifest["confidence_note"] = CONFIDENCE_NOTE
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_report(output_dir / "report.txt", manifest)
    write_findings(output_dir / "findings.txt", manifest)
    write_viewer(output_dir / "index.html", manifest)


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
    parser.add_argument("--preprocess-mode", choices=("crop", "pad"), default="crop")
    parser.add_argument(
        "--prediction-mode", choices=("pointmap", "depth"), default="pointmap"
    )
    parser.add_argument("--max-points", type=int, default=250_000)
    parser.add_argument("--hide-cameras", action="store_true")
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument(
        "--sample-id",
        nargs="*",
        help="Only process these manifest sample IDs (default: all samples)",
    )
    parser.add_argument(
        "--retry-oom",
        action="store_true",
        help="Retry samples previously recorded as dense OOM",
    )
    parser.add_argument(
        "--viewer-only",
        action="store_true",
        help="Regenerate the four-column page without loading the model",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_dir = args.output_dir.resolve()
    manifest_path = output_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    persist(output_dir, manifest)
    if args.viewer_only:
        print(f"Viewer: {output_dir / 'index.html'}", flush=True)
        return

    selected = set(args.sample_id or ())
    candidates = [
        sample
        for sample in manifest["samples"]
        if not selected or sample["id"] in selected
    ]
    unknown = selected - {sample["id"] for sample in candidates}
    if unknown:
        raise ValueError(f"Unknown --sample-id values: {', '.join(sorted(unknown))}")

    pending = []
    for sample in candidates:
        if dense_result_is_complete(output_dir, sample):
            print(f"[{sample['id']}/dense] already complete; skipping", flush=True)
            continue
        if sample.get("dense_status", {}).get("status") == "oom" and not args.retry_oom:
            print(f"[{sample['id']}/dense] previous OOM; skipping", flush=True)
            continue
        pending.append(sample)
    if not pending:
        print(f"No pending dense samples. Viewer: {output_dir / 'index.html'}", flush=True)
        return

    import torch

    from vggt.utils.load_fn import load_and_preprocess_images

    dtype = resolve_dtype(args.dtype, args.device)
    model = load_model(args.checkpoint, args.device)
    method = resolve_methods(["dense"])[0]
    key = confidence_key(args.prediction_mode)
    args.confidence = 0.0

    for sample in pending:
        images = None
        prediction = None
        converted = None
        try:
            print(
                f"[{sample['id']}/dense] running {sample['frame_count']} frames",
                flush=True,
            )
            sample_dir = output_dir / sample["directory"]
            inputs_path = sample_dir / "inputs.txt"
            image_paths = [
                Path(line).expanduser()
                for line in inputs_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            images = load_and_preprocess_images(
                [str(path) for path in image_paths], mode=args.preprocess_mode
            ).to(args.device)
            configure_method(model, method, args)
            prediction, stats = benchmark_method(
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
            threshold = float(sample["shared_confidence_threshold"])
            all_path = sample_dir / "dense_all.glb"
            shared_path = sample_dir / "dense_shared.glb"
            export_glb(converted, all_path, args)
            export_glb(apply_shared_threshold(converted, key, threshold), shared_path, args)
            upsert_dense_result(
                sample,
                {
                    "code": method.code,
                    "label": method.label,
                    **stats,
                    "actual_sparsity": None,
                    "glb": {"all": all_path.name, "shared": shared_path.name},
                    "confidence": confidence_stats(converted[key], threshold),
                },
            )
            persist(output_dir, manifest)
            print(f"[{sample['id']}/dense] complete", flush=True)
        except torch.cuda.OutOfMemoryError:
            images = prediction = converted = None
            torch.cuda.empty_cache()
            sample["dense_status"] = {
                "status": "oom",
                "message": (
                    "Dense attention OOM on this GPU; sparse results remain available."
                ),
            }
            persist(output_dir, manifest)
            print(f"[{sample['id']}/dense] OOM; recorded and continuing", flush=True)
        finally:
            images = prediction = converted = None
            if torch.device(args.device).type == "cuda":
                torch.cuda.empty_cache()

    print(f"Viewer: {output_dir / 'index.html'}", flush=True)
    print(f"Report: {output_dir / 'report.txt'}", flush=True)


if __name__ == "__main__":
    main()
