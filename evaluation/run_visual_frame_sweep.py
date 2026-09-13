"""Run a frame-count sweep and build a selectable three-method GLB gallery.

Each group samples the same temporal extent uniformly. Latency covers only the
synchronized model forward; peak memory is PyTorch peak allocated CUDA memory.
Model loading, preprocessing, and GLB export are excluded.
"""

from __future__ import annotations

import argparse
import html
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from evaluation.run_visual_inference import (
    IMAGE_SUFFIXES,
    benchmark_method,
    configure_method,
    export_glb,
    install_viewer_asset,
    load_model,
    predictions_to_numpy,
    resolve_dtype,
    resolve_methods,
)


def ordered_images(image_dir: Path) -> list[Path]:
    images = sorted(
        (
            path.resolve()
            for path in image_dir.expanduser().iterdir()
            if path.suffix.lower() in IMAGE_SUFFIXES
        ),
        key=lambda path: path.name,
    )
    color_images = [path for path in images if ".color." in path.name]
    if color_images:
        images = color_images
    if not images:
        raise ValueError(f"No supported images found in {image_dir}")
    return images


def uniform_sample(images: list[Path], count: int) -> list[Path]:
    if count < 2:
        raise ValueError("Each group needs at least two frames")
    if count > len(images):
        raise ValueError(f"Requested {count} frames, but only {len(images)} are available")
    indices = np.linspace(0, len(images) - 1, count, dtype=np.int64)
    return [images[int(index)] for index in indices]


def validate_frame_counts(values: list[int], available: int) -> list[int]:
    counts = list(dict.fromkeys(values))
    if len(counts) != 5:
        raise ValueError("--frame-counts must contain exactly five distinct values")
    if counts != sorted(counts) or counts[0] != 2:
        raise ValueError("--frame-counts must be increasing and start at 2")
    if counts[-1] > available:
        raise ValueError(f"Highest frame count {counts[-1]} exceeds {available} images")
    return counts


def write_sweep_report(path: Path, manifest: dict[str, Any]) -> None:
    lines = [
        (
            "sample\tframes\tmethod\tlatency_ms\tpeak_memory_gib\t"
            "actual_sparsity\twarmup\trepeats"
        )
    ]
    default_timing = manifest.get("timing", {})
    for group in manifest["groups"]:
        for method in group["methods"]:
            actual = method.get("actual_sparsity")
            actual_text = "" if actual is None else f"{actual:.6f}"
            lines.append(
                f"{group['label']}\t{group['frames']}\t{method['code']}\t"
                f"{method['latency_ms']:.3f}\t{method['peak_memory_gib']:.3f}\t"
                f"{actual_text}\t{method.get('warmup', default_timing.get('warmup', ''))}\t"
                f"{method.get('repeats', default_timing.get('repeats', ''))}"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_sweep_viewer(path: Path, manifest: dict[str, Any]) -> None:
    viewer_asset = html.escape(install_viewer_asset(path.parent), quote=True)
    payload = json.dumps(manifest, ensure_ascii=False).replace("<", "\\u003c")
    options = "".join(
        f'<option value="{index}">{html.escape(group["label"])} — '
        f'{group["frames"]} frames</option>'
        for index, group in enumerate(manifest["groups"])
    )
    cards = "".join(
        f"""
        <article class="card" data-method="{html.escape(code)}">
          <h2>{html.escape(label)}</h2>
          <model-viewer camera-controls shadow-intensity="1" exposure="1"></model-viewer>
          <p class="metrics"></p><a class="download" download>Download GLB</a>
        </article>"""
        for code, label in (
            ("avg", "Average pooling"),
            ("max", "Max pooling"),
            ("dual_budget", "Dual pooling"),
        )
    )
    path.write_text(
        f"""<!doctype html>
<html lang="en"><head>
  <meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
  <title>SparseVGGT frame sweep</title>
  <script type="module" src="{viewer_asset}"></script>
  <style>
    :root {{ color-scheme: dark; font-family: Inter, system-ui, sans-serif; }}
    body {{ margin: 0; padding: 24px; background: #0b1020; color: #eef2ff; }}
    header {{ max-width: 1100px; margin: 0 auto 22px; }}
    select {{ font: inherit; padding: 10px 14px; color: #eef2ff; background: #151c31; border: 1px solid #536181; border-radius: 8px; }}
    .grid {{ display: grid; grid-template-columns: repeat(3, minmax(300px, 1fr)); gap: 18px; }}
    .card {{ background: #151c31; border: 1px solid #2b3657; border-radius: 14px; padding: 14px; }}
    model-viewer {{ width: 100%; height: 560px; background: #f3f4f6; border-radius: 10px; }}
    h1, h2 {{ margin-top: 0; }} p {{ color: #b8c1db; }} a {{ color: #8ab4ff; }}
    @media (max-width: 1050px) {{ .grid {{ grid-template-columns: 1fr; }} }}
  </style>
</head><body>
  <header><h1>SparseVGGT frame-count comparison</h1>
    <p>Choose a sample size; avg, max, and dual use the same uniformly sampled input frames.</p>
    <label>Sample: <select id="sample-select">{options}</select></label>
  </header>
  <main class="grid">{cards}</main>
  <script type="application/json" id="manifest">{payload}</script>
  <script>
    const manifest = JSON.parse(document.getElementById('manifest').textContent);
    const select = document.getElementById('sample-select');
    function showGroup() {{
      const group = manifest.groups[Number(select.value)];
      for (const card of document.querySelectorAll('.card')) {{
        const result = group.methods.find(item => item.code === card.dataset.method);
        const source = `${{group.directory}}/${{result.glb}}`;
        card.querySelector('model-viewer').src = source;
        const warmup = result.warmup ?? manifest.timing?.warmup;
        const repeats = result.repeats ?? manifest.timing?.repeats;
        const protocol = repeats ? ` · ${{warmup}} warmup / ${{repeats}} repeats` : '';
        card.querySelector('.metrics').textContent = `${{result.latency_ms.toFixed(2)}} ms · ${{result.peak_memory_gib.toFixed(2)}} GiB · ${{group.frames}} frames${{protocol}}`;
        const link = card.querySelector('.download'); link.href = source;
        link.download = `${{group.label}}_${{result.code}}.glb`;
      }}
    }}
    select.addEventListener('change', showGroup); showGroup();
  </script>
</body></html>
""",
        encoding="utf-8",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument("--sample-name")
    parser.add_argument("--frame-counts", type=int, nargs=5, required=True)
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="First frame of the contiguous comparison window",
    )
    parser.add_argument("--method", nargs="+", default=["avg", "max", "dual"])
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume an existing --output-dir and skip completed method GLBs",
    )
    parser.add_argument("--checkpoint", default="facebook/VGGT-1B")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("auto", "float32", "float16", "bfloat16"), default="auto")
    parser.add_argument("--backend", choices=("fp16_sparse", "int8_fp16_sparse", "int8_fp8_sparse"), default="fp16_sparse")
    parser.add_argument("--sparse-ratio", type=float, default=0.5)
    parser.add_argument("--selection-scope", choices=("row", "head_global", "head_global_pure", "all_heads_global", "all_heads_global_safe"), default="row")
    parser.add_argument("--task-policy", choices=("none", "camera", "point"), default="none")
    parser.add_argument("--token-layout", choices=("frame_major_1d", "hybrid_2d"), default="frame_major_1d")
    parser.add_argument("--preprocess-mode", choices=("crop", "pad"), default="crop")
    parser.add_argument("--prediction-mode", choices=("pointmap", "depth"), default="pointmap")
    parser.add_argument("--confidence", type=float, default=50.0)
    parser.add_argument("--max-points", type=int, default=250_000)
    parser.add_argument("--hide-cameras", action="store_true")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    all_images = ordered_images(args.image_dir)
    counts = validate_frame_counts(args.frame_counts, len(all_images))
    if args.start_index < 0 or args.start_index + counts[-1] > len(all_images):
        raise ValueError("--start-index does not leave enough images for the largest group")
    comparison_window = all_images[args.start_index : args.start_index + counts[-1]]
    methods = resolve_methods(args.method)
    if {method.code for method in methods} != {"avg", "max", "dual_budget"}:
        raise ValueError("The gallery requires exactly: avg max dual")
    if not 0 <= args.sparse_ratio <= 1 or args.warmup < 0 or args.repeats < 1:
        raise ValueError("Invalid sparse ratio or benchmark repeat counts")

    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or Path("evaluation/outputs/visual_inference") / f"frame_sweep_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=args.resume)

    import torch

    from vggt.utils.load_fn import load_and_preprocess_images

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    torch.manual_seed(args.seed)
    dtype = resolve_dtype(args.dtype, args.device)
    print(f"Loading {args.checkpoint} on {args.device} ...", flush=True)
    model = load_model(args.checkpoint, args.device)
    sample_name = args.sample_name or args.image_dir.name
    manifest_path = output_dir / "manifest.json"
    if args.resume:
        if not manifest_path.is_file():
            raise ValueError("--resume requires an existing manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        window = manifest.get("comparison_window", {})
        if (
            manifest.get("sample_source") != str(args.image_dir.resolve())
            or window.get("start_index") != args.start_index
            or window.get("frame_count") != counts[-1]
        ):
            raise ValueError("Resume arguments do not match the existing comparison window")
    else:
        manifest: dict[str, Any] = {
            "sample_source": str(args.image_dir.resolve()),
            "comparison_window": {
                "start_index": args.start_index,
                "frame_count": counts[-1],
                "first_image": str(comparison_window[0]),
                "last_image": str(comparison_window[-1]),
            },
            "timing": {
                "warmup": args.warmup,
                "repeats": args.repeats,
                "scope": "synchronized model forward",
            },
            "groups": [],
        }

    for count in counts:
        selected = uniform_sample(comparison_window, count)
        label = f"{sample_name}_{count:03d}f"
        group_dir = output_dir / f"frames_{count:03d}"
        existing = next(
            (group for group in manifest["groups"] if group["frames"] == count), None
        )
        if existing is not None and all(
            (group_dir / result["glb"]).is_file() for result in existing["methods"]
        ) and {result["code"] for result in existing["methods"]} == {
            method.code for method in methods
        }:
            print(f"[{label}] already complete; skipping", flush=True)
            continue
        group_dir.mkdir(exist_ok=args.resume)
        (group_dir / "inputs.txt").write_text("\n".join(map(str, selected)) + "\n", encoding="utf-8")
        print(f"[{label}] preprocessing {count} frames", flush=True)
        images = load_and_preprocess_images([str(path) for path in selected], mode=args.preprocess_mode).to(args.device)
        group: dict[str, Any] = existing or {
            "label": label,
            "frames": count,
            "directory": group_dir.name,
            "methods": [],
        }
        if not group["methods"]:
            group["timing"] = {"warmup": args.warmup, "repeats": args.repeats}
        if existing is None:
            manifest["groups"].append(group)
            manifest["groups"].sort(key=lambda item: item["frames"])
        for method in methods:
            previous = next(
                (result for result in group["methods"] if result["code"] == method.code),
                None,
            )
            if previous is not None and (group_dir / previous["glb"]).is_file():
                print(f"[{label}/{method.code}] already complete; skipping", flush=True)
                continue
            print(f"[{label}/{method.code}] running", flush=True)
            runtime = configure_method(model, method, args)
            prediction, stats = benchmark_method(model, images, device=args.device, dtype=dtype, warmup=args.warmup, repeats=args.repeats)
            actual = runtime.actual_global_sparsity() if runtime is not None else None
            converted = predictions_to_numpy(
                prediction,
                tuple(images.shape[-2:]),
                include_depth_points=args.prediction_mode == "depth",
            )
            del prediction
            glb_path = group_dir / f"{method.code}.glb"
            export_glb(converted, glb_path, args)
            del converted
            group["methods"].append(
                {
                    "code": method.code,
                    "label": method.label,
                    "glb": glb_path.name,
                    **stats,
                    "actual_sparsity": actual,
                    "warmup": args.warmup,
                    "repeats": args.repeats,
                }
            )
            print(f"[{label}/{method.code}] {stats['latency_ms']:.2f} ms, {stats['peak_memory_gib']:.2f} GiB", flush=True)
            manifest_path.write_text(
                json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            write_sweep_report(output_dir / "report.txt", manifest)
        del images
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
        write_sweep_viewer(output_dir / "index.html", manifest)

    write_sweep_report(output_dir / "report.txt", manifest)
    write_sweep_viewer(output_dir / "index.html", manifest)
    print(f"Viewer: {(output_dir / 'index.html').resolve()}", flush=True)
    print(f"Report: {(output_dir / 'report.txt').resolve()}", flush=True)


if __name__ == "__main__":
    main()
