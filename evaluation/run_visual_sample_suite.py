"""Run a heterogeneous sample suite for qualitative dense/avg/max/dual comparison.

For every sample, this exporter creates two fair visualization variants:
``all`` keeps every valid point, while ``shared`` applies the median valid
dense-confidence value as one absolute threshold shared by all four methods.
This avoids independently keeping the same percentile from each method and
hiding confidence-distribution differences.
"""

from __future__ import annotations

import argparse
import html
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps

from evaluation.run_visual_frame_sweep import ordered_images, uniform_sample
from evaluation.run_visual_inference import (
    benchmark_method,
    configure_method,
    export_glb,
    install_viewer_asset,
    load_model,
    predictions_to_numpy,
    resolve_dtype,
    resolve_methods,
)


def select_images(spec: dict[str, Any]) -> list[Path]:
    images = ordered_images(Path(spec["image_dir"]))
    count = int(spec["frame_count"])
    start = int(spec.get("start_index", 0))
    window_count = int(spec.get("window_count", len(images) - start))
    window = images[start : start + window_count]
    if len(window) != window_count:
        raise ValueError(f"Sample {spec['id']}: requested window exceeds image sequence")
    return uniform_sample(window, count)


def confidence_key(prediction_mode: str) -> str:
    return "world_points_conf" if prediction_mode == "pointmap" else "depth_conf"


def shared_confidence_threshold(
    predictions: dict[str, dict[str, Any]], key: str, percentile: float
) -> float:
    values = []
    for prediction in predictions.values():
        confidence = np.asarray(prediction[key]).reshape(-1)
        values.append(confidence[np.isfinite(confidence) & (confidence > 1e-5)])
    valid = np.concatenate(values)
    if valid.size == 0:
        return 0.0
    return float(np.percentile(valid, percentile))


def dense_median_confidence_threshold(
    prediction: dict[str, Any], key: str
) -> float:
    confidence = np.asarray(prediction[key]).reshape(-1)
    valid = confidence[np.isfinite(confidence) & (confidence > 1e-5)]
    if valid.size == 0:
        return 0.0
    return float(np.median(valid))


def confidence_stats(confidence: np.ndarray, threshold: float) -> dict[str, float]:
    values = np.asarray(confidence).reshape(-1)
    values = values[np.isfinite(values) & (values > 1e-5)]
    if values.size == 0:
        return {
            "mean": 0.0,
            "p10": 0.0,
            "p50": 0.0,
            "p90": 0.0,
            "shared_retained_fraction": 0.0,
        }
    p10, p50, p90 = np.percentile(values, (10, 50, 90))
    return {
        "mean": float(values.mean()),
        "p10": float(p10),
        "p50": float(p50),
        "p90": float(p90),
        "shared_retained_fraction": float(np.mean(values >= threshold)),
    }


def apply_shared_threshold(
    prediction: dict[str, Any], key: str, threshold: float
) -> dict[str, Any]:
    result = dict(prediction)
    confidence = np.array(prediction[key], copy=True)
    confidence[confidence < threshold] = 0.0
    result[key] = confidence
    return result


def write_input_thumbnails(
    image_paths: list[Path], output_dir: Path, maximum: int = 8
) -> list[str]:
    target = output_dir / "inputs"
    target.mkdir(exist_ok=True)
    indices = np.linspace(0, len(image_paths) - 1, min(maximum, len(image_paths)), dtype=np.int64)
    names = []
    for output_index, input_index in enumerate(indices):
        image = Image.open(image_paths[int(input_index)]).convert("RGB")
        image = ImageOps.contain(image, (320, 220), method=Image.Resampling.LANCZOS)
        name = f"{output_index:02d}.jpg"
        image.save(target / name, quality=88)
        names.append(f"inputs/{name}")
    return names


def sample_is_complete(output_dir: Path, sample: dict[str, Any]) -> bool:
    sample_dir = output_dir / sample.get("directory", "")
    methods = {method.get("code"): method for method in sample.get("methods", [])}
    required = ("dense", "avg", "max", "dual_budget")
    if not all(code in methods for code in required):
        return False
    for code in required:
        method = methods[code]
        glbs = method.get("glb", {})
        if set(glbs) != {"all", "shared"}:
            return False
        if not all((sample_dir / glbs[variant]).is_file() for variant in glbs):
            return False
    return True


def write_report(path: Path, manifest: dict[str, Any]) -> None:
    lines = [
        (
            "sample\tframes\tmethod\tlatency_ms\tpeak_memory_gib\tactual_sparsity\t"
            "conf_mean\tconf_p10\tconf_p50\tconf_p90\tshared_retained_fraction"
        )
    ]
    for sample in manifest["samples"]:
        for method in sample["methods"]:
            confidence = method["confidence"]
            sparsity = method.get("actual_sparsity")
            sparsity_text = "dense" if sparsity is None else f"{sparsity:.6f}"
            lines.append(
                f"{sample['id']}\t{sample['frame_count']}\t{method['code']}\t"
                f"{method['latency_ms']:.3f}\t{method['peak_memory_gib']:.3f}\t"
                f"{sparsity_text}\t{confidence['mean']:.6f}\t"
                f"{confidence['p10']:.6f}\t{confidence['p50']:.6f}\t"
                f"{confidence['p90']:.6f}\t"
                f"{confidence['shared_retained_fraction']:.6f}"
            )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def annotate_contrast_gaps(manifest: dict[str, Any]) -> None:
    for sample in manifest["samples"]:
        by_code = {method["code"]: method for method in sample["methods"]}
        avg = by_code["avg"]["confidence"]["shared_retained_fraction"]
        maximum = by_code["max"]["confidence"]["shared_retained_fraction"]
        sample["avg_max_shared_retained_gap"] = abs(avg - maximum)


def write_findings(path: Path, manifest: dict[str, Any]) -> None:
    ranked = sorted(
        manifest["samples"],
        key=lambda sample: sample["avg_max_shared_retained_gap"],
        reverse=True,
    )
    lines = [
        "Pooling contrast qualitative-suite ranking",
        "",
        (
            "This ranking uses the absolute avg-vs-max difference in retained point "
            "fraction under one shared confidence threshold."
        ),
        (
            "It identifies samples worth inspecting; it does not establish that removed "
            "points are noise rather than fine detail."
        ),
        "",
        "rank\tsample\tframes\tavg_retained\tmax_retained\tdual_retained\tabs_gap",
    ]
    for rank, sample in enumerate(ranked, start=1):
        by_code = {method["code"]: method for method in sample["methods"]}
        retained = {
            code: by_code[code]["confidence"]["shared_retained_fraction"]
            for code in ("avg", "max", "dual_budget")
        }
        lines.append(
            f"{rank}\t{sample['id']}\t{sample['frame_count']}\t"
            f"{retained['avg']:.6f}\t{retained['max']:.6f}\t"
            f"{retained['dual_budget']:.6f}\t"
            f"{sample['avg_max_shared_retained_gap']:.6f}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_viewer(path: Path, manifest: dict[str, Any]) -> None:
    viewer_asset = html.escape(install_viewer_asset(path.parent), quote=True)
    payload = json.dumps(manifest, ensure_ascii=False).replace("<", "\\u003c")
    recommended_index = max(
        range(len(manifest["samples"])),
        key=lambda index: manifest["samples"][index].get(
            "avg_max_shared_retained_gap", 0.0
        ),
    )
    grouped: dict[int, list[tuple[int, dict[str, Any]]]] = {}
    for index, sample in enumerate(manifest["samples"]):
        grouped.setdefault(sample["frame_count"], []).append((index, sample))
    options = "".join(
        f'<optgroup label="{frames} frames">'
        + "".join(
            f'<option value="{index}"{" selected" if index == recommended_index else ""}>'
            f'{"★ " if index == recommended_index else ""}'
            f'{html.escape(sample["title"])}</option>'
            for index, sample in samples
        )
        + "</optgroup>"
        for frames, samples in sorted(grouped.items())
    )
    cards = "".join(
        f"""
        <article class="card" data-method="{code}">
          <h2>{html.escape(label)}</h2>
          <model-viewer camera-controls shadow-intensity="1" exposure="1"></model-viewer>
          <p class="metrics"></p><p class="confidence"></p>
          <a class="download" download>Download GLB</a>
        </article>"""
        for code, label in (
            ("dense", "Dense attention"),
            ("avg", "Average pooling"),
            ("max", "Max pooling"),
            ("dual_budget", "Dual pooling"),
        )
    )
    path.write_text(
        f"""<!doctype html>
<html lang="en"><head>
  <meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Pooling contrast sample suite</title>
  <script type="module" src="{viewer_asset}"></script>
  <style>
    :root {{ color-scheme: dark; font-family: Inter, system-ui, sans-serif; }}
    body {{ margin: 0; padding: 22px; background: #0b1020; color: #eef2ff; }}
    header {{ max-width: 1480px; margin: 0 auto 18px; }}
    .controls {{ display: flex; flex-wrap: wrap; gap: 14px; align-items: center; }}
    select {{ font: inherit; padding: 9px 12px; color: #eef2ff; background: #151c31; border: 1px solid #536181; border-radius: 8px; }}
    .hypothesis {{ padding: 12px; background: #121a2d; border-left: 4px solid #769cff; }}
    .inputs {{ display: flex; gap: 8px; overflow-x: auto; margin: 12px 0 18px; }}
    .inputs img {{ height: 110px; border-radius: 7px; }}
    .grid {{ display: grid; grid-template-columns: repeat(4, minmax(260px, 1fr)); gap: 16px; }}
    .card {{ background: #151c31; border: 1px solid #2b3657; border-radius: 14px; padding: 13px; }}
    model-viewer {{ width: 100%; height: 520px; background: #f3f4f6; border-radius: 10px; }}
    h1, h2 {{ margin-top: 0; }} p {{ color: #b8c1db; }} a {{ color: #8ab4ff; }}
    @media (max-width: 1180px) {{ .grid {{ grid-template-columns: repeat(2, minmax(280px, 1fr)); }} }}
    @media (max-width: 680px) {{ .grid {{ grid-template-columns: 1fr; }} }}
  </style>
</head><body>
  <header><h1>Dense / Avg / Max / Dual pooling contrast suite</h1>
    <div class="controls">
      <label>Sample: <select id="sample-select">{options}</select></label>
      <label>Point view: <select id="variant-select">
        <option value="all">All valid points</option>
        <option value="shared">Shared confidence threshold</option>
      </select></label>
    </div>
    <p id="description"></p><p id="confidence-note"></p>
    <p id="hypothesis" class="hypothesis"></p>
    <div id="inputs" class="inputs"></div>
  </header>
  <main class="grid">{cards}</main>
  <script type="application/json" id="manifest">{payload}</script>
  <script>
    const manifest = JSON.parse(document.getElementById('manifest').textContent);
    const sampleSelect = document.getElementById('sample-select');
    const variantSelect = document.getElementById('variant-select');
    function showSample() {{
      const sample = manifest.samples[Number(sampleSelect.value)];
      const variant = variantSelect.value;
      document.getElementById('description').textContent = `${{sample.frame_count}} frames · avg/max retained gap ${{(100 * sample.avg_max_shared_retained_gap).toFixed(1)}} points · ${{sample.description}}`;
      document.getElementById('confidence-note').textContent = manifest.confidence_note || '';
      document.getElementById('hypothesis').textContent = `What to inspect: ${{sample.hypothesis}}`;
      const inputs = document.getElementById('inputs'); inputs.replaceChildren();
      for (const source of sample.input_thumbnails) {{
        const image = document.createElement('img'); image.src = `${{sample.directory}}/${{source}}`; inputs.appendChild(image);
      }}
      for (const card of document.querySelectorAll('.card')) {{
        const result = sample.methods.find(item => item.code === card.dataset.method);
        const viewer = card.querySelector('model-viewer');
        const metrics = card.querySelector('.metrics');
        const confidence = card.querySelector('.confidence');
        const link = card.querySelector('.download');
        if (!result) {{
          viewer.removeAttribute('src');
          metrics.textContent = sample.dense_status?.message || 'Not evaluated yet';
          confidence.textContent = '';
          link.hidden = true;
          continue;
        }}
        const source = `${{sample.directory}}/${{result.glb[variant]}}`;
        viewer.src = source;
        metrics.textContent = `${{result.latency_ms.toFixed(2)}} ms · ${{result.peak_memory_gib.toFixed(2)}} GiB`;
        confidence.textContent = `confidence p50 ${{result.confidence.p50.toFixed(3)}} · retained ${{(100 * result.confidence.shared_retained_fraction).toFixed(1)}}%`;
        link.hidden = false; link.href = source;
        link.download = `${{sample.id}}_${{result.code}}_${{variant}}.glb`;
      }}
    }}
    sampleSelect.addEventListener('change', showSample);
    variantSelect.addEventListener('change', showSample); showSample();
  </script>
</body></html>
""",
        encoding="utf-8",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Append to an existing --output-dir and skip complete sample GLBs",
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
    parser.add_argument(
        "--shared-confidence-percentile",
        type=float,
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--max-points", type=int, default=250_000)
    parser.add_argument("--hide-cameras", action="store_true")
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=7)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    methods = resolve_methods(["dense", "avg", "max", "dual"])
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or Path("evaluation/outputs/visual_inference") / f"pooling_suite_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=args.resume)

    import torch

    from vggt.utils.load_fn import load_and_preprocess_images

    torch.manual_seed(args.seed)
    dtype = resolve_dtype(args.dtype, args.device)
    model = load_model(args.checkpoint, args.device)
    manifest_path = output_dir / "manifest.json"
    if args.resume:
        if not manifest_path.is_file():
            raise ValueError("--resume requires an existing manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    else:
        manifest: dict[str, Any] = {
            "title": suite.get("title", "Pooling contrast suite"),
            "shared_confidence_threshold_strategy": "per_scene_dense_valid_median",
            "confidence_note": "Each scene uses the median valid dense confidence as one absolute threshold for Dense/Avg/Max/Dual.",
            "timing": {"warmup": args.warmup, "repeats": args.repeats},
            "samples": [],
        }
    key = confidence_key(args.prediction_mode)
    manifest.pop("shared_confidence_percentile", None)
    manifest["shared_confidence_threshold_strategy"] = (
        "per_scene_dense_valid_median"
    )

    for spec in suite["samples"]:
        existing_index = next(
            (
                index
                for index, sample in enumerate(manifest["samples"])
                if sample["id"] == spec["id"]
            ),
            None,
        )
        if existing_index is not None and sample_is_complete(
            output_dir, manifest["samples"][existing_index]
        ):
            print(f"[{spec['id']}] already complete; skipping", flush=True)
            continue
        image_paths = select_images(spec)
        sample_dir = output_dir / spec["id"]
        sample_dir.mkdir(exist_ok=args.resume)
        (sample_dir / "inputs.txt").write_text(
            "\n".join(map(str, image_paths)) + "\n", encoding="utf-8"
        )
        thumbnails = write_input_thumbnails(image_paths, sample_dir)
        images = load_and_preprocess_images(
            [str(path) for path in image_paths], mode=args.preprocess_mode
        ).to(args.device)
        converted_by_method: dict[str, dict[str, Any]] = {}
        method_results: dict[str, dict[str, Any]] = {}
        for method in methods:
            print(f"[{spec['id']}/{method.code}] running", flush=True)
            runtime = configure_method(model, method, args)
            prediction, stats = benchmark_method(
                model,
                images,
                device=args.device,
                dtype=dtype,
                warmup=args.warmup,
                repeats=args.repeats,
            )
            actual = runtime.actual_global_sparsity() if runtime is not None else None
            converted_by_method[method.code] = predictions_to_numpy(
                prediction,
                tuple(images.shape[-2:]),
                include_depth_points=args.prediction_mode == "depth",
            )
            del prediction
            method_results[method.code] = {
                "code": method.code,
                "label": method.label,
                **stats,
                "actual_sparsity": actual,
            }

        threshold = dense_median_confidence_threshold(
            converted_by_method["dense"], key
        )
        for method in methods:
            converted = converted_by_method[method.code]
            all_path = sample_dir / f"{method.code}_all.glb"
            shared_path = sample_dir / f"{method.code}_shared.glb"
            original_confidence = args.shared_confidence_percentile
            args.confidence = 0.0
            export_glb(converted, all_path, args)
            export_glb(
                apply_shared_threshold(converted, key, threshold), shared_path, args
            )
            args.confidence = original_confidence
            method_results[method.code]["glb"] = {
                "all": all_path.name,
                "shared": shared_path.name,
            }
            method_results[method.code]["confidence"] = confidence_stats(
                converted[key], threshold
            )

        sample_result = {
            "id": spec["id"],
            "title": spec["title"],
            "description": spec["description"],
            "hypothesis": spec["hypothesis"],
            "frame_count": len(image_paths),
            "directory": sample_dir.name,
            "input_thumbnails": thumbnails,
            "shared_confidence_threshold": threshold,
            "shared_confidence_threshold_source": "dense_valid_median",
            "methods": [method_results[method.code] for method in methods],
        }
        if existing_index is None:
            manifest["samples"].append(sample_result)
        else:
            manifest["samples"][existing_index] = sample_result
        annotate_contrast_gaps(manifest)
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        write_report(output_dir / "report.txt", manifest)
        write_findings(output_dir / "findings.txt", manifest)
        write_viewer(output_dir / "index.html", manifest)
        del images, converted_by_method
        torch.cuda.empty_cache()

    print(f"Viewer: {(output_dir / 'index.html').resolve()}", flush=True)
    print(f"Report: {(output_dir / 'report.txt').resolve()}", flush=True)


if __name__ == "__main__":
    main()
