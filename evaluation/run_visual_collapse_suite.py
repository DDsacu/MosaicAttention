"""Export a resumable 80%/90% Dense/Avg/Max/Dual GLB comparison suite.

Dense is evaluated once per scene and reused across sparse ratios.  The
``shared`` view applies the median valid Dense confidence as one absolute
threshold to every method and ratio in that scene, so confidence collapse is
not hidden by independently thresholding each prediction.
"""

from __future__ import annotations

import argparse
import html
import json
from datetime import datetime
from pathlib import Path
from typing import Any

from evaluation.common import dataset_config, load_yaml, resolved_path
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
from evaluation.run_visual_sample_suite import (
    apply_shared_threshold,
    confidence_key,
    confidence_stats,
    dense_median_confidence_threshold,
    write_input_thumbnails,
)

DEFAULT_STRIDES = {"seven_scenes": 20, "nrgbd": 40, "dtu": 5}
SPARSE_METHODS = ("avg", "max", "dual_budget")


def ratio_key(ratio: float) -> str:
    if not 0.0 < ratio < 1.0:
        raise ValueError("Sparse ratios must be strictly between 0 and 1")
    percent = round(100 * ratio)
    if abs(ratio - percent / 100) > 1e-8:
        raise ValueError("Sparse ratios must use an integer percentage")
    return f"s{percent}"


def select_images(
    spec: dict[str, Any], datasets: dict[str, Any]
) -> list[Path]:
    if "images" in spec:
        paths = [resolved_path(value) for value in spec["images"]]
    else:
        from evaluation.rgbd_datasets import iter_dataset

        name = spec["dataset"]
        root = resolved_path(dataset_config(datasets, name)["root"])
        stride = int(spec.get("stride", DEFAULT_STRIDES[name]))
        maximum = int(spec.get("frame_count", 10))
        records = next(
            (
                records
                for scene, records in iter_dataset(name, root, stride, maximum)
                if scene == spec["scene"]
            ),
            None,
        )
        if records is None:
            raise ValueError(f"Scene {name}/{spec['scene']} was not found")
        paths = [record.image.resolve() for record in records]
    if len(paths) < 2 or any(not path.is_file() for path in paths):
        raise ValueError(f"Sample {spec['id']} has missing images or fewer than two frames")
    return paths


def result_is_complete(sample_dir: Path, result: dict[str, Any] | None) -> bool:
    if not result:
        return False
    glbs = result.get("glb", {})
    return set(glbs) == {"all", "shared"} and all(
        (sample_dir / name).is_file() for name in glbs.values()
    )


def sample_is_complete(
    output_dir: Path, sample: dict[str, Any], ratio_keys: list[str]
) -> bool:
    sample_dir = output_dir / sample.get("directory", "")
    if not result_is_complete(sample_dir, sample.get("dense")):
        return False
    comparisons = sample.get("comparisons", {})
    for key in ratio_keys:
        methods = comparisons.get(key, {}).get("methods", {})
        if any(not result_is_complete(sample_dir, methods.get(code)) for code in SPARSE_METHODS):
            return False
    return True


def config_signature(args: argparse.Namespace) -> dict[str, Any]:
    return {
        "checkpoint": args.checkpoint,
        "dtype": args.dtype,
        "backend": args.backend,
        "sparse_ratios": args.sparse_ratios,
        "selection_scope": args.selection_scope,
        "task_policy": args.task_policy,
        "token_layout": args.token_layout,
        "preprocess_mode": args.preprocess_mode,
        "prediction_mode": args.prediction_mode,
        "max_points": args.max_points,
        "seed": args.seed,
    }


def annotate_gaps(manifest: dict[str, Any]) -> None:
    for sample in manifest["samples"]:
        for comparison in sample.get("comparisons", {}).values():
            methods = comparison.get("methods", {})
            if all(code in methods for code in ("avg", "max")):
                avg = methods["avg"]["confidence"]["shared_retained_fraction"]
                maximum = methods["max"]["confidence"]["shared_retained_fraction"]
                comparison["avg_max_shared_retained_gap"] = abs(avg - maximum)


def write_report(path: Path, manifest: dict[str, Any]) -> None:
    lines = [(
        "sample\tframes\tratio\tmethod\tlatency_ms\tpeak_memory_gib\t"
        "actual_sparsity\tconf_mean\tconf_p50\tshared_retained_fraction"
    )]
    for sample in manifest["samples"]:
        dense = sample.get("dense")
        for key, comparison in sample.get("comparisons", {}).items():
            requested = comparison["requested_sparsity"]
            for result in ([dense] if dense else []) + list(comparison.get("methods", {}).values()):
                confidence = result["confidence"]
                actual = result.get("actual_sparsity")
                actual_text = "dense" if actual is None else f"{actual:.6f}"
                lines.append(
                    f"{sample['id']}\t{sample['frame_count']}\t{key}:{requested:.2f}\t"
                    f"{result['code']}\t{result['latency_ms']:.3f}\t"
                    f"{result['peak_memory_gib']:.3f}\t{actual_text}\t"
                    f"{confidence['mean']:.6f}\t{confidence['p50']:.6f}\t"
                    f"{confidence['shared_retained_fraction']:.6f}"
                )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_viewer(path: Path, manifest: dict[str, Any]) -> None:
    viewer_asset = html.escape(install_viewer_asset(path.parent), quote=True)
    payload = json.dumps(manifest, ensure_ascii=False).replace("<", "\\u003c")
    selected_sample_index = next(
        (
            index
            for index, sample in enumerate(manifest["samples"])
            if sample.get("dense", {}).get("geometry_metrics")
        ),
        0,
    )
    sample_options = "".join(
        f'<option value="{index}"{" selected" if index == selected_sample_index else ""}>'
        f'{html.escape(sample["title"])}</option>'
        for index, sample in enumerate(manifest["samples"])
    )
    ratio_options = "".join(
        f'<option value="{key}"{" selected" if index == 0 else ""}>'
        f'{round(100 * ratio)}% sparse</option>'
        for index, (key, ratio) in enumerate(manifest["ratios"].items())
    )
    cards = "".join(
        f"""
        <article class="card" data-method="{code}">
          <h2>{html.escape(label)}</h2>
          <model-viewer camera-controls shadow-intensity="1" exposure="1"></model-viewer>
          <p class="status">Waiting for selection</p>
          <p class="metrics"></p><p class="confidence"></p><div class="geometry"></div>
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
  <meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
  <title>80%/90% pooling collapse comparison</title>
  <script type="module" src="{viewer_asset}"></script>
  <style>
    :root {{ color-scheme: dark; font-family: Inter,system-ui,sans-serif; }}
    body {{ margin:0; padding:22px; background:#0b1020; color:#eef2ff; }}
    header {{ max-width:1600px; margin:0 auto 18px; }}
    .controls {{ display:flex; flex-wrap:wrap; gap:14px; align-items:center; }}
    select {{ font:inherit; padding:9px 12px; color:#eef2ff; background:#151c31; border:1px solid #536181; border-radius:8px; }}
    .note {{ padding:12px; background:#121a2d; border-left:4px solid #769cff; }}
    .inputs {{ display:flex; gap:8px; overflow-x:auto; margin:12px 0 18px; }}
    .inputs img {{ height:105px; border-radius:7px; }}
    .grid {{ display:grid; grid-template-columns:repeat(4,minmax(250px,1fr)); gap:14px; }}
    .card {{ background:#151c31; border:1px solid #2b3657; border-radius:14px; padding:12px; }}
    model-viewer {{ width:100%; height:520px; background:#f3f4f6; border-radius:10px; }}
    .geometry table {{ width:100%; border-collapse:collapse; margin:10px 0; font-size:13px; }}
    .geometry th,.geometry td {{ padding:6px 4px; border-top:1px solid #303c5f; text-align:left; vertical-align:top; }}
    .geometry th {{ color:#c9d4ef; font-weight:600; }} .geometry td {{ color:#e8edff; }}
    .delta {{ color:#ffb3ad; font-size:12px; }} .reference {{ color:#9fb2df; font-size:12px; }}
    h1,h2 {{ margin-top:0; }} p {{ color:#b8c1db; }} a {{ color:#8ab4ff; }}
    @media(max-width:1180px) {{ .grid {{ grid-template-columns:repeat(2,minmax(280px,1fr)); }} }}
    @media(max-width:680px) {{ .grid {{ grid-template-columns:1fr; }} }}
  </style>
</head><body>
  <header><h1>Dense / Avg / Max / Dual at 80% and 90% sparsity</h1>
    <div class="controls">
      <label>Sample: <select id="sample-select">{sample_options}</select></label>
      <label>Sparsity: <select id="sparsity-select">{ratio_options}</select></label>
      <label>Point view: <select id="variant-select">
        <option value="all" selected>All valid points</option>
        <option value="shared">Dense-median shared threshold</option>
      </select></label>
    </div>
    <p id="description"></p><p><a id="block-explorer" hidden target="_blank">Open Dual-vs-Avg Block Explorer</a></p><p id="geometry-note"></p><p id="inspection" class="note"></p>
    <p>{html.escape(manifest['confidence_note'])}</p><div id="inputs" class="inputs"></div>
  </header>
  <main class="grid">{cards}</main>
  <script type="application/json" id="manifest">{payload}</script>
  <script>
    const manifest=JSON.parse(document.getElementById('manifest').textContent);
    const sampleSelect=document.getElementById('sample-select');
    const sparsitySelect=document.getElementById('sparsity-select');
    const variantSelect=document.getElementById('variant-select');
    function metricCell(value,reference,isDense,unit='') {{
      if(value===undefined || value===null) return 'not available';
      const shown=`${{value.toFixed(4)}}${{unit}}`;
      if(isDense || reference===undefined || reference===null) return `${{shown}} <span class="reference">(Dense reference)</span>`;
      const delta=value-reference; const relative=reference===0 ? null : 100*delta/reference;
      const sign=delta>=0 ? '+' : '';
      const relativeText=relative===null ? '' : ` / ${{relative>=0?'+':''}}${{relative.toFixed(1)}}%`;
      return `${{shown}} <span class="delta">(Δ ${{sign}}${{delta.toFixed(4)}}${{unit}}${{relativeText}})</span>`;
    }}
    function geometryTable(result,dense,isDense) {{
      const item=result?.geometry_metrics; const base=dense?.geometry_metrics;
      if(!item || !base) return '<p>Ground-truth geometry metrics are not attached to this sample.</p>';
      return `<table><tbody>
        <tr><th>Depth AbsRel ↓</th><td>${{metricCell(item.depth_abs_rel,base.depth_abs_rel,isDense)}}</td></tr>
        <tr><th>Completion ↓</th><td>${{metricCell(item.completion,base.completion,isDense,' m')}}</td></tr>
        <tr><th>Chamfer ↓</th><td>${{metricCell(item.chamfer,base.chamfer,isDense,' m')}}</td></tr>
      </tbody></table>`;
    }}
    function showSelection() {{
      const sample=manifest.samples[Number(sampleSelect.value)];
      const ratioKey=sparsitySelect.value;
      const comparison=sample.comparisons[ratioKey] || {{methods:{{}}}};
      const variant=variantSelect.value;
      document.getElementById('description').textContent=`${{sample.frame_count}} frames · ${{sample.dataset}}/${{sample.scene}} · requested ${{(100*comparison.requested_sparsity).toFixed(0)}}% sparse`;
      document.getElementById('geometry-note').textContent=sample.dense?.geometry_metrics ? (manifest.geometry_metric_note || '') : '';
      const explorer=document.getElementById('block-explorer');
      explorer.hidden=!sample.block_explorer;
      if(sample.block_explorer) explorer.href=sample.block_explorer;
      document.getElementById('inspection').textContent=`What to inspect: ${{sample.inspection?.[ratioKey] || sample.hypothesis || ''}}`;
      const inputs=document.getElementById('inputs'); inputs.replaceChildren();
      for(const source of sample.input_thumbnails) {{ const image=document.createElement('img'); image.src=`${{sample.directory}}/${{source}}`; inputs.appendChild(image); }}
      for(const card of document.querySelectorAll('.card')) {{
        const code=card.dataset.method;
        const result=code==='dense' ? sample.dense : comparison.methods?.[code];
        const viewer=card.querySelector('model-viewer'); const status=card.querySelector('.status');
        const metrics=card.querySelector('.metrics'); const confidence=card.querySelector('.confidence'); const geometry=card.querySelector('.geometry'); const link=card.querySelector('.download');
        if(!result || !result.glb?.[variant]) {{ viewer.removeAttribute('src'); status.textContent='Not evaluated yet'; metrics.textContent=''; confidence.textContent=''; geometry.replaceChildren(); link.hidden=true; continue; }}
        const source=`${{sample.directory}}/${{result.glb[variant]}}`; viewer.src=source;
        status.textContent=code==='dense' ? 'Dense reference' : `actual sparsity ${{(100*result.actual_sparsity).toFixed(1)}}%`;
        metrics.textContent=`${{result.latency_ms.toFixed(2)}} ms · ${{result.peak_memory_gib.toFixed(2)}} GiB`;
        const retained=result.confidence.shared_retained_fraction;
        const warning=variant==='shared' && retained<0.001 ? ' · near-empty means confidence collapse; switch to All points for geometry' : '';
        const confidenceDelta=100*(retained-sample.dense.confidence.shared_retained_fraction);
        confidence.textContent=`confidence ≥ Dense median: ${{(100*retained).toFixed(3)}}% · Δ ${{confidenceDelta>=0?'+':''}}${{confidenceDelta.toFixed(3)}} pp${{warning}}`;
        geometry.innerHTML=geometryTable(result,sample.dense,code==='dense');
        link.hidden=false; link.href=source; link.download=`${{sample.id}}_${{ratioKey}}_${{code}}_${{variant}}.glb`;
      }}
    }}
    sampleSelect.addEventListener('change',showSelection); sparsitySelect.addEventListener('change',showSelection); variantSelect.addEventListener('change',showSelection); showSelection();
  </script>
</body></html>
""",
        encoding="utf-8",
    )


def persist(output_dir: Path, manifest: dict[str, Any]) -> None:
    annotate_gaps(manifest)
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_report(output_dir / "report.txt", manifest)
    write_viewer(output_dir / "index.html", manifest)


def export_result(
    *, model: Any, images: Any, method: Any, args: argparse.Namespace,
    dtype: Any, key: str, threshold: float | None, sample_dir: Path, suffix: str,
) -> tuple[dict[str, Any], float]:
    runtime = configure_method(model, method, args)
    prediction, stats = benchmark_method(
        model, images, device=args.device, dtype=dtype,
        warmup=args.warmup, repeats=args.repeats,
    )
    actual = runtime.actual_global_sparsity() if runtime is not None else None
    converted = predictions_to_numpy(
        prediction, tuple(images.shape[-2:]),
        include_depth_points=args.prediction_mode == "depth",
    )
    del prediction
    if threshold is None:
        threshold = dense_median_confidence_threshold(converted, key)
    all_path = sample_dir / f"{suffix}_all.glb"
    shared_path = sample_dir / f"{suffix}_shared.glb"
    args.confidence = 0.0
    export_glb(converted, all_path, args)
    export_glb(apply_shared_threshold(converted, key, threshold), shared_path, args)
    result = {
        "code": method.code, "label": method.label, **stats,
        "actual_sparsity": actual,
        "confidence": confidence_stats(converted[key], threshold),
        "glb": {"all": all_path.name, "shared": shared_path.name},
    }
    del converted
    return result, threshold


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, required=True)
    parser.add_argument("--dataset-config", type=Path, default=Path("evaluation/configs/datasets.local.yaml"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--checkpoint", default="facebook/VGGT-1B")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--dtype", choices=("auto", "float32", "float16", "bfloat16"), default="auto")
    parser.add_argument("--backend", choices=("fp16_sparse", "int8_fp16_sparse", "int8_fp8_sparse"), default="fp16_sparse")
    parser.add_argument("--sparse-ratios", nargs="+", type=float, default=[0.8, 0.9])
    parser.add_argument("--selection-scope", choices=("row", "head_global", "head_global_pure", "all_heads_global", "all_heads_global_safe"), default="row")
    parser.add_argument("--task-policy", choices=("none", "camera", "point"), default="none")
    parser.add_argument("--token-layout", choices=("frame_major_1d", "hybrid_2d"), default="frame_major_1d")
    parser.add_argument("--preprocess-mode", choices=("crop", "pad"), default="crop")
    parser.add_argument("--prediction-mode", choices=("pointmap", "depth"), default="pointmap")
    parser.add_argument("--max-points", type=int, default=250_000)
    parser.add_argument("--hide-cameras", action="store_true")
    parser.add_argument("--warmup", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--seed", type=int, default=7)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.sparse_ratios = list(dict.fromkeys(args.sparse_ratios))
    ratio_keys = [ratio_key(ratio) for ratio in args.sparse_ratios]
    if args.max_points <= 0 or args.warmup < 0 or args.repeats <= 0:
        raise ValueError("Invalid max-points/warmup/repeats")
    suite = json.loads(args.suite.read_text(encoding="utf-8"))
    datasets = load_yaml(args.dataset_config)
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or Path("evaluation/outputs/visual_inference") / f"pooling_collapse_80_90_{stamp}"
    output_dir.mkdir(parents=True, exist_ok=args.resume)
    manifest_path = output_dir / "manifest.json"
    signature = config_signature(args)
    if args.resume:
        if not manifest_path.is_file():
            raise ValueError("--resume requires an existing manifest.json")
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("config") != signature:
            raise ValueError("Resume configuration does not match manifest")
    else:
        manifest = {
            "title": suite.get("title", "Pooling collapse visual suite"),
            "created_at": datetime.now().astimezone().isoformat(),
            "config": signature,
            "ratios": dict(zip(ratio_keys, args.sparse_ratios)),
            "confidence_note": "One absolute threshold per scene: median valid Dense confidence, shared by Dense/Avg/Max/Dual at both sparsities.",
            "timing_note": "Latency is synchronized model forward only; peak memory is PyTorch peak allocated memory. Shared-GPU measurements are diagnostic.",
            "samples": [],
        }
        persist(output_dir, manifest)

    import torch

    from vggt.utils.load_fn import load_and_preprocess_images

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    torch.manual_seed(args.seed)
    dtype = resolve_dtype(args.dtype, args.device)
    print(f"Loading {args.checkpoint} on {args.device}", flush=True)
    model = load_model(args.checkpoint, args.device)
    methods = {method.code: method for method in resolve_methods(["dense", "avg", "max", "dual"])}
    key = confidence_key(args.prediction_mode)

    for spec in suite["samples"]:
        sample = next((item for item in manifest["samples"] if item["id"] == spec["id"]), None)
        if sample and sample_is_complete(output_dir, sample, ratio_keys):
            print(f"[{spec['id']}] complete; skipping", flush=True)
            continue
        image_paths = select_images(spec, datasets)
        sample_dir = output_dir / spec["id"]
        sample_dir.mkdir(exist_ok=True)
        if sample is None:
            sample = {
                "id": spec["id"], "title": spec["title"],
                "dataset": spec.get("dataset", "custom"), "scene": spec.get("scene", spec["id"]),
                "description": spec.get("description", ""), "hypothesis": spec.get("hypothesis", ""),
                "inspection": spec.get("inspection", {}), "frame_count": len(image_paths),
                "directory": sample_dir.name,
                "input_thumbnails": write_input_thumbnails(image_paths, sample_dir),
                "comparisons": {
                    key_: {"requested_sparsity": ratio, "methods": {}}
                    for key_, ratio in zip(ratio_keys, args.sparse_ratios)
                },
            }
            manifest["samples"].append(sample)
            (sample_dir / "inputs.txt").write_text("\n".join(map(str, image_paths)) + "\n", encoding="utf-8")
            persist(output_dir, manifest)
        images = load_and_preprocess_images([str(path) for path in image_paths], mode=args.preprocess_mode).to(args.device)
        threshold = sample.get("shared_confidence_threshold")
        if not result_is_complete(sample_dir, sample.get("dense")):
            print(f"[{spec['id']}/dense] running", flush=True)
            sample["dense"], threshold = export_result(
                model=model, images=images, method=methods["dense"], args=args,
                dtype=dtype, key=key, threshold=None, sample_dir=sample_dir, suffix="dense",
            )
            sample["shared_confidence_threshold"] = threshold
            sample["shared_confidence_threshold_source"] = "dense_valid_median"
            persist(output_dir, manifest)
            torch.cuda.empty_cache()
        if threshold is None:
            raise ValueError(f"Sample {spec['id']} lacks its Dense threshold")
        for ratio, key_ in zip(args.sparse_ratios, ratio_keys):
            args.sparse_ratio = ratio
            comparison = sample["comparisons"].setdefault(key_, {"requested_sparsity": ratio, "methods": {}})
            for code in SPARSE_METHODS:
                if result_is_complete(sample_dir, comparison["methods"].get(code)):
                    continue
                print(f"[{spec['id']}/{key_}/{code}] running", flush=True)
                result, _ = export_result(
                    model=model, images=images, method=methods[code], args=args,
                    dtype=dtype, key=key, threshold=threshold,
                    sample_dir=sample_dir, suffix=f"{key_}_{code}",
                )
                comparison["methods"][code] = result
                persist(output_dir, manifest)
                torch.cuda.empty_cache()
        del images
        torch.cuda.empty_cache()
    persist(output_dir, manifest)
    print(f"Viewer: {(output_dir / 'index.html').resolve()}", flush=True)
    print(f"Report: {(output_dir / 'report.txt').resolve()}", flush=True)


if __name__ == "__main__":
    main()
