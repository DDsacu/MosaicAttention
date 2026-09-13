"""Run VGGT pooling variants and export GLB reconstructions plus an HTML viewer.

Latency covers only the synchronized model forward. Model loading, image
preprocessing, tensor transfer, and GLB construction are excluded. Peak memory
is PyTorch peak allocated CUDA memory during the measured forward.
"""

from __future__ import annotations

import argparse
import base64
import html
import json
import shutil
import statistics
import sys
import time
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
MODEL_VIEWER_ASSET = REPO_ROOT / "evaluation" / "static" / "model-viewer.min.js"


def install_viewer_asset(output_dir: Path) -> str:
    """Install the vendored model-viewer module next to a generated page."""
    if not MODEL_VIEWER_ASSET.is_file():
        raise FileNotFoundError(f"Missing viewer asset: {MODEL_VIEWER_ASSET}")
    asset_dir = output_dir / "assets"
    asset_dir.mkdir(parents=True, exist_ok=True)
    target = asset_dir / MODEL_VIEWER_ASSET.name
    shutil.copy2(MODEL_VIEWER_ASSET, target)
    return target.relative_to(output_dir).as_posix()


@dataclass(frozen=True)
class MethodSpec:
    code: str
    label: str
    pool_mode: str | None

    @property
    def is_dense(self) -> bool:
        return self.pool_mode is None


METHODS = {
    "dense": MethodSpec("dense", "Dense attention", None),
    "avg": MethodSpec("avg", "Average pooling", "avg"),
    "max": MethodSpec("max", "Max pooling", "max"),
    "max_avg": MethodSpec("max_avg", "Hierarchical max-avg pooling", "max_avg"),
    "avg_max": MethodSpec("avg_max", "Hierarchical avg-max pooling", "avg_max"),
    "dual_intersection": MethodSpec(
        "dual_intersection", "Dual pooling: intersection", "dual_intersection"
    ),
    "dual_union": MethodSpec("dual_union", "Dual pooling: union", "dual_union"),
    "dual_budget": MethodSpec("dual_budget", "Dual pooling: fixed budget", "dual_budget"),
    "dual_avg_max_avg": MethodSpec(
        "dual_avg_max_avg", "Dual pooling: avg + hierarchical max-avg", "dual_avg_max_avg"
    ),
    "dual_avg_avg_max": MethodSpec(
        "dual_avg_avg_max", "Dual pooling: avg + hierarchical avg-max", "dual_avg_avg_max"
    ),
}

ALIASES = {
    "average": "avg",
    "average_pool": "avg",
    "average_pooling": "avg",
    "avg_pool": "avg",
    "avg_pooling": "avg",
    "maximum": "max",
    "maximum_pool": "max",
    "maximum_pooling": "max",
    "max_pool": "max",
    "max_pooling": "max",
    "dual": "dual_budget",
    "dual_avg_max": "dual_budget",
    "intersection": "dual_intersection",
    "union": "dual_union",
}


def normalize_method_name(value: str) -> str:
    return value.strip().lower().replace("-", "_").replace(" ", "_")


def resolve_method(value: str) -> MethodSpec:
    name = normalize_method_name(value)
    name = ALIASES.get(name, name)
    if name not in METHODS:
        choices = ", ".join(METHODS)
        raise ValueError(f"Unknown method {value!r}. Canonical methods: {choices}")
    return METHODS[name]


def resolve_methods(values: Iterable[str]) -> list[MethodSpec]:
    resolved: list[MethodSpec] = []
    seen: set[str] = set()
    for value in values:
        for item in value.split(","):
            if not item.strip():
                continue
            method = resolve_method(item)
            if method.code not in seen:
                resolved.append(method)
                seen.add(method.code)
    if not resolved:
        raise ValueError("At least one method is required")
    return resolved


def collect_images(inputs: Iterable[str]) -> list[Path]:
    images: list[Path] = []
    for raw in inputs:
        path = Path(raw).expanduser()
        if path.is_dir():
            images.extend(
                item for item in sorted(path.iterdir()) if item.suffix.lower() in IMAGE_SUFFIXES
            )
        elif path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            images.append(path)
        else:
            raise ValueError(f"Image input does not exist or is unsupported: {path}")
    unique = list(dict.fromkeys(item.resolve() for item in images))
    if not unique:
        raise ValueError("No supported images were found")
    return unique


def load_model(checkpoint: str, device: str):
    import torch

    from vggt.models.vggt import VGGT

    checkpoint_path = Path(checkpoint).expanduser()
    if checkpoint_path.is_file():
        model = VGGT()
        try:
            state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        except TypeError:
            state = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(state, dict) and isinstance(state.get("model"), dict):
            state = state["model"]
        model.load_state_dict(state)
    else:
        model = VGGT.from_pretrained(checkpoint)
    return model.float().eval().to(device)


def resolve_dtype(name: str, device: str):
    import torch

    if name == "auto":
        if not device.startswith("cuda"):
            return torch.float32
        return torch.bfloat16 if torch.cuda.get_device_capability(device)[0] >= 8 else torch.float16
    return {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[name]


def configure_method(model, method: MethodSpec, args: argparse.Namespace):
    from sparse_vggt import (
        SparseAttentionConfig,
        disable_sparse_global_attention,
        enable_sparse_global_attention,
    )

    disable_sparse_global_attention(model)
    if method.is_dense:
        return None
    return enable_sparse_global_attention(
        model,
        SparseAttentionConfig(
            sparse_ratio=args.sparse_ratio,
            pool_mode=method.pool_mode,
            task_policy=args.task_policy,
            selection_scope=args.selection_scope,
            token_layout=args.token_layout,
            backend=args.backend,
            mask_mode="compute",
            keep_special_blocks=True,
        ),
    )


def forward_once(model, images, *, device: str, dtype):
    import torch

    device_type = torch.device(device).type
    with (
        torch.inference_mode(),
        torch.autocast(
            device_type=device_type,
            dtype=dtype,
            enabled=device_type == "cuda",
        ),
    ):
        return model(images)


def benchmark_method(
    model,
    images,
    *,
    device: str,
    dtype,
    warmup: int,
    repeats: int,
) -> tuple[dict[str, Any], dict[str, float]]:
    import torch

    cuda = torch.device(device).type == "cuda"
    for _ in range(warmup):
        warmup_prediction = forward_once(model, images, device=device, dtype=dtype)
        if cuda:
            torch.cuda.synchronize(device)
        del warmup_prediction

    prediction = None
    latencies: list[float] = []
    peaks: list[float] = []
    for _ in range(repeats):
        if prediction is not None:
            del prediction
        if cuda:
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        prediction = forward_once(model, images, device=device, dtype=dtype)
        if cuda:
            torch.cuda.synchronize(device)
        latencies.append((time.perf_counter() - start) * 1000.0)
        if cuda:
            peaks.append(torch.cuda.max_memory_allocated(device) / 2**30)

    assert prediction is not None
    stats = {
        "latency_ms": statistics.median(latencies),
        "peak_memory_gib": max(peaks) if peaks else 0.0,
    }
    return prediction, stats


def predictions_to_numpy(
    predictions,
    image_shape: tuple[int, int],
    *,
    include_depth_points: bool = True,
) -> dict[str, Any]:
    import torch

    from vggt.utils.pose_enc import pose_encoding_to_extri_intri

    extrinsic, intrinsic = pose_encoding_to_extri_intri(
        predictions["pose_enc"].float(), image_shape
    )
    predictions["extrinsic"] = extrinsic
    predictions["intrinsic"] = intrinsic
    converted: dict[str, Any] = {}
    for key, value in predictions.items():
        if key == "pose_enc_list":
            continue
        converted[key] = value.detach().cpu().numpy().squeeze(0) if torch.is_tensor(value) else value
    if include_depth_points:
        from vggt.utils.geometry import unproject_depth_map_to_point_map

        converted["world_points_from_depth"] = unproject_depth_map_to_point_map(
            converted["depth"], converted["extrinsic"], converted["intrinsic"]
        )
    return converted


def downsample_predictions(predictions: dict[str, Any], max_points: int) -> dict[str, Any]:
    result = dict(predictions)
    points = result.get("world_points")
    if not isinstance(points, np.ndarray) or points.ndim != 4:
        return result
    total = int(np.prod(points.shape[:3]))
    if total <= max_points:
        return result
    step = int(np.ceil(np.sqrt(total / max_points)))
    for key in ("world_points", "world_points_from_depth", "world_points_conf", "depth_conf"):
        value = result.get(key)
        if isinstance(value, np.ndarray) and value.ndim >= 3:
            result[key] = value[:, ::step, ::step, ...]
    images = result.get("images")
    if isinstance(images, np.ndarray) and images.ndim == 4:
        result["images"] = (
            images[:, :, ::step, ::step]
            if images.shape[1] == 3
            else images[:, ::step, ::step, :]
        )
    return result


def export_glb(predictions: dict[str, Any], output: Path, args: argparse.Namespace) -> None:
    try:
        from visual_util import predictions_to_glb
    except ImportError as error:
        raise RuntimeError(
            'GLB dependencies are missing; install them with: pip install -e ".[demo]"'
        ) from error

    scene = predictions_to_glb(
        downsample_predictions(predictions, args.max_points),
        conf_thres=args.confidence,
        filter_by_frames="All",
        mask_black_bg=False,
        mask_white_bg=False,
        show_cam=not args.hide_cameras,
        mask_sky=False,
        target_dir=str(output.parent),
        prediction_mode=(
            "Predicted Pointmap"
            if args.prediction_mode == "pointmap"
            else "Depthmap and Camera Branch"
        ),
    )
    scene.export(file_obj=str(output))


def write_report(path: Path, rows: list[tuple[MethodSpec, dict[str, float]]]) -> None:
    lines = ["method\tlatency_ms\tpeak_memory_gib"]
    lines.extend(
        f"{method.code}\t{stats['latency_ms']:.3f}\t{stats['peak_memory_gib']:.3f}"
        for method, stats in rows
    )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_viewer(
    path: Path,
    rows: list[tuple[MethodSpec, dict[str, float]]],
    glb_names: dict[str, str],
) -> None:
    viewer_asset = html.escape(install_viewer_asset(path.parent), quote=True)
    cards = []
    for method, stats in rows:
        label = html.escape(method.label)
        glb_name = glb_names[method.code]
        glb_path = path.parent / glb_name
        if glb_path.is_file():
            encoded = base64.b64encode(glb_path.read_bytes()).decode("ascii")
            model_source = f"data:model/gltf-binary;base64,{encoded}"
        else:
            model_source = glb_name
        source = html.escape(model_source, quote=True)
        download = html.escape(glb_name, quote=True)
        cards.append(
            f"""
            <article class="card">
              <h2>{label}</h2>
              <model-viewer src="{source}" camera-controls shadow-intensity="1"
                exposure="1" interaction-prompt="auto" ar></model-viewer>
              <p>{stats['latency_ms']:.2f} ms &middot; {stats['peak_memory_gib']:.2f} GiB</p>
              <a href="{download}" download>Download GLB</a>
            </article>"""
        )
    payload = {
        method.code: {
            "latency_ms": stats["latency_ms"],
            "peak_memory_gib": stats["peak_memory_gib"],
        }
        for method, stats in rows
    }
    payload_json = json.dumps(payload).replace("<", "\\u003c")
    document = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>SparseVGGT GLB results</title>
  <script type="module" src="{viewer_asset}"></script>
  <style>
    :root {{ color-scheme: dark; font-family: Inter, system-ui, sans-serif; }}
    body {{ margin: 0; padding: 24px; background: #0b1020; color: #eef2ff; }}
    header {{ max-width: 900px; margin: 0 auto 24px; }}
    .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(360px, 1fr)); gap: 20px; }}
    .card {{ background: #151c31; border: 1px solid #2b3657; border-radius: 14px; padding: 16px; }}
    model-viewer {{ width: 100%; height: 560px; background: #f3f4f6; border-radius: 10px; }}
    h1, h2 {{ margin-top: 0; }}
    p {{ color: #b8c1db; }}
    a {{ color: #8ab4ff; }}
  </style>
</head>
<body>
  <header>
    <h1>SparseVGGT reconstruction results</h1>
    <p>Drag to orbit, scroll to zoom, or download the GLB. Metrics are synchronized model-forward measurements.</p>
  </header>
  <main class="grid">{''.join(cards)}</main>
  <script type="application/json" id="metrics">{payload_json}</script>
</body>
</html>
"""
    path.write_text(document, encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--images", nargs="+", required=True, help="Image files and/or directories")
    parser.add_argument(
        "--method",
        nargs="+",
        required=True,
        help="One or more aliases, e.g. avg max dual (comma-separated also accepted)",
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--checkpoint", default="facebook/VGGT-1B")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--dtype", choices=("auto", "float32", "float16", "bfloat16"), default="auto"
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
    parser.add_argument("--prediction-mode", choices=("pointmap", "depth"), default="pointmap")
    parser.add_argument(
        "--confidence", type=float, default=50.0, help="Confidence percentile [0, 100]"
    )
    parser.add_argument("--max-points", type=int, default=250_000)
    parser.add_argument("--hide-cameras", action="store_true")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=7)
    return parser


def validate_args(args: argparse.Namespace) -> None:
    if not 0.0 <= args.sparse_ratio <= 1.0:
        raise ValueError("--sparse-ratio must be in [0, 1]")
    if not 0.0 <= args.confidence <= 100.0:
        raise ValueError("--confidence must be in [0, 100]")
    if args.max_points <= 0:
        raise ValueError("--max-points must be positive")
    if args.warmup < 0 or args.repeats <= 0:
        raise ValueError("--warmup must be non-negative and --repeats must be positive")


def main() -> None:
    args = build_parser().parse_args()
    validate_args(args)
    methods = resolve_methods(args.method)
    image_paths = collect_images(args.images)
    stamp = datetime.now().astimezone().strftime("%Y%m%d_%H%M%S")
    output_dir = args.output_dir or Path("evaluation/outputs/visual_inference") / stamp
    output_dir.mkdir(parents=True, exist_ok=False)

    import torch

    from vggt.utils.load_fn import load_and_preprocess_images

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
    torch.manual_seed(args.seed)
    images = load_and_preprocess_images(
        [str(path) for path in image_paths], mode=args.preprocess_mode
    ).to(args.device)
    dtype = resolve_dtype(args.dtype, args.device)
    print(f"Loading {args.checkpoint} on {args.device} ...", flush=True)
    model = load_model(args.checkpoint, args.device)

    rows: list[tuple[MethodSpec, dict[str, float]]] = []
    glb_names: dict[str, str] = {}
    for method in methods:
        print(f"[{method.code}] configuring {method.label}", flush=True)
        runtime = configure_method(model, method, args)
        prediction, stats = benchmark_method(
            model,
            images,
            device=args.device,
            dtype=dtype,
            warmup=args.warmup,
            repeats=args.repeats,
        )
        if runtime is not None:
            actual = runtime.actual_global_sparsity()
            if actual is not None:
                print(f"[{method.code}] actual sparsity: {actual:.6f}", flush=True)
        converted = predictions_to_numpy(
            prediction,
            tuple(images.shape[-2:]),
            include_depth_points=args.prediction_mode == "depth",
        )
        del prediction
        glb_path = output_dir / f"{method.code}.glb"
        export_glb(converted, glb_path, args)
        del converted
        rows.append((method, stats))
        glb_names[method.code] = glb_path.name
        print(
            f"[{method.code}] {stats['latency_ms']:.2f} ms, "
            f"{stats['peak_memory_gib']:.2f} GiB -> {glb_path}",
            flush=True,
        )

    report_path = output_dir / "report.txt"
    viewer_path = output_dir / "index.html"
    write_report(report_path, rows)
    write_viewer(viewer_path, rows, glb_names)
    print(f"Viewer: {viewer_path.resolve()}", flush=True)
    print(f"Report: {report_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
