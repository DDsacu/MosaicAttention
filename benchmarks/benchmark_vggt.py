"""Configuration-driven numerical and latency benchmark for Sparse-VGGT."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import struct
import sys
from pathlib import Path
from typing import Any

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

import matplotlib
import torch
import torch.nn.functional as F
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sparse_vggt import SPARSE_BACKENDS, SparseAttentionConfig, enable_sparse_global_attention
from sparse_vggt.backends import run_sparse_backend
from sparse_vggt.runtime import SparseAttentionRuntime
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images

ACCURACY_KEYS = ("pose_enc", "depth", "world_points")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    return parser.parse_args()


def metrics(actual: torch.Tensor, reference: torch.Tensor) -> dict[str, float | bool]:
    actual = actual.detach().float().cpu()
    reference = reference.detach().float().cpu()
    delta = actual - reference
    reference_norm = torch.linalg.vector_norm(reference).clamp_min(1e-12)
    cosine = torch.sum(actual * reference) / (
        torch.linalg.vector_norm(actual) * reference_norm
    ).clamp_min(1e-12)
    return {
        "rel_l2": float(torch.linalg.vector_norm(delta) / reference_norm),
        "cosine": float(cosine),
        "mae": float(delta.abs().mean()),
        "max_abs": float(delta.abs().max()),
        "finite": bool(torch.isfinite(actual).all()),
    }


def forward(model: VGGT, images: torch.Tensor) -> dict[str, torch.Tensor]:
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        return model(images)


def timed_forward(
    model: VGGT, images: torch.Tensor, *, warmup: int, runs: int
) -> tuple[dict[str, torch.Tensor], list[float], float]:
    prediction: dict[str, torch.Tensor] = {}
    for _ in range(warmup):
        prediction = forward(model, images)
    prediction.clear()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    latencies: list[float] = []
    for _ in range(runs):
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        prediction = forward(model, images)
        end.record()
        end.synchronize()
        latencies.append(float(start.elapsed_time(end)))
    return prediction, latencies, torch.cuda.max_memory_allocated() / 2**30


def latency_summary(values: list[float]) -> dict[str, Any]:
    return {
        "values_ms": values,
        "mean_ms": statistics.fmean(values),
        "std_ms": statistics.pstdev(values) if len(values) > 1 else 0.0,
        "min_ms": min(values),
        "max_ms": max(values),
    }


def digest_masks(runtime: SparseAttentionRuntime) -> str:
    digest = hashlib.sha256()
    for layer_id in sorted(runtime.block_masks):
        mask = runtime.block_masks[layer_id].detach().cpu().contiguous()
        digest.update(struct.pack("<I", layer_id))
        digest.update(struct.pack(f"<{len(mask.shape)}Q", *mask.shape))
        digest.update(mask.numpy().tobytes())
    return digest.hexdigest()


def full_mask_test() -> dict[str, Any]:
    torch.manual_seed(7)
    batch, heads, query_len, key_len, head_dim = 1, 16, 256, 261, 64
    query = torch.randn(batch, heads, query_len, head_dim, device="cuda", dtype=torch.float16) / 4
    key = torch.randn(batch, heads, key_len, head_dim, device="cuda", dtype=torch.float16) / 4
    value = torch.randn_like(key) / 4
    block_mask = torch.ones(
        batch,
        heads,
        math.ceil(query_len / 128),
        math.ceil(key_len / 64),
        device="cuda",
        dtype=torch.bool,
    )
    reference = F.scaled_dot_product_attention(query, key, value)
    limits = {"fp16_sparse": 0.002, "int8_fp16_sparse": 0.03, "int8_fp8_sparse": 0.10}
    results: dict[str, Any] = {}
    for backend in SPARSE_BACKENDS:
        runtime = SparseAttentionRuntime(backend=backend)
        output = run_sparse_backend(
            query,
            key,
            value,
            block_mask,
            backend=backend,
            layer_id=0,
            runtime=runtime,
        )
        torch.cuda.synchronize()
        item = metrics(output, reference)
        item["threshold"] = limits[backend]
        item["passed"] = bool(
            item["finite"] and item["rel_l2"] < limits[backend] and item["cosine"] > 0.99
        )
        results[backend] = item
    if not all(item["passed"] for item in results.values()):
        raise AssertionError(f"100% mask numerical gate failed: {results}")
    return results


def profile_summary(runtime: SparseAttentionRuntime, runs: int) -> dict[str, float]:
    records = runtime.resolve_profile()
    kernels = [item["latency_ms"] for item in records if item["stage"] == "attention_kernel"]
    totals = [item["latency_ms"] for item in records if item["stage"] == "backend_total"]
    expected = len(runtime.block_masks) * runs
    if len(kernels) != expected or len(totals) != expected:
        raise AssertionError(
            f"Expected {expected} records/stage, got kernel={len(kernels)}, total={len(totals)}"
        )
    summary = {
        "kernel_per_forward_ms": sum(kernels) / runs,
        "kernel_per_layer_ms": statistics.fmean(kernels),
        "backend_per_forward_ms": sum(totals) / runs,
        "backend_per_layer_ms": statistics.fmean(totals),
    }
    # P0 uses identical stage names for EVG and Sparge. Missing stages (for
    # example FP16 has no quantization) are reported as zero.
    for stage in (
        "backend_route",
        "backend_pad",
        "backend_quant",
        "backend_native",
    ):
        samples = [item["latency_ms"] for item in records if item["stage"] == stage]
        summary[f"{stage}_per_forward_ms"] = sum(samples) / runs
        summary[f"{stage}_per_layer_ms"] = (
            statistics.fmean(samples) if samples else 0.0
        )
    return summary


def write_plots(results: dict[str, Any], output_dir: Path) -> None:
    backends = list(results["backends"])
    labels = ["Dense", *backends]
    end_to_end = [results["dense"]["latency"]["mean_ms"]] + [
        results["backends"][name]["latency"]["mean_ms"] for name in backends
    ]
    kernels = [results["backends"][name]["profile"]["kernel_per_forward_ms"] for name in backends]
    colors = ("#6b7280", "#60a5fa", "#f59e0b", "#10b981")
    figure, (e2e_axis, kernel_axis) = plt.subplots(1, 2, figsize=(11, 4.5))
    e2e_bars = e2e_axis.bar(range(len(labels)), end_to_end, color=colors[: len(labels)])
    e2e_axis.bar_label(e2e_bars, fmt="%.1f", fontsize=8)
    e2e_axis.set_title("Full VGGT end-to-end")
    e2e_axis.set_ylabel("Latency (ms)")
    e2e_axis.set_xticks(range(len(labels)), labels, rotation=15, ha="right")
    e2e_axis.grid(axis="y", alpha=0.25)
    kernel_bars = kernel_axis.bar(
        range(len(backends)), kernels, color=colors[1 : len(backends) + 1]
    )
    kernel_axis.bar_label(kernel_bars, fmt="%.2f", fontsize=8)
    kernel_axis.set_title("Global-attention kernels")
    kernel_axis.set_ylabel("Latency (ms / forward)")
    kernel_axis.set_xticks(range(len(backends)), backends, rotation=15, ha="right")
    kernel_axis.grid(axis="y", alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "latency.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(8, 4.5))
    offsets = (-0.25, 0.0, 0.25)
    for offset, key in zip(offsets, ACCURACY_KEYS, strict=True):
        values = [
            max(results["backends"][name]["accuracy"][key]["rel_l2"], 1e-8) for name in backends
        ]
        axis.bar([index + offset for index in range(len(backends))], values, 0.23, label=key)
    axis.set_yscale("log")
    axis.set_ylabel("Relative L2 vs dense")
    axis.set_xticks(range(len(backends)), backends, rotation=15, ha="right")
    axis.grid(axis="y", which="both", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_dir / "accuracy.png", dpi=160)
    plt.close(figure)


def write_report(results: dict[str, Any], output_dir: Path) -> None:
    dense_ms = results["dense"]["latency"]["mean_ms"]
    lines = [
        f"# {results['experiment']} benchmark",
        "",
        f"- GPU: {results['environment']['gpu']}",
        f"- Input shape: `{results['input_shape']}`",
        f"- Captured masks: {results['mask']['num_layers']} layers",
        f"- Mean actual sparsity: {results['mask']['mean_sparsity']:.2%}",
        f"- Mask SHA-256: `{results['mask']['sha256']}`",
        "",
        "![Latency](latency.png)",
        "",
        "![Accuracy](accuracy.png)",
        "",
        "## 100% mask numerical gate",
        "",
        "| Backend | Relative L2 | Cosine | Result |",
        "|---|---:|---:|:---:|",
    ]
    for name, item in results["full_mask_test"].items():
        lines.append(
            f"| `{name}` | {item['rel_l2']:.6f} | {item['cosine']:.6f} | "
            f"{'PASS' if item['passed'] else 'FAIL'} |"
        )
    lines += [
        "",
        "## Fixed-mask full VGGT",
        "",
        "| Mode | E2E ms | Speedup | Kernel ms | Backend ms | Pose rel-L2 | Depth rel-L2 | Points rel-L2 | Peak GiB |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| Dense | {dense_ms:.3f} | 1.000x | - | - | 0 | 0 | 0 | {results['dense']['peak_memory_gib']:.2f} |",
    ]
    for name, item in results["backends"].items():
        latency = item["latency"]["mean_ms"]
        accuracy = item["accuracy"]
        profile = item["profile"]
        lines.append(
            f"| `{name}` | {latency:.3f} | {dense_ms / latency:.3f}x | "
            f"{profile['kernel_per_forward_ms']:.3f} | {profile['backend_per_forward_ms']:.3f} | "
            f"{accuracy['pose_enc']['rel_l2']:.5f} | {accuracy['depth']['rel_l2']:.5f} | "
            f"{accuracy['world_points']['rel_l2']:.5f} | {item['peak_memory_gib']:.2f} |"
        )
    (output_dir / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    raw_config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    benchmark_config = raw_config["benchmark"]
    sparse_config = SparseAttentionConfig(**raw_config["sparse_attention"])
    output_dir = Path(benchmark_config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "config.yaml").write_text(
        args.config.read_text(encoding="utf-8"), encoding="utf-8"
    )
    torch.manual_seed(raw_config["experiment"]["seed"])

    image_dir = Path(raw_config["data"]["images_dir"])
    image_paths = sorted(
        path for path in image_dir.iterdir() if path.suffix.lower() in {".png", ".jpg", ".jpeg"}
    )[: raw_config["data"]["num_images"]]
    images = load_and_preprocess_images([str(path) for path in image_paths]).cuda()
    weights = Path(raw_config["model"]["weights"]).expanduser()
    model = VGGT()
    state = torch.load(weights, map_location="cpu", mmap=True, weights_only=True)
    model.load_state_dict(state)
    del state
    model = model.cuda().eval()

    results: dict[str, Any] = {
        "experiment": raw_config["experiment"]["name"],
        "config": raw_config,
        "environment": {
            "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "torch_cuda": torch.version.cuda,
        },
        "input_shape": list(images.shape),
        "full_mask_test": full_mask_test(),
    }
    warmup = benchmark_config["warmup"]
    runs = benchmark_config["runs"]
    dense_prediction, dense_times, dense_peak = timed_forward(
        model, images, warmup=warmup, runs=runs
    )
    reference = {key: dense_prediction[key].detach().float().cpu() for key in ACCURACY_KEYS}
    results["dense"] = {"latency": latency_summary(dense_times), "peak_memory_gib": dense_peak}

    runtime = enable_sparse_global_attention(model, sparse_config)
    _ = forward(model, images)
    torch.cuda.synchronize()
    if len(runtime.block_masks) != len(model.aggregator.global_blocks):
        raise AssertionError(f"Captured {len(runtime.block_masks)} masks")
    mask_sha256 = digest_masks(runtime)
    results["mask"] = {
        "sha256": mask_sha256,
        "num_layers": len(runtime.block_masks),
        "mean_sparsity": statistics.fmean(runtime.layer_sparsity.values()),
    }
    runtime.set_mask_mode("replay")
    runtime.run_selector_on_replay = True
    results["backends"] = {}

    for backend in benchmark_config["backends"]:
        runtime.set_backend(backend)
        runtime.profile = False
        _ = forward(model, images)
        torch.cuda.synchronize()
        runtime.clear_profile()
        runtime.profile = True
        prediction, times, peak = timed_forward(model, images, warmup=0, runs=runs)
        runtime.profile = False
        if digest_masks(runtime) != mask_sha256:
            raise AssertionError(f"Mask changed while running {backend}")
        results["backends"][backend] = {
            "latency": latency_summary(times),
            "profile": profile_summary(runtime, runs),
            "accuracy": {key: metrics(prediction[key], reference[key]) for key in ACCURACY_KEYS},
            "peak_memory_gib": peak,
        }

    (output_dir / "results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    write_plots(results, output_dir)
    write_report(results, output_dir)
    print(output_dir / "REPORT.md")


if __name__ == "__main__":
    main()
