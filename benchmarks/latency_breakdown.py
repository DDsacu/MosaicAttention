from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path

import matplotlib
import torch
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmarks.benchmark_vggt import forward
from sparse_vggt import SparseAttentionConfig, enable_sparse_global_attention
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images


def timed(model, images, runs, warmup):
    for _ in range(warmup):
        forward(model, images)
    torch.cuda.synchronize()
    runs_out = []
    for _ in range(runs):
        rec = {}
        handles = []
        targets = [("patch_embed", model.aggregator.patch_embed)]
        targets += [
            (f"frame_attn_{i:02d}", b.attn) for i, b in enumerate(model.aggregator.frame_blocks)
        ]
        targets += [
            (f"global_attn_{i:02d}", b.attn) for i, b in enumerate(model.aggregator.global_blocks)
        ]
        targets += [
            (n, getattr(model, n))
            for n in ("camera_head", "depth_head", "point_head")
            if getattr(model, n, None) is not None
        ]

        def pre(name, record=rec):
            def hook(module, inputs):
                e = torch.cuda.Event(enable_timing=True)
                e.record()
                record[name] = [e, None]

            return hook

        def post(name, record=rec):
            def hook(module, inputs, output):
                e = torch.cuda.Event(enable_timing=True)
                e.record()
                record[name][1] = e

            return hook

        for name, module in targets:
            handles += [
                module.register_forward_pre_hook(pre(name)),
                module.register_forward_hook(post(name)),
            ]
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        forward(model, images)
        end.record()
        end.synchronize()
        values = {n: (s.elapsed_time(e) if e is not None else 0.0) for n, (s, e) in rec.items()}
        values["full_model"] = start.elapsed_time(end)
        runs_out.append(values)
        for h in handles:
            h.remove()
    names = set().union(*(x.keys() for x in runs_out))
    return {n: statistics.fmean(x.get(n, 0.0) for x in runs_out) for n in names}


def breakdown(v):
    full = v["full_model"]
    glob = sum(v.get(f"global_attn_{i:02d}", 0) for i in range(24))
    frame = sum(v.get(f"frame_attn_{i:02d}", 0) for i in range(24))
    heads = sum(v.get(n, 0) for n in ("camera_head", "depth_head", "point_head"))
    patch = v.get("patch_embed", 0)
    camera = v.get("camera_head", 0.0)
    depth = v.get("depth_head", 0.0)
    point = v.get("point_head", 0.0)
    return {
        "full_model_ms": full,
        "patch_embed_ms": patch,
        "frame_attention_ms": frame,
        "global_attention_ms": glob,
        "camera_head_ms": camera,
        "depth_head_ms": depth,
        "point_head_ms": point,
        "heads_ms": heads,
        "other_ms": max(full - patch - frame - glob - heads, 0),
        "global_attention_pct": glob / full * 100,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--warmup", type=int, default=1)
    a = ap.parse_args()
    raw = yaml.safe_load(a.config.read_text())
    out = a.output
    out.mkdir(parents=True, exist_ok=True)
    image_dir = Path(raw["data"]["images_dir"])
    image_exts = {".png", ".jpg", ".jpeg", ".webp"}
    paths = sorted(
        p for p in image_dir.iterdir() if p.is_file() and p.suffix.lower() in image_exts
    )[: raw["data"]["num_images"]]
    if not paths:
        raise FileNotFoundError(f"No supported images found in {image_dir}")
    images = load_and_preprocess_images([str(p) for p in paths]).cuda()
    model = VGGT()
    state = torch.load(
        Path(raw["model"]["weights"]).expanduser(), map_location="cpu", mmap=True, weights_only=True
    )
    model.load_state_dict(state)
    model.cuda().eval()
    del state
    result = {"input_shape": list(images.shape), "runs": a.runs, "warmup": a.warmup, "backends": {}}
    result["backends"]["dense"] = {"breakdown": breakdown(timed(model, images, a.runs, a.warmup))}
    runtime = enable_sparse_global_attention(
        model, SparseAttentionConfig(**raw["sparse_attention"])
    )
    forward(model, images)
    torch.cuda.synchronize()
    runtime.set_mask_mode("replay")
    runtime.run_selector_on_replay = False
    result["mask"] = {
        "layers": len(runtime.block_masks),
        "mean_sparsity": statistics.fmean(runtime.layer_sparsity.values()),
    }
    for name in raw["benchmark"]["backends"]:
        runtime.set_backend(name)
        runtime.profile = False
        forward(model, images)
        torch.cuda.synchronize()
        runtime.clear_profile()
        runtime.profile = True
        b = breakdown(timed(model, images, a.runs, 0))
        prof = runtime.resolve_profile()
        ks = [x["latency_ms"] for x in prof if x["stage"] == "attention_kernel"]
        ts = [x["latency_ms"] for x in prof if x["stage"] == "backend_total"]
        stage_totals = {
            stage: sum(
                x["latency_ms"] for x in prof if x["stage"] == stage
            )
            / a.runs
            for stage in (
                "backend_route",
                "backend_pad",
                "backend_quant",
                "backend_native",
            )
        }
        result["backends"][name] = {
            "breakdown": b,
            "kernel_ms": sum(ks) / a.runs,
            "backend_total_ms": sum(ts) / a.runs,
            "prep_ms": (sum(ts) - sum(ks)) / a.runs,
            "backend_stage_ms": stage_totals,
        }
        runtime.profile = False
    (out / "latency_breakdown.json").write_text(json.dumps(result, indent=2) + "\n")
    labels = list(result["backends"])
    cats = ["patch_embed_ms", "frame_attention_ms", "global_attention_ms", "heads_ms", "other_ms"]
    fig, ax = plt.subplots(figsize=(10, 5))
    bottom = [0.0] * len(labels)
    for cat, color in zip(cats, ["#9ca3af", "#60a5fa", "#f59e0b", "#10b981", "#a78bfa"]):
        vals = [result["backends"][x]["breakdown"][cat] for x in labels]
        ax.bar(labels, vals, bottom=bottom, label=cat, color=color)
        bottom = [u + v for u, v in zip(bottom, vals)]
    ax.set_ylabel("Latency (ms)")
    ax.set_title("VGGT end-to-end latency breakdown")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "latency_breakdown.png", dpi=160)
    plt.close(fig)
    lines = [
        "# VGGT latency breakdown",
        "",
        f"- Input shape: `{list(images.shape)}`",
        f"- Runs: `{a.runs}`, warmup: `{a.warmup}`",
        f"- Global layers: `{result['mask']['layers']}`, mean sparsity: `{result['mask']['mean_sparsity']:.2%}`",
        "",
        "| Mode | Full | Patch | Frame attn | Global attn | Heads | Other | Global % | Kernel | Backend total | Prep |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, item in result["backends"].items():
        b = item["breakdown"]
        lines.append(
            f"| `{name}` | {b['full_model_ms']:.3f} | {b['patch_embed_ms']:.3f} | {b['frame_attention_ms']:.3f} | {b['global_attention_ms']:.3f} | {b['camera_head_ms']:.3f} | {b['depth_head_ms']:.3f} | {b['point_head_ms']:.3f} | {b['heads_ms']:.3f} | {b['other_ms']:.3f} | {b['global_attention_pct']:.1f}% | {item.get('kernel_ms', '-') if name != 'dense' else '-'} | {item.get('backend_total_ms', '-') if name != 'dense' else '-'} | {item.get('prep_ms', '-') if name != 'dense' else '-'} |"
        )
    lines += [
        "",
        "## Measurement notes",
        "",
        "Global attention is the sum of all 24 global `attn` modules. Kernel/backend/prep are CUDA-event measurements from the sparse runtime. Replay uses `run_selector_on_replay=False`, so selector recomputation is excluded.",
        "",
    ]
    (out / "REPORT.md").write_text("\n".join(lines))
    print(out / "REPORT.md")


if __name__ == "__main__":
    main()
