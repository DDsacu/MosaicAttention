"""Profile one VGGT method with clean E2E and hierarchical CUDA-event timing.

Each method runs in a fresh process because Sparse-VGGT and FastVGGT vendor
incompatible top-level ``vggt`` packages.  Module hooks are installed only for
the attributed profiling runs; clean E2E follows ``benchmark_method_e2e.py``
and therefore excludes image loading while including mask computation and all
enabled prediction heads.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
from types import SimpleNamespace
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


DEFAULT_CHECKPOINT = Path(
    "/home/pzz/.cache/huggingface/hub/models--facebook--VGGT-1B/"
    "snapshots/860abec7937da0a4c03c41d3c269c366e82abdf9"
)
DEFAULT_SCHEDULE = Path(
    "/home/pzz/sparsevggt/results/mask_selection_p0_p3/"
    "p1_causal_schedule_50.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method",
        choices=(
            "dense_vggt",
            "sparse_vggt",
            "fast_vggt",
            "ours",
            "ours_p0",
            "ours_anemoi_p0",
            "ours_anemoi_p1",
            "ours_p1",
            "ours_evg_fp16_p1",
            "ours_evg_p1",
            "ours_p2_sparge",
            "ours_p2",
            "ours_dualcalib2d",
        ),
        required=True,
    )
    parser.add_argument("--images-dir", type=Path, required=True)
    parser.add_argument("--frames", default="32,64,96")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--schedule", type=Path, default=DEFAULT_SCHEDULE)
    parser.add_argument("--dynamic-selector-profile", type=Path)
    parser.add_argument("--clean-warmup", type=int, default=2)
    parser.add_argument("--clean-runs", type=int, default=5)
    parser.add_argument("--profile-runs", type=int, default=2)
    parser.add_argument("--fast-merging", type=int, default=0)
    parser.add_argument("--fast-merge-ratio", type=float, default=0.9)
    parser.add_argument("--torch-profiler-frame", type=int, default=0)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def latency_summary(values: list[float]) -> dict[str, Any]:
    ordered = sorted(values)
    return {
        "values": values,
        "mean": statistics.fmean(values),
        "median": statistics.median(values),
        "std": statistics.pstdev(values) if len(values) > 1 else 0.0,
        "min": min(values),
        "max": max(values),
        "p90": ordered[round(0.90 * (len(ordered) - 1))],
    }


def input_digest(images) -> str:
    array = images.detach().cpu().contiguous().numpy()
    return hashlib.sha256(memoryview(array)).hexdigest()


def build_runner(args: argparse.Namespace):
    if args.method in {"sparse_vggt", "fast_vggt"}:
        from evaluation.external_baselines import install_external_runner

        install_external_runner(
            args.method,
            fast_merging=args.fast_merging,
            fast_merge_ratio=args.fast_merge_ratio,
        )
    from evaluation.model_runner import RunnerConfig, VGGTInferenceRunner

    common = dict(
        checkpoint=str(args.checkpoint.expanduser().resolve()),
        device="cuda",
        image_resolution=512,
    )
    if args.method == "dense_vggt":
        config = RunnerConfig(attention="dense", dtype="float16", **common)
    elif args.method == "sparse_vggt":
        config = RunnerConfig(
            attention="sparse",
            dtype="float16",
            sparse_ratio=0.5,
            cdf_threshold=0.7,
            sparse_backend="int8_fp16_sparse",
            pool_mode="avg",
            **common,
        )
    elif args.method == "fast_vggt":
        config = RunnerConfig(attention="dense", dtype="bfloat16", **common)
    else:
        schedule = json.loads(args.schedule.read_text(encoding="utf-8"))
        dualcalib2d = args.method == "ours_dualcalib2d"
        if dualcalib2d and args.dynamic_selector_profile is None:
            raise ValueError("ours_dualcalib2d requires --dynamic-selector-profile")
        optimized_mask = args.method in (
            "ours_p0",
            "ours_anemoi_p0",
            "ours_anemoi_p1",
            "ours_p1",
            "ours_evg_fp16_p1",
            "ours_evg_p1",
            "ours_p2_sparge",
            "ours_p2",
            "ours_dualcalib2d",
        )
        reused_backend = args.method in (
            "ours_p1",
            "ours_evg_fp16_p1",
            "ours_evg_p1",
            "ours_p2",
            "ours_dualcalib2d",
        )
        optimized_glue = args.method in (
            "ours_p2_sparge",
            "ours_p2",
            "ours_dualcalib2d",
        )
        config = RunnerConfig(
            attention="sparse",
            dtype="float16",
            sparse_ratio=0.5,
            layer_sparse_ratios=tuple(float(value) for value in schedule["ratios"]),
            sparse_backend={
                "ours_evg_fp16_p1": "evg_d64_fp16_sparse",
                "ours_evg_p1": "evg_d64_int8_fp8_sparse",
                "ours_p2": "evg_d64_int8_fp8_sparse",
                "ours_dualcalib2d": "evg_d64_int8_fp8_sparse",
            }.get(args.method, "int8_fp16_sparse"),
            pool_mode="dual_budget",
            selection_scope="all_heads_global_safe",
            global_topk_impl="threshold_safe" if optimized_mask else "legacy",
            reuse_backend_workspaces=reused_backend,
            evg_route_cache_mode="replay_only" if reused_backend else "legacy",
            optimize_attention_glue=optimized_glue,
            token_layout=(
                "anemoi_ragged_2d_calibrated"
                if dualcalib2d
                else "frame_major_1d"
            ),
            dynamic_selector_profile=(
                str(args.dynamic_selector_profile.expanduser().resolve())
                if dualcalib2d
                else None
            ),
            keep_special_blocks=True,
            profile=False,
            draft_score_backend=(
                "anemoi_sm89_fused_pool"
                if args.method in ("ours_anemoi_p1", "ours_dualcalib2d")
                else "anemoi_sm89"
                if args.method == "ours_anemoi_p0"
                else "torch"
            ),
            **common,
        )
    return VGGTInferenceRunner(config)


def module_targets(model) -> dict[str, Any]:
    aggregator = model.aggregator
    targets: dict[str, Any] = {
        "model": model,
        "aggregator": aggregator,
    }
    if getattr(aggregator, "patch_embed", None) is not None:
        targets["patch_embed"] = aggregator.patch_embed
    for kind in ("frame", "global"):
        blocks = getattr(aggregator, f"{kind}_blocks", ())
        for layer, block in enumerate(blocks):
            prefix = f"{kind}.{layer:02d}"
            targets[f"{prefix}.block"] = block
            if getattr(block, "attn", None) is not None:
                attention = block.attn
                targets[f"{prefix}.attn"] = attention
                if kind == "global":
                    for name in ("qkv", "q_norm", "k_norm", "proj"):
                        module = getattr(attention, name, None)
                        if module is not None:
                            targets[f"{prefix}.attn.{name}"] = module
            if getattr(block, "mlp", None) is not None:
                targets[f"{prefix}.mlp"] = block.mlp
    for name in ("camera_head", "depth_head", "point_head", "track_head"):
        module = getattr(model, name, None)
        if module is not None:
            targets[f"head.{name}"] = module
    return targets


class CudaHookTimer:
    def __init__(self, torch, targets: dict[str, Any]) -> None:
        self.torch = torch
        self.records: dict[str, list[tuple[Any, Any]]] = {name: [] for name in targets}
        self.pending: dict[str, list[Any]] = {name: [] for name in targets}
        self.handles = []
        for name, module in targets.items():
            self.handles.append(module.register_forward_pre_hook(self._pre(name)))
            self.handles.append(module.register_forward_hook(self._post(name)))

    def _pre(self, name: str):
        def hook(module, inputs):
            event = self.torch.cuda.Event(enable_timing=True)
            event.record()
            self.pending[name].append(event)

        return hook

    def _post(self, name: str):
        def hook(module, inputs, output):
            if not self.pending[name]:
                raise RuntimeError(f"Unmatched CUDA timing hook for {name}")
            start = self.pending[name].pop()
            end = self.torch.cuda.Event(enable_timing=True)
            end.record()
            self.records[name].append((start, end))

        return hook

    def resolve(self) -> dict[str, float]:
        if any(self.pending.values()):
            raise RuntimeError("Unmatched profiling pre-hooks remain")
        return {
            name: sum(float(start.elapsed_time(end)) for start, end in pairs)
            for name, pairs in self.records.items()
        }

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()


def sum_prefix(values: dict[str, float], prefix: str, suffix: str) -> float:
    return sum(
        value
        for name, value in values.items()
        if name.startswith(prefix) and name.endswith(suffix)
    )


def summarize_modules(values: dict[str, float], runtime_stages: dict[str, float]) -> dict:
    full = values.get("model", 0.0)
    aggregator = values.get("aggregator", 0.0)
    patch = values.get("patch_embed", 0.0)
    heads_by_name = {
        name.removeprefix("head."): value
        for name, value in values.items()
        if name.startswith("head.")
    }
    heads = sum(heads_by_name.values())
    frame_blocks = sum_prefix(values, "frame.", ".block")
    frame_attention = sum_prefix(values, "frame.", ".attn")
    frame_mlp = sum_prefix(values, "frame.", ".mlp")
    global_blocks = sum_prefix(values, "global.", ".block")
    global_attention = sum(
        value
        for name, value in values.items()
        if name.startswith("global.") and name.endswith(".attn")
        and name.count(".") == 2
    )
    global_mlp = sum_prefix(values, "global.", ".mlp")
    global_qkv = sum_prefix(values, "global.", ".attn.qkv")
    global_q_norm = sum_prefix(values, "global.", ".attn.q_norm")
    global_k_norm = sum_prefix(values, "global.", ".attn.k_norm")
    global_proj = sum_prefix(values, "global.", ".attn.proj")
    selector = runtime_stages.get("selector", 0.0)
    mask = runtime_stages.get("mask", 0.0)
    backend_total = runtime_stages.get("backend_total", 0.0)
    global_attn_known = (
        global_qkv + global_q_norm + global_k_norm + global_proj
        + selector + mask + backend_total
    )
    high_level = {
        "full_model_cuda_ms": full,
        "aggregator_ms": aggregator,
        "heads_ms": heads,
        "model_unattributed_ms": max(full - aggregator - heads, 0.0),
        "patch_embed_ms": patch,
        "frame_blocks_ms": frame_blocks,
        "global_blocks_ms": global_blocks,
        "aggregator_unattributed_ms": max(
            aggregator - patch - frame_blocks - global_blocks, 0.0
        ),
        "frame_attention_ms": frame_attention,
        "frame_mlp_ms": frame_mlp,
        "frame_block_other_ms": max(frame_blocks - frame_attention - frame_mlp, 0.0),
        "global_attention_ms": global_attention,
        "global_mlp_ms": global_mlp,
        "global_block_other_ms": max(global_blocks - global_attention - global_mlp, 0.0),
        "global_qkv_ms": global_qkv,
        "global_q_norm_ms": global_q_norm,
        "global_k_norm_ms": global_k_norm,
        "global_output_proj_ms": global_proj,
        "global_attention_other_ms": max(global_attention - global_attn_known, 0.0),
    }
    high_level["heads_by_name_ms"] = heads_by_name
    high_level["runtime_stages_ms"] = runtime_stages
    return high_level


def mean_nested(rows: list[dict]) -> dict:
    keys = rows[0].keys()
    result = {}
    for key in keys:
        first = rows[0][key]
        if isinstance(first, dict):
            child_rows = [row[key] for row in rows]
            child_keys = set().union(*(child.keys() for child in child_rows))
            result[key] = {
                child_key: statistics.fmean(
                    float(child.get(child_key, 0.0)) for child in child_rows
                )
                for child_key in sorted(child_keys)
            }
        else:
            result[key] = statistics.fmean(float(row[key]) for row in rows)
    return result


def runtime_stage_totals(runtime) -> dict[str, float]:
    if runtime is None:
        return {}
    records = runtime.resolve_profile()
    totals: dict[str, float] = {}
    for record in records:
        stage = str(record["stage"])
        totals[stage] = totals.get(stage, 0.0) + float(record["latency_ms"])
    return totals


def torch_profile_once(torch, runner, images, output_dir: Path, frame_count: int) -> dict:
    runtime = runner.sparse_runtime
    if runtime is not None:
        runtime.profile = False
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        record_shapes=True,
        profile_memory=True,
        with_stack=False,
    ) as profile:
        runner.infer(images)
    rows = []
    for event in profile.key_averages():
        cuda_self = float(getattr(event, "self_cuda_time_total", 0.0)) / 1000.0
        cuda_total = float(getattr(event, "cuda_time_total", 0.0)) / 1000.0
        rows.append(
            {
                "operator": event.key,
                "calls": int(event.count),
                "self_cuda_ms": cuda_self,
                "total_cuda_ms": cuda_total,
                "self_cpu_ms": float(event.self_cpu_time_total) / 1000.0,
            }
        )
    rows.sort(key=lambda row: row["self_cuda_ms"], reverse=True)
    table_path = output_dir / f"torch_profiler_{frame_count}f.txt"
    table_path.write_text(
        profile.key_averages().table(sort_by="self_cuda_time_total", row_limit=40),
        encoding="utf-8",
    )
    return {"top_operators": rows[:40], "table": str(table_path.resolve())}


def main() -> None:
    args = parse_args()
    if args.clean_warmup < 1 or args.clean_runs < 1 or args.profile_runs < 1:
        raise ValueError("warmup/runs/profile-runs must all be positive")
    frame_counts = tuple(int(value) for value in args.frames.split(","))
    paths = sorted(
        path
        for path in args.images_dir.expanduser().resolve().iterdir()
        if path.is_file() and path.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    )
    if len(paths) < max(frame_counts):
        raise RuntimeError(f"Need {max(frame_counts)} images, found {len(paths)}")

    runner = build_runner(args)
    torch = runner.torch
    output_dir = args.output.expanduser().resolve().parent
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "method": args.method,
        "images_dir": str(args.images_dir.expanduser().resolve()),
        "requested_frames": list(frame_counts),
        "clean_warmup": args.clean_warmup,
        "clean_runs": args.clean_runs,
        "profile_runs": args.profile_runs,
        "model": runner.metadata(),
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "points": {},
    }

    for frame_count in frame_counts:
        selected = paths[:frame_count]
        images = runner.load_images([str(path) for path in selected])
        point = {
            "frames": frame_count,
            "input_shape": list(images.shape),
            "input_sha256": input_digest(images),
            "image_path_sha256": hashlib.sha256(
                "\n".join(str(path) for path in selected).encode()
            ).hexdigest(),
        }
        runtime = runner.sparse_runtime
        if runtime is not None:
            runtime.profile = False
        for _ in range(args.clean_warmup):
            runner.infer(images)
        clean_values = []
        clean_peaks = []
        actual_sparsities = []
        for _ in range(args.clean_runs):
            _, stats = runner.infer(images)
            clean_values.append(float(stats["elapsed_ms"]))
            clean_peaks.append(float(stats["peak_memory_gib"]))
            if stats.get("actual_global_sparsity") is not None:
                actual_sparsities.append(float(stats["actual_global_sparsity"]))
        point["clean_e2e_ms"] = latency_summary(clean_values)
        point["peak_memory_gib"] = max(clean_peaks)
        point["actual_global_sparsity"] = (
            statistics.fmean(actual_sparsities) if actual_sparsities else None
        )

        profiled = []
        profiled_runner = []
        for _ in range(args.profile_runs):
            if runtime is not None:
                runtime.profile = True
            timer = CudaHookTimer(torch, module_targets(runner.model))
            try:
                _, stats = runner.infer(images)
                modules = timer.resolve()
            finally:
                timer.close()
            stages = runtime_stage_totals(runtime)
            profiled.append(summarize_modules(modules, stages))
            profiled_runner.append(float(stats["elapsed_ms"]))
        if runtime is not None:
            runtime.profile = False
        point["profiled_runner_e2e_ms"] = latency_summary(profiled_runner)
        point["components_ms"] = mean_nested(profiled)
        point["profile_overhead_ratio"] = (
            point["profiled_runner_e2e_ms"]["mean"]
            / point["clean_e2e_ms"]["mean"]
        )

        if args.torch_profiler_frame == frame_count:
            point["torch_profiler"] = torch_profile_once(
                torch, runner, images, output_dir, frame_count
            )
        payload["points"][str(frame_count)] = point
        args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(
            f"{args.method} {frame_count}f: clean={point['clean_e2e_ms']['mean']:.3f} ms, "
            f"profiled={point['profiled_runner_e2e_ms']['mean']:.3f} ms",
            flush=True,
        )

    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
