from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

AttentionMode = Literal["dense", "sparse"]


@dataclass(frozen=True)
class RunnerConfig:
    checkpoint: str = "facebook/VGGT-1B"
    attention: AttentionMode = "dense"
    device: str = "cuda"
    dtype: str = "auto"
    sparse_ratio: float | None = 0.5
    layer_sparse_ratios: tuple[float, ...] | None = None
    layer_sparsity_profile: str | None = None
    layer_sparsity_min: float = 0.0
    layer_sparsity_max: float = 1.0
    layer_sparsity_amplitude: float = 0.2
    concentration_output: str | None = None
    concentration_topk_fraction: float = 0.1
    cdf_threshold: float | None = None
    sparse_backend: str = "fp16_sparse"
    pool_mode: str = "avg"
    task_policy: str = "none"
    selection_scope: str = "row"
    token_layout: str = "frame_major_1d"
    spatial_tile_height: int = 8
    spatial_tile_width: int = 8
    keep_special_blocks: bool = True
    profile: bool = False


class VGGTInferenceRunner:
    """One model-loading and inference path shared by every benchmark."""

    def __init__(self, config: RunnerConfig):
        import torch

        from vggt.models.vggt import VGGT

        self.torch = torch
        self.config = config
        if config.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
        self.device = torch.device(config.device)
        self.dtype = self._resolve_dtype(config.dtype)

        checkpoint_path = Path(config.checkpoint).expanduser()
        if checkpoint_path.is_file():
            model = VGGT()
            try:
                state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            except TypeError:
                state = torch.load(checkpoint_path, map_location="cpu")
            if isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
                state = state["model"]
            model.load_state_dict(state)
        else:
            model = VGGT.from_pretrained(config.checkpoint)

        # Keep master weights in fp32; CUDA autocast then casts every supported
        # operator consistently. Half checkpoints otherwise leave some VGGT
        # convolutions with fp32 inputs and fp16 bias tensors.
        self.model = model.float().eval().to(self.device)
        self.sparse_runtime = None
        if config.attention == "sparse":
            from sparse_vggt import SparseAttentionConfig, enable_sparse_global_attention

            sparse_config = SparseAttentionConfig(
                sparse_ratio=config.sparse_ratio,
                layer_sparse_ratios=config.layer_sparse_ratios,
                cdf_threshold=config.cdf_threshold,
                pool_mode=config.pool_mode,
                task_policy=config.task_policy,
                selection_scope=config.selection_scope,
                token_layout=config.token_layout,
                spatial_tile_height=config.spatial_tile_height,
                spatial_tile_width=config.spatial_tile_width,
                backend=config.sparse_backend,
                mask_mode="compute",
                keep_special_blocks=config.keep_special_blocks,
                profile=config.profile,
            )
            self.sparse_runtime = enable_sparse_global_attention(self.model, config=sparse_config)
            if config.concentration_output is not None:
                from sparse_vggt.concentration import ConcentrationAccumulator

                self.sparse_runtime.concentration_accumulator = ConcentrationAccumulator(
                    topk_fraction=config.concentration_topk_fraction
                )
        elif config.attention != "dense":
            raise ValueError(f"Unsupported attention mode: {config.attention}")

    def _resolve_dtype(self, name: str):
        torch = self.torch
        if name == "auto":
            if self.device.type != "cuda":
                return torch.float32
            major, _ = torch.cuda.get_device_capability(self.device)
            return torch.bfloat16 if major >= 8 else torch.float16
        mapping = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        if name not in mapping:
            raise ValueError(f"Unsupported dtype {name!r}; choose {sorted(mapping)} or auto")
        return mapping[name]

    def infer(self, images):
        torch = self.torch
        images = images.to(self.device, non_blocking=True)
        if self.sparse_runtime is not None:
            self.sparse_runtime.clear_masks()
            self.sparse_runtime.clear_profile()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(self.device)
            torch.cuda.synchronize(self.device)

        start = time.perf_counter()
        with (
            torch.inference_mode(),
            torch.autocast(
                device_type=self.device.type,
                dtype=self.dtype,
                enabled=self.device.type == "cuda",
            ),
        ):
            predictions = self.model(images)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        elapsed_ms = (time.perf_counter() - start) * 1000.0

        stats: dict[str, Any] = {
            "elapsed_ms": elapsed_ms,
            "num_frames": int(images.shape[-4]),
            "height": int(images.shape[-2]),
            "width": int(images.shape[-1]),
        }
        if self.device.type == "cuda":
            stats["peak_memory_gib"] = torch.cuda.max_memory_allocated(self.device) / 2**30
        if self.sparse_runtime is not None:
            sparsities = dict(sorted(self.sparse_runtime.layer_sparsity.items()))
            stats["layer_sparsity"] = {str(k): float(v) for k, v in sparsities.items()}
            stats["mean_layer_sparsity"] = (
                sum(sparsities.values()) / len(sparsities) if sparsities else None
            )
            stats["actual_global_sparsity"] = self.sparse_runtime.actual_global_sparsity()
            if self.sparse_runtime.spatial_layout_metadata is not None:
                stats["spatial_layout"] = dict(self.sparse_runtime.spatial_layout_metadata)
            if self.sparse_runtime.layer_sparse_ratios is not None:
                stats["target_global_sparsity"] = sum(
                    self.sparse_runtime.layer_sparse_ratios
                ) / len(self.sparse_runtime.layer_sparse_ratios)
                stats["requested_layer_sparsity"] = {
                    str(k): float(v)
                    for k, v in self.sparse_runtime.layer_requested_sparsity.items()
                }
                stats["layer_remove_blocks_per_row"] = {
                    str(k): int(v) for k, v in self.sparse_runtime.layer_remove_blocks.items()
                }
                stats["layer_selected_blocks"] = {
                    str(k): int(v) for k, v in self.sparse_runtime.layer_selected_blocks.items()
                }
                stats["layer_total_blocks"] = {
                    str(k): int(v) for k, v in self.sparse_runtime.layer_total_blocks.items()
                }
                stats["layer_forced_blocks"] = {
                    str(k): int(v) for k, v in self.sparse_runtime.layer_forced_blocks.items()
                }
            if self.config.profile:
                stats["profile"] = self.sparse_runtime.resolve_profile()
        return predictions, stats

    def concentration_profile(self) -> dict:
        if self.sparse_runtime is None or self.sparse_runtime.concentration_accumulator is None:
            raise RuntimeError("Concentration collection is not enabled")
        profile = self.sparse_runtime.concentration_accumulator.profile()
        profile["q_block_size"] = 128
        profile["k_block_size"] = 64
        return profile

    def metadata(self) -> dict[str, Any]:
        value = asdict(self.config)
        value["resolved_dtype"] = str(self.dtype).replace("torch.", "")
        value["weight_dtype"] = str(next(self.model.parameters()).dtype).replace("torch.", "")
        if self.device.type == "cuda":
            value["gpu"] = self.torch.cuda.get_device_name(self.device)
            value["compute_capability"] = list(self.torch.cuda.get_device_capability(self.device))
        return value


def add_runner_arguments(parser) -> None:
    parser.add_argument("--checkpoint", default="facebook/VGGT-1B")
    parser.add_argument("--attention", choices=("dense", "sparse"), default="dense")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--dtype", choices=("auto", "float32", "float16", "bfloat16"), default="auto"
    )
    parser.add_argument("--sparse-ratio", type=float, default=0.5)
    parser.add_argument(
        "--layer-sparse-ratios",
        help="Comma-separated per-global-layer sparsity ratios; enables exact block budgeting.",
    )
    parser.add_argument("--layer-sparsity-profile", type=Path)
    parser.add_argument("--layer-sparsity-min", type=float, default=0.0)
    parser.add_argument("--layer-sparsity-max", type=float, default=1.0)
    parser.add_argument("--layer-sparsity-amplitude", type=float, default=0.2)
    parser.add_argument("--concentration-output", type=Path)
    parser.add_argument("--concentration-topk-fraction", type=float, default=0.1)
    parser.add_argument("--cdf-threshold", type=float)
    parser.add_argument(
        "--sparse-backend",
        choices=("fp16_sparse", "int8_fp16_sparse", "int8_fp8_sparse"),
        default="fp16_sparse",
    )
    parser.add_argument(
        "--pool-mode",
        choices=(
            "avg",
            "max",
            "max_avg",
            "avg_max",
            "dual_intersection",
            "dual_union",
            "dual_budget",
            "dual_avg_max_avg",
            "dual_avg_avg_max",
        ),
        default="avg",
    )
    parser.add_argument("--task-policy", choices=("none", "camera", "point"), default="none")
    parser.add_argument(
        "--selection-scope",
        choices=("row", "head_global"),
        default="row",
        help=(
            "Allocate the fixed block budget independently per query row or "
            "globally within each batch/head while retaining at least one key per row."
        ),
    )
    parser.add_argument(
        "--token-layout",
        choices=("frame_major_1d", "hybrid_2d"),
        default="frame_major_1d",
    )
    parser.add_argument("--spatial-tile-height", type=int, default=8)
    parser.add_argument("--spatial-tile-width", type=int, default=8)
    parser.add_argument("--no-keep-special-blocks", action="store_true")
    parser.add_argument("--profile", action="store_true")


def runner_config_from_args(args) -> RunnerConfig:
    if args.layer_sparse_ratios and args.layer_sparsity_profile:
        raise ValueError("Use either --layer-sparse-ratios or --layer-sparsity-profile, not both")
    layer_ratios = (
        tuple(float(value.strip()) for value in args.layer_sparse_ratios.split(","))
        if args.layer_sparse_ratios
        else None
    )
    if args.layer_sparsity_profile:
        from sparse_vggt.schedule import concentration_scores_to_ratios

        profile = json.loads(args.layer_sparsity_profile.read_text(encoding="utf-8"))
        layers = sorted(profile.get("layers", []), key=lambda row: int(row["layer_id"]))
        scores = tuple(float(row["concentration_score"]) for row in layers)
        layer_ratios = concentration_scores_to_ratios(
            scores,
            target_mean=args.sparse_ratio,
            minimum=args.layer_sparsity_min,
            maximum=args.layer_sparsity_max,
            amplitude=args.layer_sparsity_amplitude,
        )
    return RunnerConfig(
        checkpoint=args.checkpoint,
        attention=args.attention,
        device=args.device,
        dtype=args.dtype,
        sparse_ratio=args.sparse_ratio,
        layer_sparse_ratios=layer_ratios,
        layer_sparsity_profile=(
            str(args.layer_sparsity_profile) if args.layer_sparsity_profile else None
        ),
        layer_sparsity_min=args.layer_sparsity_min,
        layer_sparsity_max=args.layer_sparsity_max,
        layer_sparsity_amplitude=args.layer_sparsity_amplitude,
        concentration_output=(
            str(args.concentration_output) if args.concentration_output else None
        ),
        concentration_topk_fraction=args.concentration_topk_fraction,
        cdf_threshold=args.cdf_threshold,
        sparse_backend=args.sparse_backend,
        pool_mode=args.pool_mode,
        task_policy=args.task_policy,
        selection_scope=args.selection_scope,
        token_layout=args.token_layout,
        spatial_tile_height=args.spatial_tile_height,
        spatial_tile_width=args.spatial_tile_width,
        keep_special_blocks=not args.no_keep_special_blocks,
        profile=args.profile,
    )
