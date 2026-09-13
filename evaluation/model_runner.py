from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

AttentionMode = Literal["dense", "sparse"]


@dataclass(frozen=True)
class RunnerConfig:
    model_family: str = "vggt"
    pi3_root: str = "/home/pzz/sparse-vggt/external/Pi3"
    da3_root: str = "/home/pzz/external/depth-anything-3"
    checkpoint: str = "facebook/VGGT-1B"
    attention: AttentionMode = "dense"
    device: str = "cuda"
    dtype: str = "auto"
    sparse_ratio: float | None = 0.5
    layer_sparse_ratios: tuple[float, ...] | None = None
    layer_sparsity_profile: str | None = None
    dynamic_selector_profile: str | None = None
    layer_sparsity_min: float = 0.0
    layer_sparsity_max: float = 1.0
    layer_sparsity_amplitude: float = 0.2
    concentration_output: str | None = None
    concentration_topk_fraction: float = 0.1
    cdf_threshold: float | None = None
    sparse_backend: str = "fp16_sparse"
    evg_fp16_fraction: float = 0.2
    fake_fp8_fraction: float = 0.5
    fake_precision_policy: str = "score"
    fake_precision_seed: int = 0
    reuse_backend_workspaces: bool = False
    evg_route_cache_mode: str = "legacy"
    optimize_attention_glue: bool = False
    pool_mode: str = "avg"
    draft_score_backend: str = "torch"
    anemoi_maxpool_weight: float = 0.5
    task_policy: str = "none"
    selection_scope: str = "row"
    global_topk_impl: str = "legacy"
    token_layout: str = "frame_major_1d"
    spatial_tile_height: int = 8
    spatial_tile_width: int = 8
    temporal_ragged_layer_ids: tuple[int, ...] = (11, 12, 13, 14, 15, 16)
    keep_special_blocks: bool = True
    profile: bool = False
    qk_quant_mode: str = "none"
    qk_quant_group_size: int = 32
    qk_quant_selector: bool = True
    image_resolution: int = 512
    image_mode: str = "balanced"
    mask_score_mode: str = "legacy"
    value_score_weight: float = 1.0
    special_score_weight: float = 1.0
    special_score_tokens: str = "all"
    dual_fill_mode: str = "fused_rank"
    sparse_layer_ids: tuple[int, ...] | None = None


class VGGTInferenceRunner:
    """One model-loading and inference path shared by every benchmark."""

    def __init__(self, config: RunnerConfig):
        import torch

        self.torch = torch
        self.config = config
        if config.device.startswith("cuda") and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
        self.device = torch.device(config.device)
        self.dtype = self._resolve_dtype(config.dtype)

        checkpoint_path = Path(config.checkpoint).expanduser()
        if config.model_family == "pi3":
            pi3_root = str(Path(config.pi3_root).expanduser())
            if pi3_root not in sys.path:
                sys.path.insert(0, pi3_root)
            from pi3.models.pi3 import Pi3
            from safetensors.torch import load_file

            if not checkpoint_path.is_file():
                raise FileNotFoundError(f"Pi3 checkpoint does not exist: {checkpoint_path}")
            model = Pi3()
            model.load_state_dict(load_file(str(checkpoint_path)), strict=True)
        elif config.model_family == "da3":
            da3_src = str(Path(config.da3_root).expanduser() / "src")
            if da3_src not in sys.path:
                sys.path.insert(0, da3_src)
            from depth_anything_3.cfg import create_object, load_config
            from depth_anything_3.registry import MODEL_REGISTRY
            from safetensors.torch import load_file

            if not checkpoint_path.is_file():
                raise FileNotFoundError(f"DA3 checkpoint does not exist: {checkpoint_path}")
            model = create_object(load_config(MODEL_REGISTRY["da3-large"]))
            state = load_file(str(checkpoint_path))
            incompatible = model.load_state_dict(
                {key.removeprefix("model."): value for key, value in state.items()},
                strict=False,
            )
            allowed_missing = {
                f"head.scratch.output_conv2_aux.{index}.2.{name}"
                for index in (1, 2, 3)
                for name in ("weight", "bias")
            }
            if set(incompatible.missing_keys) != allowed_missing or incompatible.unexpected_keys:
                raise RuntimeError(f"Incompatible DA3 checkpoint: {incompatible}")
        elif checkpoint_path.is_file():
            from vggt.models.vggt import VGGT

            model = VGGT()
            try:
                state = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
            except TypeError:
                state = torch.load(checkpoint_path, map_location="cpu")
            if isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
                state = state["model"]
            model.load_state_dict(state)
        else:
            from vggt.models.vggt import VGGT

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
                dynamic_selector_profile=config.dynamic_selector_profile,
                pool_mode=config.pool_mode,
                draft_score_backend=config.draft_score_backend,
                anemoi_maxpool_weight=config.anemoi_maxpool_weight,
                task_policy=config.task_policy,
                selection_scope=config.selection_scope,
                global_topk_impl=config.global_topk_impl,
                token_layout=config.token_layout,
                spatial_tile_height=config.spatial_tile_height,
                spatial_tile_width=config.spatial_tile_width,
                temporal_ragged_layer_ids=config.temporal_ragged_layer_ids,
                backend=config.sparse_backend,
                evg_fp16_fraction=config.evg_fp16_fraction,
                fake_fp8_fraction=config.fake_fp8_fraction,
                fake_precision_policy=config.fake_precision_policy,
                fake_precision_seed=config.fake_precision_seed,
                reuse_backend_workspaces=config.reuse_backend_workspaces,
                evg_route_cache_mode=config.evg_route_cache_mode,
                optimize_attention_glue=config.optimize_attention_glue,
                mask_mode="compute",
                keep_special_blocks=config.keep_special_blocks,
                qk_quant_mode=config.qk_quant_mode,
                qk_quant_group_size=config.qk_quant_group_size,
                qk_quant_selector=config.qk_quant_selector,
                mask_score_mode=config.mask_score_mode,
                value_score_weight=config.value_score_weight,
                special_score_weight=config.special_score_weight,
                special_score_tokens=config.special_score_tokens,
                dual_fill_mode=config.dual_fill_mode,
                sparse_layer_ids=config.sparse_layer_ids,
                num_special_tokens=1 if config.model_family == "da3" else 5,
                profile=config.profile,
            )
            self.sparse_runtime = enable_sparse_global_attention(
                self.sparse_target(), config=sparse_config
            )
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
            model_images = (
                images.unsqueeze(0)
                if self.config.model_family in ("pi3", "da3")
                else images
            )
            if self.config.model_family == "da3":
                mean = images.new_tensor((0.485, 0.456, 0.406))[None, None, :, None, None]
                std = images.new_tensor((0.229, 0.224, 0.225))[None, None, :, None, None]
                model_images = (model_images - mean) / std
                if self.sparse_runtime is not None:
                    self.sparse_runtime.input_grid = (
                        images.shape[-2] // 14,
                        images.shape[-1] // 14,
                    )
            predictions = self.model(model_images)
            if self.config.model_family == "pi3":
                predictions = _normalize_pi3_predictions(predictions)
            elif self.config.model_family == "da3":
                predictions = _normalize_da3_predictions(predictions)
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
            stats["actual_effective_pair_sparsity"] = (
                self.sparse_runtime.actual_effective_pair_sparsity()
            )
            stats["reference_global_sparsity"] = (
                self.sparse_runtime.reference_global_sparsity()
            )
            if self.sparse_runtime.quant_stats:
                stats["quant_stats"] = self.sparse_runtime.quant_stats
            if self.sparse_runtime.precision_route_stats:
                stats["precision_route_stats"] = self.sparse_runtime.precision_route_stats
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
                stats["layer_reference_total_blocks"] = {
                    str(k): int(v)
                    for k, v in self.sparse_runtime.layer_reference_total_blocks.items()
                }
                stats["layer_reference_selected_blocks"] = {
                    str(k): int(v)
                    for k, v in self.sparse_runtime.layer_reference_selected_blocks.items()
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

    def global_blocks(self):
        """Return the global-attention blocks for the selected backbone."""
        if self.config.model_family == "pi3":
            return tuple(self.model.decoder[1::2])
        if self.config.model_family == "da3":
            backbone = self.model.backbone.pretrained
            return tuple(backbone.blocks[backbone.alt_start + 1 :: 2])
        return tuple(self.model.aggregator.global_blocks)

    def sparse_target(self):
        """Expose every backbone through the adapter interface already used by sparse attention."""
        from types import SimpleNamespace

        return SimpleNamespace(global_blocks=self.global_blocks())

    @property
    def special_tokens_per_frame(self) -> int:
        return 1 if self.config.model_family == "da3" else 5

    def metadata(self) -> dict[str, Any]:
        value = asdict(self.config)
        # Keep resume comparisons stable across JSON's tuple-to-list encoding.
        value["temporal_ragged_layer_ids"] = list(
            self.config.temporal_ragged_layer_ids
        )
        value["resolved_dtype"] = str(self.dtype).replace("torch.", "")
        value["weight_dtype"] = str(next(self.model.parameters()).dtype).replace("torch.", "")
        if self.device.type == "cuda":
            value["gpu"] = self.torch.cuda.get_device_name(self.device)
            value["compute_capability"] = list(self.torch.cuda.get_device_capability(self.device))
        return value

    def load_images(self, paths: list[str]):
        from vggt.utils.load_fn import load_and_preprocess_images

        return load_and_preprocess_images(paths)


def add_runner_arguments(parser) -> None:
    parser.add_argument(
        "--model-family", choices=("vggt", "omega", "pi3", "da3"), default="vggt"
    )
    parser.add_argument("--pi3-root", default="/home/pzz/sparse-vggt/external/Pi3")
    parser.add_argument("--da3-root", default="/home/pzz/external/depth-anything-3")
    parser.add_argument("--image-resolution", type=int, default=512)
    parser.add_argument("--image-mode", choices=("balanced", "max_size"), default="balanced")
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
    parser.add_argument(
        "--dynamic-selector-profile",
        type=Path,
        help="Opt-in frozen Conditional-Dual selector metadata JSON.",
    )
    parser.add_argument("--layer-sparsity-min", type=float, default=0.0)
    parser.add_argument("--layer-sparsity-max", type=float, default=1.0)
    parser.add_argument("--layer-sparsity-amplitude", type=float, default=0.2)
    parser.add_argument("--concentration-output", type=Path)
    parser.add_argument("--concentration-topk-fraction", type=float, default=0.1)
    parser.add_argument("--cdf-threshold", type=float)
    parser.add_argument(
        "--sparse-backend",
        choices=(
            "fp16_sparse",
            "int8_fp16_sparse",
            "int8_fp8_sparse",
            "evg_d64_fp16_sparse",
            "evg_d64_int8_fp8_sparse",
            "evg_d64_mixed_sparse",
            "fake_fp8_fp4_sparse",
        ),
        default="fp16_sparse",
    )
    parser.add_argument(
        "--evg-fp16-fraction",
        type=float,
        default=0.2,
        help=(
            "Debug-only retained-block FP16 fraction for evg_d64_mixed_sparse; "
            "the first adapter does not yet receive calibrated selector scores."
        ),
    )
    parser.add_argument("--fake-fp8-fraction", type=float, default=0.5)
    parser.add_argument(
        "--fake-precision-policy",
        choices=("score", "random", "reverse"),
        default="score",
    )
    parser.add_argument("--fake-precision-seed", type=int, default=0)
    parser.add_argument(
        "--reuse-backend-workspaces",
        action="store_true",
        help="Opt in to P1 bounded route/quant/output workspace reuse.",
    )
    parser.add_argument(
        "--optimize-attention-glue",
        action="store_true",
        help=(
            "Opt in to the P2 FP16 backend-input lifetime and sequence-major "
            "output assembly path."
        ),
    )
    parser.add_argument(
        "--evg-route-cache-mode",
        choices=("legacy", "replay_only", "disabled"),
        default="legacy",
        help="Bound EVG full-capacity route lifetime; legacy is the rollback path.",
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
            "anemoi_blend",
        ),
        default="avg",
    )
    parser.add_argument(
        "--draft-score-backend",
        choices=("torch", "anemoi_sm89", "anemoi_sm89_fused_pool"),
        default="torch",
        help=(
            "Opt-in native pooled-QK probability backend. torch is the exact "
            "rollback path; Anemoi modes require SPARSEVGGT_ANEMOI_ROOT."
        ),
    )
    parser.add_argument(
        "--anemoi-maxpool-weight",
        type=float,
        default=0.5,
        help="Mean/Max probability blend used only by pool-mode anemoi_blend.",
    )
    parser.add_argument("--task-policy", choices=("none", "camera", "point"), default="none")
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
        help=(
            "Allocate the fixed block budget independently per query row or "
            "globally within each batch/head (legacy safeguarded or pure), or jointly "
            "across all heads in a batch. The *_safe mode first retains one patch "
            "block per head/query row before the shared H x Q x K top-k."
        ),
    )
    parser.add_argument(
        "--global-topk-impl",
        choices=("legacy", "threshold_safe"),
        default="legacy",
        help=(
            "Cross-head exact Top-K implementation. threshold_safe avoids the "
            "large retained INT64 index tensor and keeps one block per row."
        ),
    )
    parser.add_argument(
        "--token-layout",
        choices=(
            "frame_major_1d",
            "hybrid_2d",
            "anemoi_ragged_2d_calibrated",
            "temporal_ragged_3d_stage2",
        ),
        default="frame_major_1d",
    )
    parser.add_argument("--spatial-tile-height", type=int, default=8)
    parser.add_argument("--spatial-tile-width", type=int, default=8)
    parser.add_argument(
        "--temporal-ragged-layer-ids",
        default="11,12,13,14,15,16",
        help="Comma-separated temporal Q2F/K1F layers for the opt-in Stage-2 layout.",
    )
    parser.add_argument("--no-keep-special-blocks", action="store_true")
    parser.add_argument("--qk-quant-mode", choices=("none", "fake_int4"), default="none")
    parser.add_argument("--qk-quant-group-size", type=int, default=32)
    parser.add_argument("--qk-quant-execution-only", action="store_true")
    parser.add_argument(
        "--mask-score-mode",
        choices=("legacy", "value", "special", "value_special", "oracle_mass", "oracle_pv"),
        default="legacy",
        help="Opt-in P0--P3 mask scoring; legacy preserves the existing selector.",
    )
    parser.add_argument("--value-score-weight", type=float, default=1.0)
    parser.add_argument("--special-score-weight", type=float, default=1.0)
    parser.add_argument("--special-score-tokens", choices=("all", "camera"), default="all")
    parser.add_argument(
        "--dual-fill-mode",
        choices=("fused_rank", "special_quota"),
        default="fused_rank",
        help="Opt-in dynamic allocation of Avg/Max disagreement fill slots.",
    )
    parser.add_argument(
        "--sparse-layer-ids",
        help="Comma-separated global layer ids; omitted means all layers (legacy behavior).",
    )
    parser.add_argument("--profile", action="store_true")


def runner_config_from_args(args) -> RunnerConfig:
    if args.layer_sparse_ratios and args.layer_sparsity_profile:
        raise ValueError("Use either --layer-sparse-ratios or --layer-sparsity-profile, not both")
    layer_ratios = (
        tuple(float(value.strip()) for value in args.layer_sparse_ratios.split(","))
        if args.layer_sparse_ratios
        else None
    )
    sparse_layer_ids = (
        tuple(int(value.strip()) for value in args.sparse_layer_ids.split(","))
        if args.sparse_layer_ids
        else None
    )
    temporal_ragged_layer_ids = tuple(
        int(value.strip()) for value in args.temporal_ragged_layer_ids.split(",")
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
        model_family=args.model_family,
        pi3_root=args.pi3_root,
        da3_root=args.da3_root,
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
        dynamic_selector_profile=(
            str(args.dynamic_selector_profile) if args.dynamic_selector_profile else None
        ),
        sparse_backend=args.sparse_backend,
        evg_fp16_fraction=args.evg_fp16_fraction,
        fake_fp8_fraction=args.fake_fp8_fraction,
        fake_precision_policy=args.fake_precision_policy,
        fake_precision_seed=args.fake_precision_seed,
        reuse_backend_workspaces=args.reuse_backend_workspaces,
        evg_route_cache_mode=args.evg_route_cache_mode,
        optimize_attention_glue=args.optimize_attention_glue,
        pool_mode=args.pool_mode,
        draft_score_backend=args.draft_score_backend,
        anemoi_maxpool_weight=args.anemoi_maxpool_weight,
        task_policy=args.task_policy,
        selection_scope=args.selection_scope,
        global_topk_impl=args.global_topk_impl,
        token_layout=args.token_layout,
        spatial_tile_height=args.spatial_tile_height,
        spatial_tile_width=args.spatial_tile_width,
        temporal_ragged_layer_ids=temporal_ragged_layer_ids,
        keep_special_blocks=not args.no_keep_special_blocks,
        qk_quant_mode=args.qk_quant_mode,
        qk_quant_group_size=args.qk_quant_group_size,
        qk_quant_selector=not args.qk_quant_execution_only,
        image_resolution=args.image_resolution,
        image_mode=args.image_mode,
        mask_score_mode=args.mask_score_mode,
        value_score_weight=args.value_score_weight,
        special_score_weight=args.special_score_weight,
        special_score_tokens=args.special_score_tokens,
        dual_fill_mode=args.dual_fill_mode,
        sparse_layer_ids=sparse_layer_ids,
        profile=args.profile,
    )


def build_runner(args):
    config = runner_config_from_args(args)
    if config.model_family == "omega":
        from evaluation.omega_runner import OmegaInferenceRunner

        return OmegaInferenceRunner(config)
    return VGGTInferenceRunner(config)


def _normalize_pi3_predictions(predictions):
    """Expose Pi3 outputs under the evaluator's existing geometry keys."""
    normalized = dict(predictions)
    normalized["depth"] = predictions["local_points"][..., 2:3]
    normalized["world_points"] = predictions["points"]
    normalized["world_points_conf"] = predictions["conf"][..., 0]
    return normalized


def _normalize_da3_predictions(predictions):
    """Expose DA3 depth/cameras as evaluator-compatible world geometry."""
    import torch

    normalized = dict(predictions)
    depth = predictions["depth"].float()
    w2c = predictions["extrinsics"].float()
    intrinsics = predictions["intrinsics"].float()
    height, width = depth.shape[-2:]
    yy, xx = torch.meshgrid(
        torch.arange(height, device=depth.device, dtype=depth.dtype),
        torch.arange(width, device=depth.device, dtype=depth.dtype),
        indexing="ij",
    )
    cam = torch.stack(
        (
            (xx - intrinsics[..., 0, 2, None, None])
            * depth
            / intrinsics[..., 0, 0, None, None],
            (yy - intrinsics[..., 1, 2, None, None])
            * depth
            / intrinsics[..., 1, 1, None, None],
            depth,
        ),
        dim=-1,
    )
    rotation, translation = w2c[..., :3, :3], w2c[..., :3, 3]
    normalized["depth"] = depth.unsqueeze(-1)
    normalized["world_points"] = torch.einsum(
        "bsij,bshwj->bshwi",
        rotation.transpose(-1, -2),
        cam - translation[..., None, None, :],
    )
    normalized["world_points_conf"] = predictions["depth_conf"]
    return normalized
