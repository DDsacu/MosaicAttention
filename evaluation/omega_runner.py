from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

from evaluation.model_runner import RunnerConfig


class OmegaInferenceRunner:
    """VGGT-Omega adapter exposing the same evaluator contract as VGGT."""

    def __init__(self, config: RunnerConfig):
        import torch
        from vggt_omega.models import VGGTOmega

        self.torch = torch
        self.config = config
        self.device = torch.device(config.device)
        checkpoint = Path(config.checkpoint).expanduser().resolve()
        if not checkpoint.is_file():
            raise FileNotFoundError(
                f"VGGT-Omega checkpoint missing: {checkpoint}. Expected vggt_omega_1b_512.pt"
            )
        model = VGGTOmega()
        try:
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        except TypeError:
            state = torch.load(checkpoint, map_location="cpu")
        if isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
            state = state["model"]
        model.load_state_dict(state)
        self.model = model.float().eval().to(self.device)
        self.dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        self.sparse_runtime = None
        if config.attention == "sparse":
            from sparse_vggt.config import SparseAttentionConfig
            from sparse_vggt.integration.omega import enable_sparse_omega_attention

            sparse_config = SparseAttentionConfig(
                sparse_ratio=config.sparse_ratio,
                layer_sparse_ratios=config.layer_sparse_ratios,
                cdf_threshold=config.cdf_threshold,
                pool_mode=config.pool_mode,
                task_policy=config.task_policy,
                selection_scope=config.selection_scope,
                backend=config.sparse_backend,
                keep_special_blocks=config.keep_special_blocks,
                num_special_tokens=17,
                qk_quant_mode=config.qk_quant_mode,
                qk_quant_group_size=config.qk_quant_group_size,
                qk_quant_selector=config.qk_quant_selector,
                profile=config.profile,
            )
            self.sparse_runtime = enable_sparse_omega_attention(self.model, sparse_config)
            if config.concentration_output is not None:
                from sparse_vggt.concentration import ConcentrationAccumulator
                self.sparse_runtime.concentration_accumulator = ConcentrationAccumulator(topk_fraction=config.concentration_topk_fraction)

    def load_images(self, paths: list[str]):
        from vggt_omega.utils.load_fn import load_and_preprocess_images

        return load_and_preprocess_images(
            paths,
            mode=self.config.image_mode,
            image_resolution=self.config.image_resolution,
        )

    def infer(self, images):
        torch = self.torch
        images = images.to(self.device, non_blocking=True)
        if self.sparse_runtime is not None:
            self.sparse_runtime.clear_masks()
            self.sparse_runtime.clear_profile()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)
        torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        with torch.inference_mode():
            predictions = self.model(images)
        torch.cuda.synchronize(self.device)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        self._add_compatible_geometry(predictions)
        stats: dict[str, Any] = {
            "elapsed_ms": elapsed_ms,
            "num_frames": int(images.shape[-4]),
            "height": int(images.shape[-2]),
            "width": int(images.shape[-1]),
            "peak_memory_gib": torch.cuda.max_memory_allocated(self.device) / 2**30,
        }
        if self.sparse_runtime is not None:
            sparsities = dict(sorted(self.sparse_runtime.layer_sparsity.items()))
            stats["layer_sparsity"] = {str(k): float(v) for k, v in sparsities.items()}
            stats["mean_layer_sparsity"] = sum(sparsities.values()) / len(sparsities) if sparsities else None
            stats["actual_global_sparsity"] = self.sparse_runtime.actual_global_sparsity()
            if self.sparse_runtime.quant_stats:
                stats["quant_stats"] = self.sparse_runtime.quant_stats
            if self.config.profile:
                stats["profile"] = self.sparse_runtime.resolve_profile()
        return predictions, stats

    def _add_compatible_geometry(self, predictions) -> None:
        import torch
        from vggt_omega.utils.pose_enc import encoding_to_camera

        if "pose_enc" not in predictions:
            return
        image_hw = predictions.get("images").shape[-2:]
        w2c, intrinsics = encoding_to_camera(predictions["pose_enc"].float(), image_hw)
        predictions["extrinsic"] = w2c
        predictions["intrinsic"] = intrinsics
        if "depth" not in predictions:
            return
        depth = predictions["depth"].float()
        z = depth.squeeze(-1)
        height, width = z.shape[-2:]
        yy, xx = torch.meshgrid(
            torch.arange(height, device=z.device, dtype=z.dtype),
            torch.arange(width, device=z.device, dtype=z.dtype),
            indexing="ij",
        )
        fx, fy = intrinsics[..., 0, 0], intrinsics[..., 1, 1]
        cx, cy = intrinsics[..., 0, 2], intrinsics[..., 1, 2]
        cam = torch.stack(
            (
                (xx - cx[..., None, None]) * z / fx[..., None, None],
                (yy - cy[..., None, None]) * z / fy[..., None, None],
                z,
            ),
            dim=-1,
        )
        rotation = w2c[..., :3, :3]
        translation = w2c[..., :3, 3]
        world = torch.einsum(
            "bsij,bshwj->bshwi",
            rotation.transpose(-1, -2),
            cam - translation[..., None, None, :],
        )
        predictions["world_points"] = world
        predictions["world_points_conf"] = predictions["depth_conf"]

    def concentration_profile(self) -> dict:
        if self.sparse_runtime is None or self.sparse_runtime.concentration_accumulator is None:
            raise RuntimeError("Concentration collection is not enabled")
        profile = self.sparse_runtime.concentration_accumulator.profile()
        profile["q_block_size"] = 128
        profile["k_block_size"] = 64
        profile["model_family"] = "omega"
        return profile


    def metadata(self) -> dict[str, Any]:
        value = asdict(self.config)
        value["resolved_dtype"] = str(self.dtype).replace("torch.", "")
        value["weight_dtype"] = str(next(self.model.parameters()).dtype).replace("torch.", "")
        value["gpu"] = self.torch.cuda.get_device_name(self.device)
        value["compute_capability"] = list(self.torch.cuda.get_device_capability(self.device))
        value["omega_global_sparse_layers"] = 19 if self.config.attention == "sparse" else 0
        return value
