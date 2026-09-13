"""Isolated adapters for external Sparse-VGGT and FastVGGT baselines.

The external projects both provide a top-level ``vggt`` package, while the
research repository vendors its own copy.  Call :func:`install_external_runner`
in a fresh Python process before any ``vggt`` or ``sparse_vggt`` import.  The
adapters intentionally monkeypatch only the shared evaluation runner in that
process; the default SparseVGGT code path is unchanged.
"""

from __future__ import annotations

import inspect
import math
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Literal


Method = Literal["sparse_vggt", "fast_vggt"]

EVALUATION_ROOT = Path("/home/pzz/sparsevggt")
SPARSE_VGGT_ROOT = Path("/home/pzz/sparse-vggt-upstream-7e8824f")
SPARSE_VGGT_HOST_ROOT = Path("/home/pzz/sparse-vggt")
FAST_VGGT_ROOT = Path("/home/pzz/FastVGGT")
SPARSE_VGGT_COMMIT = "7e8824ff773859ce6f25333bc4fa3f9b5d4cfbbb"
FAST_VGGT_COMMIT = "6526e275a29572653a034762bb3c6c9ce280ff55"


def _prepend_imports(method: Method) -> None:
    if any(name == "vggt" or name.startswith("vggt.") for name in sys.modules):
        raise RuntimeError(
            "External baseline adapters must be installed before importing vggt; "
            "run each method in a fresh subprocess."
        )
    if any(
        name == "sparse_vggt" or name.startswith("sparse_vggt.")
        for name in sys.modules
    ):
        raise RuntimeError(
            "External Sparse-VGGT adapter must be installed before importing "
            "sparse_vggt; run each method in a fresh subprocess."
        )

    paths = [EVALUATION_ROOT]
    if method == "sparse_vggt":
        paths = [
            # The clean, commit-pinned worktree does not materialize git
            # submodules.  Reuse the host checkout's pinned dependency trees,
            # while importing Sparse-VGGT itself from the clean worktree below.
            SPARSE_VGGT_HOST_ROOT / "external/SpargeAttn",
            SPARSE_VGGT_HOST_ROOT / "external/Pi3",
            SPARSE_VGGT_HOST_ROOT / "external/vggt",
            SPARSE_VGGT_ROOT / "src",
            *paths,
        ]
    elif method == "fast_vggt":
        paths = [FAST_VGGT_ROOT, *paths]
    else:  # pragma: no cover - guarded by argparse in callers.
        raise ValueError(f"Unsupported external method: {method}")

    for path in reversed(paths):
        resolved = str(path.resolve())
        if resolved in sys.path:
            sys.path.remove(resolved)
        sys.path.insert(0, resolved)


def _resolve_dtype(torch, device, name: str):
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if name == "auto":
        return torch.bfloat16 if device.type == "cuda" else torch.float32
    if name not in mapping:
        raise ValueError(f"Unsupported dtype for external baseline: {name}")
    return mapping[name]


def _load_torch_checkpoint(torch, checkpoint: str):
    path = Path(checkpoint).expanduser()
    if path.is_dir():
        path = path / "model.pt"
    if not path.is_file():
        raise FileNotFoundError(
            f"External baseline requires a local model.pt checkpoint, got {path}"
        )
    kwargs = {"map_location": "cpu"}
    try:
        state = torch.load(path, mmap=True, weights_only=True, **kwargs)
    except TypeError:
        try:
            state = torch.load(path, weights_only=True, **kwargs)
        except TypeError:
            state = torch.load(path, **kwargs)
    if isinstance(state, dict) and "model" in state and isinstance(state["model"], dict):
        state = state["model"]
    return path.resolve(), state


def _common_infer_prefix(self, images):
    torch = self.torch
    images = images.to(self.device, non_blocking=True)
    if self.device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(self.device)
        torch.cuda.synchronize(self.device)
    return torch, images


def _common_infer_suffix(self, images, start: float, predictions, extra: dict):
    torch = self.torch
    if self.device.type == "cuda":
        torch.cuda.synchronize(self.device)
    stats = {
        "elapsed_ms": (time.perf_counter() - start) * 1000.0,
        "num_frames": int(images.shape[-4]),
        "height": int(images.shape[-2]),
        "width": int(images.shape[-1]),
        **extra,
    }
    if self.device.type == "cuda":
        stats["peak_memory_gib"] = (
            torch.cuda.max_memory_allocated(self.device) / 2**30
        )
    return predictions, stats


def _install_sparse_vggt(model_runner) -> None:
    def upstream_init(self, config) -> None:
        import torch
        from sparse_vggt.models.vggt import sparse_aggregator_from_vggt
        from vggt.models.vggt import VGGT

        implementation = Path(inspect.getfile(sparse_aggregator_from_vggt)).resolve()
        expected = SPARSE_VGGT_ROOT.resolve()
        if not implementation.is_relative_to(expected):
            raise RuntimeError(f"Wrong Sparse-VGGT import: {implementation}")
        self.torch = torch
        self.config = config
        self.device = torch.device(config.device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
        self.dtype = _resolve_dtype(torch, self.device, config.dtype)
        model = VGGT.from_pretrained(config.checkpoint).float().eval()
        model.aggregator, self.upstream_aux = sparse_aggregator_from_vggt(
            model.aggregator,
            sparse_ratio=config.sparse_ratio,
            cdf_threshold=config.cdf_threshold,
            pool_mode=config.pool_mode,
            backend=config.sparse_backend,
            aux_output=True,
            aux_sparsity_only=True,
            verbose=False,
        )
        self.model = model.to(self.device)
        self.sparse_runtime = None
        self.external_implementation = implementation

    def upstream_infer(self, images):
        torch, images = _common_infer_prefix(self, images)
        for store in self.upstream_aux.values():
            store.clear()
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
        layer_sparsity = {
            str(layer_id): float(store["sparsity"].detach().cpu())
            for layer_id, store in sorted(self.upstream_aux.items())
            if "sparsity" in store
        }
        mean_sparsity = (
            sum(layer_sparsity.values()) / len(layer_sparsity)
            if layer_sparsity
            else None
        )
        return _common_infer_suffix(
            self,
            images,
            start,
            predictions,
            {
                "layer_sparsity": layer_sparsity,
                "mean_layer_sparsity": mean_sparsity,
                "actual_global_sparsity": mean_sparsity,
            },
        )

    def upstream_metadata(self):
        value = asdict(self.config)
        value.update(
            {
                "method": "sparse_vggt",
                "resolved_dtype": str(self.dtype).replace("torch.", ""),
                "weight_dtype": str(next(self.model.parameters()).dtype).replace(
                    "torch.", ""
                ),
                "upstream_commit": SPARSE_VGGT_COMMIT,
                "upstream_implementation_file": str(self.external_implementation),
                "upstream_kernel": "INT8-QK/FP16-V SpargeAttn block sparse",
            }
        )
        if self.device.type == "cuda":
            value["gpu"] = self.torch.cuda.get_device_name(self.device)
            value["compute_capability"] = list(
                self.torch.cuda.get_device_capability(self.device)
            )
        return value

    model_runner.VGGTInferenceRunner.__init__ = upstream_init
    model_runner.VGGTInferenceRunner.infer = upstream_infer
    model_runner.VGGTInferenceRunner.metadata = upstream_metadata


def _pair_sparsity(records: list[tuple[int, int]]) -> float | None:
    """Attention-pair sparsity implied by the observed global-token lengths."""
    dense_pairs = sum(original * original for original, _ in records)
    kept_pairs = sum(merged * merged for _, merged in records)
    return 1.0 - kept_pairs / dense_pairs if dense_pairs else None


def _install_fast_vggt(
    model_runner,
    *,
    merging: int,
    merge_ratio: float,
    target_pair_sparsity: float | None,
) -> None:
    def fast_init(self, config) -> None:
        import torch
        import vggt.layers.attention as fast_attention
        from vggt.models.vggt import VGGT

        if target_pair_sparsity is not None and not 0.0 <= target_pair_sparsity < 1.0:
            raise ValueError("target_pair_sparsity must be in [0, 1)")

        merge_records: list[tuple[int, int]] = []
        original_token_merge = fast_attention.token_merge_bipartite2d

        def observed_token_merge(metric, *args, **kwargs):
            merge, unmerge = original_token_merge(metric, *args, **kwargs)

            def observed_merge(x, *merge_args, **merge_kwargs):
                result = merge(x, *merge_args, **merge_kwargs)
                merged = result[0] if isinstance(result, tuple) else result
                merge_records.append((int(x.shape[1]), int(merged.shape[1])))
                return result

            return observed_merge, unmerge

        fast_attention.token_merge_bipartite2d = observed_token_merge

        implementation = Path(inspect.getfile(VGGT)).resolve()
        if not implementation.is_relative_to(FAST_VGGT_ROOT.resolve()):
            raise RuntimeError(f"Wrong FastVGGT import: {implementation}")
        self.torch = torch
        self.config = config
        self.device = torch.device(config.device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but torch.cuda.is_available() is false")
        # The released FastVGGT implementation explicitly converts aggregator
        # activations and the full model to BF16.  Preserve its native contract
        # instead of silently benchmarking a modified FP16 variant.
        self.dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        checkpoint_path, state = _load_torch_checkpoint(torch, config.checkpoint)
        model = VGGT(
            enable_camera=True,
            enable_point=True,
            enable_depth=True,
            enable_track=False,
            merging=merging,
            merge_ratio=merge_ratio,
            vis_attn_map=False,
        )
        incompat = model.load_state_dict(state, strict=False)
        del state
        unexpected = [
            key for key in incompat.unexpected_keys if not key.startswith("track_head.")
        ]
        if incompat.missing_keys or unexpected:
            raise RuntimeError(
                "FastVGGT checkpoint mismatch: "
                f"missing={incompat.missing_keys[:10]}, unexpected={unexpected[:10]}"
            )
        self.model = model.eval().to(self.device)
        if self.device.type == "cuda":
            self.model = self.model.to(torch.bfloat16)
        self.sparse_runtime = None
        self.external_implementation = implementation
        self.external_checkpoint = checkpoint_path
        self.fast_merging = int(merging)
        self.fast_merge_ratio = float(merge_ratio)
        self.fast_target_pair_sparsity = target_pair_sparsity
        self.fast_merge_records = merge_records
        self.fast_calibrated_ratios = {}
        self.fast_ignored_checkpoint_keys = list(incompat.unexpected_keys)

    def set_merge_ratio(self, ratio: float) -> None:
        for module in self.model.modules():
            if hasattr(module, "merge_ratio"):
                module.merge_ratio = ratio
        self.fast_merge_ratio = ratio

    def run_model(self, images):
        with (
            self.torch.inference_mode(),
            self.torch.autocast(
                device_type=self.device.type,
                dtype=self.dtype,
                enabled=self.device.type == "cuda",
            ),
        ):
            return self.model(images)

    def fast_infer(self, images):
        torch, images = _common_infer_prefix(self, images)
        patch_height = int(images.shape[-2]) // 14
        patch_width = int(images.shape[-1]) // 14
        self.model.update_patch_dimensions(patch_width, patch_height)
        shape_key = (int(images.shape[-4]), patch_height, patch_width)
        if self.fast_target_pair_sparsity is not None:
            ratio = self.fast_calibrated_ratios.get(shape_key)
            if ratio is None:
                # One untimed probe measures FastVGGT's protection/topology overhead.
                initial = 1.0 - math.sqrt(1.0 - self.fast_target_pair_sparsity)
                set_merge_ratio(self, initial)
                self.fast_merge_records.clear()
                calibration_predictions = run_model(self, images)
                del calibration_predictions
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
                observed = _pair_sparsity(self.fast_merge_records)
                if observed is None:
                    raise RuntimeError("FastVGGT calibration observed no merged layers")
                original, merged = self.fast_merge_records[0]
                wanted = original * math.sqrt(1.0 - self.fast_target_pair_sparsity)
                ratio = min(1.0, max(0.0, initial + (merged - wanted) / original))
                self.fast_calibrated_ratios[shape_key] = ratio
            set_merge_ratio(self, ratio)
        self.fast_merge_records.clear()
        start = time.perf_counter()
        predictions = run_model(self, images)
        actual_pair_sparsity = _pair_sparsity(self.fast_merge_records)
        return _common_infer_suffix(
            self,
            images,
            start,
            predictions,
            {
                "patch_grid": [patch_height, patch_width],
                "merging_from_global_layer": self.fast_merging,
                "merge_ratio": self.fast_merge_ratio,
                "target_global_sparsity": self.fast_target_pair_sparsity,
                "actual_global_sparsity": actual_pair_sparsity,
                "global_token_lengths": [
                    {"original": original, "merged": merged}
                    for original, merged in self.fast_merge_records
                ],
            },
        )

    def fast_metadata(self):
        value = asdict(self.config)
        value.update(
            {
                "method": "fast_vggt",
                "resolved_dtype": str(self.dtype).replace("torch.", ""),
                "weight_dtype": str(next(self.model.parameters()).dtype).replace(
                    "torch.", ""
                ),
                "fast_vggt_commit": FAST_VGGT_COMMIT,
                "fast_vggt_implementation_file": str(self.external_implementation),
                "checkpoint_file": str(self.external_checkpoint),
                "merging_from_global_layer": self.fast_merging,
                "merge_ratio": self.fast_merge_ratio,
                "target_pair_sparsity": self.fast_target_pair_sparsity,
                "ignored_checkpoint_keys": self.fast_ignored_checkpoint_keys,
            }
        )
        if self.device.type == "cuda":
            value["gpu"] = self.torch.cuda.get_device_name(self.device)
            value["compute_capability"] = list(
                self.torch.cuda.get_device_capability(self.device)
            )
        return value

    model_runner.VGGTInferenceRunner.__init__ = fast_init
    model_runner.VGGTInferenceRunner.infer = fast_infer
    model_runner.VGGTInferenceRunner.metadata = fast_metadata


def install_external_runner(
    method: Method,
    *,
    fast_merging: int = 0,
    fast_merge_ratio: float = 0.9,
    fast_target_pair_sparsity: float | None = None,
) -> None:
    """Install an external baseline into the shared evaluator for this process."""

    _prepend_imports(method)
    from evaluation import model_runner

    if method == "sparse_vggt":
        _install_sparse_vggt(model_runner)
    elif method == "fast_vggt":
        _install_fast_vggt(
            model_runner,
            merging=fast_merging,
            merge_ratio=fast_merge_ratio,
            target_pair_sparsity=fast_target_pair_sparsity,
        )
    else:  # pragma: no cover
        raise ValueError(method)
