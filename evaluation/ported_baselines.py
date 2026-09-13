"""Opt-in cross-backbone baseline adapters; defaults remain untouched."""

from __future__ import annotations

def install_fastvggt_style_runner(*, target_pair_sparsity: float | None, merge_ratio: float) -> None:
    """Install a Pi3/DA3 FastVGGT-style adapter in the current evaluator process."""
    from evaluation import model_runner

    original_init = model_runner.VGGTInferenceRunner.__init__
    original_infer = model_runner.VGGTInferenceRunner.infer
    original_metadata = model_runner.VGGTInferenceRunner.metadata

    def init(self, config) -> None:
        if config.model_family not in ("pi3", "da3"):
            raise ValueError("FastVGGT-style port is only defined for Pi3 or DA3")
        if config.attention != "dense":
            raise ValueError("Use --attention dense; this opt-in adapter owns global attention")
        original_init(self, config)
        from sparse_vggt.integration.fast_vggt import enable_fastvggt_style_global_attention

        self.fastvggt_style_runtime = enable_fastvggt_style_global_attention(
            self.sparse_target(),
            merge_ratio=merge_ratio,
            special_tokens_per_frame=self.special_tokens_per_frame,
        )
        self.fastvggt_style_target = target_pair_sparsity
        self.fastvggt_style_ratios = {}

    def run_once(self, images):
        runtime = self.fastvggt_style_runtime
        runtime.clear_records()
        if self.config.model_family == "da3":
            runtime.input_grid = (images.shape[-2] // 14, images.shape[-1] // 14)
        else:
            runtime.input_grid = None
        predictions, stats = original_infer(self, images)
        return predictions, stats, runtime.pair_sparsity()

    def infer(self, images):
        runtime = self.fastvggt_style_runtime
        key = (int(images.shape[-4]), int(images.shape[-2]) // 14, int(images.shape[-1]) // 14)
        target = self.fastvggt_style_target
        if target is not None and key not in self.fastvggt_style_ratios:
            if not 0.0 <= target < 1.0:
                raise ValueError("target_pair_sparsity must be in [0, 1)")
            if target == 0.0:
                self.fastvggt_style_ratios[key] = 0.0
            else:
                # Untimed monotone calibration.  It captures first-frame retention,
                # protection and the backbone's actual token topology.
                low, high, best = 0.0, 1.0, (float("inf"), 0.0)
                for _ in range(8):
                    runtime.merge_ratio = (low + high) * 0.5
                    _, _, observed = run_once(self, images)
                    if observed is None:
                        raise RuntimeError("FastVGGT-style calibration observed no global layers")
                    error = abs(observed - target)
                    if error < best[0]:
                        best = (error, runtime.merge_ratio)
                    if observed < target:
                        low = runtime.merge_ratio
                    else:
                        high = runtime.merge_ratio
                self.fastvggt_style_ratios[key] = best[1]
        if target is not None:
            runtime.merge_ratio = self.fastvggt_style_ratios[key]
        predictions, stats, actual = run_once(self, images)
        stats.update(
            {
                "target_global_sparsity": target,
                "actual_global_sparsity": actual,
                "actual_effective_pair_sparsity": actual,
                "merge_ratio": runtime.merge_ratio,
                "global_token_lengths": [
                    {"original": before, "merged": after}
                    for before, after in runtime.records
                ],
            }
        )
        return predictions, stats

    def metadata(self):
        value = original_metadata(self)
        value.update(
            {
                "method": "ported_fast_vggt",
                "baseline_algorithm": "FastVGGT 2x2 bipartite merge + dense SDPA + unmerge",
                "target_pair_sparsity": self.fastvggt_style_target,
                "baseline_attention_mode": "ported_fastvggt_style",
            }
        )
        return value

    model_runner.VGGTInferenceRunner.__init__ = init
    model_runner.VGGTInferenceRunner.infer = infer
    model_runner.VGGTInferenceRunner.metadata = metadata


__all__ = ["install_fastvggt_style_runner"]
