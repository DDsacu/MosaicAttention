import os
import unittest

import torch

from sparse_vggt.config import SparseAttentionConfig
from sparse_vggt.anemoi_ragged_2d import (
    build_anemoi_ragged_2d_layout,
    predict_anemoi_ragged_dual_probabilities,
    predict_native_anemoi_ragged_dual_probabilities,
)
from sparse_vggt.dynamic_dual_calibration import ConditionalDualCalibrator
from sparse_vggt.integration.attention import sparse_global_attention_forward
from sparse_vggt.runtime import SparseAttentionRuntime
from vggt.layers.attention import Attention


def _has_sm89_cuda() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 9)


@unittest.skipUnless(_has_sm89_cuda(), "ragged-2D integration requires an SM89 CUDA GPU")
class AnemoiRagged2DCudaTest(unittest.TestCase):
    @unittest.skipUnless(
        os.environ.get("SPARSEVGGT_ANEMOI_ROOT"),
        "native ragged pooling requires SPARSEVGGT_ANEMOI_ROOT",
    )
    def test_native_fused_pool_matches_torch_ragged_scores(self):
        torch.manual_seed(23)
        layout = build_anemoi_ragged_2d_layout(
            frames=2,
            grid_height=8,
            grid_width=17,
            device="cuda",
        )
        query = torch.randn(
            1, 2, layout.original_tokens, 64, device="cuda", dtype=torch.float16
        ) / 4
        key = torch.randn_like(query)
        expected = predict_anemoi_ragged_dual_probabilities(
            query, key, layout=layout
        )
        actual = predict_native_anemoi_ragged_dual_probabilities(
            layout.pack(query), layout.pack(key), layout=layout
        )
        for native, reference in zip(actual, expected):
            torch.testing.assert_close(
                native.float(), reference.float(), atol=2e-3, rtol=2e-3
            )

    def _assert_full_mask_matches_dense_attention(
        self, draft_score_backend="torch", backend="fp16_sparse", tolerance=2e-2
    ):
        torch.manual_seed(29)
        frames, height, width, special = 2, 8, 17, 5
        total_tokens = frames * (height * width + special)
        attention = Attention(dim=128, num_heads=2, rope=None).eval().cuda()
        inputs = torch.randn(
            1, total_tokens, 128, device="cuda", dtype=torch.float16
        ) / 4
        positions = torch.zeros(total_tokens, 2, device="cuda", dtype=torch.long)
        positions[0] = torch.tensor((height, width), device="cuda")

        calibrator = ConditionalDualCalibrator(
            weights=torch.zeros(55),
            bias=torch.tensor(0.0),
            num_heads=2,
            context_mean=torch.zeros(22),
            context_scale=torch.ones(22),
        )
        config = SparseAttentionConfig(
            sparse_ratio=0.0,
            dynamic_selector_profile="test-profile.json",
            pool_mode="dual_budget",
            selection_scope="all_heads_global_safe",
            token_layout="anemoi_ragged_2d_calibrated",
            backend=backend,
            draft_score_backend=draft_score_backend,
        )
        runtime = SparseAttentionRuntime(backend=backend)
        runtime.dynamic_calibrators = {12: calibrator}
        runtime.set_layer_sparse_ratios((0.0,) * 24)

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            dense = attention(inputs, positions)
            sparse = sparse_global_attention_forward(
                attention,
                inputs,
                positions,
                layer_id=12,
                layer_sparse_ratio=0.0,
                config=config,
                runtime=runtime,
            )

        self.assertEqual(sparse.shape, dense.shape)
        self.assertTrue(torch.isfinite(sparse).all())
        torch.testing.assert_close(sparse, dense, atol=tolerance, rtol=tolerance)
        self.assertAlmostEqual(runtime.reference_global_sparsity(), 0.0)

    def test_full_mask_matches_dense_attention(self):
        self._assert_full_mask_matches_dense_attention()

    @unittest.skipUnless(
        os.environ.get("SPARSEVGGT_ANEMOI_ROOT"),
        "native ragged pooling requires SPARSEVGGT_ANEMOI_ROOT",
    )
    def test_native_fused_pool_full_mask_matches_dense_attention(self):
        self._assert_full_mask_matches_dense_attention("anemoi_sm89_fused_pool")

    @unittest.skipUnless(
        os.environ.get("SPARSEVGGT_EVG_ROOT"),
        "ragged INT8-QK/FP8-PV requires SPARSEVGGT_EVG_ROOT",
    )
    def test_int8_fp8_full_mask_matches_dense_attention(self):
        self._assert_full_mask_matches_dense_attention(
            "anemoi_sm89_fused_pool",
            "evg_d64_int8_fp8_sparse",
            tolerance=0.12,
        )


if __name__ == "__main__":
    unittest.main()
