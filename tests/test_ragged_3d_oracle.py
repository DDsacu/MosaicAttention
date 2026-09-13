import unittest

import torch

from evaluation.analyze_ragged_2d_layout_oracle import _oracle_metrics
from evaluation.analyze_temporal_ragged_3d_oracle import (
    build_temporal_ragged_3d_physical_layout,
)


class TemporalRagged3DOracleTest(unittest.TestCase):
    def test_full_dense_invariant_and_exact_budget(self):
        torch.manual_seed(17)
        frames, height, width = 3, 8, 9
        patch_tokens = frames * height * width
        special_tokens = 5
        heads, channels = 2, 8
        tensors = {
            "patch_q": torch.randn(1, heads, patch_tokens, channels),
            "patch_k": torch.randn(1, heads, patch_tokens, channels),
            "patch_v": torch.randn(1, heads, patch_tokens, channels),
            "special_k": torch.randn(1, heads, special_tokens, channels),
            "special_v": torch.randn(1, heads, special_tokens, channels),
        }
        layout = build_temporal_ragged_3d_physical_layout(
            frames=frames,
            grid_height=height,
            grid_width=width,
            special_tokens=special_tokens,
            device=torch.device("cpu"),
        )
        target = heads * layout.query_blocks * 2
        result = _oracle_metrics(
            tensors,
            layout,
            target_total_pairs=target,
            device=torch.device("cpu"),
        )
        self.assertLess(result["full_mask_dense_invariant"]["relative_l2"], 1e-6)
        self.assertEqual(result["budget"]["budget_error"]["oracle_mass"], 0)
        self.assertEqual(result["budget"]["budget_error"]["oracle_pv"], 0)
        self.assertEqual(
            result["layout"]["name"],
            "temporal_paired_ragged_3d_q2f_k1f",
        )


if __name__ == "__main__":
    unittest.main()
