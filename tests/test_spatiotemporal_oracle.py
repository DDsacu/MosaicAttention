import unittest

import torch

from evaluation.analyze_spatiotemporal_layout_oracle import _oracle_layout_metrics
from sparse_vggt.spatiotemporal_layout import build_candidate_layouts


class SpatioTemporalOracleTest(unittest.TestCase):
    def test_oracle_metrics_are_finite_and_budgeted_for_every_layout(self):
        torch.manual_seed(11)
        frames, height, width = 2, 8, 8
        tokens = frames * height * width
        heads, channels = 2, 8
        tensors = {
            "patch_q": torch.randn(1, heads, tokens, channels),
            "patch_k": torch.randn(1, heads, tokens, channels),
            "patch_v": torch.randn(1, heads, tokens, channels),
            "special_k": torch.randn(1, heads, 4, channels),
            "special_v": torch.randn(1, heads, 4, channels),
        }
        layouts = build_candidate_layouts(
            frames=frames,
            grid_height=height,
            grid_width=width,
            device="cpu",
        )
        for name, layout in layouts.items():
            with self.subTest(layout=name):
                result = _oracle_layout_metrics(
                    tensors,
                    layout,
                    sparse_ratio=0.5,
                    device=torch.device("cpu"),
                )
                self.assertEqual(result["budget"]["keep_key_blocks_per_active_row"], 1)
                for mode in ("oracle_mass", "oracle_pv"):
                    self.assertTrue(0.0 <= result[mode]["retained_dense_attention_mass"] <= 1.0)
                    self.assertTrue(
                        torch.isfinite(torch.tensor(result[mode]["sparse_output_relative_l2"]))
                    )
                    self.assertTrue(-1.0 <= result[mode]["sparse_output_cosine"] <= 1.0)

    def test_explicit_keep_count_enables_compute_matched_budget(self):
        torch.manual_seed(7)
        frames, height, width = 4, 9, 9
        tokens = frames * height * width
        tensors = {
            "patch_q": torch.randn(1, 1, tokens, 8),
            "patch_k": torch.randn(1, 1, tokens, 8),
            "patch_v": torch.randn(1, 1, tokens, 8),
            "special_k": torch.randn(1, 1, 2, 8),
            "special_v": torch.randn(1, 1, 2, 8),
        }
        layout = build_candidate_layouts(
            frames=frames,
            grid_height=height,
            grid_width=width,
            device="cpu",
        )["st3d_a_k1x8x8_q2x8x8"]
        active_queries = int((layout.q_valid_counts > 0).sum())
        result = _oracle_layout_metrics(
            tensors,
            layout,
            sparse_ratio=0.5,
            device=torch.device("cpu"),
            keep_key_blocks=2,
            target_physical_block_pairs=active_queries * 2,
        )
        self.assertEqual(result["budget"]["budget_mode"], "compute_matched")
        self.assertEqual(result["budget"]["keep_key_blocks_per_active_row"], 2)
        self.assertEqual(
            result["budget"]["selected_physical_block_pairs_per_head"],
            result["budget"]["target_physical_block_pairs_per_head"],
        )


if __name__ == "__main__":
    unittest.main()
