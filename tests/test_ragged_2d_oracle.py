import unittest

import torch

from evaluation.analyze_ragged_2d_layout_oracle import (
    _exact_all_heads_safe_mask,
    _oracle_metrics,
    build_production_1d_layout,
    build_ragged_physical_layout,
)


class Ragged2DOracleTest(unittest.TestCase):
    def test_exact_global_safe_budget_and_forced_blocks(self):
        scores = torch.arange(2 * 3 * 7, dtype=torch.float32).view(2, 3, 7)
        forced = torch.tensor([False, False, False, False, False, True, True])
        selectable = ~forced
        mask = _exact_all_heads_safe_mask(
            scores,
            active_q=torch.ones(3, dtype=torch.bool),
            selectable_k=selectable,
            forced_k=forced,
            target_total_pairs=24,
        )
        self.assertEqual(int(mask.sum()), 24)
        self.assertTrue(mask[..., forced].all())
        self.assertTrue((mask[..., selectable].sum(dim=-1) >= 1).all())

    def test_infeasible_safe_budget_is_rejected(self):
        with self.assertRaises(ValueError):
            _exact_all_heads_safe_mask(
                torch.zeros(1, 2, 3),
                active_q=torch.ones(2, dtype=torch.bool),
                selectable_k=torch.tensor([True, True, False]),
                forced_k=torch.tensor([False, False, True]),
                target_total_pairs=3,
            )

    def test_production_mixed_patch_special_block_is_forced(self):
        layout = build_production_1d_layout(
            patch_tokens=130, special_tokens=5, device=torch.device("cpu")
        )
        self.assertEqual(layout.key_blocks, 3)
        self.assertEqual(layout.forced_k_blocks.tolist(), [False, False, True])
        self.assertEqual(layout.k_counts.tolist(), [64, 64, 7])

    def test_full_dense_invariant_and_exact_compute_budget(self):
        torch.manual_seed(3)
        frames, height, width = 2, 8, 9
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
        baseline = build_production_1d_layout(
            patch_tokens=patch_tokens,
            special_tokens=special_tokens,
            device=torch.device("cpu"),
        )
        ragged = build_ragged_physical_layout(
            frames=frames,
            grid_height=height,
            grid_width=width,
            special_tokens=special_tokens,
            device=torch.device("cpu"),
        )
        target = heads * baseline.query_blocks * 2
        for layout in (baseline, ragged):
            result = _oracle_metrics(
                tensors,
                layout,
                target_total_pairs=target,
                device=torch.device("cpu"),
            )
            self.assertLess(result["full_mask_dense_invariant"]["relative_l2"], 1e-6)
            self.assertEqual(result["budget"]["budget_error"]["oracle_mass"], 0)
            self.assertEqual(result["budget"]["budget_error"]["oracle_pv"], 0)


if __name__ == "__main__":
    unittest.main()
