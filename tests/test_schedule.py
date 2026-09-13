import unittest
from itertools import pairwise

import torch

from sparse_vggt.concentration import ConcentrationAccumulator
from sparse_vggt.mask import resolve_block_mask
from sparse_vggt.runtime import SparseAttentionRuntime
from sparse_vggt.schedule import (
    allocate_integer_removal_budget,
    concentration_scores_to_ratios,
    project_to_bounded_mean,
)


class LayerSparsityScheduleTest(unittest.TestCase):
    def test_concentration_accumulator_ranks_concentrated_layer_higher(self):
        accumulator = ConcentrationAccumulator(topk_fraction=0.25)
        uniform = torch.full((1, 2, 3, 4), 0.25)
        concentrated = torch.tensor([0.7, 0.1, 0.1, 0.1]).repeat(1, 2, 3, 1)
        accumulator.update(0, uniform)
        accumulator.update(1, concentrated)
        profile = accumulator.profile()
        self.assertEqual([row["layer_id"] for row in profile["layers"]], [0, 1])
        self.assertLess(
            profile["layers"][0]["concentration_score"],
            profile["layers"][1]["concentration_score"],
        )
        self.assertAlmostEqual(profile["layers"][0]["normalized_entropy"], 1.0)

    def test_bounded_projection_preserves_mean_and_bounds(self):
        values = (-1.0, 0.1, 0.3, 2.0)
        projected = project_to_bounded_mean(
            values,
            target_mean=0.3,
            minimum=0.1,
            maximum=0.5,
        )
        self.assertAlmostEqual(sum(projected) / len(projected), 0.3, places=12)
        self.assertTrue(all(0.1 <= value <= 0.5 for value in projected))

    def test_concentration_mapping_is_monotonic_and_mean_preserving(self):
        ratios = concentration_scores_to_ratios(
            tuple(float(index) for index in range(24)),
            target_mean=0.3,
            minimum=0.1,
            maximum=0.5,
            amplitude=0.2,
        )
        self.assertAlmostEqual(sum(ratios) / len(ratios), 0.3, places=12)
        self.assertTrue(all(left <= right for left, right in pairwise(ratios)))

    def test_integer_budget_is_exact_and_respects_forced_blocks(self):
        ratios = (0.1, 0.2, 0.3, 0.4, 0.5) * 4 + (0.1, 0.2, 0.4, 0.5)
        removed = allocate_integer_removal_budget(
            ratios,
            total_blocks=100,
            forced_blocks=2,
        )
        self.assertEqual(sum(removed), round(24 * 100 * (sum(ratios) / 24)))
        self.assertTrue(all(0 <= value <= 98 for value in removed))

    def test_exact_masks_keep_special_blocks_and_hit_global_target(self):
        ratios = (0.3,) * 24
        runtime = SparseAttentionRuntime()
        runtime.set_layer_sparse_ratios(ratios)
        query = torch.randn(1, 2, 256, 64)
        key = torch.randn(1, 2, 276, 64)
        probabilities = torch.tensor([0.4, 0.3, 0.2, 0.1]).repeat(1, 2, 2, 1)
        masks = []
        for layer_id in range(24):
            mask = resolve_block_mask(
                query,
                key,
                probabilities,
                layer_id=layer_id,
                runtime=runtime,
                sparse_ratio=ratios[layer_id],
                cdf_threshold=None,
                patch_key_len=256,
                exact_layer_budget=True,
            )
            masks.append(mask)
            self.assertTrue(mask[..., 4].all())
        removed = sum(mask.numel() - int(mask.sum()) for mask in masks)
        total = sum(mask.numel() for mask in masks)
        self.assertEqual(removed, round(total * 0.3))
        self.assertAlmostEqual(runtime.actual_global_sparsity(), 0.3)

    def test_head_global_exact_masks_keep_special_blocks_and_hit_target(self):
        ratios = (0.3,) * 24
        runtime = SparseAttentionRuntime()
        runtime.set_layer_sparse_ratios(ratios)
        query = torch.randn(1, 2, 256, 64)
        key = torch.randn(1, 2, 276, 64)
        probabilities = torch.tensor([[[[0.9, 0.8, 0.7, 0.6], [0.5, 0.1, 0.0, -0.1]]]]).repeat(
            1, 2, 1, 1
        )
        masks = []
        for layer_id in range(24):
            mask = resolve_block_mask(
                query,
                key,
                probabilities,
                layer_id=layer_id,
                runtime=runtime,
                sparse_ratio=ratios[layer_id],
                cdf_threshold=None,
                patch_key_len=256,
                exact_layer_budget=True,
                selection_scope="head_global",
            )
            masks.append(mask)
            self.assertTrue(mask[..., 4].all())
            self.assertTrue(mask[..., :4].any(dim=-1).all())
        removed = sum(mask.numel() - int(mask.sum()) for mask in masks)
        total = sum(mask.numel() for mask in masks)
        self.assertEqual(removed, round(total * 0.3))
        self.assertAlmostEqual(runtime.actual_global_sparsity(), 0.3)

    def test_all_heads_global_exact_masks_keep_special_blocks_and_hit_target(self):
        ratios = (0.3,) * 24
        runtime = SparseAttentionRuntime()
        runtime.set_layer_sparse_ratios(ratios)
        query = torch.randn(1, 2, 256, 64)
        key = torch.randn(1, 2, 276, 64)
        probabilities = torch.tensor(
            [
                [
                    [[0.9, 0.8, 0.7, 0.6], [0.5, 0.1, 0.0, -0.1]],
                    [[0.4, 0.3, 0.2, 0.1], [0.35, 0.25, 0.15, 0.05]],
                ]
            ]
        )
        masks = []
        for layer_id in range(24):
            mask = resolve_block_mask(
                query,
                key,
                probabilities,
                layer_id=layer_id,
                runtime=runtime,
                sparse_ratio=ratios[layer_id],
                cdf_threshold=None,
                patch_key_len=256,
                exact_layer_budget=True,
                selection_scope="all_heads_global",
            )
            masks.append(mask)
            self.assertTrue(mask[..., 4].all())
        removed = sum(mask.numel() - int(mask.sum()) for mask in masks)
        total = sum(mask.numel() for mask in masks)
        self.assertEqual(removed, round(total * 0.3))
        self.assertAlmostEqual(runtime.actual_global_sparsity(), 0.3)


if __name__ == "__main__":
    unittest.main()
