import unittest

import torch

from evaluation.analyze_dual_score_optimization import _coupled_calibrated_selection
from evaluation.analyze_ragged_2d_layout_oracle import PhysicalLayout
from sparse_vggt.dual_score_calibration import (
    dual_priority,
    head_ecdf_score,
    valid_area_probability,
)


class DualScoreCalibrationTest(unittest.TestCase):
    def test_head_ecdf_is_invariant_to_headwise_positive_affine_transform(self):
        torch.manual_seed(3)
        value = torch.rand(1, 3, 4, 5)
        scale = torch.tensor([1.0, 7.0, 0.2]).view(1, 3, 1, 1)
        shift = torch.tensor([0.0, -2.0, 9.0]).view(1, 3, 1, 1)
        torch.testing.assert_close(
            head_ecdf_score(value), head_ecdf_score(value * scale + shift)
        )

    def test_valid_area_probability_accounts_for_region_cardinality(self):
        probability = torch.tensor([[[[0.5, 0.5]]]])
        calibrated = valid_area_probability(probability, torch.tensor([1, 3]))
        torch.testing.assert_close(calibrated, torch.tensor([[[[0.25, 0.75]]]]))

    def test_rank_fusion_has_no_oracle_input_and_preserves_shape(self):
        torch.manual_seed(5)
        average = torch.softmax(torch.randn(1, 2, 3, 4), dim=-1)
        maximum = torch.softmax(torch.randn(1, 2, 3, 4), dim=-1)
        priority = dual_priority(
            average, maximum, mode="rank_fusion", branch_keep=6
        )
        self.assertEqual(priority.shape, average.shape)
        self.assertTrue(torch.isfinite(priority).all())

    def test_area_mode_requires_counts(self):
        value = torch.ones(1, 1, 2, 3) / 3
        with self.assertRaises(ValueError):
            dual_priority(
                value,
                value,
                mode="area_head_ecdf_consensus",
                branch_keep=2,
            )

    def test_region_coupled_calibration_selects_both_k64_halves(self):
        torch.manual_seed(13)
        regions = 3
        key_blocks = 7
        layout = PhysicalLayout(
            name="test",
            patch_tokens=18,
            special_tokens=2,
            q_indices=torch.arange(384),
            k_indices=torch.arange(key_blocks * 64),
            q_counts=torch.tensor([6, 6, 6]),
            k_counts=torch.tensor([3, 3, 3, 3, 3, 3, 2]),
            forced_k_blocks=torch.tensor([False] * 6 + [True]),
            details={},
        )
        average = torch.softmax(torch.randn(1, 2, regions, regions), dim=-1)
        maximum = torch.softmax(torch.randn_like(average), dim=-1)
        forced_pairs = 2 * regions
        target = forced_pairs + 2 * 8
        mask = _coupled_calibrated_selection(
            average,
            maximum,
            layout=layout,
            region_valid_counts=torch.tensor([6, 6, 6]),
            target_total_pairs=target,
            mode="head_ecdf_consensus",
        )
        halves = mask[..., :6].view(2, regions, regions, 2)
        self.assertTrue(torch.equal(halves[..., 0], halves[..., 1]))
        self.assertTrue(mask[..., -1].all())
        self.assertEqual(int(mask.sum()), target)


if __name__ == "__main__":
    unittest.main()
