import math
import unittest

import torch

from sparse_vggt.config import SparseAttentionConfig
from sparse_vggt.mask import build_dual_patch_block_mask
from sparse_vggt.mask_selection import (
    predict_oracle_block_scores,
    predict_special_key_scores,
    predict_value_block_scores,
)
from sparse_vggt.schedule import sensitivity_scores_to_ratios


class MaskSelectionP0P3Test(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)

    def test_legacy_is_default_and_auxiliary_modes_are_opt_in(self):
        self.assertEqual(SparseAttentionConfig().mask_score_mode, "legacy")
        with self.assertRaises(ValueError):
            SparseAttentionConfig(pool_mode="avg", mask_score_mode="value")

    def test_value_scores_are_block_rms(self):
        value = torch.tensor([[[[3.0, 4.0], [0.0, 0.0], [6.0, 8.0]]]])
        score = predict_value_block_scores(value, k_block_size=2)
        expected = torch.tensor([[[[math.sqrt(25.0 / 4.0), math.sqrt(100.0 / 2.0)]]]])
        torch.testing.assert_close(score, expected)

    def test_special_scores_equal_dense_attention_block_mass(self):
        query = torch.randn(1, 2, 3, 4)
        key = torch.randn(1, 2, 8, 4)
        score = predict_special_key_scores(query, key, patch_key_len=6, k_block_size=3)
        probability = torch.softmax(query.float() @ key.float().transpose(-1, -2) / 2.0, dim=-1)
        expected = probability[..., :6].reshape(1, 2, 3, 2, 3).sum(-1).mean(-2, keepdim=True)
        torch.testing.assert_close(score.float(), expected)

    def test_streamed_oracles_equal_bruteforce(self):
        query = torch.randn(1, 2, 7, 4)
        key = torch.randn(1, 2, 11, 4)
        value = torch.randn(1, 2, 11, 4)
        mass = predict_oracle_block_scores(
            query, key, value, patch_key_len=9, q_block_size=4, k_block_size=3,
            mode="oracle_mass",
        )
        pv = predict_oracle_block_scores(
            query, key, value, patch_key_len=9, q_block_size=4, k_block_size=3,
            mode="oracle_pv",
        )
        expected_mass = []
        expected_pv = []
        for start in (0, 4):
            probability = torch.softmax(
                query[..., start : start + 4, :].float() @ key.float().transpose(-1, -2) / 2.0,
                dim=-1,
            )[..., :9]
            blocked = probability.reshape(1, 2, probability.shape[-2], 3, 3)
            expected_mass.append(blocked.sum(-1).mean(-2).unsqueeze(-2))
            contributions = []
            for block in range(3):
                contributions.append(
                    (probability[..., block * 3 : (block + 1) * 3]
                     @ value[..., block * 3 : (block + 1) * 3, :].float()).norm(dim=-1)
                )
            expected_pv.append(torch.stack(contributions, dim=-1).mean(-2).unsqueeze(-2))
        torch.testing.assert_close(mass.float(), torch.cat(expected_mass, dim=-2))
        torch.testing.assert_close(pv.float(), torch.cat(expected_pv, dim=-2))

    def test_auxiliary_fusion_preserves_exact_row_budget(self):
        average = torch.softmax(torch.randn(1, 2, 3, 7), dim=-1)
        maximum = torch.softmax(torch.randn(1, 2, 3, 7), dim=-1)
        value = torch.rand(1, 2, 1, 7)
        special = torch.rand(1, 2, 1, 7)
        legacy = build_dual_patch_block_mask(
            average, maximum, mode="dual_budget", keep_count=3
        )
        fused = build_dual_patch_block_mask(
            average, maximum, mode="dual_budget", keep_count=3,
            value_scores=value, special_scores=special,
        )
        self.assertTrue((legacy.sum(-1) == 3).all())
        self.assertTrue((fused.sum(-1) == 3).all())

    def test_special_quota_is_dynamic_and_preserves_consensus_budget(self):
        average = torch.tensor([[[[9.0, 8.0, 7.0, 1.0, 0.0]]]])
        maximum = torch.tensor([[[[9.0, 1.0, 7.0, 8.0, 0.0]]]])
        special = torch.tensor([[[[0.0, 1.0, 0.0, 9.0, 0.0]]]])
        selected = build_dual_patch_block_mask(
            average,
            maximum,
            mode="dual_budget",
            keep_count=3,
            selection_scope="row",
            special_scores=special,
            dual_fill_mode="special_quota",
        )
        self.assertEqual(selected.sum(-1).item(), 3)
        self.assertTrue(selected[..., 0].item())
        self.assertTrue(selected[..., 2].item())
        self.assertTrue(selected[..., 3].item())

    def test_sensitivity_schedule_protects_sensitive_layers(self):
        ratios = sensitivity_scores_to_ratios(
            [0.1, 0.2, 0.9], target_mean=0.5, minimum=0.3, maximum=0.7, amplitude=0.2
        )
        self.assertAlmostEqual(sum(ratios) / len(ratios), 0.5)
        self.assertGreater(ratios[0], ratios[1])
        self.assertGreater(ratios[1], ratios[2])


if __name__ == "__main__":
    unittest.main()
