import unittest

import torch

from sparse_vggt.effective_budget import (
    effective_token_pairs,
    match_effective_budget_by_pair_count,
)
from sparse_vggt.runtime import SparseAttentionRuntime


class EffectiveBudgetTest(unittest.TestCase):
    def test_effective_pair_count(self):
        mask = torch.tensor([[[True, False], [True, True]]])
        self.assertEqual(
            effective_token_pairs(mask, torch.tensor([2, 3]), torch.tensor([5, 7])),
            2 * 5 + 3 * 5 + 3 * 7,
        )

    def test_search_finds_closest_representable_budget(self):
        scores = torch.tensor([[[9.0, 8.0, 7.0, 6.0]]])

        def selector(count: int) -> torch.Tensor:
            mask = torch.zeros_like(scores, dtype=torch.bool)
            mask.view(-1)[scores.flatten().topk(count).indices] = True
            return mask

        mask, report = match_effective_budget_by_pair_count(
            selector,
            target_effective_pairs=17,
            minimum_physical_pairs=1,
            maximum_physical_pairs=4,
            q_valid_counts=torch.tensor([2]),
            k_valid_counts=torch.tensor([3, 4, 5, 6]),
        )
        self.assertEqual(int(mask.sum()), 2)
        self.assertEqual(report["selected_effective_pairs"], 14)
        self.assertEqual(report["absolute_effective_budget_error"], 3)

    def test_runtime_reports_weighted_pair_sparsity(self):
        runtime = SparseAttentionRuntime(backend="fp16_sparse")
        runtime.record_effective_pairs(0, selected=50, dense=100)
        runtime.record_effective_pairs(1, selected=100, dense=400)
        self.assertAlmostEqual(runtime.actual_effective_pair_sparsity(), 0.7)


if __name__ == "__main__":
    unittest.main()
