import unittest

from evaluation.external_baselines import _pair_sparsity


class FastVGGTBudgetTest(unittest.TestCase):
    def test_pair_sparsity_uses_attention_pairs(self):
        self.assertAlmostEqual(_pair_sparsity([(100, 50)] * 24), 0.75)
        self.assertIsNone(_pair_sparsity([]))


if __name__ == "__main__":
    unittest.main()
