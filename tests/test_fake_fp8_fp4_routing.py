import unittest

import torch

from sparse_vggt.precision_routing import split_fp8_fp4_routes
from sparse_vggt.quantization import fake_quant_float
from sparse_vggt.backends.fake_fp8_fp4 import run as run_fake_attention


class FakePrecisionRoutingTest(unittest.TestCase):
    def test_e2m1_codebook_and_route_partition(self):
        tensor = torch.tensor([[[[-6.0, -2.5, -0.4, 0.0, 0.4, 2.5, 6.0, 7.0]]]])
        quantized, stats = fake_quant_float(tensor, format="e2m1", group_size=8)
        self.assertTrue(torch.isfinite(quantized).all())
        self.assertGreater(stats["max_abs_error"], 0.0)

        mask = torch.ones(2, 2, 4, dtype=torch.bool)
        score = torch.arange(mask.numel(), dtype=torch.float32).reshape(mask.shape)
        forced = torch.tensor([False, False, False, True])
        score8, score4, score_meta = split_fp8_fp4_routes(
            mask, score, forced_k_blocks=forced, fp8_fraction=0.5,
            policy="score", seed=0,
        )
        reverse8, reverse4, reverse_meta = split_fp8_fp4_routes(
            mask, score, forced_k_blocks=forced, fp8_fraction=0.5,
            policy="reverse", seed=0,
        )
        self.assertTrue(torch.equal(score8 | score4, mask))
        self.assertFalse(bool((score8 & score4).any()))
        self.assertTrue(torch.equal(reverse8 | reverse4, mask))
        self.assertEqual(score_meta["fp8_physical_pairs"], reverse_meta["fp8_physical_pairs"])
        self.assertTrue(bool(score8[..., -1].all()))
        self.assertTrue(bool(reverse8[..., -1].all()))
        selectable = ~forced.view(1, 1, -1)
        self.assertGreater(float(score[score8 & selectable].mean()), float(score[reverse8 & selectable].mean()))

    def test_reference_backend_is_finite_and_keeps_exact_route(self):
        torch.manual_seed(3)
        query = torch.randn(1, 2, 128, 64, dtype=torch.float16) / 4
        key = torch.randn(1, 2, 128, 64, dtype=torch.float16) / 4
        value = torch.randn_like(key) / 4
        mask = torch.ones(1, 2, 1, 2, dtype=torch.bool)
        output, stats = run_fake_attention(
            query, key, value, mask,
            precision_scores=torch.tensor([[[[0.1, 0.9]], [[0.8, 0.2]]]]),
            forced_k_blocks=torch.tensor([False, True]),
            fp8_fraction=0.5, policy="score", seed=0, scale=64**-0.5,
        )
        self.assertEqual(output.shape, query.shape)
        self.assertTrue(torch.isfinite(output).all())
        self.assertEqual(stats["fp8_physical_pairs"], 2)
        self.assertEqual(stats["fp4_physical_pairs"], 2)


if __name__ == "__main__":
    unittest.main()
