import unittest

import torch

from sparse_vggt.quantization import fake_quant_int4


class FakeInt4Test(unittest.TestCase):
    def test_signed_range_and_shape(self):
        x = torch.linspace(-2, 2, 65 * 8).reshape(1, 1, 65, 8)
        y, stats = fake_quant_int4(x, group_size=32)
        self.assertEqual(y.shape, x.shape)
        self.assertEqual(y.dtype, x.dtype)
        self.assertGreater(stats["mean_scale"], 0)
        self.assertGreaterEqual(stats["mean_abs_error"], 0)

    def test_per_token_is_no_worse_than_large_group(self):
        generator = torch.Generator().manual_seed(0)
        x = torch.randn(1, 2, 64, 64, generator=generator)
        _, token_stats = fake_quant_int4(x, group_size=1)
        _, group_stats = fake_quant_int4(x, group_size=64)
        self.assertLessEqual(token_stats["mean_abs_error"], group_stats["mean_abs_error"])


if __name__ == "__main__":
    unittest.main()
