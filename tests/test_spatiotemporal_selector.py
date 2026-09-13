import unittest

import torch

from sparse_vggt.spatiotemporal_selector import (
    masked_spatial_pool2d,
    predict_st3d_a_dual_probabilities,
)


class SpatioTemporalSelectorTest(unittest.TestCase):
    def test_masked_average_does_not_count_tile_padding(self):
        tensor = torch.arange(1, 10, dtype=torch.float32).view(1, 1, 9, 1)
        pooled, counts = masked_spatial_pool2d(
            tensor,
            frames=1,
            grid_height=3,
            grid_width=3,
            tile_height=2,
            tile_width=2,
            mode="avg",
        )
        self.assertEqual(counts.flatten().tolist(), [4.0, 2.0, 2.0, 1.0])
        self.assertEqual(pooled.flatten().tolist(), [3.0, 4.5, 7.5, 9.0])

    def test_st3d_a_selector_shape_and_invalid_temporal_padding(self):
        torch.manual_seed(13)
        frames, height, width = 3, 9, 17
        tokens = frames * height * width
        query = torch.randn(1, 2, tokens, 8)
        key = torch.randn_like(query)
        primary, secondary, metadata = predict_st3d_a_dual_probabilities(
            query,
            key,
            frames=frames,
            grid_height=height,
            grid_width=width,
        )
        # padded F=4, tile grid=2x3: 24 K blocks and 12 Q blocks.
        self.assertEqual(tuple(primary.shape), (1, 2, 12, 24))
        self.assertEqual(primary.shape, secondary.shape)
        self.assertEqual(int(metadata["k_block_valid"][0, 0].sum()), 18)
        self.assertEqual(int(metadata["q_block_valid"][0, 0].sum()), 12)
        invalid_keys = ~metadata["k_block_valid"].unsqueeze(-2).expand_as(primary)
        self.assertTrue(torch.equal(primary.masked_select(invalid_keys), torch.zeros(144)))
        self.assertTrue(torch.allclose(primary.sum(dim=-1), torch.ones_like(primary.sum(dim=-1))))
        self.assertTrue(torch.isfinite(primary).all())
        self.assertTrue(torch.isfinite(secondary).all())


if __name__ == "__main__":
    unittest.main()
