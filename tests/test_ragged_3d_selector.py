import unittest

import torch

from sparse_vggt.ragged_3d_layout import build_temporal_paired_ragged_3d_layout
from sparse_vggt.ragged_3d_selector import (
    predict_temporal_paired_ragged_3d_dual_probabilities,
)


class TemporalPairedRagged3DSelectorTest(unittest.TestCase):
    def test_dual_draft_shape_counts_and_normalization(self):
        layout = build_temporal_paired_ragged_3d_layout(
            frames=3, grid_height=9, grid_width=17
        )
        generator = torch.Generator().manual_seed(5)
        query = torch.randn(2, 4, layout.original_tokens, 8, generator=generator)
        key = torch.randn(2, 4, layout.original_tokens, 8, generator=generator)
        primary, secondary, metadata = (
            predict_temporal_paired_ragged_3d_dual_probabilities(
                query, key, layout=layout
            )
        )
        expected = (2, 4, layout.q_total_blocks, layout.kv.total_blocks)
        self.assertEqual(primary.shape, expected)
        self.assertEqual(secondary.shape, expected)
        self.assertTrue(torch.allclose(primary.sum(-1), torch.ones_like(primary[..., 0])))
        self.assertTrue(torch.allclose(secondary.sum(-1), torch.ones_like(secondary[..., 0])))
        self.assertTrue(torch.equal(metadata["q_block_counts"], layout.q_counts))
        self.assertTrue(torch.equal(metadata["q_frame_pairs"], layout.q_frame_pairs))

    def test_negative_values_do_not_select_invalid_odd_tail_lanes(self):
        layout = build_temporal_paired_ragged_3d_layout(
            frames=3, grid_height=9, grid_width=17
        )
        values = -torch.arange(
            1, layout.original_tokens + 1, dtype=torch.float32
        ).view(1, 1, -1, 1)
        primary, secondary, _ = predict_temporal_paired_ragged_3d_dual_probabilities(
            values, values, layout=layout
        )
        self.assertTrue(torch.isfinite(primary).all())
        self.assertTrue(torch.isfinite(secondary).all())

    def test_bad_shape_is_rejected(self):
        layout = build_temporal_paired_ragged_3d_layout(
            frames=2, grid_height=3, grid_width=5
        )
        query = torch.zeros(1, 1, layout.original_tokens, 4)
        with self.assertRaises(ValueError):
            predict_temporal_paired_ragged_3d_dual_probabilities(
                query, query[..., :-1, :], layout=layout
            )


if __name__ == "__main__":
    unittest.main()
