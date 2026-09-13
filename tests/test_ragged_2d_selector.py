import unittest

import torch

from sparse_vggt.ragged_2d_layout import build_ragged_2d_layout
from sparse_vggt.ragged_2d_selector import (
    predict_ragged_2d_dual_probabilities,
    ragged_block_pool,
)


class Ragged2DSelectorTest(unittest.TestCase):
    def test_pooling_matches_explicit_region_reductions(self):
        layout = build_ragged_2d_layout(
            frames=3, grid_height=9, grid_width=17
        )
        tokens = layout.original_tokens
        source = torch.arange(tokens * 4, dtype=torch.float32).view(1, 1, tokens, 4)
        for axis in (layout.q, layout.kv):
            for mode in ("avg", "max"):
                pooled = ragged_block_pool(source, axis, mode=mode)
                expected = []
                slots = axis.packed_to_original.view(-1, axis.capacity)
                for block_id, count in enumerate(axis.counts.tolist()):
                    values = source[..., slots[block_id, :count], :]
                    expected.append(
                        values.mean(dim=-2) if mode == "avg" else values.amax(dim=-2)
                    )
                expected = torch.stack(expected, dim=-2)
                self.assertTrue(torch.equal(pooled, expected))

    def test_negative_max_and_average_ignore_synthetic_lanes(self):
        layout = build_ragged_2d_layout(
            frames=1, grid_height=37, grid_width=37
        )
        source = -torch.arange(
            1, layout.original_tokens + 1, dtype=torch.float32
        ).view(1, 1, -1, 1)
        average = ragged_block_pool(source, layout.q, mode="avg")
        maximum = ragged_block_pool(source, layout.q, mode="max")
        last_count = int(layout.q_counts[-1])
        last_indices = layout.q.packed_to_original.view(-1, 128)[-1, :last_count]
        expected = source[..., last_indices, :]
        self.assertTrue(torch.equal(average[..., -1, :], expected.mean(dim=-2)))
        self.assertTrue(torch.equal(maximum[..., -1, :], expected.amax(dim=-2)))
        self.assertLess(float(maximum.max()), 0.0)

    def test_dual_draft_shape_and_normalization(self):
        layout = build_ragged_2d_layout(
            frames=3, grid_height=37, grid_width=37
        )
        generator = torch.Generator().manual_seed(0)
        query = torch.randn(2, 4, layout.original_tokens, 8, generator=generator)
        key = torch.randn(2, 4, layout.original_tokens, 8, generator=generator)
        primary, secondary, metadata = predict_ragged_2d_dual_probabilities(
            query, key, layout=layout
        )
        expected_shape = (2, 4, layout.q.total_blocks, layout.kv.total_blocks)
        self.assertEqual(primary.shape, expected_shape)
        self.assertEqual(secondary.shape, expected_shape)
        self.assertTrue(torch.allclose(primary.sum(dim=-1), torch.ones_like(primary[..., 0])))
        self.assertTrue(torch.allclose(secondary.sum(dim=-1), torch.ones_like(secondary[..., 0])))
        self.assertTrue(metadata["q_block_valid"].all())
        self.assertTrue(metadata["k_block_valid"].all())

    def test_invalid_inputs_are_rejected(self):
        layout = build_ragged_2d_layout(frames=1, grid_height=3, grid_width=5)
        source = torch.zeros(1, 1, layout.original_tokens, 4)
        with self.assertRaises(ValueError):
            ragged_block_pool(source, layout.q, mode="median")
        with self.assertRaises(ValueError):
            predict_ragged_2d_dual_probabilities(
                source, source[..., :-1, :], layout=layout
            )


if __name__ == "__main__":
    unittest.main()
