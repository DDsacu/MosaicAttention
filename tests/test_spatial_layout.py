import math
import unittest

import torch

from sparse_vggt.config import SparseAttentionConfig
from sparse_vggt.spatial_layout import build_hybrid_spatial_layout


class HybridSpatialLayoutTest(unittest.TestCase):
    def test_pack_unpack_is_exact_for_arbitrary_patch_grids(self):
        for frames, height, width in ((1, 37, 37), (2, 37, 28), (3, 8, 16), (2, 9, 17)):
            with self.subTest(frames=frames, height=height, width=width):
                layout = build_hybrid_spatial_layout(
                    frames=frames,
                    grid_height=height,
                    grid_width=width,
                    device="cpu",
                )
                tokens = torch.arange(frames * height * width).view(1, 1, -1, 1)
                restored = layout.unpack(layout.pack(tokens))
                self.assertTrue(torch.equal(restored, tokens))
                self.assertEqual(layout.patch_tokens, tokens.shape[-2])
                self.assertEqual(
                    layout.q_block_frame_ids.numel(), math.ceil(tokens.shape[-2] / 128)
                )
                self.assertEqual(layout.k_block_frame_ids.numel(), math.ceil(tokens.shape[-2] / 64))

    def test_complete_8x8_tiles_are_physical_k_blocks(self):
        layout = build_hybrid_spatial_layout(
            frames=2,
            grid_height=37,
            grid_width=37,
            device="cpu",
        )
        first_tile = [row * 37 + column for row in range(8) for column in range(8)]
        second_tile = [row * 37 + column for row in range(8) for column in range(8, 16)]
        self.assertEqual(layout.packed_to_original[:64].tolist(), first_tile)
        self.assertEqual(layout.packed_to_original[64:128].tolist(), second_tile)
        self.assertEqual(layout.interior_tokens, 2 * 32 * 32)
        self.assertEqual(layout.boundary_tokens, 2 * (37 * 37 - 32 * 32))

    def test_frame_topology_uses_exact_reorganized_token_membership(self):
        layout = build_hybrid_spatial_layout(
            frames=2,
            grid_height=37,
            grid_width=37,
            device="cpu",
        )
        relation = layout.same_frame_relation()
        self.assertEqual(
            tuple(relation.shape),
            (1, 1, math.ceil(2 * 37 * 37 / 128), math.ceil(2 * 37 * 37 / 64)),
        )
        self.assertTrue(bool(relation[..., 0, 0]))
        self.assertFalse(bool(relation[..., 0, 16]))
        metadata = layout.metadata()
        self.assertAlmostEqual(metadata["interior_token_ratio"], 2048 / 2738)
        self.assertGreater(metadata["mixed_query_blocks"], 0)
        self.assertGreater(metadata["mixed_key_blocks"], 0)

    def test_config_keeps_old_layout_default_and_validates_tile_area(self):
        self.assertEqual(SparseAttentionConfig().token_layout, "frame_major_1d")
        config = SparseAttentionConfig(token_layout="hybrid_2d")
        self.assertEqual((config.spatial_tile_height, config.spatial_tile_width), (8, 8))
        with self.assertRaises(ValueError):
            SparseAttentionConfig(
                token_layout="hybrid_2d",
                spatial_tile_height=4,
                spatial_tile_width=8,
            )


if __name__ == "__main__":
    unittest.main()
