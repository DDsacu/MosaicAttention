import unittest

import torch

from sparse_vggt.spatiotemporal_layout import build_candidate_layouts


class SpatioTemporalLayoutTest(unittest.TestCase):
    def test_all_layouts_pack_unpack_arbitrary_grids_exactly(self):
        for frames, height, width in ((10, 37, 37), (3, 14, 37), (1, 9, 17)):
            layouts = build_candidate_layouts(
                frames=frames, grid_height=height, grid_width=width, device="cpu"
            )
            source = torch.arange(frames * height * width).view(1, 1, -1, 1).float()
            for name, layout in layouts.items():
                with self.subTest(shape=(frames, height, width), layout=name):
                    self.assertEqual(layout.packed_tokens % 128, 0)
                    self.assertTrue(torch.equal(layout.unpack(layout.pack(source)), source))
                    self.assertEqual(int(layout.q_valid_counts.sum()), source.shape[-2])
                    self.assertEqual(int(layout.k_valid_counts.sum()), source.shape[-2])

    def test_st3d_a_q_block_pairs_same_tile_across_two_frames(self):
        layout = build_candidate_layouts(frames=2, grid_height=8, grid_width=8, device="cpu")[
            "st3d_a_k1x8x8_q2x8x8"
        ]
        first_frame = set(layout.packed_to_original[:64].tolist())
        second_frame = set(layout.packed_to_original[64:128].tolist())
        self.assertEqual(first_frame, set(range(64)))
        self.assertEqual(second_frame, set(range(64, 128)))
        self.assertEqual(layout.q_valid_counts.tolist(), [128])
        self.assertEqual(layout.k_valid_counts.tolist(), [64, 64])

    def test_compact_layout_matches_historical_interior_prefix(self):
        layout = build_candidate_layouts(frames=2, grid_height=37, grid_width=37, device="cpu")[
            "compact_2d_historical"
        ]
        first_tile = [row * 37 + column for row in range(8) for column in range(8)]
        self.assertEqual(layout.packed_to_original[:64].tolist(), first_tile)
        self.assertEqual(layout.original_tokens, 2 * 37 * 37)

    def test_tile_padding_is_synthetic_and_reported(self):
        layout = build_candidate_layouts(frames=3, grid_height=9, grid_width=17, device="cpu")[
            "st3d_a_k1x8x8_q2x8x8"
        ]
        self.assertGreater(layout.padding_ratio, 0.0)
        self.assertTrue((layout.packed_to_original < 0).any())
        self.assertEqual(layout.metadata()["original_tokens"], 3 * 9 * 17)
        self.assertEqual(layout.metadata()["padded_frames"], 4)


if __name__ == "__main__":
    unittest.main()
