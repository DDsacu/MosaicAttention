import math
import unittest

import torch

from sparse_vggt.ragged_3d_layout import build_temporal_paired_ragged_3d_layout


class TemporalPairedRagged3DLayoutTest(unittest.TestCase):
    def test_even_frames_pair_identical_spatial_regions(self):
        frames, height, width = 4, 37, 37
        layout = build_temporal_paired_ragged_3d_layout(
            frames=frames, grid_height=height, grid_width=width
        )
        regions = math.ceil(height * width / 64)
        self.assertEqual(layout.spatial_regions_per_frame, regions)
        self.assertEqual(layout.q_total_blocks, 2 * regions)
        self.assertEqual(layout.kv.total_blocks, frames * regions)
        q_blocks = layout.q_packed_to_original.view(-1, 128)
        frame_tokens = height * width
        for block_id, block in enumerate(q_blocks):
            pair = layout.q_frame_pairs[block_id].tolist()
            region = int(layout.q_region_ids[block_id])
            self.assertEqual(pair, [2 * (block_id // regions), 2 * (block_id // regions) + 1])
            first = block[:64][block[:64] >= 0]
            second = block[64:][block[64:] >= 0]
            self.assertTrue((first // frame_tokens == pair[0]).all())
            self.assertTrue((second // frame_tokens == pair[1]).all())
            self.assertEqual(
                (first % frame_tokens).tolist(),
                (second % frame_tokens).tolist(),
            )
            self.assertEqual(region, block_id % regions)

    def test_odd_tail_frame_uses_invalid_second_half(self):
        frames, height, width = 3, 9, 17
        layout = build_temporal_paired_ragged_3d_layout(
            frames=frames, grid_height=height, grid_width=width
        )
        regions = math.ceil(height * width / 64)
        self.assertEqual(layout.q_total_blocks, 2 * regions)
        tail = layout.q_packed_to_original.view(-1, 128)[-regions:]
        self.assertTrue((tail[:, 64:] == -1).all())
        self.assertTrue((layout.q_frame_pairs[-regions:, 1] == -1).all())
        self.assertEqual(int(layout.q_counts.sum()), frames * height * width)

    def test_q_and_k_exact_cover_and_roundtrip(self):
        frames, height, width = 5, 14, 37
        layout = build_temporal_paired_ragged_3d_layout(
            frames=frames, grid_height=height, grid_width=width
        )
        tokens = frames * height * width
        for indices in (layout.q_packed_to_original, layout.kv_packed_to_original):
            valid = indices[indices >= 0]
            self.assertEqual(torch.sort(valid).values.tolist(), list(range(tokens)))
        source = torch.arange(2 * 3 * tokens * 4, dtype=torch.float32).view(
            2, 3, tokens, 4
        )
        self.assertTrue(torch.equal(layout.unpack_q(layout.pack_q(source)), source))
        packed_k = layout.pack_kv(source)
        self.assertTrue(torch.equal(layout.kv.unpack(packed_k), source))

    def test_metadata_and_validation(self):
        layout = build_temporal_paired_ragged_3d_layout(
            frames=3, grid_height=37, grid_width=37
        )
        metadata = layout.metadata()
        self.assertEqual(metadata["name"], "temporal_paired_ragged_3d_q2f_k1f")
        self.assertTrue(metadata["odd_tail_frame"])
        self.assertEqual(metadata["spatial_regions_per_frame"], 22)
        with self.assertRaises(ValueError):
            build_temporal_paired_ragged_3d_layout(
                frames=0, grid_height=37, grid_width=37
            )


if __name__ == "__main__":
    unittest.main()
