import math
import unittest

import torch

from sparse_vggt.ragged_2d_layout import build_ragged_2d_layout


def _assert_connected(test: unittest.TestCase, tokens: list[int], height: int, width: int):
    cells = set(tokens)
    reached = {next(iter(cells))}
    frontier = list(reached)
    while frontier:
        token = frontier.pop()
        row, column = divmod(token, width)
        for next_row, next_column in (
            (row - 1, column),
            (row + 1, column),
            (row, column - 1),
            (row, column + 1),
        ):
            neighbor = next_row * width + next_column
            if (
                0 <= next_row < height
                and 0 <= next_column < width
                and neighbor in cells
                and neighbor not in reached
            ):
                reached.add(neighbor)
                frontier.append(neighbor)
    test.assertEqual(reached, cells)


class Ragged2DLayoutTest(unittest.TestCase):
    def test_37x37_odd_frames_has_capacity_minimum_exact_cover(self):
        frames, height, width = 3, 37, 37
        layout = build_ragged_2d_layout(
            frames=frames, grid_height=height, grid_width=width
        )
        tokens_per_frame = height * width

        self.assertEqual(layout.q.blocks_per_frame, math.ceil(tokens_per_frame / 128))
        self.assertEqual(layout.kv.blocks_per_frame, math.ceil(tokens_per_frame / 64))
        self.assertEqual(layout.q.total_blocks, frames * 11)
        self.assertEqual(layout.kv.total_blocks, frames * 22)
        self.assertEqual(int(layout.q_counts.sum()), frames * tokens_per_frame)
        self.assertEqual(int(layout.kv_counts.sum()), frames * tokens_per_frame)
        self.assertTrue((layout.q_counts > 0).all())
        self.assertTrue((layout.q_counts <= 128).all())
        self.assertTrue((layout.kv_counts > 0).all())
        self.assertTrue((layout.kv_counts <= 64).all())

    def test_every_real_token_occurs_once_and_blocks_are_connected(self):
        frames, height, width = 3, 9, 17
        layout = build_ragged_2d_layout(
            frames=frames, grid_height=height, grid_width=width
        )
        total_tokens = frames * height * width
        for axis in (layout.q, layout.kv):
            valid_indices = axis.packed_to_original[axis.slot_valid]
            self.assertEqual(
                torch.sort(valid_indices).values.tolist(), list(range(total_tokens))
            )
            slots = axis.packed_to_original.view(-1, axis.capacity)
            for block_id, count in enumerate(axis.counts.tolist()):
                frame = block_id // axis.blocks_per_frame
                block = slots[block_id, :count].tolist()
                self.assertTrue(all(token // (height * width) == frame for token in block))
                local = [token - frame * height * width for token in block]
                _assert_connected(self, local, height, width)

    def test_batch_head_generic_roundtrip_for_q_and_kv(self):
        frames, height, width = 5, 7, 19
        tokens = frames * height * width
        layout = build_ragged_2d_layout(
            frames=frames, grid_height=height, grid_width=width
        )
        source = torch.arange(2 * 3 * tokens * 5, dtype=torch.float32).view(
            2, 3, tokens, 5
        )

        packed_q = layout.pack_q(source)
        packed_kv = layout.pack_kv(source)
        self.assertEqual(packed_q.shape, (2, 3, layout.q.packed_tokens, 5))
        self.assertEqual(packed_kv.shape, (2, 3, layout.kv.packed_tokens, 5))
        self.assertTrue(torch.equal(layout.unpack_q(packed_q), source))
        self.assertTrue(torch.equal(layout.unpack_kv(packed_kv), source))
        self.assertTrue(
            torch.equal(
                layout.q_packed_to_original[layout.q_inverse],
                torch.arange(tokens),
            )
        )

    def test_invalid_slots_are_minus_one_and_pack_to_zero(self):
        layout = build_ragged_2d_layout(
            frames=3, grid_height=37, grid_width=37
        )
        source = torch.ones(1, 2, layout.original_tokens, 4)
        for axis, packed in (
            (layout.q, layout.pack_q(source)),
            (layout.kv, layout.pack_kv(source)),
        ):
            self.assertTrue((axis.packed_to_original[~axis.slot_valid] == -1).all())
            self.assertTrue((packed[..., ~axis.slot_valid, :] == 0).all())
            expected_invalid = axis.packed_tokens - layout.original_tokens
            self.assertEqual(int((~axis.slot_valid).sum()), expected_invalid)
            self.assertEqual(
                axis.counts.tolist(),
                axis.counts[: axis.blocks_per_frame].repeat(3).tolist(),
            )

    def test_non_square_and_degenerate_grids(self):
        for frames, height, width in ((1, 1, 129), (3, 14, 37), (5, 23, 2)):
            with self.subTest(shape=(frames, height, width)):
                layout = build_ragged_2d_layout(
                    frames=frames, grid_height=height, grid_width=width
                )
                self.assertEqual(
                    layout.q.blocks_per_frame, math.ceil(height * width / 128)
                )
                self.assertEqual(
                    layout.kv.blocks_per_frame, math.ceil(height * width / 64)
                )
                self.assertEqual(int(layout.q_counts.sum()), frames * height * width)
                self.assertEqual(int(layout.kv_counts.sum()), frames * height * width)

    def test_metadata_and_input_validation(self):
        layout = build_ragged_2d_layout(
            frames=3, grid_height=9, grid_width=17
        )
        metadata = layout.metadata()
        self.assertEqual(metadata["name"], "ragged_2d_q128_k64")
        self.assertEqual(metadata["original_tokens"], 3 * 9 * 17)
        self.assertEqual(metadata["query"]["capacity"], 128)
        self.assertEqual(metadata["key_value"]["capacity"], 64)
        with self.assertRaises(ValueError):
            build_ragged_2d_layout(frames=0, grid_height=9, grid_width=17)
        with self.assertRaises(ValueError):
            layout.pack_q(torch.zeros(1, 1, layout.original_tokens - 1, 4))


if __name__ == "__main__":
    unittest.main()
