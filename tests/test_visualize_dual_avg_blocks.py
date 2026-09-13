from __future__ import annotations

import unittest

import numpy as np

from evaluation.visualize_dual_avg_blocks import (
    block_patch_statistics,
    categorize_row,
)


class VisualizeDualAvgBlocksTest(unittest.TestCase):
    def test_categories_are_disjoint_and_preserve_mass(self):
        average = np.array([True, True, False, False])
        dual = np.array([True, False, True, False])
        mass = np.array([0.4, 0.3, 0.2, 0.1])
        result = categorize_row(average, dual, mass)
        self.assertEqual(result["common"], [[0, 0.4]])
        self.assertEqual(result["avg_only"], [[1, 0.3]])
        self.assertEqual(result["dual_only"], [[2, 0.2]])

    def test_block_statistics_follow_frame_major_patch_order(self):
        image = np.zeros((1, 4, 4, 3), dtype=np.float32)
        image[:, :, 2:] = 1.0
        result = block_patch_statistics(image, patch_size=2, block_size=2)
        self.assertEqual(len(result["texture_std"]), 2)
        self.assertGreater(result["edge_energy"][0], 0.0)
        self.assertGreater(result["edge_energy"][1], 0.0)


if __name__ == "__main__":
    unittest.main()
