import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from evaluation.analyze_overlap_attention_topology import (
    frame_matrix_metrics,
    graph_ablation,
    pooled_frame_attention,
)
from evaluation.run_view_budget_tradeoff import RUNS
from evaluation.view_overlap import (
    ViewRecord,
    fixed_budget_frame_masks,
    is_connected,
    maximum_spanning_tree_edges,
    pose_affinity,
    spearman_correlation,
    uniform_indices,
)


class ViewOverlapTest(unittest.TestCase):
    def test_compute_matched_sparse_ratio_for_double_frames_is_75_percent(self):
        dense_subset_work = 50**2
        sparse_all_work = (1.0 - RUNS["sparse100_75"]["sparse_ratio"]) * 100**2
        sparse_half_work = (1.0 - RUNS["sparse100_50"]["sparse_ratio"]) * 100**2
        self.assertEqual(sparse_all_work, dense_subset_work)
        self.assertEqual(sparse_half_work, 2 * dense_subset_work)

    def test_uniform_indices_preserve_endpoints_without_duplicates(self):
        self.assertEqual(uniform_indices(100, 50)[0], 0)
        self.assertEqual(uniform_indices(100, 50)[-1], 99)
        self.assertEqual(len(set(uniform_indices(100, 50))), 50)

    def test_pose_affinity_is_symmetric_and_nearby_view_is_stronger(self):
        records = []
        with tempfile.TemporaryDirectory() as directory:
            for index, angle in enumerate((0.0, 0.1, 1.0)):
                rotation = np.array(
                    [
                        [np.cos(angle), 0.0, np.sin(angle)],
                        [0.0, 1.0, 0.0],
                        [-np.sin(angle), 0.0, np.cos(angle)],
                    ]
                )
                records.append(
                    ViewRecord(
                        category="test",
                        sequence="sequence",
                        frame_number=index,
                        image_path=Path(directory) / f"{index}.jpg",
                        rotation=rotation,
                        translation=np.array([0.0, 0.0, 3.0]),
                    )
                )
            affinity = pose_affinity(records)
        self.assertTrue(np.allclose(affinity, affinity.T))
        self.assertTrue(np.allclose(np.diag(affinity), 1.0))
        self.assertGreater(affinity[0, 1], affinity[0, 2])

    def test_graph_mask_is_equal_budget_and_connected(self):
        attention = np.full((6, 6), 1e-6)
        affinity = np.full((6, 6), 0.05)
        for start in (0, 3):
            attention[start : start + 3, start : start + 3] = 0.2
            affinity[start : start + 3, start : start + 3] = 0.9
        np.fill_diagonal(attention, 0.8)
        np.fill_diagonal(affinity, 1.0)
        # The pose graph has one weak but necessary inter-cluster bridge.
        affinity[2, 3] = affinity[3, 2] = 0.8
        attention_mask, graph_mask = fixed_budget_frame_masks(attention, affinity, keep_ratio=0.5)
        self.assertEqual(int(attention_mask.sum()), int(graph_mask.sum()))
        self.assertFalse(is_connected(attention_mask))
        self.assertTrue(is_connected(graph_mask))
        self.assertEqual(len(maximum_spanning_tree_edges(affinity)), 5)
        result = graph_ablation(attention, affinity, 0.5)
        self.assertFalse(result["attention_topk"]["connected"])
        self.assertTrue(result["graph_preserving"]["connected"])

    def test_spearman_and_frame_metrics_have_expected_direction(self):
        affinity = np.array([[1.0, 0.9, 0.1], [0.9, 1.0, 0.2], [0.1, 0.2, 1.0]])
        attention = affinity / affinity.sum(axis=-1, keepdims=True)
        off_diagonal = ~np.eye(3, dtype=bool)
        self.assertGreater(
            spearman_correlation(attention[off_diagonal], affinity[off_diagonal]), 0.95
        )
        metrics = frame_matrix_metrics(attention, affinity)
        self.assertGreater(metrics["diagonal_mass"], metrics["cross_frame_mass"])

    def test_pooled_frame_attention_shape_and_rows(self):
        torch.manual_seed(3)
        frames, height, width, heads, channels = 3, 2, 2, 2, 8
        tokens_per_frame = height * width + 5
        tokens = frames * tokens_per_frame
        query = torch.randn(1, heads, tokens, channels)
        key = torch.randn_like(query)
        matrix = pooled_frame_attention(
            query,
            key,
            frames=frames,
            tokens_per_frame=tokens_per_frame,
            grid_height=height,
            grid_width=width,
            pool_grid=1,
            scale=channels**-0.5,
        )
        self.assertEqual(tuple(matrix.shape), (heads, frames, frames))
        self.assertTrue(torch.allclose(matrix.sum(-1), torch.ones(heads, frames)))


if __name__ == "__main__":
    unittest.main()
