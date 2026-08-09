from __future__ import annotations

import unittest

import numpy as np

from evaluation.pose_metrics import pairwise_pose_errors, summarize_pose_errors
from evaluation.reconstruction_metrics import depth_to_world, fit_similarity


class PoseMetricsTest(unittest.TestCase):
    def test_identical_poses_have_zero_error(self):
        poses = np.broadcast_to(np.eye(4), (4, 4, 4)).copy()
        poses[:, 0, 3] = np.arange(4)
        rotation, translation = pairwise_pose_errors(poses, poses)
        np.testing.assert_allclose(rotation, 0.0, atol=1e-6)
        np.testing.assert_allclose(translation, 0.0, atol=1e-6)
        self.assertAlmostEqual(summarize_pose_errors(rotation, translation)["auc@30"], 1.0)

    def test_translation_sign_is_ambiguous(self):
        ground_truth = np.broadcast_to(np.eye(4), (2, 4, 4)).copy()
        predicted = ground_truth.copy()
        ground_truth[1, 0, 3] = 1.0
        predicted[1, 0, 3] = -1.0
        _, translation = pairwise_pose_errors(predicted, ground_truth)
        np.testing.assert_allclose(translation, 0.0, atol=1e-6)


class ReconstructionMetricsTest(unittest.TestCase):
    def test_similarity_recovery(self):
        rng = np.random.default_rng(7)
        source = rng.normal(size=(100, 3))
        angle = np.deg2rad(25.0)
        rotation = np.array(
            [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
        )
        target = 2.5 * (source @ rotation.T) + np.array([1.0, -2.0, 0.5])
        scale_fit, rotation_fit, translation_fit = fit_similarity(source, target)
        self.assertAlmostEqual(scale_fit, 2.5, places=10)
        np.testing.assert_allclose(rotation_fit, rotation, atol=1e-10)
        np.testing.assert_allclose(translation_fit, [1.0, -2.0, 0.5], atol=1e-10)

    def test_depth_unprojection(self):
        depth = np.ones((2, 2), dtype=np.float32)
        intrinsic = np.eye(3)
        points = depth_to_world(depth, intrinsic, np.eye(4))
        np.testing.assert_allclose(points[0, 0], [0, 0, 1])
        np.testing.assert_allclose(points[1, 1], [1, 1, 1])


if __name__ == "__main__":
    unittest.main()
