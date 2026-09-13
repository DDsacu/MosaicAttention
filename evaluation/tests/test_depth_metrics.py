from __future__ import annotations

import unittest

import numpy as np

from evaluation.depth_metrics import evaluate_depth


class DepthMetricsTest(unittest.TestCase):
    def test_scene_global_scale_recovers_scaled_prediction(self):
        target = np.array([[[1.0, 2.0], [3.0, 4.0]], [[2.0, 4.0], [6.0, 8.0]]])
        predicted = (target / 4.0)[..., None]
        metrics = evaluate_depth(predicted, target)
        self.assertAlmostEqual(metrics["scale"], 4.0)
        self.assertAlmostEqual(metrics["abs_rel"], 0.0)
        self.assertAlmostEqual(metrics["delta1"], 1.0)
        self.assertAlmostEqual(metrics["edge_f1"], 1.0)

    def test_frame_scale_drift_is_not_removed(self):
        target = np.ones((2, 2, 2), dtype=np.float32)
        predicted = np.stack((target[0], target[1] / 2.0))[..., None]
        metrics = evaluate_depth(predicted, target)
        self.assertGreater(metrics["abs_rel"], 0.0)
        self.assertGreater(metrics["frame_scale_log_std"], 0.0)


if __name__ == "__main__":
    unittest.main()
