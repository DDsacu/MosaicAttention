import unittest

import torch

from sparse_vggt.dynamic_dual_calibration import CONTEXT_FEATURES
from sparse_vggt.dynamic_selector_targets import fit_conditional_dual_objective


class DynamicSelectorTargetsTest(unittest.TestCase):
    def _batch(self):
        torch.manual_seed(9)
        features = torch.zeros(1, 2, 3, 5, 7)
        ramp = torch.linspace(-2.0, 2.0, 5)
        features[..., 0] = ramp
        features[..., 1] = torch.randn(1, 2, 3, 5) * 0.05
        context = torch.zeros(1, 2, CONTEXT_FEATURES)
        context[..., 6] = torch.tensor([[0.2, 0.8]])
        eligible = torch.ones(3, 5, dtype=torch.bool)
        return features, context, eligible

    def test_membership_bce_learns_keep_order(self):
        features, context, eligible = self._batch()
        target = (features[..., 0] > 0).float()
        model = fit_conditional_dual_objective(
            [features],
            [context],
            [target],
            [eligible],
            objective="membership_bce",
            ridge=1e-4,
            max_iter=40,
        )
        score = model.predict(features, context)
        self.assertGreater(float(score[..., -1].mean()), float(score[..., 0].mean()))
        self.assertGreater(float(score[target.bool()].mean()), float(score[~target.bool()].mean()))

    def test_global_kl_learns_joint_distribution_order(self):
        features, context, eligible = self._batch()
        target = torch.exp(2.0 * features[..., 0] + context[..., 6, None, None])
        model = fit_conditional_dual_objective(
            [features],
            [context],
            [target],
            [eligible],
            objective="global_kl",
            ridge=1e-4,
            max_iter=40,
        )
        score = model.predict(features, context)
        self.assertGreater(float(score[..., -1].mean()), float(score[..., 0].mean()))
        student = torch.softmax(score.flatten(), dim=0)
        teacher = target.flatten() / target.sum()
        self.assertLess(float((student - teacher).abs().mean()), 0.02)

    def test_objective_validation_rejects_invalid_targets(self):
        features, context, eligible = self._batch()
        with self.assertRaises(ValueError):
            fit_conditional_dual_objective(
                [features], [context], [features[..., 0]], [eligible],
                objective="membership_bce",
            )
        with self.assertRaises(ValueError):
            fit_conditional_dual_objective(
                [features], [context], [-torch.ones_like(features[..., 0])], [eligible],
                objective="global_kl",
            )


if __name__ == "__main__":
    unittest.main()
