import unittest

import torch

from sparse_vggt.dynamic_selector_routing import (
    choose_layer_budget_actions,
    context_descriptor,
    fit_marginal_loss_calibrator,
    fit_scalar_ridge,
    regret_target,
    use_conditional_from_regret,
)


class DynamicSelectorRoutingTest(unittest.TestCase):
    def test_regret_calibrator_learns_input_dependent_fallback(self):
        torch.manual_seed(7)
        x = torch.randn(64, 22)
        y = 0.7 * x[:, 2] - 0.4 * x[:, 9]
        model = fit_scalar_ridge(x, y, ridge=1e-5)
        prediction = model.predict(x)
        self.assertLess(float((prediction - y).square().mean()), 1e-6)
        decision = use_conditional_from_regret(prediction)
        self.assertTrue(bool((decision == (y <= 0)).all()))
        self.assertAlmostEqual(
            regret_target(conditional_loss=0.12, current_loss=0.10), 0.02
        )

    def test_context_descriptor_has_mean_and_std(self):
        context = torch.arange(2 * 3 * 11, dtype=torch.float32).view(2, 3, 11)
        result = context_descriptor(context)
        self.assertEqual(result.shape, (2, 22))
        torch.testing.assert_close(result[:, :11], context.mean(dim=1))

    def test_marginal_model_learns_context_conditioned_curve(self):
        torch.manual_seed(11)
        descriptor = torch.randn(80, 22)
        delta = torch.linspace(-0.1, 0.1, 80)
        loss = 0.3 + 0.2 * descriptor[:, 0] - 0.5 * delta + 1.7 * delta.square()
        model = fit_marginal_loss_calibrator(
            descriptor, delta, loss, ridge=1e-5
        )
        prediction = model.predict(descriptor, delta)
        self.assertLess(float((prediction - loss).square().mean()), 1e-6)

    def test_exact_layer_action_solver_finds_global_optimum(self):
        losses = torch.tensor(
            [
                [2.0, 1.0, 0.5],
                [0.4, 1.0, 2.0],
            ]
        )
        budgets = torch.tensor(
            [
                [90, 100, 110],
                [90, 100, 110],
            ]
        )
        choice, report = choose_layer_budget_actions(
            losses, candidate_budgets=budgets, reference_total=200
        )
        self.assertEqual(choice, (2, 0))
        self.assertEqual(report["budget_error"], 0)


if __name__ == "__main__":
    unittest.main()
