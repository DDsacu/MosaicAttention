import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from evaluation.analyze_dynamic_dual_selector import (
    _fit_cache_path,
    _load_fit_cache,
    _parse_frame_counts,
    _write_fit_cache,
)
from evaluation.run_dynamic_dual_selector_stage1 import _parse_frames
from sparse_vggt.dual_oracle_calibration import dual_rank_features
from sparse_vggt.dynamic_dual_calibration import (
    _conditional_design,
    allocate_dynamic_layer_budgets,
    dual_sample_context,
    fit_conditional_dual_calibrator,
    global_oracle_rank_target,
    predict_calibrated_dual_scores,
)


class DynamicDualCalibrationTest(unittest.TestCase):
    def test_split_frame_parser_preserves_legacy_default(self):
        self.assertEqual(_parse_frame_counts(None, fallback=10), (10,))
        self.assertEqual(_parse_frame_counts("4,8,16", fallback=10), (4, 8, 16))
        with self.assertRaises(ValueError):
            _parse_frame_counts("8,8", fallback=10)
        self.assertEqual(_parse_frames("4,8,10"), (4, 8, 10))

    def test_fit_cache_roundtrip_is_keyed_by_distribution(self):
        with TemporaryDirectory() as directory:
            path = _fit_cache_path(
                Path(directory),
                category="apple",
                frames=8,
                layer_ids=(12, 14),
                head_ids=(0, 1),
                maximum=32,
                seed=3,
            )
            payload = {
                "schema_version": 1,
                "layers": (12, 14),
                "per_layer": {"12": {"value": 1}, "14": {"value": 2}},
            }
            _write_fit_cache(path, payload)
            loaded = _load_fit_cache(path, layer_ids=(12, 14))
            self.assertEqual(loaded["per_layer"]["14"]["value"], 2)
            self.assertIn("apple_f8", path.name)

    def _inputs(self):
        torch.manual_seed(23)
        average = torch.softmax(torch.randn(1, 3, 4, 6), dim=-1)
        maximum = torch.softmax(torch.randn(1, 3, 4, 6), dim=-1)
        q_counts = torch.tensor([128, 128, 80, 20])
        k_counts = torch.tensor([64, 64, 40, 20, 12, 8])
        forced = torch.tensor([False, False, False, False, False, True])
        return average, maximum, q_counts, k_counts, forced

    def test_context_is_finite_and_input_conditioned(self):
        average, maximum, q_counts, k_counts, forced = self._inputs()
        first = dual_sample_context(
            average,
            maximum,
            query_valid_counts=q_counts,
            key_valid_counts=k_counts,
            forced_k_blocks=forced,
            frames=4,
            grid_height=20,
            grid_width=37,
        )
        second = dual_sample_context(
            average,
            maximum,
            query_valid_counts=q_counts,
            key_valid_counts=k_counts,
            forced_k_blocks=forced,
            frames=16,
            grid_height=37,
            grid_width=37,
        )
        self.assertEqual(first.shape, (1, 3, 11))
        self.assertTrue(bool(torch.isfinite(first).all()))
        self.assertFalse(torch.equal(first, second))

    def test_global_target_preserves_cross_head_order(self):
        oracle = torch.tensor(
            [
                [[1.0, 2.0], [3.0, 4.0]],
                [[10.0, 20.0], [30.0, 40.0]],
            ]
        )
        target = global_oracle_rank_target(
            oracle, torch.ones(2, 2, dtype=torch.bool)
        )
        self.assertLess(float(target[0].max()), float(target[1].min()))
        self.assertEqual(float(target.min()), 0.0)
        self.assertEqual(float(target.max()), 1.0)

    def test_conditional_fit_responds_to_context(self):
        average, maximum, q_counts, k_counts, forced = self._inputs()
        block = dual_rank_features(
            average, maximum, key_valid_counts=k_counts
        )
        context_a = dual_sample_context(
            average,
            maximum,
            query_valid_counts=q_counts,
            key_valid_counts=k_counts,
            forced_k_blocks=forced,
            frames=4,
            grid_height=20,
            grid_width=37,
        )
        context_b = context_a.clone()
        context_b[..., 8] = (context_b[..., 8] + 0.4).clamp_max(1.0)
        eligible = torch.ones(4, 6, dtype=torch.bool)
        target_a = 0.8 * block[..., 0] + 0.2 * block[..., 1]
        target_b = target_a + block[..., 0] * context_b[..., 8, None, None]
        model = fit_conditional_dual_calibrator(
            [block, block],
            [context_a, context_b],
            [target_a, target_b],
            [eligible, eligible],
            ridge=1e-4,
        )
        prediction_a = model.predict(block, context_a)
        prediction_b = model.predict(block, context_b)
        reference_a = torch.einsum(
            "bhqkf,f->bhqk", _conditional_design(block, context_a), model.weights
        ) + model.bias
        torch.testing.assert_close(prediction_a, reference_a, rtol=1e-5, atol=1e-5)
        self.assertGreater(float((prediction_b - prediction_a).abs().mean()), 0.01)
        self.assertLess(float(model.ood_distance(context_a)), 2.0)
        restored = type(model).from_metadata(model.metadata())
        torch.testing.assert_close(
            restored.predict(block, context_b), prediction_b, rtol=1e-6, atol=1e-6
        )

    def test_opt_in_static_context_interaction_changes_block_ranking(self):
        average, maximum, q_counts, k_counts, forced = self._inputs()
        block = dual_rank_features(average, maximum, key_valid_counts=k_counts)
        context = dual_sample_context(
            average,
            maximum,
            query_valid_counts=q_counts,
            key_valid_counts=k_counts,
            forced_k_blocks=forced,
            frames=4,
            grid_height=20,
            grid_width=37,
        )
        target = block[..., 0] * context[..., 0, None, None]
        model = fit_conditional_dual_calibrator(
            [block],
            [context],
            [target],
            [torch.ones(4, 6, dtype=torch.bool)],
            interaction_context=tuple(range(11)),
        )
        changed = context.clone()
        changed[..., 0] *= 0.5
        first = model.predict(block, context)
        second = model.predict(block, changed)
        self.assertFalse(torch.equal(first, second))
        restored = type(model).from_metadata(model.metadata())
        self.assertEqual(restored.interaction_context, tuple(range(11)))
        torch.testing.assert_close(restored.predict(block, changed), second)

    def test_frozen_prediction_is_finite_and_shape_preserving(self):
        average, maximum, q_counts, k_counts, _ = self._inputs()
        block = dual_rank_features(average, maximum, key_valid_counts=k_counts)
        context = dual_sample_context(
            average,
            maximum,
            query_valid_counts=q_counts,
            key_valid_counts=k_counts,
            forced_k_blocks=torch.zeros_like(k_counts, dtype=torch.bool),
            frames=4,
            grid_height=20,
            grid_width=37,
        )
        target = block[..., 0] + 0.25 * block[..., 1]
        model = fit_conditional_dual_calibrator(
            [block], [context], [target], [torch.ones(4, 6, dtype=torch.bool)]
        )
        scores = predict_calibrated_dual_scores(
            average,
            maximum,
            calibrator=model,
            query_valid_counts=q_counts,
            key_valid_counts=k_counts,
            frames=4,
            grid_height=20,
            grid_width=37,
        )
        self.assertEqual(scores.shape, average.shape)
        self.assertTrue(bool(torch.isfinite(scores).all()))

    def test_dynamic_layer_budget_is_exact_bounded_and_difficulty_aware(self):
        result = allocate_dynamic_layer_budgets(
            [100, 100, 100, 100],
            [0.0, 1.0, 2.0, 3.0],
            amplitude=0.2,
            minimums=[80] * 4,
            maximums=[120] * 4,
        )
        self.assertEqual(sum(result), 400)
        self.assertTrue(all(80 <= value <= 120 for value in result))
        self.assertGreater(result[-1], result[0])


if __name__ == "__main__":
    unittest.main()
