import math
import unittest

from evaluation.collect_dynamic_selector_routing import _mode
from evaluation.fit_dynamic_selector_routing import (
    _evaluate,
    _fit_models,
    _freeze_regret_thresholds,
)


DELTAS = (-0.1, -0.05, 0.0, 0.05, 0.1)
LAYERS = (12, 14)


def _sample(index: int):
    per_layer = {}
    for layer_index, layer in enumerate(LAYERS):
        descriptor = [0.0] * 22
        descriptor[0] = index / 10.0
        descriptor[1] = float(layer_index)
        metrics = {
            "current": {
                "raw": {"diff_sq": 12.0 + layer_index, "ref_sq": 100.0}
            }
        }
        matches = {}
        for delta in DELTAS:
            # Layer 12 benefits from added budget; layer 14 can donate it.
            slope = -20.0 if layer == 12 else 5.0
            diff = 10.0 + layer_index + slope * delta + 20.0 * delta * delta
            metrics[_mode(delta)] = {
                "raw": {"diff_sq": diff, "ref_sq": 100.0}
            }
            matches[_mode(delta)] = {
                "selected_effective_pairs": int(round(1000 * (1.0 + delta)))
            }
        per_layer[str(layer)] = {
            "context_descriptor": descriptor,
            "reference_effective_pairs": 1000,
            "matches": matches,
            "metrics": metrics,
        }
    return {"category": f"sample{index}", "per_layer": per_layer}


class FitDynamicSelectorRoutingTest(unittest.TestCase):
    def test_cpu_fit_and_exact_router_evaluation(self):
        fit = {"samples": [_sample(index) for index in range(8)]}
        meta = {"samples": [_sample(index) for index in range(8, 12)]}
        validation = {"samples": [_sample(index) for index in range(12, 16)]}
        marginal, regret = _fit_models(fit, LAYERS, DELTAS, 1e-4)
        thresholds = _freeze_regret_thresholds(meta, LAYERS, regret)
        self.assertTrue(all(math.isfinite(value) for value in thresholds.values()))
        result = _evaluate(
            validation,
            LAYERS,
            DELTAS,
            marginal,
            regret,
            thresholds,
            max_budget_error_ppm=1.0,
        )
        self.assertGreater(
            result["current_dual"]["global_sparse_output_relative_l2"],
            result["fixed_conditional"]["global_sparse_output_relative_l2"],
        )
        self.assertLessEqual(
            result["predicted_marginal_router"]["global_sparse_output_relative_l2"],
            result["fixed_conditional"]["global_sparse_output_relative_l2"],
        )
        self.assertTrue(
            all(row["route_budget"]["budget_error"] == 0 for row in result["samples"])
        )


if __name__ == "__main__":
    unittest.main()
