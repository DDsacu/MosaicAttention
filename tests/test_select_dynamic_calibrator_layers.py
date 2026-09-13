import unittest

from evaluation.select_dynamic_calibrator_layers import summarize


def _entry(current, conditional, oracle=1.0):
    def mode(value):
        return {"raw": {"diff_sq": value, "ref_sq": 100.0}}

    return {"metrics": {"current": mode(current), "conditional": mode(conditional), "oracle_pv": mode(oracle)}}


class DynamicLayerSelectionTest(unittest.TestCase):
    def test_topk_uses_meta_not_validation(self):
        layers = list(range(24))
        meta = {str(layer): _entry(10.0, 9.0) for layer in layers}
        meta["7"] = _entry(10.0, 1.0)
        validation = {str(layer): _entry(10.0, 9.0) for layer in layers}
        validation["8"] = _entry(10.0, 0.0)
        payload = {
            "layers": layers,
            "conditional_calibrators": {str(layer): {"layer": layer} for layer in layers},
            "meta_samples": [{"per_layer": meta}],
            "validation_samples": [{"category": "heldout", "frames": 10, "per_layer": validation}],
        }
        result = summarize([payload], top_k=1)
        self.assertEqual(result["selected_layers"], [7])
        self.assertLess(
            result["validation"]["all24"]["global_sparse_output_relative_l2"],
            result["validation"]["topk"]["global_sparse_output_relative_l2"],
        )


if __name__ == "__main__":
    unittest.main()
