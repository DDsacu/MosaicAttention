import unittest

from evaluation.summarize_anemoi_ragged_p2 import BASELINE, RAGGED, summarize


def _mode(diff_sq: float, ref_sq: float, mass: float, lanes: float):
    return {
        "raw": {"diff_sq": diff_sq, "ref_sq": ref_sq, "mass": mass, "queries": 1},
        "useful_lane_utilization": lanes,
    }


def _entry(stable: float, ragged: float, stable_oracle: float, ragged_oracle: float):
    return {
        BASELINE: {
            "dual_draft": _mode(stable, 1.0, 0.7, 0.99),
            "oracle_pv": _mode(stable_oracle, 1.0, 0.8, 0.99),
        },
        RAGGED: {
            "dual_region_coupled": _mode(ragged, 1.0, 0.71, 0.90),
            "oracle_pv": _mode(ragged_oracle, 1.0, 0.82, 0.91),
        },
    }


class AnemoiRaggedP2SummaryTests(unittest.TestCase):
    def test_reports_shape_failure_and_stops_before_execution(self):
        samples = []
        for category, grid, values in (
            ("square", [37, 37], (0.04, 0.01, 0.02, 0.01)),
            ("wide", [21, 37], (0.04, 0.09, 0.02, 0.01)),
        ):
            samples.append(
                {
                    "category": category,
                    "patch_grid": grid,
                    "baseline_layout": {"name": "baseline"},
                    "anemoi_layout": {"name": "ragged"},
                    "per_layer": {"12": _entry(*values)},
                }
            )
        payload = {
            "experiment": "test",
            "categories": ["square", "wide"],
            "layers": [12],
            "num_frames": 10,
            "sparse_ratio": 0.5,
            "gate": {"budget_exact": True, "full_mask_dense_invariant": True},
            "samples": samples,
        }
        result = summarize(payload)
        self.assertLess(result["per_grid"]["37x37"]["dual_relative_l2_change_percent"], 0)
        self.assertGreater(result["per_grid"]["21x37"]["dual_relative_l2_change_percent"], 0)
        self.assertEqual(result["category_win_counts"]["ragged_dual_better"], 1)
        self.assertFalse(result["stage_decision"]["proceed_to_pack_execute"])


if __name__ == "__main__":
    unittest.main()
