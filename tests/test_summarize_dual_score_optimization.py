import unittest

from evaluation.summarize_dual_score_optimization import summarize


def _metric(error: float, pairs: int = 10):
    return {
        "raw": {"diff_sq": error, "ref_sq": 4.0, "cand_sq": 4.0, "dot": 4.0, "mass": 2.0, "queries": 4},
        "real_token_pairs": pairs,
        "useful_lane_utilization": 0.5,
    }


class SummarizeDualScoreOptimizationTest(unittest.TestCase):
    def test_aggregates_raw_error_instead_of_mean_of_l2(self):
        layouts = ("production_frame_major_1d", "anemoi_ragged_2d_q128_region_k64x2")
        entry = {layout: {"current_consensus": _metric(1.0), "rank_fusion": _metric(0.25), "oracle_pv": _metric(0.04)} for layout in layouts}
        payload = {
            "score_modes": ["current_consensus", "rank_fusion"],
            "layers": [12],
            "samples": [{"category": "x", "patch_grid": [2, 3], "per_layer": {"12": entry}}],
        }
        result = summarize(payload)["overall"][layouts[0]]
        self.assertAlmostEqual(result["current_consensus"]["relative_l2"], 0.5)
        self.assertAlmostEqual(result["rank_fusion"]["relative_l2"], 0.25)
        self.assertAlmostEqual(result["rank_fusion"]["relative_l2_change_vs_current_percent"], -50.0)


if __name__ == "__main__":
    unittest.main()
