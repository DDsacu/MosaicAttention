import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from evaluation.summarize_dynamic_dual_stage1 import summarize


class SummarizeDynamicDualStage1Test(unittest.TestCase):
    def test_reports_only_completed_lofo_artifacts(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            payload = {
                "validation_frames": [8],
                "validation_samples": [
                    {
                        "per_layer": {
                            "12": {
                                "selected_fixed_match": {
                                    "effective_budget_error": 1,
                                    "target_effective_pairs": 1000000,
                                },
                                "metrics": {
                                    "current": {
                                        "sparse_output_relative_l2": 0.1,
                                        "raw": {"diff_sq": 1.0, "ref_sq": 100.0},
                                    },
                                    "conditional": {
                                        "sparse_output_relative_l2": 0.08,
                                        "raw": {"diff_sq": 0.64, "ref_sq": 100.0},
                                    },
                                },
                            }
                        }
                    }
                ],
                "summary_by_validation_frame": {
                    "8": {
                        "current": {"global_sparse_output_relative_l2": 0.1},
                        "conditional": {"global_sparse_output_relative_l2": 0.08},
                        "selected_policy_dynamic_layer": {
                            "global_sparse_output_relative_l2": 0.079
                        },
                        "oracle_pv": {"global_sparse_output_relative_l2": 0.04},
                    }
                },
            }
            (root / "lofo_f8.json").write_text(json.dumps(payload), encoding="utf-8")
            report = summarize(root)
            self.assertIn("| 8 | 0.10000 | 0.08000 | -20.00% | 33.33%", report)
            self.assertIn("1/1", report)
            self.assertIn("1.000 ppm", report)


if __name__ == "__main__":
    unittest.main()
