import unittest

from evaluation.analyze_dual_calibrator_feature_ablation import (
    BLOCK_FEATURE_NAMES,
    ablation_variants,
)
from sparse_vggt.dynamic_dual_calibration import CONTEXT_FEATURE_NAMES


class DualCalibratorFeatureAblationTest(unittest.TestCase):
    def test_every_declared_feature_has_a_retrained_drop_variant(self):
        variants = ablation_variants(16)
        self.assertEqual(len(variants["full"]), 69)
        for name in BLOCK_FEATURE_NAMES:
            self.assertIn(f"drop_block_{name}", variants)
        for name in CONTEXT_FEATURE_NAMES:
            self.assertIn(f"drop_context_{name}", variants)
        self.assertEqual(len(variants), 31)
        self.assertIn("drop_max_head_ecdf_no_interactions", variants)
        for name in (
            "no_static_context",
            "no_dynamic_context",
            "no_static_interactions",
            "no_dynamic_interactions",
            "no_geometry_context",
            "no_fill_context",
        ):
            self.assertIn(name, variants)
        self.assertTrue(all(len(set(columns)) == len(columns) for columns in variants.values()))

    def test_all_context_interactions_make_static_context_ablatable(self):
        interactions = tuple(range(len(CONTEXT_FEATURE_NAMES)))
        variants = ablation_variants(16, interactions)
        self.assertEqual(len(variants["full"]), 111)
        self.assertEqual(
            len(variants["drop_context_log_frames"]),
            len(variants["full"]) - 8,
        )


if __name__ == "__main__":
    unittest.main()
