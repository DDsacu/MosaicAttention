import unittest

from sparse_vggt.paper_method import (
    MOSAIC_SENSITIVITY_RATIOS,
    build_mosaic_attention_config,
)


class PaperMethodConfigTest(unittest.TestCase):
    def test_frozen_schedules_and_execution_modes(self):
        for target, ratios in MOSAIC_SENSITIVITY_RATIOS.items():
            self.assertEqual(len(ratios), 24)
            self.assertAlmostEqual(sum(ratios) / len(ratios), target)

        reference = build_mosaic_attention_config("profile.json")
        self.assertEqual(reference.backend, "fp16_sparse")
        self.assertEqual(reference.token_layout, "anemoi_ragged_2d_calibrated")
        self.assertEqual(reference.selection_scope, "all_heads_global_safe")
        self.assertFalse(reference.reuse_backend_workspaces)

        optimized = build_mosaic_attention_config("profile.json", backend="evg_d64_int8_fp8_sparse")
        self.assertTrue(optimized.reuse_backend_workspaces)
        self.assertEqual(optimized.evg_route_cache_mode, "replay_only")

        with self.assertRaisesRegex(ValueError, "frozen schedules"):
            build_mosaic_attention_config("profile.json", sparse_ratio=0.6)


if __name__ == "__main__":
    unittest.main()
