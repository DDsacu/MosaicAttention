from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluation.append_dense_visual_results import (
    dense_result_is_complete,
    upsert_dense_result,
)
from evaluation.run_visual_sample_suite import (
    annotate_contrast_gaps,
    apply_shared_threshold,
    confidence_stats,
    dense_median_confidence_threshold,
    sample_is_complete,
    shared_confidence_threshold,
    write_viewer,
)


class VisualSampleSuiteTest(unittest.TestCase):
    def test_sample_completion_requires_all_six_glbs(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            sample_dir = root / "sample"
            sample_dir.mkdir()
            sample = {
                "directory": "sample",
                "methods": [
                    {
                        "code": code,
                        "glb": {
                            "all": f"{code}_all.glb",
                            "shared": f"{code}_shared.glb",
                        },
                    }
                    for code in ("avg", "max", "dual_budget")
                ],
            }
            self.assertFalse(sample_is_complete(root, sample))
            for method in sample["methods"]:
                for name in method["glb"].values():
                    (sample_dir / name).write_bytes(b"glTF")
            self.assertFalse(sample_is_complete(root, sample))
            dense = {
                "code": "dense",
                "glb": {"all": "dense_all.glb", "shared": "dense_shared.glb"},
            }
            sample["methods"].insert(0, dense)
            for name in dense["glb"].values():
                (sample_dir / name).write_bytes(b"glTF")
            self.assertTrue(sample_is_complete(root, sample))

    def test_dense_completion_and_upsert(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            sample_dir = root / "sample"
            sample_dir.mkdir()
            sample = {
                "directory": "sample",
                "dense_status": {"status": "oom"},
                "methods": [{"code": "avg"}],
            }
            dense = {
                "code": "dense",
                "glb": {"all": "dense_all.glb", "shared": "dense_shared.glb"},
            }
            upsert_dense_result(sample, dense)
            self.assertEqual(sample["methods"][0]["code"], "dense")
            self.assertNotIn("dense_status", sample)
            self.assertFalse(dense_result_is_complete(root, sample))
            for name in dense["glb"].values():
                (sample_dir / name).write_bytes(b"glTF")
            self.assertTrue(dense_result_is_complete(root, sample))

    def test_shared_threshold_is_absolute_across_methods(self):
        predictions = {
            "avg": {"world_points_conf": np.array([1.0, 2.0, 3.0])},
            "max": {"world_points_conf": np.array([4.0, 5.0, 6.0])},
            "dual": {"world_points_conf": np.array([7.0, 8.0, 9.0])},
        }
        threshold = shared_confidence_threshold(
            predictions, "world_points_conf", percentile=50
        )
        self.assertEqual(threshold, 5.0)
        filtered = apply_shared_threshold(
            predictions["avg"], "world_points_conf", threshold
        )
        np.testing.assert_array_equal(filtered["world_points_conf"], [0.0, 0.0, 0.0])
        self.assertEqual(
            confidence_stats(
                predictions["max"]["world_points_conf"], threshold
            )["shared_retained_fraction"],
            2 / 3,
        )

    def test_dense_median_threshold_is_robust_to_outlier(self):
        prediction = {"world_points_conf": np.array([1.0, 2.0, 3.0, 1000.0])}
        threshold = dense_median_confidence_threshold(
            prediction, "world_points_conf"
        )
        self.assertEqual(threshold, 2.5)
        self.assertNotEqual(threshold, prediction["world_points_conf"].mean())

    def test_viewer_has_sample_and_variant_selectors(self):
        result = {
            "code": "avg",
            "latency_ms": 1.0,
            "peak_memory_gib": 2.0,
            "glb": {"all": "avg_all.glb", "shared": "avg_shared.glb"},
            "confidence": {"p50": 3.0, "shared_retained_fraction": 0.5},
        }
        manifest = {
            "timing": {"warmup": 0, "repeats": 1},
            "samples": [
                {
                    "id": "test_2f",
                    "title": "Test",
                    "description": "description",
                    "hypothesis": "hypothesis",
                    "frame_count": 2,
                    "directory": "test_2f",
                    "input_thumbnails": ["inputs/00.jpg"],
                    "methods": [
                        {**result, "code": "dense"},
                        result,
                        {**result, "code": "max"},
                        {**result, "code": "dual_budget"},
                    ],
                }
            ],
        }
        with tempfile.TemporaryDirectory() as raw:
            output = Path(raw) / "index.html"
            annotate_contrast_gaps(manifest)
            write_viewer(output, manifest)
            document = output.read_text(encoding="utf-8")
            self.assertIn('id="sample-select"', document)
            self.assertIn('id="variant-select"', document)
            self.assertIn("Shared confidence threshold", document)
            self.assertIn('data-method="dense"', document)
            self.assertEqual(document.count('class="card" data-method='), 4)
            self.assertIn("Not evaluated yet", document)
            self.assertIn("selected", document)
            self.assertIn('src="assets/model-viewer.min.js"', document)
            self.assertTrue(
                (output.parent / "assets" / "model-viewer.min.js").is_file()
            )
            self.assertNotIn("ajax.googleapis.com", document)
            self.assertNotIn("auto-rotate", document)


if __name__ == "__main__":
    unittest.main()
