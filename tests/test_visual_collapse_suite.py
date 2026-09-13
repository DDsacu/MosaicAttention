from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from evaluation.run_visual_collapse_suite import (
    annotate_gaps,
    ratio_key,
    sample_is_complete,
    write_report,
    write_viewer,
)


def result(code: str, prefix: str) -> dict:
    return {
        "code": code,
        "label": code,
        "latency_ms": 1.0,
        "peak_memory_gib": 2.0,
        "actual_sparsity": None if code == "dense" else 0.89,
        "confidence": {
            "mean": 2.0,
            "p10": 1.0,
            "p50": 2.0,
            "p90": 3.0,
            "shared_retained_fraction": 0.5 if code != "max" else 0.2,
        },
        "glb": {"all": f"{prefix}_all.glb", "shared": f"{prefix}_shared.glb"},
        "geometry_metrics": {
            "depth_abs_rel": 0.02 if code == "dense" else 0.04,
            "completion": 0.05 if code == "dense" else 0.07,
            "chamfer": 0.04 if code == "dense" else 0.06,
        },
    }


class VisualCollapseSuiteTest(unittest.TestCase):
    def manifest(self) -> dict:
        return {
            "ratios": {"s80": 0.8, "s90": 0.9},
            "confidence_note": "shared threshold",
            "samples": [
                {
                    "id": "sample",
                    "title": "Sample",
                    "dataset": "dtu",
                    "scene": "scan77",
                    "frame_count": 10,
                    "directory": "sample",
                    "input_thumbnails": ["inputs/00.jpg"],
                    "hypothesis": "inspect",
                    "inspection": {"s80": "inspect 80", "s90": "inspect 90"},
                    "dense": result("dense", "dense"),
                    "comparisons": {
                        key: {
                            "requested_sparsity": ratio,
                            "methods": {
                                code: result(code, f"{key}_{code}")
                                for code in ("avg", "max", "dual_budget")
                            },
                        }
                        for key, ratio in (("s80", 0.8), ("s90", 0.9))
                    },
                }
            ],
        }

    def test_ratio_key_validation(self):
        self.assertEqual(ratio_key(0.8), "s80")
        self.assertEqual(ratio_key(0.9), "s90")
        with self.assertRaises(ValueError):
            ratio_key(1.0)
        with self.assertRaises(ValueError):
            ratio_key(0.805)

    def test_completion_requires_all_fourteen_glbs(self):
        manifest = self.manifest()
        sample = manifest["samples"][0]
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            sample_dir = root / "sample"
            sample_dir.mkdir()
            self.assertFalse(sample_is_complete(root, sample, ["s80", "s90"]))
            results = [sample["dense"]]
            for comparison in sample["comparisons"].values():
                results.extend(comparison["methods"].values())
            for item in results:
                for name in item["glb"].values():
                    (sample_dir / name).write_bytes(b"glTF")
            self.assertTrue(sample_is_complete(root, sample, ["s80", "s90"]))

    def test_viewer_has_three_selectors_four_cards_and_no_rotation(self):
        manifest = self.manifest()
        annotate_gaps(manifest)
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            write_viewer(root / "index.html", manifest)
            write_report(root / "report.txt", manifest)
            document = (root / "index.html").read_text(encoding="utf-8")
            self.assertIn('id="sample-select"', document)
            self.assertIn('id="sparsity-select"', document)
            self.assertIn('id="variant-select"', document)
            self.assertIn("80% sparse", document)
            self.assertIn("90% sparse", document)
            self.assertIn('<option value="s80" selected>', document)
            self.assertIn('<option value="all" selected>', document)
            self.assertIn("near-empty means confidence collapse", document)
            self.assertIn("Depth AbsRel", document)
            self.assertIn("Completion", document)
            self.assertIn("Chamfer", document)
            self.assertIn("confidence ≥ Dense median", document)
            self.assertEqual(document.count('class="card" data-method='), 4)
            self.assertNotIn("auto-rotate", document)
            self.assertIn('src="assets/model-viewer.min.js"', document)
            self.assertTrue((root / "assets" / "model-viewer.min.js").is_file())
            report = (root / "report.txt").read_text(encoding="utf-8")
            self.assertIn("s80:0.80", report)
            self.assertIn("s90:0.90", report)


if __name__ == "__main__":
    unittest.main()
