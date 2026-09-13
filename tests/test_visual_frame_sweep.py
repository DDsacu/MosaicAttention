from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from evaluation.run_visual_frame_sweep import (
    ordered_images,
    uniform_sample,
    validate_frame_counts,
    write_sweep_report,
    write_sweep_viewer,
)


class VisualFrameSweepTest(unittest.TestCase):
    def test_selection_and_counts(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            for index in range(10):
                (root / f"frame-{index:03d}.color.png").touch()
                (root / f"frame-{index:03d}.depth.png").touch()
            images = ordered_images(root)
            self.assertEqual(len(images), 10)
            self.assertEqual(
                [path.name for path in uniform_sample(images, 3)],
                ["frame-000.color.png", "frame-004.color.png", "frame-009.color.png"],
            )
            self.assertEqual(
                validate_frame_counts([2, 3, 5, 7, 10], 10), [2, 3, 5, 7, 10]
            )

    def test_gallery_contains_selectable_relative_glbs(self):
        manifest = {
            "groups": [
                {
                    "label": "chess_002f",
                    "frames": 2,
                    "directory": "frames_002",
                    "methods": [
                        {
                            "code": code,
                            "glb": f"{code}.glb",
                            "latency_ms": 1.25,
                            "peak_memory_gib": 2.5,
                            "actual_sparsity": 0.5,
                        }
                        for code in ("avg", "max", "dual_budget")
                    ],
                }
            ]
        }
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            write_sweep_report(root / "report.txt", manifest)
            write_sweep_viewer(root / "index.html", manifest)
            document = (root / "index.html").read_text(encoding="utf-8")
            self.assertIn('id="sample-select"', document)
            self.assertIn("group.directory", document)
            self.assertIn("dual_budget", document)
            self.assertIn('src="assets/model-viewer.min.js"', document)
            self.assertTrue((root / "assets" / "model-viewer.min.js").is_file())
            self.assertNotIn("ajax.googleapis.com", document)
            self.assertNotIn("auto-rotate", document)
            self.assertIn(
                "chess_002f\t2\tavg", (root / "report.txt").read_text(encoding="utf-8")
            )


if __name__ == "__main__":
    unittest.main()
