from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from evaluation.run_visual_inference import (
    collect_images,
    resolve_methods,
    write_report,
    write_viewer,
)


class VisualInferenceTest(unittest.TestCase):
    def test_aliases_and_comma_separated_methods(self):
        methods = resolve_methods(["average,max", "dual", "avg"])
        self.assertEqual([method.code for method in methods], ["avg", "max", "dual_budget"])

    def test_collect_images_accepts_directory_and_deduplicates(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            first = root / "001.jpg"
            second = root / "002.png"
            (root / "notes.txt").touch()
            first.touch()
            second.touch()
            images = collect_images([str(root), str(first)])
            self.assertEqual(images, [first.resolve(), second.resolve()])

    def test_report_and_viewer_reference_glb(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            method = resolve_methods(["dual"])[0]
            rows = [(method, {"latency_ms": 12.3456, "peak_memory_gib": 7.891})]
            report = root / "report.txt"
            viewer = root / "index.html"
            (root / "dual_budget.glb").write_bytes(b"glTF-test")
            write_report(report, rows)
            write_viewer(viewer, rows, {method.code: "dual_budget.glb"})
            self.assertIn("12.346", report.read_text(encoding="utf-8"))
            document = viewer.read_text(encoding="utf-8")
            self.assertIn('src="data:model/gltf-binary;base64,', document)
            self.assertIn('href="dual_budget.glb"', document)
            self.assertIn("Dual pooling: fixed budget", document)
            self.assertIn('src="assets/model-viewer.min.js"', document)
            self.assertTrue((root / "assets" / "model-viewer.min.js").is_file())
            self.assertNotIn("ajax.googleapis.com", document)
            self.assertNotIn("auto-rotate", document)


if __name__ == "__main__":
    unittest.main()
