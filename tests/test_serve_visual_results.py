from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from evaluation.serve_visual_results import find_latest_result, resolve_result_dir


class ServeVisualResultsTest(unittest.TestCase):
    def test_latest_result_requires_index_and_uses_mtime(self):
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            older = root / "older"
            newer = root / "newer"
            ignored = root / "ignored"
            older.mkdir()
            newer.mkdir()
            ignored.mkdir()
            older_index = older / "index.html"
            newer_index = newer / "index.html"
            older_index.touch()
            newer_index.touch()
            os.utime(older_index, ns=(1_000_000_000, 1_000_000_000))
            os.utime(newer_index, ns=(2_000_000_000, 2_000_000_000))
            self.assertEqual(find_latest_result(root), newer)

    def test_explicit_result_directory(self):
        with tempfile.TemporaryDirectory() as raw:
            result = Path(raw)
            (result / "index.html").touch()
            self.assertEqual(resolve_result_dir(result, False, result.parent), result.resolve())

    def test_explicit_and_latest_are_mutually_exclusive(self):
        with self.assertRaisesRegex(ValueError, "either"):
            resolve_result_dir(Path("result"), True, Path("root"))


if __name__ == "__main__":
    unittest.main()
