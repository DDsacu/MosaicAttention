import unittest

from evaluation.build_clean_dual_calibration_split import assign_splits


class CleanCalibrationSplitTest(unittest.TestCase):
    def test_assignment_consumes_rows_and_covers_bins(self):
        rows = [
            {
                "category": f"c{index:02d}",
                "sequence": f"s{index:02d}",
                "overlap_bin": ("low", "mid", "high")[index % 3],
                "geometry_bin": ("square", "landscape")[index % 2],
            }
            for index in range(12)
        ]
        splits = assign_splits(rows, {"fit": 6, "meta": 3, "validation": 3})
        self.assertEqual(sum(map(len, splits.values())), len(rows))
        self.assertEqual({row["category"] for values in splits.values() for row in values}, {row["category"] for row in rows})
        self.assertTrue(all({row["overlap_bin"] for row in values} == {"low", "mid", "high"} for values in splits.values()))


if __name__ == "__main__":
    unittest.main()
