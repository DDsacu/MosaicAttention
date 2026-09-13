from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from evaluation.enrich_visual_geometry_metrics import enrich_manifest


def evaluation_payload(attention: str, pool_mode: str, ratio: float | None) -> dict:
    return {
        "dataset": "nrgbd",
        "stride": 40,
        "max_frames": 10,
        "seed": 42,
        "model": {
            "attention": attention,
            "pool_mode": pool_mode,
            "sparse_ratio": ratio,
            "checkpoint": "facebook/VGGT-1B",
        },
        "scenes": {
            "green_room": {
                "num_frames": 10,
                "depth": {"abs_rel": 0.02},
                "reconstruction": {"completion": 0.05, "chamfer": 0.04},
            }
        },
    }


class EnrichVisualGeometryMetricsTest(unittest.TestCase):
    def test_enriches_dense_and_both_sparse_ratios(self):
        manifest = {
            "samples": [{
                "id": "green", "dataset": "nrgbd", "scene": "green_room",
                "frame_count": 10, "dense": {},
                "comparisons": {
                    key: {"requested_sparsity": ratio, "methods": {
                        code: {} for code in ("avg", "max", "dual_budget")
                    }} for key, ratio in (("s80", 0.8), ("s90", 0.9))
                },
            }],
        }
        with tempfile.TemporaryDirectory() as raw:
            root = Path(raw)
            (root / "geometry_nrgbd_dense.json").write_text(
                json.dumps(evaluation_payload("dense", "avg", None)), encoding="utf-8"
            )
            for key, ratio in (("s80", 0.8), ("s90", 0.9)):
                for code, pool in (("avg", "avg"), ("max", "max"), ("dual", "dual_budget")):
                    (root / f"geometry_nrgbd_{code}_{key}.json").write_text(
                        json.dumps(evaluation_payload("sparse", pool, ratio)), encoding="utf-8"
                    )
            enrich_manifest(manifest, evaluation_dir=root, sample_id="green")
        sample = manifest["samples"][0]
        self.assertEqual(sample["dense"]["geometry_metrics"]["depth_abs_rel"], 0.02)
        self.assertEqual(
            sample["comparisons"]["s90"]["methods"]["max"]["geometry_metrics"]["chamfer"],
            0.04,
        )
        self.assertEqual(sample["geometry_metric_signature"]["stride"], 40)


if __name__ == "__main__":
    unittest.main()
