import unittest
from types import SimpleNamespace

import torch

from evaluation.calibrate_mask_sensitivity import _camera_target
from evaluation.model_runner import (
    VGGTInferenceRunner,
    _normalize_da3_predictions,
    _normalize_pi3_predictions,
)


class Pi3RunnerTest(unittest.TestCase):
    def test_backbone_global_block_views(self):
        runner = object.__new__(VGGTInferenceRunner)
        runner.config = SimpleNamespace(model_family="pi3")
        runner.model = SimpleNamespace(decoder=list(range(8)))
        self.assertEqual(runner.global_blocks(), (1, 3, 5, 7))
        self.assertEqual(runner.special_tokens_per_frame, 5)

        runner.config = SimpleNamespace(model_family="da3")
        pretrained = SimpleNamespace(blocks=list(range(12)), alt_start=4)
        runner.model = SimpleNamespace(backbone=SimpleNamespace(pretrained=pretrained))
        self.assertEqual(runner.global_blocks(), (5, 7, 9, 11))
        self.assertEqual(runner.special_tokens_per_frame, 1)

    def test_camera_sensitivity_target_is_backbone_specific(self):
        values = {
            "pose_enc": torch.tensor([1.0]),
            "camera_poses": torch.tensor([2.0]),
            "extrinsics": torch.tensor([3.0]),
        }
        self.assertEqual(_camera_target("vggt", values).item(), 1.0)
        self.assertEqual(_camera_target("pi3", values).item(), 2.0)
        self.assertEqual(_camera_target("da3", values).item(), 3.0)

    def test_normalizes_geometry_outputs(self):
        local = torch.randn(1, 2, 3, 4, 3)
        points = torch.randn_like(local)
        conf = torch.randn(1, 2, 3, 4, 1)
        output = _normalize_pi3_predictions(
            {"local_points": local, "points": points, "conf": conf}
        )
        self.assertTrue(torch.equal(output["depth"], local[..., 2:3]))
        self.assertTrue(torch.equal(output["world_points"], points))
        self.assertTrue(torch.equal(output["world_points_conf"], conf[..., 0]))

    def test_normalizes_da3_geometry_outputs(self):
        depth = torch.ones(1, 2, 2, 3)
        extrinsics = torch.eye(4).repeat(1, 2, 1, 1)
        intrinsics = torch.eye(3).repeat(1, 2, 1, 1)
        confidence = torch.ones_like(depth)
        output = _normalize_da3_predictions(
            {
                "depth": depth,
                "depth_conf": confidence,
                "extrinsics": extrinsics,
                "intrinsics": intrinsics,
            }
        )
        self.assertEqual(output["depth"].shape, (1, 2, 2, 3, 1))
        self.assertEqual(output["world_points"].shape, (1, 2, 2, 3, 3))
        self.assertTrue(torch.equal(output["world_points_conf"], confidence))


if __name__ == "__main__":
    unittest.main()
