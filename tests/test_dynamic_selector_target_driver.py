import unittest
from types import SimpleNamespace

import torch

from evaluation.analyze_dynamic_selector_targets import seer_2d_max_teacher


class DynamicSelectorTargetDriverTest(unittest.TestCase):
    def test_seer_teacher_masks_internal_padding_before_2d_max(self):
        heads, dimension = 1, 2
        patch_q = torch.zeros(1, heads, 64, dimension)
        patch_k = torch.zeros(1, heads, 32, dimension)
        patch_v = torch.zeros_like(patch_k)
        layout = SimpleNamespace(
            q_indices=torch.cat((torch.arange(64), torch.full((64,), -1))),
            k_indices=torch.cat((torch.arange(32), torch.full((32,), -1))),
            query_blocks=1,
            key_blocks=1,
        )
        tensors = {
            "patch_q": patch_q,
            "patch_k": patch_k,
            "patch_v": patch_v,
            "special_k": torch.empty(1, heads, 0, dimension),
            "special_v": torch.empty(1, heads, 0, dimension),
        }
        result = seer_2d_max_teacher(tensors, layout, device=torch.device("cpu"))
        self.assertEqual(result.shape, (1, 1, 1))
        self.assertAlmostEqual(float(result), 1.0 / 32.0, places=6)


if __name__ == "__main__":
    unittest.main()
