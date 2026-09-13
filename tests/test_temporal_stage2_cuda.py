import math
import unittest

import torch

from sparse_vggt.config import SparseAttentionConfig
from sparse_vggt.integration.attention import sparse_global_attention_forward
from sparse_vggt.runtime import SparseAttentionRuntime
from vggt.layers.attention import Attention


def _has_sm89_cuda() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 9)


@unittest.skipUnless(_has_sm89_cuda(), "Stage-2 integration test requires an SM89 CUDA GPU")
class TemporalStage2CudaTest(unittest.TestCase):
    def test_temporal_and_stable_layers_share_one_exact_schedule(self):
        torch.manual_seed(23)
        frames, height, width, special = 4, 8, 8, 5
        total_tokens = frames * (height * width + special)
        attention = Attention(dim=128, num_heads=2, rope=None).eval().cuda()
        inputs = torch.randn(1, total_tokens, 128, device="cuda", dtype=torch.float16) / 4
        positions = torch.zeros(total_tokens, 2, device="cuda", dtype=torch.long)
        positions[0, 0] = height
        positions[0, 1] = width
        config = SparseAttentionConfig(
            sparse_ratio=0.5,
            pool_mode="dual_budget",
            selection_scope="all_heads_global_safe",
            token_layout="temporal_ragged_3d_stage2",
            backend="fp16_sparse",
        )
        runtime = SparseAttentionRuntime(backend="fp16_sparse")
        runtime.set_layer_sparse_ratios((0.5,) * 24)

        outputs = {}
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            for layer_id in range(24):
                outputs[layer_id] = sparse_global_attention_forward(
                    attention,
                    inputs,
                    positions,
                    layer_id=layer_id,
                    layer_sparse_ratio=0.5,
                    config=config,
                    runtime=runtime,
                )
        for output in outputs.values():
            self.assertEqual(tuple(output.shape), tuple(inputs.shape))
            self.assertTrue(torch.isfinite(output).all())
        self.assertIn(11, runtime.layer_reference_selected_blocks)
        self.assertNotIn(0, runtime.layer_reference_selected_blocks)
        production_key_blocks = math.ceil((frames * height * width + frames * special) / 64)
        production_forced = production_key_blocks - (frames * height * width) // 64
        removals = runtime.resolve_layer_removal_budget(
            total_blocks=production_key_blocks,
            forced_blocks=production_forced,
        )
        production_query_blocks = math.ceil(frames * height * width / 128)
        expected_temporal_pairs = (
            attention.num_heads
            * production_query_blocks
            * (production_key_blocks - removals[11])
        )
        self.assertEqual(
            runtime.layer_reference_selected_blocks[11],
            expected_temporal_pairs,
        )
        self.assertAlmostEqual(runtime.reference_global_sparsity(), 0.5)


if __name__ == "__main__":
    unittest.main()
