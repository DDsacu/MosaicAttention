import math
import unittest
from types import SimpleNamespace

import torch

from sparse_vggt.config import SparseAttentionConfig
from sparse_vggt.integration.vggt import (
    disable_sparse_global_attention,
    enable_sparse_global_attention,
)
from sparse_vggt.ragged_3d_layout import build_temporal_paired_ragged_3d_layout
from sparse_vggt.runtime import SparseAttentionRuntime
from sparse_vggt.temporal_stage2 import resolve_temporal_stage2_block_mask
from vggt.layers.attention import Attention


class TemporalStage2Test(unittest.TestCase):
    def test_config_is_opt_in_and_rejects_unsupported_backend(self):
        self.assertEqual(SparseAttentionConfig().token_layout, "frame_major_1d")
        config = SparseAttentionConfig(
            token_layout="temporal_ragged_3d_stage2",
            pool_mode="dual_budget",
            selection_scope="all_heads_global_safe",
        )
        self.assertEqual(config.temporal_ragged_layer_ids, (11, 12, 13, 14, 15, 16))
        with self.assertRaises(ValueError):
            SparseAttentionConfig(
                token_layout="temporal_ragged_3d_stage2",
                pool_mode="dual_budget",
                selection_scope="all_heads_global_safe",
                backend="int8_fp16_sparse",
            )

    def test_temporal_mask_matches_reference_1d_total_pairs(self):
        frames, height, width = 4, 37, 37
        batch, heads = 2, 4
        layout = build_temporal_paired_ragged_3d_layout(
            frames=frames,
            grid_height=height,
            grid_width=width,
        )
        special_tokens = frames * 5
        query = torch.empty(batch, heads, layout.q_packed_tokens, 1)
        key = torch.empty(batch, heads, layout.kv.packed_tokens + special_tokens, 1)
        average = torch.rand(
            batch,
            heads,
            layout.q_total_blocks,
            layout.kv.total_blocks,
        )
        maximum = torch.rand_like(average)
        runtime = SparseAttentionRuntime()
        runtime.set_layer_sparse_ratios((0.5,) * 24)
        layer_id = 11
        mask = resolve_temporal_stage2_block_mask(
            query,
            key,
            average,
            maximum,
            layer_id=layer_id,
            runtime=runtime,
            original_patch_tokens=layout.original_tokens,
            packed_patch_tokens=layout.kv.packed_tokens,
            selection_scope="all_heads_global_safe",
        )

        production_q_blocks = math.ceil(layout.original_tokens / 128)
        production_k_blocks = math.ceil((layout.original_tokens + special_tokens) / 64)
        production_forced = production_k_blocks - layout.original_tokens // 64
        removals = runtime.resolve_layer_removal_budget(
            total_blocks=production_k_blocks,
            forced_blocks=production_forced,
        )
        expected = heads * production_q_blocks * (production_k_blocks - removals[layer_id])
        self.assertTrue(
            torch.equal(mask.sum(dim=(-3, -2, -1)), torch.full((batch,), expected))
        )
        self.assertTrue(mask.any(dim=-1).all())
        self.assertTrue(mask[..., -1].all())

    def test_enable_expands_scalar_ratio_to_exact_24_layer_schedule(self):
        aggregator = SimpleNamespace(
            global_blocks=[
                SimpleNamespace(attn=Attention(dim=64, num_heads=1)) for _ in range(24)
            ]
        )
        config = SparseAttentionConfig(
            sparse_ratio=0.5,
            token_layout="temporal_ragged_3d_stage2",
            pool_mode="dual_budget",
            selection_scope="all_heads_global_safe",
        )
        runtime = enable_sparse_global_attention(aggregator, config)
        self.assertEqual(runtime.layer_sparse_ratios, (0.5,) * 24)
        disable_sparse_global_attention(aggregator)
        self.assertFalse(hasattr(aggregator, "sparse_attention_runtime"))


if __name__ == "__main__":
    unittest.main()
