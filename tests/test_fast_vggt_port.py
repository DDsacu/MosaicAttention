import unittest

import torch
from torch import nn

from sparse_vggt.integration.fast_vggt import (
    FastVGGTStyleRuntime,
    _fastvggt_merge_plan,
    fastvggt_style_attention_forward,
)


class _ToyAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_heads = 2
        self.qkv = nn.Linear(8, 24)
        self.q_norm = nn.Identity()
        self.k_norm = nn.Identity()
        self.rope = None
        self.proj = nn.Linear(8, 8)
        self.proj_drop = nn.Identity()

    def dense(self, x):
        batch, tokens, hidden = x.shape
        q, k, v = self.qkv(x).reshape(batch, tokens, 3, 2, 4).permute(2, 0, 3, 1, 4)
        return self.proj(torch.nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(batch, tokens, hidden))


class FastVGGTStylePortTest(unittest.TestCase):
    def test_zero_merge_is_an_exact_layout_round_trip(self):
        metric = torch.randn(1, 2 * (4 * 4 + 1), 8)
        plan = _fastvggt_merge_plan(
            metric,
            frames=2,
            height=4,
            width=4,
            special_tokens=1,
            merge_ratio=0.0,
        )
        value = torch.randn_like(metric)
        merged = plan.merge(value)
        self.assertEqual(merged.shape, value.shape)
        self.assertTrue(torch.equal(plan.unmerge(merged), value))

    def test_pair_saving_increases_with_merge_ratio(self):
        metric = torch.randn(1, 3 * (4 * 4 + 5), 8)
        small = _fastvggt_merge_plan(
            metric, frames=3, height=4, width=4, special_tokens=5, merge_ratio=0.2
        )
        large = _fastvggt_merge_plan(
            metric, frames=3, height=4, width=4, special_tokens=5, merge_ratio=0.8
        )
        self.assertLess(large.merge(metric).shape[1], small.merge(metric).shape[1])

    def test_zero_merge_attention_equals_dense(self):
        torch.manual_seed(3)
        attention = _ToyAttention().eval()
        value = torch.randn(1, 2 * (4 * 4 + 1), 8)
        runtime = FastVGGTStyleRuntime(merge_ratio=0.0, special_tokens_per_frame=1)
        ported = fastvggt_style_attention_forward(
            attention, value, runtime=runtime, xpos=torch.zeros(1, value.shape[1], 2)
        )
        self.assertTrue(torch.equal(ported, attention.dense(value)))

    def test_ported_attention_restores_original_sequence_length(self):
        attention = _ToyAttention().eval()
        value = torch.randn(1, 3 * (4 * 4 + 1), 8)
        runtime = FastVGGTStyleRuntime(
            merge_ratio=0.6, special_tokens_per_frame=1, input_grid=(4, 4)
        )
        output = fastvggt_style_attention_forward(
            attention, value, runtime=runtime, xpos=torch.zeros(1, value.shape[1], 2)
        )
        self.assertEqual(output.shape, value.shape)
        self.assertEqual(len(runtime.records), 1)
        self.assertLess(runtime.records[0][1], runtime.records[0][0])


if __name__ == "__main__":
    unittest.main()
