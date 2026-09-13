import math
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from evaluation.analyze_anemoi_ragged_2d_p2 import (
    _anemoi_region_coupled_selection,
    build_anemoi_physical_layout,
)
from evaluation.analyze_ragged_2d_layout_oracle import _oracle_metrics
from sparse_vggt.anemoi_ragged_2d import (
    build_anemoi_ragged_2d_layout,
    predict_anemoi_ragged_dual_probabilities,
    predict_native_anemoi_ragged_dual_probabilities,
)
from sparse_vggt.anemoi_ragged_2d_inference import (
    build_complete_k64_valid_counts,
    expand_region_scores_to_k64,
    resolve_anemoi_ragged_2d_mask,
)
from sparse_vggt.config import SparseAttentionConfig
from sparse_vggt.runtime import SparseAttentionRuntime


ANEMOI_ROOT = Path(__file__).resolve().parents[2] / "anemoi-sparsevggt"


class AnemoiRagged2DConfigTest(unittest.TestCase):
    def test_calibrated_layout_is_opt_in_and_rejects_sparge(self):
        self.assertEqual(SparseAttentionConfig().token_layout, "frame_major_1d")
        config = SparseAttentionConfig(
            token_layout="anemoi_ragged_2d_calibrated",
            dynamic_selector_profile="profile.json",
            pool_mode="dual_budget",
            selection_scope="all_heads_global_safe",
        )
        self.assertEqual(config.backend, "fp16_sparse")
        native = SparseAttentionConfig(
            token_layout="anemoi_ragged_2d_calibrated",
            dynamic_selector_profile="profile.json",
            pool_mode="dual_budget",
            selection_scope="all_heads_global_safe",
            draft_score_backend="anemoi_sm89_fused_pool",
        )
        self.assertEqual(native.draft_score_backend, "anemoi_sm89_fused_pool")
        with self.assertRaises(ValueError):
            SparseAttentionConfig(
                token_layout="anemoi_ragged_2d_calibrated",
                dynamic_selector_profile="profile.json",
                pool_mode="dual_budget",
                selection_scope="all_heads_global_safe",
                backend="int8_fp16_sparse",
            )
        mixed_precision = SparseAttentionConfig(
            token_layout="anemoi_ragged_2d_calibrated",
            dynamic_selector_profile="profile.json",
            pool_mode="dual_budget",
            selection_scope="all_heads_global_safe",
            backend="evg_d64_int8_fp8_sparse",
        )
        self.assertEqual(mixed_precision.backend, "evg_d64_int8_fp8_sparse")


@unittest.skipUnless(ANEMOI_ROOT.is_dir(), "isolated Anemoi worktree is unavailable")
class AnemoiRagged2DP2Test(unittest.TestCase):
    def test_complete_k64_counts_cover_ragged_regions_and_special_tail(self):
        layout = build_anemoi_ragged_2d_layout(
            frames=2,
            grid_height=8,
            grid_width=17,
            anemoi_root=ANEMOI_ROOT,
        )
        counts = build_complete_k64_valid_counts(
            layout, special_tokens=10, batch=2
        )
        self.assertEqual(tuple(counts.shape), (2, layout.physical_k64_blocks + 1))
        self.assertEqual(counts[0, -1].item(), 10)
        self.assertEqual(int(counts[0].sum()), layout.original_tokens + 10)
        self.assertTrue(torch.equal(counts[0], counts[1]))
    def test_exact_latest_anemoi_partition_and_roundtrip(self):
        frames, height, width = 3, 37, 37
        layout = build_anemoi_ragged_2d_layout(
            frames=frames,
            grid_height=height,
            grid_width=width,
            anemoi_root=ANEMOI_ROOT,
        )
        self.assertEqual(layout.regions_per_frame, math.ceil(height * width / 128))
        self.assertEqual(layout.total_regions, frames * 11)
        self.assertEqual(layout.physical_k64_blocks, frames * 22)
        self.assertEqual(int(layout.valid_counts.sum()), frames * height * width)
        self.assertEqual(int(layout.physical_k64_counts.sum()), frames * height * width)
        self.assertEqual(layout.valid_counts[:4].tolist(), [124, 124, 124, 124])
        valid_indices = layout.packed_to_original[layout.slot_valid]
        self.assertEqual(
            torch.sort(valid_indices).values.tolist(),
            list(range(frames * height * width)),
        )
        source = torch.arange(frames * height * width * 3, dtype=torch.float32).view(
            1, 1, frames * height * width, 3
        )
        self.assertTrue(torch.equal(layout.unpack(layout.pack(source)), source))

    def test_region_dual_pool_matches_manual_reference(self):
        torch.manual_seed(7)
        frames, height, width = 2, 8, 17
        layout = build_anemoi_ragged_2d_layout(
            frames=frames,
            grid_height=height,
            grid_width=width,
            anemoi_root=ANEMOI_ROOT,
        )
        query = torch.randn(1, 2, layout.original_tokens, 8)
        key = torch.randn_like(query)
        average, maximum = predict_anemoi_ragged_dual_probabilities(
            query, key, layout=layout
        )
        packed_q = layout.pack(query).view(1, 2, layout.total_regions, 128, 8)
        packed_k = layout.pack(key).view(1, 2, layout.total_regions, 128, 8)
        valid = layout.slot_valid.view(1, 1, layout.total_regions, 128, 1)
        denominator = layout.valid_counts.view(1, 1, -1, 1).float()
        q_mean = (packed_q * valid).sum(dim=-2) / denominator
        k_mean = (packed_k * valid).sum(dim=-2) / denominator
        q_max = packed_q.masked_fill(~valid, -torch.inf).amax(dim=-2)
        k_max = packed_k.masked_fill(~valid, -torch.inf).amax(dim=-2)
        expected_average = torch.softmax(
            q_mean @ k_mean.transpose(-1, -2) / math.sqrt(8), dim=-1
        )
        expected_maximum = torch.softmax(
            q_max @ k_max.transpose(-1, -2) / math.sqrt(8), dim=-1
        )
        torch.testing.assert_close(average, expected_average)
        torch.testing.assert_close(maximum, expected_maximum)

    def test_native_bridge_preserves_ragged_region_semantics(self):
        torch.manual_seed(17)
        layout = build_anemoi_ragged_2d_layout(
            frames=2,
            grid_height=8,
            grid_width=17,
            anemoi_root=ANEMOI_ROOT,
        )
        query = layout.pack(torch.randn(1, 2, layout.original_tokens, 64))
        key = layout.pack(torch.randn_like(query[..., : layout.original_tokens, :]))

        def pool(q, k, *, has_maxpool, query_valid_counts, key_valid_counts):
            def reduce(source, block, counts):
                blocked = source.view(1, 2, -1, block, 64)
                valid = torch.arange(block).view(1, 1, 1, block, 1) < counts.view(
                    1, 1, -1, 1, 1
                )
                mean = (blocked * valid).sum(3) / counts.clamp_min(1).view(1, 1, -1, 1)
                maximum = blocked.masked_fill(~valid, -torch.inf).amax(3)
                return mean.half(), maximum.half()

            q_mean, q_max = reduce(q, 128, query_valid_counts)
            k_mean, k_max = reduce(k, 64, key_valid_counts)
            return q_mean, k_mean, q_max, k_max

        def score(q, k, *_args, **_kwargs):
            return torch.softmax(q.float() @ k.float().transpose(-1, -2) / 8, dim=-1).half()

        with patch("sparse_vggt.anemoi_selector._load_anemoi_pool", return_value=pool), patch(
            "sparse_vggt.anemoi_selector._load_anemoi_probability", return_value=score
        ):
            actual = predict_native_anemoi_ragged_dual_probabilities(
                query, key, layout=layout
            )
        expected = predict_anemoi_ragged_dual_probabilities(
            layout.unpack(query), layout.unpack(key), layout=layout
        )
        for lhs, rhs in zip(actual, expected):
            torch.testing.assert_close(lhs.float(), rhs.float(), atol=2e-3, rtol=2e-3)

    def test_native_region_route_lowers_each_region_to_two_k64_blocks(self):
        layout = build_anemoi_ragged_2d_layout(
            frames=2,
            grid_height=8,
            grid_width=17,
            anemoi_root=ANEMOI_ROOT,
        )
        physical = build_anemoi_physical_layout(
            layout, special_tokens=5, device=torch.device("cpu")
        )
        heads = 2
        regions = layout.total_regions
        torch.manual_seed(11)
        average = torch.softmax(torch.randn(1, heads, regions, regions), dim=-1)
        maximum = torch.softmax(torch.randn_like(average), dim=-1)
        forced_pairs = heads * regions * int(physical.forced_k_blocks.sum())
        target = forced_pairs + 2 * heads * regions * 2
        selection = _anemoi_region_coupled_selection(
            average,
            maximum,
            layout=physical,
            target_total_pairs=target,
        )
        self.assertEqual(int(selection.sum()), target)
        patch = selection[..., : 2 * regions].view(heads, regions, regions, 2)
        self.assertTrue(torch.equal(patch[..., 0], patch[..., 1]))
        self.assertTrue(selection[..., physical.forced_k_blocks].all())
        tensors = {
            "patch_q": torch.randn(1, heads, layout.original_tokens, 8),
            "patch_k": torch.randn(1, heads, layout.original_tokens, 8),
            "patch_v": torch.randn(1, heads, layout.original_tokens, 8),
            "special_k": torch.randn(1, heads, 5, 8),
            "special_v": torch.randn(1, heads, 5, 8),
        }
        metrics = _oracle_metrics(
            tensors,
            physical,
            target_total_pairs=target,
            device=torch.device("cpu"),
            extra_selections={"dual_region_coupled": selection},
        )
        self.assertEqual(
            metrics["budget"]["budget_error"]["dual_region_coupled"], 0
        )
        self.assertIn(
            "dual_region_coupled", metrics["selection_overlap_with_oracle_pv"]
        )

    def test_calibrated_scores_lower_and_resolve_to_kernel_mask(self):
        frames, height, width, heads, special = 2, 8, 17, 2, 10
        layout = build_anemoi_ragged_2d_layout(
            frames=frames,
            grid_height=height,
            grid_width=width,
            anemoi_root=ANEMOI_ROOT,
        )
        region_scores = torch.rand(
            1, heads, layout.total_regions, layout.total_regions
        )
        scores = expand_region_scores_to_k64(region_scores, layout)
        runtime = SparseAttentionRuntime()
        runtime.set_layer_sparse_ratios((0.5,) * 24)
        query = torch.empty(1, heads, layout.packed_tokens, 1)
        key = torch.empty(1, heads, layout.packed_tokens + special, 1)
        mask = resolve_anemoi_ragged_2d_mask(
            query,
            key,
            scores,
            layout=layout,
            layer_id=12,
            runtime=runtime,
            selection_scope="all_heads_global_safe",
            global_topk_impl="threshold_safe",
        )
        self.assertEqual(
            tuple(mask.shape),
            (1, heads, layout.total_regions, math.ceil(key.shape[-2] / 64)),
        )
        self.assertTrue(mask.any(dim=-1).all())
        self.assertEqual(runtime.layer_reference_total_blocks[12], 30)
        self.assertEqual(runtime.layer_reference_selected_blocks[12], 18)

    def test_zero_sparsity_retains_every_valid_2d_pair(self):
        layout = build_anemoi_ragged_2d_layout(
            frames=1,
            grid_height=8,
            grid_width=8,
            anemoi_root=ANEMOI_ROOT,
        )
        runtime = SparseAttentionRuntime()
        runtime.set_layer_sparse_ratios((0.0,) * 24)
        scores = torch.ones(1, 1, 1, 2)
        query = torch.empty(1, 1, 128, 1)
        key = torch.empty(1, 1, 128, 1)
        mask = resolve_anemoi_ragged_2d_mask(
            query,
            key,
            scores,
            layout=layout,
            layer_id=12,
            runtime=runtime,
            selection_scope="all_heads_global_safe",
            global_topk_impl="legacy",
        )
        self.assertEqual(mask.flatten().tolist(), [True, False])
        self.assertEqual(runtime.reference_global_sparsity(), 0.0)


if __name__ == "__main__":
    unittest.main()
