import unittest
from types import SimpleNamespace

import torch

from sparse_vggt.config import SparseAttentionConfig
from sparse_vggt.integration.vggt import (
    disable_sparse_global_attention,
    enable_sparse_global_attention,
)
from sparse_vggt.mask import (
    _descending_rank_score,
    build_dual_patch_block_mask,
    build_dual_patch_block_mask_with_total_keep,
    build_patch_block_mask,
    build_patch_block_mask_with_keep_count,
    build_patch_block_mask_with_total_keep,
    build_same_frame_relation,
    resolve_block_mask,
)
from sparse_vggt.runtime import SparseAttentionRuntime
from sparse_vggt.selector import (
    hierarchical_pool1d,
    predict_block_probabilities,
    predict_dual_block_probabilities,
)
from vggt.layers.attention import Attention


class BlockMaskTest(unittest.TestCase):
    def test_compact_rank_score_is_identical_to_legacy_formula(self):
        values = torch.tensor(
            [[[[0.125, 0.75, -0.5, 0.25, 1.0]]]], dtype=torch.float16
        )
        order = torch.argsort(values, dim=-1, descending=True)
        ranks = torch.empty_like(order)
        source = torch.arange(values.shape[-1]).view(1, 1, 1, -1)
        ranks.scatter_(-1, order, source.expand_as(order))
        legacy = 1.0 - ranks.to(values.dtype) / float(values.shape[-1] - 1)
        self.assertTrue(torch.equal(_descending_rank_score(values), legacy))
        self.assertTrue(
            torch.equal(_descending_rank_score(values, compact=True), legacy)
        )

    def test_fixed_ratio_selects_highest_blocks_per_row(self):
        probabilities = torch.tensor([[[[0.1, 0.4, 0.2, 0.3]]]])
        mask = build_patch_block_mask(probabilities, sparse_ratio=0.5, cdf_threshold=None)
        expected = torch.tensor([[[[False, True, False, True]]]])
        self.assertTrue(torch.equal(mask, expected))

    def test_head_global_preserves_total_budget_and_minimum_per_row(self):
        probabilities = torch.tensor([[[[0.9, 0.8, 0.7, 0.6], [0.5, 0.1, 0.0, -0.1]]]])
        row_mask = build_patch_block_mask_with_keep_count(
            probabilities, keep_count=2, selection_scope="row"
        )
        global_mask = build_patch_block_mask_with_keep_count(
            probabilities, keep_count=2, selection_scope="head_global"
        )
        self.assertTrue(torch.equal(row_mask.sum(-1), torch.tensor([[[2, 2]]])))
        self.assertTrue(torch.equal(global_mask.sum(-1), torch.tensor([[[3, 1]]])))
        self.assertEqual(int(global_mask.sum()), int(row_mask.sum()))
        self.assertTrue(global_mask.any(dim=-1).all())

    def test_head_global_budget_is_exact_for_every_batch_and_head(self):
        probabilities = torch.rand(2, 3, 5, 7)
        mask = build_patch_block_mask_with_keep_count(
            probabilities, keep_count=3, selection_scope="head_global"
        )
        self.assertTrue(torch.equal(mask.sum(dim=(-2, -1)), torch.full((2, 3), 15)))
        self.assertTrue(mask.any(dim=-1).all())

    def test_all_heads_global_redistributes_budget_between_heads(self):
        probabilities = torch.tensor(
            [
                [
                    [[9.0, 8.0, 7.0, 6.0], [5.0, 4.0, 3.0, 2.0]],
                    [[1.0, 0.0, -1.0, -2.0], [0.5, -0.5, -1.5, -2.5]],
                ]
            ]
        )
        per_head = build_patch_block_mask_with_keep_count(
            probabilities, keep_count=2, selection_scope="head_global"
        )
        per_head_pure = build_patch_block_mask_with_keep_count(
            probabilities, keep_count=2, selection_scope="head_global_pure"
        )
        all_heads = build_patch_block_mask_with_keep_count(
            probabilities, keep_count=2, selection_scope="all_heads_global"
        )
        self.assertTrue(torch.equal(per_head.sum(dim=(-2, -1)), torch.tensor([[4, 4]])))
        self.assertTrue(torch.equal(per_head_pure.sum(dim=(-2, -1)), torch.tensor([[4, 4]])))
        expected_per_head_pure = torch.tensor(
            [
                [
                    [[True, True, True, True], [False, False, False, False]],
                    [[True, True, False, False], [True, True, False, False]],
                ]
            ]
        )
        self.assertTrue(torch.equal(per_head_pure, expected_per_head_pure))
        self.assertTrue(torch.equal(all_heads.sum(dim=(-2, -1)), torch.tensor([[8, 0]])))
        expected = torch.tensor(
            [
                [
                    [[True, True, True, True], [True, True, True, True]],
                    [[False, False, False, False], [False, False, False, False]],
                ]
            ]
        )
        self.assertTrue(torch.equal(all_heads, expected))
        self.assertEqual(int(all_heads.sum()), int(per_head.sum()))

    def test_all_heads_global_budget_is_exact_for_every_batch(self):
        probabilities = torch.rand(2, 3, 5, 7)
        mask = build_patch_block_mask_with_keep_count(
            probabilities, keep_count=3, selection_scope="all_heads_global"
        )
        self.assertTrue(torch.equal(mask.sum(dim=(-3, -2, -1)), torch.full((2,), 45)))

    def test_all_heads_global_safe_redistributes_without_empty_rows(self):
        probabilities = torch.tensor(
            [
                [
                    [[9.0, 8.0, 7.0, 6.0], [5.0, 4.0, 3.0, 2.0]],
                    [[1.0, 0.0, -1.0, -2.0], [0.5, -0.5, -1.5, -2.5]],
                ]
            ]
        )
        mask = build_patch_block_mask_with_keep_count(
            probabilities, keep_count=2, selection_scope="all_heads_global_safe"
        )
        self.assertTrue(torch.equal(mask.sum(dim=(-2, -1)), torch.tensor([[6, 2]])))
        self.assertEqual(int(mask.sum()), 8)
        self.assertTrue(mask.any(dim=-1).all())

    def test_threshold_safe_matches_legacy_for_unique_scores(self):
        probabilities = torch.arange(2 * 3 * 5 * 7, dtype=torch.float32).reshape(
            2, 3, 5, 7
        )
        probabilities = probabilities * 0.001 + torch.rand_like(probabilities) * 1e-6
        legacy = build_patch_block_mask_with_keep_count(
            probabilities,
            keep_count=3,
            selection_scope="all_heads_global_safe",
            global_topk_impl="legacy",
        )
        threshold = build_patch_block_mask_with_keep_count(
            probabilities,
            keep_count=3,
            selection_scope="all_heads_global_safe",
            global_topk_impl="threshold_safe",
        )
        self.assertTrue(torch.equal(threshold, legacy))

    def test_threshold_safe_is_exact_and_row_safe_with_ties(self):
        probabilities = torch.ones(2, 3, 5, 7)
        threshold = build_patch_block_mask_with_keep_count(
            probabilities,
            keep_count=3,
            selection_scope="all_heads_global_safe",
            global_topk_impl="threshold_safe",
        )
        self.assertTrue(
            torch.equal(
                threshold.sum(dim=(-3, -2, -1)),
                torch.full((2,), 3 * 5 * 3),
            )
        )
        self.assertTrue(threshold.any(dim=-1).all())

    def test_threshold_safe_forces_low_row_max(self):
        probabilities = torch.tensor(
            [[[[100.0, 99.0, 98.0, 97.0], [0.4, 0.3, 0.2, 0.1]]]]
        )
        threshold = build_patch_block_mask_with_keep_count(
            probabilities,
            keep_count=2,
            selection_scope="all_heads_global_safe",
            global_topk_impl="threshold_safe",
        )
        self.assertEqual(int(threshold.sum()), 4)
        self.assertTrue(threshold.any(dim=-1).all())
        self.assertTrue(threshold[0, 0, 1, 0])

    def test_all_heads_global_safe_rejects_budget_below_row_count(self):
        probabilities = torch.rand(1, 2, 3, 4)
        with self.assertRaises(ValueError):
            build_patch_block_mask_with_keep_count(
                probabilities,
                keep_count=0,
                selection_scope="all_heads_global_safe",
            )

    def test_dual_head_global_uses_exact_total_budget(self):
        average = torch.rand(2, 2, 4, 6)
        maximum = torch.rand(2, 2, 4, 6)
        mask = build_dual_patch_block_mask(
            average,
            maximum,
            mode="dual_budget",
            keep_count=2,
            selection_scope="head_global",
        )
        self.assertTrue(torch.equal(mask.sum(dim=(-2, -1)), torch.full((2, 2), 8)))
        self.assertTrue(mask.any(dim=-1).all())

    def test_dual_all_heads_global_uses_exact_total_budget(self):
        average = torch.rand(2, 3, 4, 6)
        maximum = torch.rand(2, 3, 4, 6)
        mask = build_dual_patch_block_mask(
            average,
            maximum,
            mode="dual_budget",
            keep_count=2,
            selection_scope="all_heads_global",
        )
        self.assertTrue(torch.equal(mask.sum(dim=(-3, -2, -1)), torch.full((2,), 24)))

    def test_dual_all_heads_global_safe_is_exact_and_has_no_empty_rows(self):
        average = torch.rand(2, 3, 4, 6)
        maximum = torch.rand(2, 3, 4, 6)
        mask = build_dual_patch_block_mask(
            average,
            maximum,
            mode="dual_budget",
            keep_count=2,
            selection_scope="all_heads_global_safe",
        )
        self.assertTrue(torch.equal(mask.sum(dim=(-3, -2, -1)), torch.full((2,), 24)))
        self.assertTrue(mask.any(dim=-1).all())

    def test_all_heads_total_keep_preserves_nondivisible_budget(self):
        probabilities = torch.rand(2, 3, 4, 7)
        mask = build_patch_block_mask_with_total_keep(
            probabilities,
            total_keep=29,
            selection_scope="all_heads_global_safe",
        )
        self.assertTrue(torch.equal(mask.sum(dim=(-3, -2, -1)), torch.full((2,), 29)))
        self.assertTrue(mask.any(dim=-1).all())

    def test_dual_total_keep_preserves_nondivisible_budget(self):
        average = torch.rand(2, 3, 4, 7)
        maximum = torch.rand(2, 3, 4, 7)
        mask = build_dual_patch_block_mask_with_total_keep(
            average,
            maximum,
            total_keep=31,
            selection_scope="all_heads_global_safe",
        )
        self.assertTrue(torch.equal(mask.sum(dim=(-3, -2, -1)), torch.full((2,), 31)))
        self.assertTrue(mask.any(dim=-1).all())

    def test_cdf_selects_enough_blocks_to_reach_threshold(self):
        probabilities = torch.tensor([[[[0.4, 0.3, 0.2, 0.1]]]])
        mask = build_patch_block_mask(probabilities, sparse_ratio=None, cdf_threshold=0.65)
        self.assertTrue(torch.equal(mask, torch.tensor([[[[True, True, False, False]]]])))

    def test_ratio_and_cdf_use_the_larger_selection(self):
        probabilities = torch.tensor([[[[0.4, 0.3, 0.2, 0.1]]]])
        mask = build_patch_block_mask(probabilities, sparse_ratio=0.25, cdf_threshold=0.5)
        self.assertEqual(int(mask.sum()), 3)

    def test_special_blocks_are_forced_and_capture_replays_exact_mask(self):
        query = torch.randn(1, 2, 256, 64)
        key = torch.randn(1, 2, 276, 64)
        probabilities = torch.tensor([0.4, 0.3, 0.2, 0.1]).repeat(1, 2, 2, 1)
        runtime = SparseAttentionRuntime(mask_mode="capture")
        captured = resolve_block_mask(
            query,
            key,
            probabilities,
            layer_id=3,
            runtime=runtime,
            sparse_ratio=0.5,
            cdf_threshold=None,
            patch_key_len=256,
        )
        self.assertEqual(tuple(captured.shape), (1, 2, 2, 5))
        self.assertTrue(captured[..., 4].all())
        self.assertTrue(torch.equal(runtime.block_masks[3], captured))

        runtime.set_mask_mode("replay")
        replayed = resolve_block_mask(
            query,
            key,
            None,
            layer_id=3,
            runtime=runtime,
            sparse_ratio=0.9,
            cdf_threshold=None,
            patch_key_len=256,
        )
        self.assertTrue(torch.equal(replayed, captured))

    def test_hierarchical_pool_values_and_tail(self):
        values = torch.arange(1, 6, dtype=torch.float32).view(1, 1, -1)
        max_avg = hierarchical_pool1d(values, final_block_size=4, subblocks=2, mode="max_avg")
        avg_max = hierarchical_pool1d(values, final_block_size=4, subblocks=2, mode="avg_max")
        torch.testing.assert_close(max_avg, torch.tensor([[[3.0, 5.0]]]))
        torch.testing.assert_close(avg_max, torch.tensor([[[3.5, 5.0]]]))

    def test_hierarchical_selector_shape_and_normalization(self):
        query = torch.randn(1, 2, 257, 64)
        key = torch.randn(1, 2, 130, 64)
        for mode in ("max_avg", "avg_max"):
            probabilities = predict_block_probabilities(query, key, pool_mode=mode)
            self.assertEqual(tuple(probabilities.shape), (1, 2, 3, 3))
            torch.testing.assert_close(
                probabilities.sum(dim=-1),
                torch.ones(1, 2, 3),
                rtol=1e-5,
                atol=1e-6,
            )

    def test_selector_shape(self):
        query = torch.randn(1, 2, 257, 64)
        key = torch.randn(1, 2, 130, 64)
        probabilities = predict_block_probabilities(query, key)
        self.assertEqual(tuple(probabilities.shape), (1, 2, 3, 3))
        torch.testing.assert_close(
            probabilities.sum(dim=-1), torch.ones(1, 2, 3), rtol=1e-5, atol=1e-6
        )

    def test_dual_selector_shape_and_normalization(self):
        query = torch.randn(1, 2, 257, 64)
        key = torch.randn(1, 2, 130, 64)
        average, maximum = predict_dual_block_probabilities(query, key)
        self.assertEqual(tuple(average.shape), (1, 2, 3, 3))
        self.assertEqual(tuple(maximum.shape), (1, 2, 3, 3))
        torch.testing.assert_close(average.sum(-1), torch.ones(1, 2, 3))
        torch.testing.assert_close(maximum.sum(-1), torch.ones(1, 2, 3))
        for secondary_mode in ("max_avg", "avg_max"):
            average, secondary = predict_dual_block_probabilities(
                query, key, secondary_pool_mode=secondary_mode
            )
            self.assertEqual(tuple(secondary.shape), tuple(average.shape))
            torch.testing.assert_close(secondary.sum(-1), torch.ones(1, 2, 3))

    def test_dual_set_operations_and_exact_budget(self):
        average = torch.tensor([[[[0.9, 0.8, 0.2, 0.1]]]])
        maximum = torch.tensor([[[[0.1, 0.8, 0.9, 0.2]]]])
        intersection = build_dual_patch_block_mask(
            average, maximum, mode="dual_intersection", keep_count=2
        )
        union = build_dual_patch_block_mask(average, maximum, mode="dual_union", keep_count=2)
        budgeted = build_dual_patch_block_mask(average, maximum, mode="dual_budget", keep_count=2)
        expected_intersection = torch.tensor([[[[False, True, False, False]]]])
        expected_union = torch.tensor([[[[True, True, True, False]]]])
        self.assertTrue(torch.equal(intersection, expected_intersection))
        self.assertTrue(torch.equal(union, expected_union))
        self.assertEqual(int(budgeted.sum()), 2)
        self.assertTrue(bool(budgeted[..., 1]))

    def test_hierarchical_dual_aliases_resolve_exact_budget(self):
        query = torch.randn(1, 1, 256, 64)
        key = torch.randn(1, 1, 256, 64)
        primary = torch.tensor([[[[0.4, 0.3, 0.2, 0.1], [0.1, 0.2, 0.3, 0.4]]]])
        secondary = torch.tensor([[[[0.1, 0.3, 0.4, 0.2], [0.4, 0.2, 0.1, 0.3]]]])
        for mode in ("dual_avg_max_avg", "dual_avg_avg_max"):
            mask = resolve_block_mask(
                query,
                key,
                primary,
                layer_id=0,
                runtime=SparseAttentionRuntime(),
                sparse_ratio=0.5,
                cdf_threshold=None,
                patch_key_len=256,
                secondary_probabilities=secondary,
                pool_mode=mode,
            )
            self.assertEqual(tuple(mask.shape), (1, 1, 2, 4))
            self.assertTrue(torch.equal(mask.sum(dim=-1), torch.full((1, 1, 2), 2)))

    def test_task_policy_only_resolves_dual_disagreement(self):
        average = torch.tensor([[[[0.9, 0.1]]]])
        maximum = torch.tensor([[[[0.1, 0.9]]]])
        same_frame = torch.tensor([[[[True, False]]]])
        camera = build_dual_patch_block_mask(
            average,
            maximum,
            mode="dual_budget",
            keep_count=1,
            same_frame=same_frame,
            task_policy="camera",
        )
        point = build_dual_patch_block_mask(
            average,
            maximum,
            mode="dual_budget",
            keep_count=1,
            same_frame=same_frame,
            task_policy="point",
        )
        self.assertTrue(torch.equal(camera, torch.tensor([[[[False, True]]]])))
        self.assertTrue(torch.equal(point, torch.tensor([[[[True, False]]]])))

    def test_same_frame_relation_uses_current_1d_block_midpoints(self):
        relation = build_same_frame_relation(
            query_blocks=2,
            key_blocks=4,
            frames=2,
            patches_per_frame=128,
            q_block_size=128,
            k_block_size=64,
            device=torch.device("cpu"),
        )
        expected = torch.tensor([[[[True, True, False, False], [False, False, True, True]]]])
        self.assertTrue(torch.equal(relation, expected))

    def test_enable_disable_does_not_replace_aggregator_forward(self):
        attention = Attention(dim=64, num_heads=1, rope=None)
        aggregator = SimpleNamespace(
            global_blocks=[SimpleNamespace(attn=attention)],
            forward=lambda images: images,
        )
        original_aggregator_forward = aggregator.forward
        original_attention_forward = attention.forward.__func__
        runtime = enable_sparse_global_attention(
            aggregator, SparseAttentionConfig(sparse_ratio=0.5)
        )
        self.assertIs(aggregator.forward, original_aggregator_forward)
        self.assertIs(aggregator.sparse_attention_runtime, runtime)
        self.assertIsNot(attention.forward.__func__, original_attention_forward)

        disable_sparse_global_attention(aggregator)
        self.assertIs(attention.forward.__func__, original_attention_forward)
        self.assertFalse(hasattr(aggregator, "sparse_attention_runtime"))

    def test_invalid_config_fails_early(self):
        self.assertEqual(SparseAttentionConfig().global_topk_impl, "legacy")
        self.assertFalse(SparseAttentionConfig().reuse_backend_workspaces)
        self.assertEqual(SparseAttentionConfig().evg_route_cache_mode, "legacy")
        self.assertFalse(SparseAttentionConfig().optimize_attention_glue)
        self.assertIsNone(SparseAttentionConfig().dynamic_selector_profile)
        with self.assertRaises(ValueError):
            SparseAttentionConfig(sparse_ratio=None, cdf_threshold=None)
        with self.assertRaises(ValueError):
            SparseAttentionConfig(sparse_ratio=1.1)
        with self.assertRaises(ValueError):
            SparseAttentionConfig(sparse_ratio=0.5, pool_mode="avg", task_policy="camera")
        with self.assertRaises(ValueError):
            SparseAttentionConfig(
                sparse_ratio=0.5,
                dynamic_selector_profile="frozen.json",
                pool_mode="avg",
                selection_scope="all_heads_global_safe",
            )
        with self.assertRaises(ValueError):
            SparseAttentionConfig(
                sparse_ratio=0.5,
                dynamic_selector_profile="frozen.json",
                pool_mode="dual_budget",
                selection_scope="row",
            )
        with self.assertRaises(ValueError):
            SparseAttentionConfig(
                sparse_ratio=0.5, cdf_threshold=0.5, selection_scope="head_global"
            )
        with self.assertRaises(ValueError):
            SparseAttentionConfig(
                sparse_ratio=0.5,
                cdf_threshold=0.5,
                selection_scope="all_heads_global",
            )
        with self.assertRaises(ValueError):
            SparseAttentionConfig(global_topk_impl="threshold_safe")
        with self.assertRaises(ValueError):
            SparseAttentionConfig(evg_route_cache_mode="unknown")
        optimized = SparseAttentionConfig(
            selection_scope="all_heads_global_safe",
            global_topk_impl="threshold_safe",
            reuse_backend_workspaces=True,
            evg_route_cache_mode="replay_only",
            optimize_attention_glue=True,
        )
        self.assertEqual(optimized.global_topk_impl, "threshold_safe")
        self.assertTrue(optimized.reuse_backend_workspaces)
        self.assertTrue(optimized.optimize_attention_glue)
        self.assertEqual(
            SparseAttentionConfig(sparse_ratio=0.5, selection_scope="head_global").selection_scope,
            "head_global",
        )
        self.assertEqual(
            SparseAttentionConfig(
                sparse_ratio=0.5, selection_scope="head_global_pure"
            ).selection_scope,
            "head_global_pure",
        )
        self.assertEqual(
            SparseAttentionConfig(
                sparse_ratio=0.5, selection_scope="all_heads_global"
            ).selection_scope,
            "all_heads_global",
        )
        self.assertEqual(
            SparseAttentionConfig(
                sparse_ratio=0.5, selection_scope="all_heads_global_safe"
            ).selection_scope,
            "all_heads_global_safe",
        )
        for mode in (
            "max_avg",
            "avg_max",
            "dual_avg_max_avg",
            "dual_avg_avg_max",
        ):
            self.assertEqual(
                SparseAttentionConfig(sparse_ratio=0.5, pool_mode=mode).pool_mode, mode
            )


if __name__ == "__main__":
    unittest.main()
