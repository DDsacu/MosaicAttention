from __future__ import annotations

import math
import unittest

import torch
import torch.nn.functional as F

from sparse_vggt.anemoi_selector import (
    predict_anemoi_block_probabilities,
    predict_anemoi_dual_block_probabilities,
)
from sparse_vggt.config import SparseAttentionConfig
from sparse_vggt.selector import predict_block_probabilities


def _reference_native(
    q_pool: torch.Tensor,
    k_pool: torch.Tensor,
    q_max_pool: torch.Tensor | None = None,
    k_max_pool: torch.Tensor | None = None,
    maxpool_weight: float = 0.0,
) -> torch.Tensor:
    def probability(query: torch.Tensor, key: torch.Tensor) -> torch.Tensor:
        return torch.softmax(
            torch.matmul(query.float(), key.float().transpose(-1, -2))
            / math.sqrt(query.size(-1)),
            dim=-1,
        ).half()

    mean = probability(q_pool, k_pool)
    if maxpool_weight == 0.0:
        return mean
    assert q_max_pool is not None and k_max_pool is not None
    maximum = probability(q_max_pool, k_max_pool)
    return (
        (1.0 - maxpool_weight) * mean.float()
        + maxpool_weight * maximum.float()
    ).half()


class AnemoiSelectorTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(7)
        self.query = torch.randn((1, 2, 257, 64))
        self.key = torch.randn((1, 2, 199, 64))

    def test_default_configuration_preserves_torch_backend(self) -> None:
        config = SparseAttentionConfig()
        self.assertEqual(config.draft_score_backend, "torch")
        self.assertEqual(config.pool_mode, "avg")

    def test_anemoi_configuration_is_strictly_opt_in(self) -> None:
        config = SparseAttentionConfig(
            pool_mode="anemoi_blend",
            draft_score_backend="anemoi_sm89",
            anemoi_maxpool_weight=0.25,
        )
        self.assertEqual(config.anemoi_maxpool_weight, 0.25)
        with self.assertRaisesRegex(ValueError, "requires draft_score_backend"):
            SparseAttentionConfig(pool_mode="anemoi_blend")
        with self.assertRaisesRegex(ValueError, "maxpool_weight"):
            SparseAttentionConfig(
                draft_score_backend="anemoi_sm89",
                anemoi_maxpool_weight=1.1,
            )

    def test_rectangular_avg_and_max_match_existing_selector(self) -> None:
        for mode in ("avg", "max"):
            with self.subTest(mode=mode):
                expected = predict_block_probabilities(
                    self.query,
                    self.key,
                    q_block_size=128,
                    k_block_size=64,
                    pool_mode=mode,
                )
                actual = predict_anemoi_block_probabilities(
                    self.query,
                    self.key,
                    q_block_size=128,
                    k_block_size=64,
                    mode=mode,
                    operation=_reference_native,
                )
                self.assertEqual(actual.shape, (1, 2, 3, 4))
                torch.testing.assert_close(actual.float(), expected, atol=8e-4, rtol=8e-4)

    def test_dual_maps_and_probability_blend_share_descriptors(self) -> None:
        average, maximum = predict_anemoi_dual_block_probabilities(
            self.query,
            self.key,
            operation=_reference_native,
        )
        weight = 0.3
        fused = predict_anemoi_block_probabilities(
            self.query,
            self.key,
            mode="anemoi_blend",
            maxpool_weight=weight,
            operation=_reference_native,
        )
        expected = (
            (1.0 - weight) * average.float() + weight * maximum.float()
        ).half()
        torch.testing.assert_close(fused, expected, atol=0, rtol=0)

    def test_p1_fused_pool_matches_p0_and_reads_both_branches_once(self) -> None:
        calls: list[bool] = []

        def fake_pool(query, key, *, has_maxpool=False):
            calls.append(has_maxpool)

            def pool(tensor, block, maximum):
                channels = tensor.flatten(0, 1).transpose(1, 2)
                operation = F.max_pool1d if maximum else F.avg_pool1d
                pooled = operation(channels, kernel_size=block, ceil_mode=True)
                return (
                    pooled.transpose(1, 2)
                    .reshape(tensor.shape[0], tensor.shape[1], -1, tensor.shape[-1])
                    .half()
                )

            q_mean = pool(query, 128, False)
            k_mean = pool(key, 64, False)
            if not has_maxpool:
                empty = torch.empty(0, dtype=torch.float16)
                return q_mean, k_mean, empty, empty
            return q_mean, k_mean, pool(query, 128, True), pool(key, 64, True)

        p0 = predict_anemoi_dual_block_probabilities(
            self.query, self.key, operation=_reference_native
        )
        p1 = predict_anemoi_dual_block_probabilities(
            self.query,
            self.key,
            operation=_reference_native,
            fused_pool=True,
            pool_operation=fake_pool,
        )
        self.assertEqual(calls, [True])
        torch.testing.assert_close(p1[0], p0[0], atol=0, rtol=0)
        torch.testing.assert_close(p1[1], p0[1], atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
