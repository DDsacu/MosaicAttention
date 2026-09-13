from __future__ import annotations

import unittest
from unittest.mock import patch

import torch

from sparse_vggt.backends.evg_d64 import (
    block_mask_to_absolute_route,
    pad_qkv_for_evg,
    resolve_absolute_route,
)
from sparse_vggt.backends import run_sparse_backend
from sparse_vggt.config import SparseAttentionConfig
from sparse_vggt.runtime import (
    ALL_SPARSE_BACKENDS,
    EXPERIMENTAL_SPARSE_BACKENDS,
    SPARSE_BACKENDS,
    SparseAttentionRuntime,
)


class EVGD64AdapterTests(unittest.TestCase):
    def test_stable_backend_tuple_is_unchanged(self) -> None:
        self.assertEqual(
            SPARSE_BACKENDS,
            ("fp16_sparse", "int8_fp16_sparse", "int8_fp8_sparse"),
        )
        self.assertEqual(
            EXPERIMENTAL_SPARSE_BACKENDS,
            (
                "evg_d64_fp16_sparse",
                "evg_d64_int8_fp8_sparse",
                "evg_d64_mixed_sparse",
            ),
        )
        self.assertEqual(ALL_SPARSE_BACKENDS, SPARSE_BACKENDS + EXPERIMENTAL_SPARSE_BACKENDS)

    def test_experimental_backend_is_explicitly_accepted(self) -> None:
        config = SparseAttentionConfig(backend="evg_d64_fp16_sparse")
        runtime = SparseAttentionRuntime(backend=config.backend)
        self.assertEqual(runtime.backend, "evg_d64_fp16_sparse")

    def test_binary_mask_compacts_absolute_ids_without_changing_budget(self) -> None:
        mask = torch.tensor(
            [[[[True, False, True, False], [False, True, False, True]]]],
            dtype=torch.bool,
        )
        route, counts = block_mask_to_absolute_route(mask)
        self.assertEqual(route.dtype, torch.int32)
        self.assertEqual(counts.tolist(), [[[2, 2]]])
        self.assertEqual(route[0, 0, 0, :2].tolist(), [0, 2])
        self.assertEqual(route[0, 0, 1, :2].tolist(), [1, 3])

    def test_empty_route_row_is_rejected(self) -> None:
        mask = torch.tensor([[[[True, False], [False, False]]]], dtype=torch.bool)
        with self.assertRaisesRegex(ValueError, "at least one selected"):
            block_mask_to_absolute_route(mask)

    def test_identical_replay_mask_reuses_compact_route(self) -> None:
        mask = torch.tensor(
            [[[[True, False, True], [False, True, True]]]], dtype=torch.bool
        )
        runtime = SparseAttentionRuntime(backend="evg_d64_fp16_sparse")
        first_route, first_counts = resolve_absolute_route(
            mask, layer_id=4, runtime=runtime
        )
        second_route, second_counts = resolve_absolute_route(
            mask, layer_id=4, runtime=runtime
        )
        self.assertIs(first_route, second_route)
        self.assertIs(first_counts, second_counts)

        replacement = mask.clone()
        third_route, third_counts = resolve_absolute_route(
            replacement, layer_id=4, runtime=runtime
        )
        self.assertIsNot(first_route, third_route)
        self.assertTrue(torch.equal(first_route, third_route))
        self.assertTrue(torch.equal(first_counts, third_counts))

    def test_replay_only_cache_does_not_retain_fresh_compute_routes(self) -> None:
        mask = torch.tensor(
            [[[[True, False, True], [False, True, True]]]], dtype=torch.bool
        )
        runtime = SparseAttentionRuntime(
            backend="evg_d64_fp16_sparse",
            mask_mode="compute",
            evg_route_cache_mode="replay_only",
        )
        first_route, first_counts = resolve_absolute_route(
            mask, layer_id=4, runtime=runtime
        )
        second_route, second_counts = resolve_absolute_route(
            mask, layer_id=4, runtime=runtime
        )
        self.assertIsNot(first_route, second_route)
        self.assertIsNot(first_counts, second_counts)
        self.assertEqual(runtime.evg_routes, {})
        self.assertTrue(torch.equal(first_route, second_route))
        self.assertTrue(torch.equal(first_counts, second_counts))

    def test_replay_only_cache_reuses_replayed_route(self) -> None:
        mask = torch.tensor(
            [[[[True, False, True], [False, True, True]]]], dtype=torch.bool
        )
        runtime = SparseAttentionRuntime(
            backend="evg_d64_fp16_sparse",
            mask_mode="replay",
            evg_route_cache_mode="replay_only",
        )
        first_route, first_counts = resolve_absolute_route(
            mask, layer_id=4, runtime=runtime
        )
        second_route, second_counts = resolve_absolute_route(
            mask, layer_id=4, runtime=runtime
        )
        self.assertIs(first_route, second_route)
        self.assertIs(first_counts, second_counts)
        self.assertEqual(len(runtime.evg_routes), 1)

    def test_tail_padding_preserves_q128_k64_contract_and_valid_k(self) -> None:
        query = torch.randn(2, 4, 257, 64, dtype=torch.float16)
        key = torch.randn(2, 4, 261, 64, dtype=torch.float16)
        value = torch.randn_like(key)
        padded_q, padded_k, padded_v, valid_k, original_q = pad_qkv_for_evg(
            query, key, value
        )
        self.assertEqual(padded_q.shape, (2, 4, 384, 64))
        self.assertEqual(padded_k.shape, (2, 4, 320, 64))
        self.assertEqual(padded_v.shape, padded_k.shape)
        self.assertEqual(original_q, 257)
        self.assertEqual(valid_k.shape, (2, 5))
        self.assertEqual(valid_k[0].tolist(), [64, 64, 64, 64, 5])
        self.assertTrue((padded_q[..., 257:, :] == 0).all())
        self.assertTrue((padded_k[..., 261:, :] == 0).all())

    def test_mixed_fraction_range_is_validated(self) -> None:
        with self.assertRaisesRegex(ValueError, "evg_fp16_fraction"):
            SparseAttentionConfig(evg_fp16_fraction=1.01)

    def test_ragged_valid_counts_reach_the_int8_fp8_backend(self) -> None:
        query = torch.zeros(1, 2, 256, 64, dtype=torch.float16)
        key = torch.zeros(1, 2, 320, 64, dtype=torch.float16)
        counts = torch.tensor([[64, 53, 64, 17, 10]], dtype=torch.int32)
        mask = torch.ones(1, 2, 2, 5, dtype=torch.bool)
        runtime = SparseAttentionRuntime(backend="evg_d64_int8_fp8_sparse")
        with patch(
            "sparse_vggt.backends.evg_d64.run", return_value=torch.zeros_like(query)
        ) as native:
            run_sparse_backend(
                query,
                key,
                key,
                mask,
                backend=runtime.backend,
                layer_id=12,
                runtime=runtime,
                query_valid_mask=torch.ones(256, dtype=torch.bool),
                key_valid_mask=torch.ones(320, dtype=torch.bool),
                key_valid_counts=counts,
            )
        self.assertIs(native.call_args.kwargs["valid_k_counts"], counts)


if __name__ == "__main__":
    unittest.main()
