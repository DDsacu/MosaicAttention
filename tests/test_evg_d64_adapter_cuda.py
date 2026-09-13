from __future__ import annotations

import math
import os
import unittest

import torch
import torch.nn.functional as F

from sparse_vggt.backends import run_sparse_backend
from sparse_vggt.backends.evg_d64 import (
    block_mask_to_absolute_route,
    pad_qkv_for_evg,
)
from sparse_vggt.runtime import SparseAttentionRuntime


def _ready() -> bool:
    return (
        bool(os.environ.get("SPARSEVGGT_EVG_ROOT"))
        and torch.cuda.is_available()
        and torch.cuda.get_device_capability() == (8, 9)
    )


@unittest.skipUnless(_ready(), "EVG D64 worktree and an SM89 GPU are required")
class EVGD64AdapterCudaTests(unittest.TestCase):
    def setUp(self) -> None:
        torch.manual_seed(20260827)
        self.query = torch.randn(
            1, 2, 256, 64, device="cuda", dtype=torch.float16
        ) / 4
        self.key = torch.randn(
            1, 2, 261, 64, device="cuda", dtype=torch.float16
        ) / 4
        self.value = torch.randn_like(self.key) / 4
        self.mask = torch.ones(
            1, 2, 2, math.ceil(261 / 64), device="cuda", dtype=torch.bool
        )
        self.reference = F.scaled_dot_product_attention(
            self.query, self.key, self.value
        )

    def _run_and_measure(self, backend: str) -> tuple[float, float]:
        runtime = SparseAttentionRuntime(backend=backend)
        output = run_sparse_backend(
            self.query,
            self.key,
            self.value,
            self.mask,
            backend=backend,
            layer_id=0,
            runtime=runtime,
        )
        torch.cuda.synchronize()
        rel_l2 = float(
            torch.linalg.vector_norm((output - self.reference).float())
            / torch.linalg.vector_norm(self.reference.float())
        )
        cosine = float(
            F.cosine_similarity(
                output.float().flatten(), self.reference.float().flatten(), dim=0
            )
        )
        self.assertTrue(torch.isfinite(output).all())
        return rel_l2, cosine

    def test_full_mask_numerical_gate(self) -> None:
        limits = {
            "evg_d64_fp16_sparse": 0.003,
            "evg_d64_int8_fp8_sparse": 0.10,
            "evg_d64_mixed_sparse": 0.10,
        }
        for backend, limit in limits.items():
            with self.subTest(backend=backend):
                rel_l2, cosine = self._run_and_measure(backend)
                self.assertLess(rel_l2, limit)
                self.assertGreater(cosine, 0.99)

    def test_cuda_route_compaction_matches_selected_ids(self) -> None:
        mask = torch.tensor(
            [[[[True, False, True, False, True], [False, True, False, True, False]]]],
            device="cuda",
            dtype=torch.bool,
        )
        route, counts = block_mask_to_absolute_route(mask)
        torch.cuda.synchronize()
        self.assertEqual(counts.cpu().tolist(), [[[3, 2]]])
        self.assertEqual(route[0, 0, 0, :3].cpu().tolist(), [0, 2, 4])
        self.assertEqual(route[0, 0, 1, :2].cpu().tolist(), [1, 3])

    def test_fused_padding_reuses_workspace_and_zeroes_tail(self) -> None:
        runtime = SparseAttentionRuntime(backend="evg_d64_fp16_sparse")
        first = pad_qkv_for_evg(
            self.query, self.key, self.value, runtime=runtime
        )
        second = pad_qkv_for_evg(
            self.query, self.key, self.value, runtime=runtime
        )
        torch.cuda.synchronize()
        for lhs, rhs in zip(first[:3], second[:3]):
            self.assertEqual(lhs.data_ptr(), rhs.data_ptr())
        self.assertTrue(torch.equal(second[0][..., :256, :], self.query))
        self.assertTrue(torch.equal(second[1][..., :261, :], self.key))
        self.assertTrue(torch.equal(second[2][..., :261, :], self.value))
        self.assertTrue((second[1][..., 261:, :] == 0).all())
        self.assertTrue((second[2][..., 261:, :] == 0).all())

    def test_padding_workspace_cache_is_bounded_across_shapes(self) -> None:
        runtime = SparseAttentionRuntime(backend="evg_d64_fp16_sparse")
        first = pad_qkv_for_evg(
            self.query, self.key, self.value, runtime=runtime
        )
        query = torch.randn(1, 2, 257, 64, device="cuda", dtype=torch.float16)
        key = torch.randn(1, 2, 300, 64, device="cuda", dtype=torch.float16)
        value = torch.randn_like(key)
        second = pad_qkv_for_evg(query, key, value, runtime=runtime)
        self.assertEqual(len(runtime.evg_padded_workspaces), 1)
        self.assertNotEqual(first[0].data_ptr(), second[0].data_ptr())
        third = pad_qkv_for_evg(query, key, value, runtime=runtime)
        self.assertEqual(second[0].data_ptr(), third[0].data_ptr())

    def test_fp8_quant_workspace_is_reused_and_values_are_recomputed(self) -> None:
        runtime = SparseAttentionRuntime(backend="evg_d64_int8_fp8_sparse")
        first_output = run_sparse_backend(
            self.query,
            self.key,
            self.value,
            self.mask,
            backend=runtime.backend,
            layer_id=0,
            runtime=runtime,
        )
        self.assertEqual(len(runtime.evg_quant_workspaces), 1)
        workspace = next(iter(runtime.evg_quant_workspaces.values()))
        pointers = tuple(
            getattr(workspace, name).data_ptr()
            for name in (
                "q8",
                "k8",
                "v8",
                "q_scale",
                "k_scale",
                "v_scale",
                "permuted_v",
            )
        )
        first_q8 = workspace.q8.clone()
        changed_query = self.query.clone()
        changed_query[..., 0, 0] += 1.0
        second_output = run_sparse_backend(
            changed_query,
            self.key * 0.75,
            self.value * 1.25,
            self.mask,
            backend=runtime.backend,
            layer_id=1,
            runtime=runtime,
        )
        torch.cuda.synchronize()
        workspace2 = next(iter(runtime.evg_quant_workspaces.values()))
        pointers2 = tuple(
            getattr(workspace2, name).data_ptr()
            for name in (
                "q8",
                "k8",
                "v8",
                "q_scale",
                "k_scale",
                "v_scale",
                "permuted_v",
            )
        )
        self.assertEqual(pointers, pointers2)
        self.assertFalse(torch.equal(first_q8, workspace2.q8))
        self.assertFalse(torch.equal(first_output, second_output))
        # The pure FP8 path pads while quantizing and does not materialize a
        # second FP16 Q/K/V workspace.
        self.assertEqual(len(runtime.evg_padded_workspaces), 0)

    def test_quant_workspace_cache_is_bounded_across_shapes(self) -> None:
        runtime = SparseAttentionRuntime(backend="evg_d64_int8_fp8_sparse")
        run_sparse_backend(
            self.query,
            self.key,
            self.value,
            self.mask,
            backend=runtime.backend,
            layer_id=0,
            runtime=runtime,
        )
        first = next(iter(runtime.evg_quant_workspaces.values()))
        query = torch.randn(1, 2, 257, 64, device="cuda", dtype=torch.float16)
        key = torch.randn(1, 2, 300, 64, device="cuda", dtype=torch.float16)
        value = torch.randn_like(key)
        mask = torch.ones(
            1,
            2,
            math.ceil(257 / 128),
            math.ceil(300 / 64),
            device="cuda",
            dtype=torch.bool,
        )
        run_sparse_backend(
            query,
            key,
            value,
            mask,
            backend=runtime.backend,
            layer_id=1,
            runtime=runtime,
        )
        self.assertEqual(len(runtime.evg_quant_workspaces), 1)
        second = next(iter(runtime.evg_quant_workspaces.values()))
        self.assertNotEqual(first.q8.data_ptr(), second.q8.data_ptr())

    def test_profile_has_uniform_backend_boundaries(self) -> None:
        runtime = SparseAttentionRuntime(
            backend="evg_d64_int8_fp8_sparse", profile=True
        )
        run_sparse_backend(
            self.query,
            self.key,
            self.value,
            self.mask,
            backend=runtime.backend,
            layer_id=0,
            runtime=runtime,
        )
        stages = {row["stage"] for row in runtime.resolve_profile()}
        self.assertTrue(
            {
                "backend_pad",
                "backend_route",
                "backend_quant",
                "backend_native",
                "attention_kernel",
                "backend_total",
            }.issubset(stages)
        )


if __name__ == "__main__":
    unittest.main()
