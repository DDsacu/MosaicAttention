import math
import unittest

import torch
import torch.nn.functional as F

from sparse_vggt.backends import run_sparse_backend
from sparse_vggt.backends.sparge import quantize_value_fp8
from sparse_vggt.runtime import SPARSE_BACKENDS, SparseAttentionRuntime
from sparse_vggt.spatial_layout import build_hybrid_spatial_layout


def _has_sm89_cuda() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 9)


@unittest.skipUnless(_has_sm89_cuda(), "mixed-precision tests require an SM89 CUDA GPU")
class SparseBackendCudaTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)

    def test_fp8_value_layout_and_scale(self):
        value = torch.randn(1, 2, 130, 64, device="cuda", dtype=torch.float16)
        value_fp8, value_scale = quantize_value_fp8(value)
        self.assertEqual(tuple(value_fp8.shape), (1, 2, 64, 192))
        self.assertEqual(value_fp8.dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(value_scale.shape), (1, 2, 64))
        self.assertTrue(torch.isfinite(value_fp8.float()).all())
        self.assertTrue(torch.isfinite(value_scale).all())

    def test_sparge_profile_uses_uniform_backend_boundaries(self):
        query = torch.randn(1, 2, 256, 64, device="cuda", dtype=torch.float16)
        key = torch.randn(1, 2, 261, 64, device="cuda", dtype=torch.float16)
        value = torch.randn_like(key)
        mask = torch.ones(1, 2, 2, 5, device="cuda", dtype=torch.bool)
        runtime = SparseAttentionRuntime(backend="int8_fp8_sparse", profile=True)
        run_sparse_backend(
            query,
            key,
            value,
            mask,
            backend=runtime.backend,
            layer_id=0,
            runtime=runtime,
        )
        stages = {row["stage"] for row in runtime.resolve_profile()}
        self.assertTrue(
            {
                "backend_route",
                "backend_quant",
                "backend_native",
                "attention_kernel",
                "backend_total",
            }.issubset(stages)
        )

    def test_sparge_reused_workspace_matches_legacy_and_is_stable(self):
        query = torch.randn(1, 2, 256, 64, device="cuda", dtype=torch.float16) / 4
        key = torch.randn(1, 2, 261, 64, device="cuda", dtype=torch.float16) / 4
        value = torch.randn_like(key) / 4
        mask = torch.tensor(
            [[
                [[True, False, True, False, True], [False, True, True, False, True]],
                [[False, True, True, False, True], [True, False, False, True, True]],
            ]],
            device="cuda",
            dtype=torch.bool,
        )
        legacy = SparseAttentionRuntime(backend="int8_fp16_sparse")
        reused = SparseAttentionRuntime(
            backend="int8_fp16_sparse", reuse_backend_workspaces=True
        )
        with torch.inference_mode():
            expected = run_sparse_backend(
                query,
                key,
                value,
                mask,
                backend="int8_fp16_sparse",
                layer_id=0,
                runtime=legacy,
            )
            actual = run_sparse_backend(
                query,
                key,
                value,
                mask,
                backend="int8_fp16_sparse",
                layer_id=0,
                runtime=reused,
            ).clone()
            torch.cuda.synchronize()
            self.assertEqual(len(reused.sparge_workspaces), 1)
            workspace = next(iter(reused.sparge_workspaces.values()))
            pointers = {name: tensor.data_ptr() for name, tensor in workspace.items()}
            repeated = run_sparse_backend(
                query,
                key,
                value,
                mask,
                backend="int8_fp16_sparse",
                layer_id=1,
                runtime=reused,
            )
            torch.cuda.synchronize()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(repeated, expected, rtol=0, atol=0)
        self.assertEqual(
            pointers,
            {name: tensor.data_ptr() for name, tensor in workspace.items()},
        )

    def test_all_backends_pass_full_mask_numerical_gate(self):
        batch, heads, query_len, key_len, head_dim = 1, 2, 256, 261, 64
        query = (
            torch.randn(batch, heads, query_len, head_dim, device="cuda", dtype=torch.float16) / 4
        )
        key = torch.randn(batch, heads, key_len, head_dim, device="cuda", dtype=torch.float16) / 4
        value = torch.randn_like(key) / 4
        mask = torch.ones(
            batch,
            heads,
            math.ceil(query_len / 128),
            math.ceil(key_len / 64),
            device="cuda",
            dtype=torch.bool,
        )
        reference = F.scaled_dot_product_attention(query, key, value)
        limits = {
            "fp16_sparse": 0.002,
            "int8_fp16_sparse": 0.03,
            "int8_fp8_sparse": 0.10,
        }

        for backend in SPARSE_BACKENDS:
            with self.subTest(backend=backend):
                runtime = SparseAttentionRuntime(backend=backend)
                output = run_sparse_backend(
                    query,
                    key,
                    value,
                    mask,
                    backend=backend,
                    layer_id=0,
                    runtime=runtime,
                )
                torch.cuda.synchronize()
                rel_l2 = float(
                    torch.linalg.vector_norm((output - reference).float())
                    / torch.linalg.vector_norm(reference.float())
                )
                cosine = float(
                    F.cosine_similarity(
                        output.float().flatten(), reference.float().flatten(), dim=0
                    )
                )
                self.assertTrue(torch.isfinite(output).all())
                self.assertLess(rel_l2, limits[backend])
                self.assertGreater(cosine, 0.99)

    def test_hybrid_2d_reorg_full_mask_matches_unpermuted_dense(self):
        frames, height, width = 2, 9, 16
        tokens = frames * height * width
        query = torch.randn(1, 2, tokens, 64, device="cuda", dtype=torch.float16) / 4
        key = torch.randn_like(query) / 4
        value = torch.randn_like(query) / 4
        layout = build_hybrid_spatial_layout(
            frames=frames,
            grid_height=height,
            grid_width=width,
            device=query.device,
        )
        packed_query = layout.pack(query)
        packed_key = layout.pack(key)
        packed_value = layout.pack(value)
        mask = torch.ones(
            1,
            2,
            math.ceil(tokens / 128),
            math.ceil(tokens / 64),
            device="cuda",
            dtype=torch.bool,
        )
        reference = F.scaled_dot_product_attention(query, key, value)
        limits = {
            "fp16_sparse": 0.002,
            "int8_fp16_sparse": 0.03,
            "int8_fp8_sparse": 0.10,
        }
        for backend in SPARSE_BACKENDS:
            with self.subTest(backend=backend):
                runtime = SparseAttentionRuntime(backend=backend)
                packed_output = run_sparse_backend(
                    packed_query,
                    packed_key,
                    packed_value,
                    mask,
                    backend=backend,
                    layer_id=0,
                    runtime=runtime,
                )
                output = layout.unpack(packed_output)
                torch.cuda.synchronize()
                rel_l2 = float(
                    torch.linalg.vector_norm((output - reference).float())
                    / torch.linalg.vector_norm(reference.float())
                )
                cosine = float(
                    F.cosine_similarity(
                        output.float().flatten(), reference.float().flatten(), dim=0
                    )
                )
                self.assertLess(rel_l2, limits[backend])
                self.assertGreater(cosine, 0.99)

    def test_fp16_internal_valid_masks_match_dense_logical_attention(self):
        batch, heads, head_dim = 1, 2, 64
        logical_query = torch.randn(
            batch, heads, 160, head_dim, device="cuda", dtype=torch.float16
        ) / 4
        logical_key = torch.randn(
            batch, heads, 150, head_dim, device="cuda", dtype=torch.float16
        ) / 4
        logical_value = torch.randn_like(logical_key) / 4
        query_valid = torch.zeros(256, device="cuda", dtype=torch.bool)
        key_valid = torch.zeros(192, device="cuda", dtype=torch.bool)
        query_valid[:80] = True
        query_valid[128:208] = True
        key_valid[:75] = True
        key_valid[96:171] = True
        query = torch.zeros(batch, heads, 256, head_dim, device="cuda", dtype=torch.float16)
        key = torch.zeros(batch, heads, 192, head_dim, device="cuda", dtype=torch.float16)
        value = torch.zeros_like(key)
        query[..., query_valid, :] = logical_query
        key[..., key_valid, :] = logical_key
        value[..., key_valid, :] = logical_value
        mask = torch.ones(batch, heads, 2, 3, device="cuda", dtype=torch.bool)

        runtime = SparseAttentionRuntime(backend="fp16_sparse")
        packed_output = run_sparse_backend(
            query,
            key,
            value,
            mask,
            backend="fp16_sparse",
            layer_id=0,
            runtime=runtime,
            query_valid_mask=query_valid,
            key_valid_mask=key_valid,
        )
        reference = F.scaled_dot_product_attention(
            logical_query,
            logical_key,
            logical_value,
        )
        output = packed_output[..., query_valid, :]
        rel_l2 = float(
            torch.linalg.vector_norm((output - reference).float())
            / torch.linalg.vector_norm(reference.float())
        )
        self.assertLess(rel_l2, 0.002)
        self.assertTrue((packed_output[..., ~query_valid, :] == 0).all())


if __name__ == "__main__":
    unittest.main()
