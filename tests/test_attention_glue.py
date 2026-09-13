from __future__ import annotations

import unittest

import torch

from sparse_vggt.integration.attention import (
    assemble_sequence_major_attention_output,
)


def _legacy_assemble(
    patch_output: torch.Tensor,
    special_output: torch.Tensor | None,
    *,
    batch: int,
    heads: int,
    frames: int,
    patches: int,
    special: int,
    head_dim: int,
) -> torch.Tensor:
    patch_output = patch_output.view(batch, heads, frames, patches, head_dim)
    if special_output is not None:
        special_output = special_output.view(
            batch, heads, frames, special, head_dim
        )
        output = torch.cat((special_output, patch_output), dim=-2)
    else:
        output = patch_output
    output = output.reshape(batch, heads, frames * (special + patches), head_dim)
    return output.transpose(1, 2).reshape(
        batch, frames * (special + patches), heads * head_dim
    )


class AttentionGlueTests(unittest.TestCase):
    def test_sequence_major_assembly_matches_legacy_with_special_tokens(self) -> None:
        batch, heads, frames, patches, special, head_dim = 2, 3, 4, 7, 2, 5
        patch = torch.arange(
            batch * heads * frames * patches * head_dim, dtype=torch.float16
        ).view(batch, heads, frames * patches, head_dim)
        special_output = -torch.arange(
            batch * heads * frames * special * head_dim, dtype=torch.float16
        ).view(batch, heads, frames * special, head_dim)
        expected = _legacy_assemble(
            patch,
            special_output,
            batch=batch,
            heads=heads,
            frames=frames,
            patches=patches,
            special=special,
            head_dim=head_dim,
        )
        actual = assemble_sequence_major_attention_output(
            patch,
            special_output,
            batch=batch,
            heads=heads,
            frames=frames,
            patches_per_frame=patches,
            special_tokens_per_frame=special,
            head_dim=head_dim,
        )
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(actual.is_contiguous())

    def test_sequence_major_assembly_matches_legacy_without_special_tokens(self) -> None:
        batch, heads, frames, patches, head_dim = 1, 2, 3, 5, 4
        patch = torch.randn(batch, heads, frames * patches, head_dim)
        expected = _legacy_assemble(
            patch,
            None,
            batch=batch,
            heads=heads,
            frames=frames,
            patches=patches,
            special=0,
            head_dim=head_dim,
        )
        actual = assemble_sequence_major_attention_output(
            patch,
            None,
            batch=batch,
            heads=heads,
            frames=frames,
            patches_per_frame=patches,
            special_tokens_per_frame=0,
            head_dim=head_dim,
        )
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(actual.is_contiguous())

    def test_special_output_is_cast_to_backend_compute_dtype(self) -> None:
        patch = torch.randn(1, 2, 6, 4, dtype=torch.float16)
        special_output = torch.randn(1, 2, 2, 4, dtype=torch.float32)
        actual = assemble_sequence_major_attention_output(
            patch,
            special_output,
            batch=1,
            heads=2,
            frames=2,
            patches_per_frame=3,
            special_tokens_per_frame=1,
            head_dim=4,
        )
        self.assertEqual(actual.dtype, torch.float16)


if __name__ == "__main__":
    unittest.main()
