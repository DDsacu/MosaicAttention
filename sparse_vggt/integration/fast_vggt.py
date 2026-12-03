"""Opt-in FastVGGT-style token merging for Pi3/DA3 global attention.

This keeps FastVGGT's published attention contract (2x2 random destinations,
first-frame retention, 10% protection, mean Q/K/V merge, dense SDPA, then
unmerge) while parameterising the number of special tokens per frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MethodType

import torch
import torch.nn.functional as F


@dataclass
class FastVGGTStyleRuntime:
    merge_ratio: float
    special_tokens_per_frame: int
    records: list[tuple[int, int]] = field(default_factory=list)
    input_grid: tuple[int, int] | None = None

    def clear_records(self) -> None:
        self.records.clear()

    def pair_sparsity(self) -> float | None:
        dense = sum(before * before for before, _ in self.records)
        if not dense:
            return None
        return 1.0 - sum(after * after for _, after in self.records) / dense


@dataclass(frozen=True)
class _MergePlan:
    source: torch.Tensor
    destination: torch.Tensor
    protected: torch.Tensor
    unmerged_source: torch.Tensor
    merged_source: torch.Tensor
    destination_for_merged: torch.Tensor
    token_count: int

    def merge(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, channels = x.shape
        source = x.index_select(1, self.source)
        destination = x.index_select(1, self.destination)
        protected = x.index_select(1, self.protected)
        unmerged = source.index_select(1, self.unmerged_source)
        merged = source.index_select(1, self.merged_source)
        destination = destination.scatter_reduce(
            1,
            self.destination_for_merged.view(1, -1, 1).expand(batch, -1, channels),
            merged,
            reduce="mean",
            include_self=True,
        )
        return torch.cat((unmerged, destination, protected), dim=1)

    def unmerge(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, channels = x.shape
        unmerged_length = self.unmerged_source.numel()
        destination_length = self.destination.numel()
        unmerged = x[:, :unmerged_length]
        destination = x[:, unmerged_length : unmerged_length + destination_length]
        protected = x[:, unmerged_length + destination_length :]
        merged = destination.index_select(1, self.destination_for_merged)
        output = x.new_zeros((batch, self.token_count, channels))
        output[:, self.destination] = destination
        output[:, self.source.index_select(0, self.unmerged_source)] = unmerged
        output[:, self.source.index_select(0, self.merged_source)] = merged
        output[:, self.protected] = protected
        return output


def _fastvggt_merge_plan(
    metric: torch.Tensor,
    *,
    frames: int,
    height: int,
    width: int,
    special_tokens: int,
    merge_ratio: float,
) -> _MergePlan:
    """Build FastVGGT's deterministic 2-D bipartite merge map for B=1."""
    if metric.shape[0] != 1:
        raise ValueError("FastVGGT-style port currently requires batch size 1")
    tokens_per_frame = height * width + special_tokens
    token_count = metric.shape[1]
    if token_count != frames * tokens_per_frame:
        raise ValueError("Token count does not match frame/grid/special-token layout")
    if not 0.0 <= merge_ratio <= 1.0:
        raise ValueError("merge_ratio must be in [0, 1]")

    device = metric.device
    # The released FastVGGT helper returns do_nothing immediately when r=0.
    # Preserve that exact gate: protection must not create extra SDPA tokens.
    if merge_ratio == 0.0:
        identity = torch.arange(token_count, device=device)
        empty = torch.empty(0, dtype=torch.long, device=device)
        return _MergePlan(
            source=empty,
            destination=identity,
            protected=empty,
            unmerged_source=empty,
            merged_source=empty,
            destination_for_merged=empty,
            token_count=token_count,
        )
    kinds = torch.zeros(token_count, dtype=torch.int64, device=device)
    kinds[:tokens_per_frame] = -1  # FastVGGT keeps the complete first frame.
    generator = torch.Generator(device=device)
    generator.manual_seed(33)
    usable_h, usable_w = (height // 2) * 2, (width // 2) * 2
    for frame in range(1, frames):
        base = frame * tokens_per_frame
        kinds[base : base + special_tokens] = -1
        random_destination = torch.randint(
            4, (usable_h // 2, usable_w // 2), generator=generator, device=device
        )
        for dy in range(2):
            for dx in range(2):
                selected = random_destination == dy * 2 + dx
                ys, xs = selected.nonzero(as_tuple=True)
                patch = (ys * 2 + dy) * width + xs * 2 + dx
                kinds[base + special_tokens + patch] = -1

    destination = (kinds == -1).nonzero(as_tuple=False).flatten()
    source = (kinds == 0).nonzero(as_tuple=False).flatten()
    protected_count = int(token_count * 0.1)
    protected = torch.arange(
        0, token_count, max(1, token_count // max(1, protected_count)), device=device
    )[:protected_count]

    source_metric = F.normalize(metric.index_select(1, source), dim=-1)
    destination_metric = F.normalize(metric.index_select(1, destination), dim=-1)
    similarity = source_metric @ destination_metric.transpose(-1, -2)
    best_value, best_destination = similarity.max(dim=-1)
    ranked_source = best_value[0].argsort(descending=True)
    requested = min(int(token_count * merge_ratio), source.numel())
    protected_source = torch.isin(source, protected)
    ranked_source = ranked_source[~protected_source.index_select(0, ranked_source)]
    merged_source = ranked_source[:requested]
    unmerged_source = ranked_source[requested:]
    destination_for_merged = best_destination[0].index_select(0, merged_source)
    return _MergePlan(
        source=source,
        destination=destination,
        protected=protected,
        unmerged_source=unmerged_source,
        merged_source=merged_source,
        destination_for_merged=destination_for_merged,
        token_count=token_count,
    )


def fastvggt_style_attention_forward(
    self,
    x: torch.Tensor,
    pos: torch.Tensor | None = None,
    xpos: torch.Tensor | None = None,
    attn_mask: torch.Tensor | None = None,
    *,
    runtime: FastVGGTStyleRuntime,
) -> torch.Tensor:
    """Drop-in dense attention with FastVGGT-style merge/unmerge."""
    if self.training:
        raise NotImplementedError("FastVGGT-style port supports eval/inference only")
    if attn_mask is not None:
        raise NotImplementedError("FastVGGT-style port does not support attn_mask")
    pos = pos if pos is not None else xpos
    if runtime.input_grid is None:
        if pos is None:
            raise ValueError("FastVGGT-style port needs positions or input_grid")
        height = int(pos[..., 0].max())
        width = int(pos[..., 1].max())
    else:
        height, width = runtime.input_grid
    special = runtime.special_tokens_per_frame
    per_frame = height * width + special
    if x.shape[1] % per_frame:
        raise ValueError("Cannot infer frame count from token sequence")
    frames = x.shape[1] // per_frame
    plan = _fastvggt_merge_plan(
        x,
        frames=frames,
        height=height,
        width=width,
        special_tokens=special,
        merge_ratio=runtime.merge_ratio,
    )

    batch, tokens, hidden = x.shape
    heads = self.num_heads
    head_dim = hidden // heads
    qkv = self.qkv(x).reshape(batch, tokens, 3, heads, head_dim)
    q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
    q, k = self.q_norm(q).to(v.dtype), self.k_norm(k).to(v.dtype)
    if self.rope is not None:
        q = self.rope(q, pos)
        k = self.rope(k, pos)
    def merge_qkv(value: torch.Tensor) -> torch.Tensor:
        flat = value.transpose(1, 2).reshape(batch, tokens, hidden)
        merged = plan.merge(flat)
        return merged.reshape(batch, -1, heads, head_dim).transpose(1, 2)
    q, k, v = merge_qkv(q), merge_qkv(k), merge_qkv(v)
    runtime.records.append((tokens, q.shape[-2]))
    output = F.scaled_dot_product_attention(q, k, v)
    output = output.transpose(1, 2).reshape(batch, -1, hidden)
    output = self.proj_drop(self.proj(output))
    return plan.unmerge(output)


def enable_fastvggt_style_global_attention(
    target,
    *,
    merge_ratio: float,
    special_tokens_per_frame: int,
) -> FastVGGTStyleRuntime:
    """Patch an explicit global-block target; no default model path is changed."""
    runtime = FastVGGTStyleRuntime(
        merge_ratio=merge_ratio,
        special_tokens_per_frame=special_tokens_per_frame,
    )
    for block in target.global_blocks:
        attention = block.attn
        if not hasattr(attention, "_fastvggt_style_original_forward"):
            attention._fastvggt_style_original_forward = attention.forward
        original_forward = attention._fastvggt_style_original_forward

        def forward(self, x, *args, _original=original_forward, **kwargs):
            # A zero merge budget is the dense control, so retain the model's
            # native forward exactly instead of reproducing its SDPA details.
            if runtime.merge_ratio == 0.0:
                return _original(x, *args, **kwargs)
            return fastvggt_style_attention_forward(
                self, x, *args, runtime=runtime, **kwargs
            )

        attention.forward = MethodType(forward, attention)
    return runtime


__all__ = [
    "FastVGGTStyleRuntime",
    "enable_fastvggt_style_global_attention",
]
