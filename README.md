# Sparse-VGGT / MosaicAttention

Research code for mixed-precision block-sparse global attention in
[VGGT](https://github.com/facebookresearch/vggt). The repository is organized
for paper development: block selection is separated from numerical backends,
all precision variants can replay the same binary mask, and experiments are
configuration-driven.

> Status: research prototype. The current implementation supports inference on
> NVIDIA CUDA GPUs and is not a training replacement for dense VGGT.

## Paper method

The frozen VGGT method is **MosaicAttention**. It allocates one fixed sparse
attention budget at three levels:

1. a camera-pose sensitivity profile assigns non-uniform sparsity to all 24
   global-attention layers;
2. Avg/Max DraftMaps and a frozen Conditional-Dual ridge scorer estimate block
   utility in layers 12--15, using frame-local ragged-2D regions; the other
   layers retain the stable frame-major 1D Dual selector;
3. row-safe all-head selection lets heads share the remaining budget while
   retaining at least one patch block per query row.

The current formal profile is the test-sequence-disjoint 69-column model in
`results/clean_dual_calibration_v1/profile.json`. It keeps the seven block
features used by the reported task results, including the now-redundant
`agreement` feature. Removing that feature and enabling 111-column static
interactions are ablations, not silently substituted paper configurations.

At execution time, `fp16_sparse` is the same-mask accuracy reference and
`evg_d64_int8_fp8_sparse` is the optimized INT8-QK/FP8-PV backend. Both consume
the same binary Q128xK64 mask. The primary operating point is 50% target
sparsity; a separately frozen 75% schedule/profile is retained for the tradeoff
table.

### Formal code path

| Stage | Implementation |
|---|---|
| Frozen paper preset | `sparse_vggt/paper_method.py` |
| VGGT patching/profile loading | `sparse_vggt/integration/vggt.py` |
| QKV, DraftMap and sparse-forward orchestration | `sparse_vggt/integration/attention.py` |
| Frame-local ragged-2D partition/packing | `sparse_vggt/anemoi_ragged_2d.py` |
| Conditional Avg/Max scorer | `sparse_vggt/dynamic_dual_calibration.py` |
| Exact row-safe all-head mask | `sparse_vggt/anemoi_ragged_2d_inference.py`, `sparse_vggt/mask.py` |
| Anemoi fused Avg/Max DraftMap bridge | `sparse_vggt/anemoi_selector.py` |
| FP16 reference / INT8-FP8 executor | `sparse_vggt/backends/fp16.py`, `sparse_vggt/backends/evg_d64.py` |

The complete data flow and mathematical definitions are documented in
[`results/DUAL_CALIBRATOR_DATAFLOW_REPORT.md`](results/DUAL_CALIBRATOR_DATAFLOW_REPORT.md).
The clean calibration protocol, task results, exact commands, and validity
boundaries are in
[`results/clean_dual_calibration_v1/REPORT.md`](results/clean_dual_calibration_v1/REPORT.md).

### Programmatic use

```python
from sparse_vggt import build_mosaic_attention_config, enable_sparse_global_attention

config = build_mosaic_attention_config(
    "results/clean_dual_calibration_v1/profile.json",
    sparse_ratio=0.5,
    backend="fp16_sparse",  # same-mask accuracy reference
)
runtime = enable_sparse_global_attention(model, config)
```

For the optimized executor, select `backend="evg_d64_int8_fp8_sparse"` and set
both `SPARSEVGGT_ANEMOI_ROOT` and `SPARSEVGGT_EVG_ROOT` to the validated Anemoi
checkout. Use `profile_s75.json` together with `sparse_ratio=0.75`; do not mix a
profile and schedule trained for different target sparsities.

## Implemented backends

| Name | QK | PV | Accumulator |
|---|---|---|---|
| `fp16_sparse` | FP16 | FP16 | FP32 online softmax, FP16 output |
| `int8_fp16_sparse` | INT8 + scale | FP16 | FP16 |
| `int8_fp8_sparse` | INT8 + scale | E4M3 FP8 + scale | FP16 |
| `evg_d64_int8_fp8_sparse` | INT8 + scale | E4M3 FP8 + scale | Anemoi SM89 D64 |

The mask is selected once per global-attention layer and can be captured and
replayed unchanged across the backends.

## Repository layout

```text
.
|-- sparse_vggt/              paper implementation
|   |-- backends/             precision-specific execution
|   |-- integration/          non-invasive VGGT adapters
|   `-- kernels/              Triton reference kernels
|-- vggt/                     upstream VGGT implementation
|-- third_party/SpargeAttn/   pinned CUDA-kernel dependency
|-- configs/                  committed experiment definitions
|-- benchmarks/               numerical and performance entry points
|-- tests/                    CPU mask tests and CUDA kernel tests
|-- docs/                     architecture and experiment protocol
`-- results/                  small reproducible reports and figures
```

See [architecture](docs/ARCHITECTURE.md),
[experiment protocol](docs/EXPERIMENTS.md), and
[development guide](docs/DEVELOPMENT.md).

## Installation

```bash
git clone --recursive https://github.com/DDsacu/SparseVGGT.git
cd SparseVGGT

python -m pip install -e ".[dev,benchmark]"
make install-kernels
```

The FP8 backend currently targets SM89 GPUs such as RTX 4090.
`make install-kernels` idempotently applies the tracked tail-padding quantization
patch before compiling. SpargeAttn must be compiled with a local CUDA toolkit. The FP16 backend uses Triton.

## Quick start

```python
import torch

from sparse_vggt import SparseAttentionConfig, enable_sparse_global_attention
from vggt.models.vggt import VGGT

model = VGGT.from_pretrained("facebook/VGGT-1B").cuda().eval()
runtime = enable_sparse_global_attention(
    model,
    SparseAttentionConfig(
        sparse_ratio=0.5,
        backend="fp16_sparse",
        mask_mode="capture",
    ),
)

images = torch.randn(4, 3, 350, 518, device="cuda")
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    prediction = model(images)

# Reuse exactly the same 24 layer masks with another numerical backend.
runtime.set_backend("int8_fp8_sparse")
runtime.set_mask_mode("replay")
with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
    prediction_fp8 = model(images)
```

## Validation and benchmark

```bash
make lint
make test
make test-cuda
python benchmarks/benchmark_vggt.py --config configs/vggt_4frames_50.yaml
```

The benchmark reports:

- 100%-mask numerical error against PyTorch SDPA;
- fixed-mask output error against dense VGGT;
- sparse attention kernel latency;
- quantization/LUT/backend latency;
- full VGGT end-to-end latency and peak memory.

## Attribution

This project builds on VGGT, SpargeAttn, DraftAttention, and Anemoi. Please
follow their licenses and cite the upstream work. VGGT is described in:

```bibtex
@inproceedings{wang2025vggt,
  title={VGGT: Visual Geometry Grounded Transformer},
  author={Wang, Jianyuan and Chen, Minghao and Karaev, Nikita and Vedaldi, Andrea and Rupprecht, Christian and Novotny, David},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition},
  year={2025}
}
```

Add this paper's citation after the title, author list, and identifier are
finalized.
