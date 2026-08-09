# Development guide

## Environment

```bash
git submodule update --init --recursive
python -m pip install -e ".[dev,benchmark]"
make install-kernels
```

`make install-kernels` first applies `third_party/spargeattn-zero-pad.patch` idempotently, then compiles SpargeAttn against the installed CUDA toolkit.
The current FP8
backend targets NVIDIA SM89 (Ada); the FP16 Triton backend is the portable
reference implementation for CUDA development.

## Before committing

```bash
make lint
make test
make test-cuda
```

Do not commit checkpoints, datasets, generated `.npz` tensors, CUDA build
products, or exploratory output folders. Small JSON/Markdown summaries and
figures that support a paper result may be committed under `results/`.

## Upstream VGGT

Changes under `vggt/` should be limited to generally useful instrumentation or
an upstream compatibility fix. Sparse algorithms belong under `sparse_vggt/`.
This keeps upstream merges reviewable and makes ablations easier to isolate.
