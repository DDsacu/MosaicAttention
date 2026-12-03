# MosaicAttention

**Block-sparse attention for multi-view VGGT inference.** Give it an ordered set
of RGB images of the same scene to estimate camera parameters, depth, or a
world-space point map.

This inference preview ships the frozen VGGT-1B configurations at **50% and 75%
target sparsity**. The default is **50% with INT8 QK and FP8 PV** on an NVIDIA
SM89 GPU. FP16 sparse attention is available as a reference executor. This
release does not include training or benchmark evaluation code.

## Installation

You need Linux, Python 3.10 or newer, CUDA-enabled PyTorch and matching
torchvision, an **SM89 GPU** (tested on RTX 4090), and a compatible **Anemoi
SM89 build** with fused DraftMap pooling and the D64 Q128/K64 executor.

```bash
python -m pip install -e .
export ANEMOI_ROOT=/absolute/path/to/compatible/anemoi-checkout
```

The distribution and Python import are both named `mosaicattn`. When
migrating an earlier preview, change its `sparse_vggt` imports to
`mosaicattn`; the low-level Anemoi environment variables now use the
`MOSAICATTN_` prefix. The CLI sets them from `--anemoi-root` for you.

`ANEMOI_ROOT` must point to the directory containing the `anemoi/` source
package. Installing this repo does **not** build the external CUDA kernels.
The FP16 executor also uses Anemoi for draft pooling. See
[tested environment and build status](DEPENDENCIES.md) before installing:
the preview was tested with an existing build; a standalone build recipe for
that exact build is not yet included.

## Quick start

Run from the repository root. Replace the paths below with at least two RGB
images of the same scene, listed in the order you want them processed.

```bash
python examples/infer.py frames/001.jpg frames/002.jpg \
  --anemoi-root "$ANEMOI_ROOT" \
  --output outputs/camera.npz
```

This runs the default configuration and saves world-to-camera extrinsics and
camera intrinsics. The command prints the executor and recorded block
sparsity. On first run it fetches `facebook/VGGT-1B` at a pinned revision, or
you can pass `--checkpoint /path/to/model.safetensors` to use a local copy.
Existing output files are not overwritten.

## More examples

```bash
# Depth and camera parameters, using the FP16 sparse executor.
python examples/infer.py frames/001.jpg frames/002.jpg \
  --anemoi-root "$ANEMOI_ROOT" --task depth --backend fp16 \
  --output outputs/depth.npz

# World-space point maps at 75% target sparsity with the separate 75% profile.
python examples/infer.py frames/001.jpg frames/002.jpg \
  --anemoi-root "$ANEMOI_ROOT" --task points --sparsity 0.75 \
  --output outputs/points.npz
```

| Task | Arrays in the output |
|---|---|
| `camera` | `extrinsic`, `intrinsic` |
| `depth` | Camera arrays plus `depth` and `depth_conf` |
| `points` | Camera arrays plus `world_points` and `world_points_conf` |

The NPZ arrays retain VGGT's batch and view dimensions. Intrinsics and dense
maps correspond to the **preprocessed** images, not the original image
resolution.

## License and attribution

The included VGGT code is distributed under the [VGGT license](LICENSE.txt).
MosaicAttention builds on VGGT, SpargeAttn, DraftAttention, and Anemoi.
Model weights and example images are not included in this repository.
