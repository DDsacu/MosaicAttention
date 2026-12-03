# Native dependency status

The Python source is based on MosaicAttention commit `28e695d`. The inference
profiles are extracted from the committed test-sequence-disjoint 50% and 75%
profiles; only the fields needed for inference are included.

The SM89 executor loads the external Anemoi extension, and the selector uses
the Anemoi ragged layout and fused pooling. A build that only supports SM120 is
not suitable. The exact portable source revision and build recipe for the
validated SM89 extension must be supplied before calling this a standalone
public installation. Do not silently substitute a newer kernel build.

## Smoke test

The isolated source snapshot ran on an RTX 4090 using Python 3.10,
PyTorch `2.7.1+cu126`, and the existing CUDA 13.0 Anemoi build.
All three examples returned finite outputs on four real 518×518 RGB views:

| Task | Executor | Target sparsity | Recorded block sparsity |
|---|---|---:|---:|
| Camera | INT8-QK / FP8-PV | 50% | 0.5049 |
| Depth | FP16 | 50% | 0.5049 |
| Points | INT8-QK / FP8-PV | 75% | 0.7524 |

The smoke used locally cached files at the documented VGGT-1B revision;
it did not test network downloads or rebuild the native extension.
Two source fingerprints from the tested external build:

- `anemoi/layers/attention/mpa/ragged_2d.py`: `a20f3d6e502823afa91cb2a5ea9c89e37ea3e21a84fa3c4b6fb1084cadcba91b`
- `anemoi/layers/attention/mpa/backends/sm89_k64.py`: `5a6c7d240df12eb1df6d215a2476ba47aa456c15ac3cf6734a840e52fa163667`

These identify files from the validated environment, not a complete build lock.
