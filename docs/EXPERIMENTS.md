# Experiment protocol

Every paper table should be reproducible from a committed YAML file in
`configs/`. Generated files go to `results/<experiment-name>/`; raw tensors and
model checkpoints are ignored by Git.

For backend comparisons:

1. Run dense VGGT and retain its predictions.
2. Run `fp16_sparse` once in `capture` mode.
3. Freeze the 24 layer masks and record their SHA-256 digest.
4. Replay the same masks for all backends.
5. Report 100%-mask kernel error separately from fixed-sparsity model error.
6. Exclude compilation and warm-up from CUDA Event timings.
7. Report attention-kernel, backend-total, and full-model E2E latency.

The first development configuration is
`configs/vggt_4frames_50.yaml`. It is a functional gate, not a paper-scale
evaluation. Final experiments should include multiple scenes, longer frame
sequences, task metrics, and confidence intervals.
