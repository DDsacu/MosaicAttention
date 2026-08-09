# Results

Each experiment writes to its own directory:

```text
results/<experiment-name>/
  config.yaml
  results.json
  REPORT.md
  latency.png
  accuracy.png
```

Raw predictions and checkpoints are intentionally ignored. Report the Git
commit, mask digest, GPU, CUDA/PyTorch versions, input frames, warm-up count,
and timed repetitions with every result.
