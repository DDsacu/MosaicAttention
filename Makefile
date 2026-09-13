.PHONY: install install-kernels apply-kernel-patches test test-cuda lint benchmark preview

install:
	python -m pip install -e ".[dev,benchmark]"

apply-kernel-patches:
	@git -C third_party/SpargeAttn apply --reverse --check ../spargeattn-zero-pad.patch >/dev/null 2>&1 || git -C third_party/SpargeAttn apply ../spargeattn-zero-pad.patch

install-kernels: apply-kernel-patches
	python -m pip install -e third_party/SpargeAttn --no-build-isolation

test:
	python -m unittest discover -s tests -p "test_*.py" -v

test-cuda:
	python -m unittest tests.test_backends_cuda -v

lint:
	ruff check sparse_vggt tests benchmarks

benchmark:
	python benchmarks/benchmark_vggt.py --config configs/vggt_4frames_50.yaml

preview:
	python3 -m evaluation.serve_visual_results --latest --port 8765
