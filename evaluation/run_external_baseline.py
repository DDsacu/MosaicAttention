"""Run an existing evaluator with an isolated external baseline adapter."""

from __future__ import annotations

import argparse
import runpy
import sys


TARGET_MODULES = {
    "co3d": "evaluation.evaluate_co3d",
    "re10k": "evaluation.evaluate_re10k",
    "geometry": "evaluation.evaluate_geometry",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("sparse_vggt", "fast_vggt"), required=True)
    parser.add_argument("--target", choices=tuple(TARGET_MODULES), required=True)
    parser.add_argument("--fast-merging", type=int, default=0)
    parser.add_argument("--fast-merge-ratio", type=float, default=0.9)
    parser.add_argument("--fast-target-pair-sparsity", type=float)
    args, evaluator_args = parser.parse_known_args()

    from evaluation.external_baselines import install_external_runner

    install_external_runner(
        args.method,
        fast_merging=args.fast_merging,
        fast_merge_ratio=args.fast_merge_ratio,
        fast_target_pair_sparsity=args.fast_target_pair_sparsity,
    )
    sys.argv = [TARGET_MODULES[args.target], *evaluator_args]
    runpy.run_module(TARGET_MODULES[args.target], run_name="__main__")


if __name__ == "__main__":
    main()
