"""Run Pi3/DA3 ported baselines through an existing evaluator."""

from __future__ import annotations

import argparse
import runpy
import sys


TARGETS = {
    "co3d": "evaluation.evaluate_co3d",
    "re10k": "evaluation.evaluate_re10k",
    "geometry": "evaluation.evaluate_geometry",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("fast_vggt",), required=True)
    parser.add_argument("--target", choices=tuple(TARGETS), required=True)
    parser.add_argument("--target-pair-sparsity", type=float)
    parser.add_argument("--merge-ratio", type=float, default=0.0)
    args, evaluator_args = parser.parse_known_args()
    from evaluation.ported_baselines import install_fastvggt_style_runner

    install_fastvggt_style_runner(
        target_pair_sparsity=args.target_pair_sparsity,
        merge_ratio=args.merge_ratio,
    )
    sys.argv = [TARGETS[args.target], *evaluator_args]
    runpy.run_module(TARGETS[args.target], run_name="__main__")


if __name__ == "__main__":
    main()
