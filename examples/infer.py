"""MosaicAttention inference for an ordered list of RGB views."""

import argparse
import os
from pathlib import Path

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

from sparse_vggt import build_mosaic_attention_config, enable_sparse_global_attention
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

ROOT = Path(__file__).resolve().parents[1]
REVISION = "860abec7937da0a4c03c41d3c269c366e82abdf9"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="+", type=Path, help="Input views in sequence order")
    parser.add_argument("--task", choices=("camera", "depth", "points"), default="camera")
    parser.add_argument("--sparsity", choices=(0.5, 0.75), type=float, default=0.5)
    parser.add_argument("--backend", choices=("int8-fp8", "fp16"), default="int8-fp8")
    parser.add_argument("--anemoi-root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, help="Local model.safetensors or trusted model.pt")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if len(args.images) < 2 or not all(p.is_file() for p in args.images):
        parser.error("Pass at least two existing RGB image files.")
    if args.output.suffix != ".npz" or args.output.exists():
        parser.error("--output must be a new .npz path.")
    root = args.anemoi_root.resolve()
    if not (root / "anemoi").is_dir():
        parser.error("--anemoi-root must contain the Anemoi source package.")
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 9):
        parser.error("This release example requires an NVIDIA SM89 GPU (e.g. RTX 4090).")
    os.environ["SPARSEVGGT_ANEMOI_ROOT"] = str(root)
    os.environ["SPARSEVGGT_EVG_ROOT"] = str(root)
    profile = ROOT / "configs" / f"dualcalib_s{int(args.sparsity * 100)}.json"
    backend = "evg_d64_int8_fp8_sparse" if args.backend == "int8-fp8" else "fp16_sparse"
    config = build_mosaic_attention_config(profile, sparse_ratio=args.sparsity, backend=backend)

    checkpoint = args.checkpoint or Path(
        hf_hub_download("facebook/VGGT-1B", "model.safetensors", revision=REVISION)
    )
    model = VGGT()
    state = (load_file(str(checkpoint)) if checkpoint.suffix == ".safetensors"
             else torch.load(checkpoint, map_location="cpu", weights_only=True))
    model.load_state_dict(state, strict=True)
    del state
    model.point_head = model.point_head if args.task == "points" else None
    model.depth_head = model.depth_head if args.task == "depth" else None
    model.track_head = None
    model = model.eval().cuda()
    runtime = enable_sparse_global_attention(model, config)
    images = load_and_preprocess_images([str(p) for p in args.images]).cuda()
    with torch.inference_mode():
        with torch.autocast("cuda", dtype=torch.float16):
            predictions = model(images)
        extrinsic, intrinsic = pose_encoding_to_extri_intri(
            predictions["pose_enc"].float(), images.shape[-2:]
        )
    fields = {
        "camera": (),
        "depth": ("depth", "depth_conf"),
        "points": ("world_points", "world_points_conf"),
    }[args.task]
    arrays = {"extrinsic": extrinsic, "intrinsic": intrinsic}
    arrays.update({key: predictions[key] for key in fields})
    arrays = {key: value.detach().float().cpu().numpy() for key, value in arrays.items()}
    if runtime.actual_global_sparsity() is None or not all(np.isfinite(a).all() for a in arrays.values()):
        raise RuntimeError("No sparse route recorded or inference returned non-finite values.")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as handle:
        np.savez_compressed(handle, **arrays)
    print(f"Saved {args.output}; input {tuple(images.shape)}; "
          f"executed {backend}; recorded block sparsity {runtime.actual_global_sparsity():.4f}")


if __name__ == "__main__":
    main()
