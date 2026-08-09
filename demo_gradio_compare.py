"""Interactive dense-vs-sparse VGGT GLB reconstruction demo."""
from __future__ import annotations

import argparse
import gc
import shutil
import time
from datetime import datetime
from pathlib import Path

import gradio as gr
import gradio.networking as gr_networking
import numpy as np
import torch

from evaluation.model_runner import RunnerConfig, VGGTInferenceRunner
from visual_util import predictions_to_glb
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from vggt.utils.geometry import unproject_depth_map_to_point_map


def prepare_uploads(files, max_frames=24):
    if not files:
        raise gr.Error("Please upload an image sequence first.")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    target = Path("gradio_compare_inputs") / stamp
    image_dir = target / "images"
    image_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    files = list(files)
    if len(files) > max_frames:
        indices = np.linspace(0, len(files) - 1, max_frames, dtype=int).tolist()
        files = [files[index] for index in indices]
        print(f"[demo] limiting input to {max_frames} uniformly sampled frames", flush=True)
    for item in files:
        source = Path(item if isinstance(item, str) else item.name)
        destination = image_dir / source.name
        shutil.copy2(source, destination)
        paths.append(destination)
    return target, sorted(paths)


def infer_predictions(runner, image_paths):
    images = load_and_preprocess_images([str(path) for path in image_paths])
    predictions, stats = runner.infer(images)
    extrinsic, intrinsic = pose_encoding_to_extri_intri(
        predictions["pose_enc"].float(), images.shape[-2:]
    )
    predictions["extrinsic"] = extrinsic
    predictions["intrinsic"] = intrinsic
    converted = {}
    for key, value in predictions.items():
        if isinstance(value, torch.Tensor):
            converted[key] = value.detach().cpu().numpy().squeeze(0)
        else:
            converted[key] = value
    converted.pop("pose_enc_list", None)
    converted["world_points_from_depth"] = unproject_depth_map_to_point_map(
        converted["depth"], converted["extrinsic"], converted["intrinsic"]
    )
    return converted, stats


def downsample_for_glb(predictions, max_points=250_000):
    """Reduce visualization-only point count; model predictions remain untouched."""
    points = predictions.get("world_points_from_depth")
    if points is None or points.ndim != 4:
        return predictions
    total = int(points.shape[0] * points.shape[1] * points.shape[2])
    if total <= max_points:
        return predictions
    step = int(np.ceil(np.sqrt(total / max_points)))
    for key in ("world_points", "world_points_from_depth", "world_points_conf", "depth_conf"):
        value = predictions.get(key)
        if isinstance(value, np.ndarray) and value.ndim >= 3:
            predictions[key] = value[:, ::step, ::step, ...]
    images = predictions.get("images")
    if isinstance(images, np.ndarray) and images.ndim == 4:
        if images.shape[1] == 3:  # NCHW
            predictions["images"] = images[:, :, ::step, ::step]
        else:  # NHWC
            predictions["images"] = images[:, ::step, ::step, :]
    return predictions


def downsample_for_glb(predictions, max_points=250_000):
    """Reduce visualization-only point count; model predictions remain untouched."""
    points = predictions.get("world_points_from_depth")
    if points is None or points.ndim != 4:
        return predictions
    total = int(points.shape[0] * points.shape[1] * points.shape[2])
    if total <= max_points:
        return predictions
    step = int(np.ceil(np.sqrt(total / max_points)))
    for key in ("world_points", "world_points_from_depth", "world_points_conf", "depth_conf"):
        value = predictions.get(key)
        if isinstance(value, np.ndarray) and value.ndim >= 3:
            predictions[key] = value[:, ::step, ::step, ...]
    images = predictions.get("images")
    if isinstance(images, np.ndarray) and images.ndim == 4:
        if images.shape[1] == 3:
            predictions["images"] = images[:, :, ::step, ::step]
        else:
            predictions["images"] = images[:, ::step, ::step, :]
    return predictions


def make_glb(predictions, target, mode, conf_thres, show_cam, prediction_mode):
    output = target / f"{mode}_conf{conf_thres:g}_cam{show_cam}.glb"
    predictions = downsample_for_glb(predictions)
    predictions = downsample_for_glb(predictions)
    scene = predictions_to_glb(
        predictions,
        conf_thres=conf_thres,
        filter_by_frames="All",
        mask_black_bg=False,
        mask_white_bg=False,
        show_cam=show_cam,
        mask_sky=False,
        target_dir=str(target),
        prediction_mode=prediction_mode,
    )
    scene.export(file_obj=str(output))
    return output


def build_demo():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device != "cuda":
        raise RuntimeError("This demo requires CUDA for dense/sparse VGGT inference.")
    dense = VGGTInferenceRunner(RunnerConfig(attention="dense", dtype="float16", device=device))
    sparse = VGGTInferenceRunner(
        RunnerConfig(
            attention="sparse", dtype="float16", device=device,
            sparse_backend="fp16_sparse", sparse_ratio=0.5,
        )
    )

    def reconstruct(files, conf_thres, show_cam, prediction_mode, progress=gr.Progress()):
        start = time.perf_counter()
        target, paths = prepare_uploads(files)
        print(f"[demo] uploaded {len(paths)} frames under {target}", flush=True)
        progress(0.05, desc=f"Loaded {len(paths)} images")
        print("[demo] starting dense inference", flush=True)
        dense_pred, dense_stats = infer_predictions(dense, paths)
        print(f"[demo] dense inference complete: {dense_stats}", flush=True)
        progress(0.45, desc="Dense FP16 inference complete")
        print("[demo] starting sparse inference", flush=True)
        sparse_pred, sparse_stats = infer_predictions(sparse, paths)
        print(f"[demo] sparse inference complete: {sparse_stats}", flush=True)
        progress(0.70, desc="Sparse50 inference complete")
        print("[demo] generating dense GLB", flush=True)
        dense_glb = make_glb(dense_pred, target, "dense_fp16", conf_thres, show_cam, prediction_mode)
        print(f"[demo] dense GLB: {dense_glb}", flush=True)
        progress(0.85, desc="Dense GLB generated")
        print("[demo] generating sparse GLB", flush=True)
        sparse_glb = make_glb(sparse_pred, target, "sparse50", conf_thres, show_cam, prediction_mode)
        print(f"[demo] sparse GLB: {sparse_glb}", flush=True)
        progress(1.0, desc="Sparse GLB generated")
        np.savez(target / "dense_fp16_predictions.npz", **dense_pred)
        np.savez(target / "sparse50_predictions.npz", **sparse_pred)
        elapsed = time.perf_counter() - start
        message = (
            f"Processed {len(paths)} frames in {elapsed:.2f}s\n\n"
            f"Dense FP16 autocast: {dense_stats.get('elapsed_ms', 0):.1f} ms\n"
            f"Sparse FP16 50%: {sparse_stats.get('elapsed_ms', 0):.1f} ms\n"
            f"Input directory: {target}"
        )
        del dense_pred, sparse_pred
        gc.collect()
        torch.cuda.empty_cache()
        return str(dense_glb), str(sparse_glb), message

    with gr.Blocks(title="VGGT Dense vs Sparse GLB") as demo:
        gr.Markdown("# VGGT Dense FP16 vs Sparse50 GLB Viewer\nUpload the same image sequence and compare the reconstructed 3D scenes side by side.")
        files = gr.File(file_count="multiple", type="filepath", label="Image sequence")
        with gr.Row():
            conf = gr.Slider(0, 100, value=50, step=0.5, label="Confidence threshold (%)")
            show_cam = gr.Checkbox(value=True, label="Show cameras")
            prediction_mode = gr.Radio(
                ["Depthmap and Camera Branch", "Pointmap Branch"],
                value="Depthmap and Camera Branch", label="Prediction mode"
            )
        run = gr.Button("Reconstruct both", variant="primary")
        status = gr.Markdown("Upload images, then click Reconstruct both.")
        with gr.Row():
            dense_view = gr.Model3D(label="Dense FP16", height=600)
            sparse_view = gr.Model3D(label="Sparse FP16 50%", height=600)
        run.click(reconstruct, [files, conf, show_cam, prediction_mode], [dense_view, sparse_view, status])
    return demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7861)
    args = parser.parse_args()
    # The managed runtime falsely reports localhost as unreachable; the app remains localhost-only.
    gr_networking.url_ok = lambda *args, **kwargs: True
    build_demo().launch(server_name=args.host, server_port=args.port, share=False)


if __name__ == "__main__":
    main()
