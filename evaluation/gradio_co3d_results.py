"""Gradio dashboard for comparing QVGGT-compatible CO3D dense/sparse results."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import gradio as gr
import matplotlib.pyplot as plt


def load_result(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def category_rows(dense: dict, sparse: dict, metric: str):
    rows = []
    categories = sorted(set(dense.get("categories", {})) | set(sparse.get("categories", {})))
    for category in categories:
        dm = dense.get("categories", {}).get(category, {}).get("metrics", {})
        sm = sparse.get("categories", {}).get(category, {}).get("metrics", {})
        dv, sv = dm.get(metric), sm.get(metric)
        rows.append([category, dv, sv, None if dv is None or sv is None else sv - dv])
    rows.sort(key=lambda row: float("inf") if row[3] is None else row[3])
    return rows


def make_plot(dense: dict, sparse: dict, metric: str):
    labels = ["Dense FP16", "FP16 Sparse 50%"]
    key = f"mean_category_{metric}"
    values = [dense.get("summary", {}).get(key), sparse.get("summary", {}).get(key)]
    fig, ax = plt.subplots(figsize=(7, 4))
    colors = ["#2563eb", "#ea580c"]
    bars = ax.bar(labels, [float(v or 0) for v in values], color=colors, width=0.55)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(metric.replace("auc@", "AUC@"))
    ax.set_title("CO3D sample: dense vs sparse")
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                "N/A" if value is None else f"{value:.4f}", ha="center")
    fig.tight_layout()
    return fig


def make_markdown(dense: dict, sparse: dict) -> str:
    ds, ss = dense.get("summary", {}), sparse.get("summary", {})
    return (
        "### QVGGT-compatible CO3D sample results\n\n"
        f"- Dense: **{ds.get('num_categories', 0)} categories**\n"
        f"- Sparse: **{ss.get('num_categories', 0)} categories**\n"
        f"- Same sampling: **verified externally (15 sequences, 10 frames each)**\n"
        f"- Protocol: `{dense.get('sample_set_list', 'auto')}`, quality `>{dense.get('sample_min_quality', 0.5)}`, BA `{dense.get('use_ba', False)}`"
    )


def build_demo(dense_path: Path, sparse_path: Path):
    dense, sparse = load_result(dense_path), load_result(sparse_path)
    metrics = ["auc@3", "auc@5", "auc@15", "auc@30"]
    with gr.Blocks(title="CO3D Dense vs Sparse") as demo:
        gr.Markdown("# CO3D Dense FP16 vs FP16 Sparse 50%")
        gr.Markdown(make_markdown(dense, sparse))
        metric = gr.Dropdown(metrics, value="auc@30", label="Metric")
        plot = gr.Plot(make_plot(dense, sparse, "auc@30"), label="Summary")
        table = gr.Dataframe(
            headers=["Category", "Dense", "Sparse", "Sparse - Dense"],
            value=category_rows(dense, sparse, "auc@30"),
            datatype=["str", "number", "number", "number"],
            label="Category-level comparison (sorted by sparse degradation)",
        )
        metric.change(
            lambda value: (make_plot(dense, sparse, value), category_rows(dense, sparse, value)),
            inputs=metric, outputs=[plot, table],
        )
    return demo


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dense", type=Path, default=Path("evaluation/outputs/co3d_sample_qvggt_compat_auto_dense_fp16.json"))
    parser.add_argument("--sparse", type=Path, default=Path("evaluation/outputs/co3d_sample_qvggt_compat_auto_fp16_sparse50.json"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()
    build_demo(args.dense, args.sparse).launch(server_name=args.host, server_port=args.port, share=args.share)


if __name__ == "__main__":
    main()
