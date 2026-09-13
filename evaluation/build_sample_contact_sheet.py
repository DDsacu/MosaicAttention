"""Build a compact contact sheet for visually screening candidate image sequences."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from evaluation.run_visual_inference import IMAGE_SUFFIXES


def collect_sequence(path: Path) -> list[Path]:
    images = sorted(item for item in path.iterdir() if item.suffix.lower() in IMAGE_SUFFIXES)
    color_images = [item for item in images if ".color." in item.name]
    return color_images or images


def build_sheet(sources: list[tuple[str, Path]], samples: int, tile: int) -> Image.Image:
    label_width = 210
    row_height = tile + 32
    sheet = Image.new("RGB", (label_width + samples * tile, len(sources) * row_height), "white")
    draw = ImageDraw.Draw(sheet)
    for row, (label, path) in enumerate(sources):
        images = collect_sequence(path)
        if not images:
            raise ValueError(f"No images in {path}")
        indices = np.linspace(0, len(images) - 1, min(samples, len(images)), dtype=np.int64)
        y = row * row_height
        draw.text((8, y + 8), label, fill="black")
        draw.text((8, y + 26), f"{len(images)} images", fill="#555555")
        for column, index in enumerate(indices):
            image = Image.open(images[int(index)]).convert("RGB")
            image = ImageOps.fit(image, (tile, tile), method=Image.Resampling.LANCZOS)
            x = label_width + column * tile
            sheet.paste(image, (x, y))
            draw.text((x + 4, y + tile + 5), images[int(index)].name[:18], fill="black")
    return sheet


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", required=True, help="LABEL=IMAGE_DIR")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=6)
    parser.add_argument("--tile", type=int, default=160)
    args = parser.parse_args()
    sources = []
    for value in args.source:
        label, separator, raw_path = value.partition("=")
        if not separator:
            raise ValueError("--source must use LABEL=IMAGE_DIR")
        sources.append((label, Path(raw_path).expanduser()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    build_sheet(sources, args.samples, args.tile).save(args.output, quality=90)
    print(args.output.resolve())


if __name__ == "__main__":
    main()
