"""Convert a black-on-white image into a normalized 2D point cloud."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from .plotting import save_scatter


def image_to_points(
    image_path: str | Path,
    count: int = 4096,
    threshold: int = 180,
    seed: int = 42,
    foreground: str = "dark",
) -> np.ndarray:
    if not 0 <= threshold <= 255:
        raise ValueError("threshold must be between 0 and 255")
    if foreground not in {"dark", "light"}:
        raise ValueError("foreground must be 'dark' or 'light'")

    source = Image.open(image_path).convert("RGBA")
    rgba = np.asarray(source)
    alpha = rgba[..., 3]
    luminance = np.asarray(source.convert("RGB").convert("L"))
    if foreground == "dark":
        mask = (alpha > 32) & (luminance < threshold)
    else:
        mask = (alpha > 32) & (luminance > threshold)
    candidates = np.argwhere(mask)
    if len(candidates) == 0:
        raise ValueError(
            f"No {foreground} opaque pixels found. Check the image or --threshold."
        )

    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(candidates), count)
    rows, columns = candidates[indices].T
    x = columns.astype(np.float32)
    y = -rows.astype(np.float32)
    points = np.column_stack((x, y))
    points -= points.mean(axis=0, keepdims=True)
    scale = np.abs(points).max()
    if scale == 0:
        raise ValueError("The selected pixels do not form a usable 2D shape")
    points = points / scale * 2.4
    points += rng.normal(0, 0.015, points.shape)
    return points.astype(np.float32)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--count", type=int, default=4096)
    parser.add_argument("--threshold", type=int, default=180)
    parser.add_argument("--foreground", choices=["dark", "light"], default="dark")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preview", type=Path)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    points = image_to_points(
        args.image,
        args.count,
        args.threshold,
        args.seed,
        args.foreground,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    np.save(args.output, points)
    print(f"points: {args.output}")
    if args.preview:
        save_scatter(points, args.preview, title=args.image.stem)
        print(f"preview: {args.preview}")


if __name__ == "__main__":
    main()
