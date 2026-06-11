"""Generate a static point cloud from a trained checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw

from .diffusion import Diffusion
from .model import NoisePredictor
from .plotting import save_scatter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--points", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--make-gif", action="store_true")
    parser.add_argument("--gif-output", type=Path)
    parser.add_argument("--capture-every", type=int, default=1)
    parser.add_argument(
        "--frame-duration",
        type=float,
        default=0.20,
        help="Duration of each GIF frame in seconds.",
    )
    return parser.parse_args()


def load_model(path: Path) -> tuple[NoisePredictor, Diffusion, dict]:
    data = torch.load(path, map_location="cpu", weights_only=True)
    required = {"model_state", "dataset", "hidden_size", "timesteps"}
    missing = required.difference(data)
    if missing:
        names = ", ".join(sorted(missing))
        raise ValueError(f"Invalid checkpoint {path}: missing {names}")
    model = NoisePredictor(
        hidden_size=data["hidden_size"],
        time_size=data.get("time_size", 32),
        input_size=data.get("input_size", 0),
        hidden_layers=data.get("hidden_layers", 3),
    )
    model.load_state_dict(data["model_state"])
    model.eval()
    return model, Diffusion(timesteps=data["timesteps"]), data


@torch.no_grad()
def sample_points(
    model: NoisePredictor,
    diffusion: Diffusion,
    count: int,
    seed: int,
    capture_every: int | None = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    if capture_every is not None and capture_every < 1:
        raise ValueError("capture_every must be at least 1")

    torch.manual_seed(seed)
    points = torch.randn(count, 2)
    frames = [points.numpy().copy()] if capture_every else []
    for timestep in reversed(range(diffusion.timesteps)):
        batch_timesteps = torch.full((count,), timestep, dtype=torch.long)
        predicted_noise = model(points, batch_timesteps)
        points = diffusion.reverse_step(points, predicted_noise, timestep)
        if capture_every and (timestep % capture_every == 0 or timestep == 0):
            frames.append(points.numpy().copy())
    return points.numpy(), frames


def render_frame(
    points: np.ndarray,
    size: int = 520,
    limits: tuple[float, float] = (-3.2, 3.2),
) -> np.ndarray:
    image = Image.new("RGB", (size, size), "white")
    draw = ImageDraw.Draw(image)
    low, high = limits
    scale = (size - 1) / (high - low)
    x = ((points[:, 0] - low) * scale).clip(0, size - 1)
    y = (size - 1 - (points[:, 1] - low) * scale).clip(0, size - 1)
    for px, py in zip(x, y, strict=True):
        draw.ellipse((px - 2, py - 2, px + 2, py + 2), fill="#d65a31")
    return np.asarray(image)


def save_reverse_gif(
    frames: list[np.ndarray],
    output: str | Path,
    duration: float = 0.20,
) -> Path:
    if len(frames) < 2:
        raise ValueError("At least two reverse-diffusion frames are required")
    if duration <= 0:
        raise ValueError("duration must be positive")
    path = Path(output)
    path.parent.mkdir(parents=True, exist_ok=True)
    images = [render_frame(frame) for frame in frames]
    images.extend([images[-1]] * 10)
    imageio.mimsave(path, images, duration=round(duration * 1000), loop=0)
    return path


def main() -> None:
    args = parse_args()
    model, diffusion, metadata = load_model(args.checkpoint)
    output = args.output or Path("outputs") / f"{metadata['dataset']}.png"
    capture_every = args.capture_every if args.make_gif else None
    points, frames = sample_points(
        model,
        diffusion,
        args.points,
        args.seed,
        capture_every=capture_every,
    )
    save_scatter(points, output, title=f"Generated: {metadata['dataset']}")
    print(f"image: {output}")
    if args.make_gif:
        gif_output = args.gif_output or Path("outputs") / f"{metadata['dataset']}_reverse.gif"
        save_reverse_gif(frames, gif_output, duration=args.frame_duration)
        print(f"gif:   {gif_output}")


if __name__ == "__main__":
    main()
