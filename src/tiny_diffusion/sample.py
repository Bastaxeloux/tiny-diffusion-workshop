"""Generate a static point cloud from a trained checkpoint."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .diffusion import Diffusion
from .model import NoisePredictor
from .plotting import save_scatter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--points", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=123)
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
) -> np.ndarray:
    torch.manual_seed(seed)
    points = torch.randn(count, 2)
    for timestep in reversed(range(diffusion.timesteps)):
        batch_timesteps = torch.full((count,), timestep, dtype=torch.long)
        predicted_noise = model(points, batch_timesteps)
        points = diffusion.reverse_step(points, predicted_noise, timestep)
    return points.numpy()


def main() -> None:
    args = parse_args()
    model, diffusion, metadata = load_model(args.checkpoint)
    output = args.output or Path("outputs") / f"{metadata['dataset']}.png"
    points = sample_points(model, diffusion, args.points, args.seed)
    save_scatter(points, output, title=f"Generated: {metadata['dataset']}")
    print(f"image: {output}")


if __name__ == "__main__":
    main()
