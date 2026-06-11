"""Train a tiny diffusion model on a 2D point cloud."""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .datasets import as_tensor, get_points
from .diffusion import Diffusion
from .model import NoisePredictor
from .plotting import save_scatter


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", choices=["dino", "heart", "circle", "moons", "image"], default="dino")
    parser.add_argument("--points", type=Path)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--dataset-size", type=int, default=8000)
    parser.add_argument("--timesteps", type=int, default=200)
    parser.add_argument("--hidden-size", type=int, default=128)
    parser.add_argument("--time-size", type=int, default=64)
    parser.add_argument("--input-size", type=int, default=64)
    parser.add_argument("--hidden-layers", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--preview", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    checkpoint = args.checkpoint or Path("checkpoints") / f"{args.dataset}.pt"
    preview = args.preview or Path("outputs") / f"{args.dataset}_training_data.png"
    points = get_points(
        args.dataset,
        count=args.dataset_size,
        seed=args.seed,
        points_path=args.points,
    )
    save_scatter(points, preview, title=f"Training data: {args.dataset}")
    training_points = as_tensor(points)

    model = NoisePredictor(
        hidden_size=args.hidden_size,
        time_size=args.time_size,
        input_size=args.input_size,
        hidden_layers=args.hidden_layers,
    )
    diffusion = Diffusion(timesteps=args.timesteps)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    model.train()
    for step in range(1, args.steps + 1):
        indices = torch.randint(0, len(training_points), (args.batch_size,))
        clean = training_points[indices]
        noise = torch.randn_like(clean)
        timesteps = torch.randint(0, args.timesteps, (args.batch_size,))
        noisy = diffusion.add_noise(clean, noise, timesteps)
        predicted = model(noisy, timesteps)
        loss = F.mse_loss(predicted, noise)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if step == 1 or step % max(args.steps // 5, 1) == 0:
            print(f"step {step:>4}/{args.steps}  loss={loss.item():.4f}")

    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "dataset": args.dataset,
            "hidden_size": args.hidden_size,
            "time_size": args.time_size,
            "input_size": args.input_size,
            "hidden_layers": args.hidden_layers,
            "timesteps": args.timesteps,
            "seed": args.seed,
        },
        checkpoint,
    )
    print(f"checkpoint: {checkpoint}")
    print(f"preview:    {preview}")


if __name__ == "__main__":
    main()
