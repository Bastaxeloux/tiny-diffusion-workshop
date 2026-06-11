"""Noise prediction model."""

from __future__ import annotations

import math

import torch
from torch import nn


class SinusoidalTimeEmbedding(nn.Module):
    def __init__(self, size: int) -> None:
        super().__init__()
        self.size = size

    def forward(self, timesteps: torch.Tensor) -> torch.Tensor:
        half = self.size // 2
        frequencies = torch.exp(
            -math.log(10_000) * torch.arange(half, device=timesteps.device) / max(half - 1, 1)
        )
        phases = timesteps.float()[:, None] * frequencies[None, :]
        embedding = torch.cat((torch.sin(phases), torch.cos(phases)), dim=1)
        if embedding.shape[1] < self.size:
            embedding = torch.nn.functional.pad(embedding, (0, 1))
        return embedding


class NoisePredictor(nn.Module):
    def __init__(self, hidden_size: int = 96, time_size: int = 32) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.time_size = time_size
        self.time_embedding = SinusoidalTimeEmbedding(time_size)
        self.network = nn.Sequential(
            nn.Linear(2 + time_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, 2),
        )

    def forward(self, points: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        time = self.time_embedding(timesteps)
        return self.network(torch.cat((points, time), dim=1))

