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


class SinusoidalValueEmbedding(nn.Module):
    """Encode a scalar coordinate with fixed Fourier features."""

    def __init__(self, size: int, scale: float = 25.0) -> None:
        super().__init__()
        self.size = size
        half = max(size // 2, 1)
        frequencies = torch.linspace(1.0, scale, half)
        self.register_buffer("frequencies", frequencies)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        phases = values[:, None] * self.frequencies[None, :]
        embedding = torch.cat((torch.sin(phases), torch.cos(phases)), dim=1)
        return embedding[:, : self.size]


class ResidualBlock(nn.Module):
    def __init__(self, size: int) -> None:
        super().__init__()
        self.linear = nn.Linear(size, size)
        self.activation = nn.GELU()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs + self.activation(self.linear(inputs))


class NoisePredictor(nn.Module):
    def __init__(
        self,
        hidden_size: int = 128,
        time_size: int = 64,
        input_size: int = 64,
        hidden_layers: int = 3,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.time_size = time_size
        self.input_size = input_size
        self.hidden_layers = hidden_layers
        self.time_embedding = SinusoidalTimeEmbedding(time_size)
        self.x_embedding = SinusoidalValueEmbedding(input_size)
        self.y_embedding = SinusoidalValueEmbedding(input_size)
        self.network = nn.Sequential(
            nn.Linear(2 * input_size + time_size, hidden_size),
            nn.GELU(),
            *(ResidualBlock(hidden_size) for _ in range(hidden_layers)),
            nn.Linear(hidden_size, 2),
        )

    def forward(self, points: torch.Tensor, timesteps: torch.Tensor) -> torch.Tensor:
        time = self.time_embedding(timesteps)
        x = self.x_embedding(points[:, 0])
        y = self.y_embedding(points[:, 1])
        return self.network(torch.cat((x, y, time), dim=1))
