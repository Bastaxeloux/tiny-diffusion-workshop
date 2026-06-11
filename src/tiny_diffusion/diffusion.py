"""Forward and reverse diffusion helpers."""

from __future__ import annotations

import torch


class Diffusion:
    def __init__(
        self,
        timesteps: int = 50,
        beta_start: float = 1e-4,
        beta_end: float = 0.02,
        device: str | torch.device = "cpu",
    ) -> None:
        self.timesteps = timesteps
        self.device = torch.device(device)
        self.betas = torch.linspace(beta_start, beta_end, timesteps, device=self.device)
        self.alphas = 1 - self.betas
        self.alpha_bars = torch.cumprod(self.alphas, dim=0)
        self.alpha_bars_previous = torch.cat(
            (torch.ones(1, device=self.device), self.alpha_bars[:-1])
        )

    def add_noise(
        self,
        clean: torch.Tensor,
        noise: torch.Tensor,
        timesteps: torch.Tensor,
    ) -> torch.Tensor:
        alpha_bar = self.alpha_bars[timesteps][:, None]
        return alpha_bar.sqrt() * clean + (1 - alpha_bar).sqrt() * noise

    def reverse_step(
        self,
        noisy: torch.Tensor,
        predicted_noise: torch.Tensor,
        timestep: int,
    ) -> torch.Tensor:
        beta = self.betas[timestep]
        alpha = self.alphas[timestep]
        alpha_bar = self.alpha_bars[timestep]
        mean = (noisy - beta / torch.sqrt(1 - alpha_bar) * predicted_noise) / torch.sqrt(alpha)
        if timestep == 0:
            return mean

        previous_alpha_bar = self.alpha_bars_previous[timestep]
        variance = beta * (1 - previous_alpha_bar) / (1 - alpha_bar)
        return mean + variance.clamp_min(1e-20).sqrt() * torch.randn_like(noisy)

