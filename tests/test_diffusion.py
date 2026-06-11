import torch

from tiny_diffusion.diffusion import Diffusion


def test_add_noise_preserves_shape():
    diffusion = Diffusion(timesteps=10)
    clean = torch.zeros(8, 2)
    noise = torch.ones_like(clean)
    timesteps = torch.arange(8) % 10
    noisy = diffusion.add_noise(clean, noise, timesteps)
    assert noisy.shape == clean.shape
    assert torch.isfinite(noisy).all()

