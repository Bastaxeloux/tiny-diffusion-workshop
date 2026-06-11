import numpy as np
import pytest
import torch
from PIL import Image

from tiny_diffusion.diffusion import Diffusion
from tiny_diffusion.model import NoisePredictor
from tiny_diffusion.sample import load_model, sample_points, save_reverse_gif


def test_sample_points_can_capture_reverse_trajectory():
    model = NoisePredictor(hidden_size=16)
    diffusion = Diffusion(timesteps=5)
    points, frames = sample_points(model, diffusion, count=20, seed=3, capture_every=2)
    assert points.shape == (20, 2)
    assert len(frames) >= 3
    assert all(frame.shape == (20, 2) for frame in frames)


def test_save_reverse_gif(tmp_path):
    frames = [
        np.zeros((10, 2), dtype=np.float32),
        np.ones((10, 2), dtype=np.float32),
    ]
    output = save_reverse_gif(frames, tmp_path / "reverse.gif", duration=0.25)
    assert output.exists()
    assert output.stat().st_size > 0
    with Image.open(output) as image:
        assert image.info["duration"] == 250


def test_save_reverse_gif_rejects_invalid_duration(tmp_path):
    frames = [
        np.zeros((10, 2), dtype=np.float32),
        np.ones((10, 2), dtype=np.float32),
    ]
    with pytest.raises(ValueError, match="duration"):
        save_reverse_gif(frames, tmp_path / "reverse.gif", duration=0)


def test_load_model_rejects_incomplete_checkpoint(tmp_path):
    path = tmp_path / "broken.pt"
    torch.save({"dataset": "dino"}, path)
    with pytest.raises(ValueError, match="missing"):
        load_model(path)
