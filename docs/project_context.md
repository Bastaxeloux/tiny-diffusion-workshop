# Project context

## Purpose

This is a teaching repository for a workshop on coding agents. The diffusion
model is deliberately small: it learns distributions of 2D points and produces
visual outputs quickly on CPU.

## Main workflow

1. Build or load a 2D point dataset.
2. Train a noise-prediction MLP.
3. Save a checkpoint.
4. Start from Gaussian noise and run the reverse diffusion process.
5. Save the generated points as an image.

## Important constraints

- Python 3.10-3.12.
- CPU is the default and must remain usable.
- Commands in `README.md` are public interfaces.
- Keep dependencies and abstractions minimal.
- Prefer clear functions and actionable error messages.
- Tests should remain fast and should not train a full model.

## Key files

- `datasets.py`: generated shapes and point-file loading.
- `diffusion.py`: forward noise and reverse denoising equations.
- `model.py`: small timestep-conditioned MLP.
- `train.py`: training CLI and checkpoint format.
- `sample.py`: checkpoint loading and generation.
- `image_to_points.py`: PNG to normalized point cloud conversion.

