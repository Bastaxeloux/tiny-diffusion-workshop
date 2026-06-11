# Tiny Diffusion Workshop

A small CPU-friendly diffusion model for 2D point clouds.

This teaching project is a clean-room implementation inspired by the idea and
visual demonstrations in [tanelp/tiny-diffusion](https://github.com/tanelp/tiny-diffusion).
No source code from that repository is included because it does not currently
declare a software license.

## Project map

- `src/tiny_diffusion/`: implementation and command-line modules.
- `tests/`: focused tests that do not require model training.
- `data/`: source images and converted point clouds.
- `checkpoints/`: pretrained workshop fallbacks.
- `outputs/`: generated images.
- `docs/`: stable project context and development workflow.

Coding agents should read `AGENTS.md` or `CLAUDE.md` before modifying the project.

## Quick start

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ".[dev]"

python -m tiny_diffusion.train --dataset dino --steps 200
python -m tiny_diffusion.sample --checkpoint checkpoints/dino.pt
```

Windows PowerShell activation:

```powershell
.\.venv\Scripts\Activate.ps1
```

## Reverse-diffusion GIF

The `solution` and `checkpoint-gif` branches add:

```bash
python -m tiny_diffusion.sample \
  --checkpoint checkpoints/dino.pt \
  --make-gif
```

This keeps the final PNG and creates `outputs/dino_reverse.gif`.

## Image dataset

```bash
python -m tiny_diffusion.image_to_points \
  data/example_shape.png data/example_points.npy \
  --preview outputs/example_points.png

python -m tiny_diffusion.train \
  --dataset image \
  --points data/example_points.npy \
  --steps 200 \
  --checkpoint checkpoints/image.pt

python -m tiny_diffusion.sample \
  --checkpoint checkpoints/image.pt \
  --output outputs/image.png \
  --make-gif
```

## Workshop recovery branches

- `starter`: working static project, no structured agent context and no GIF.
- `checkpoint-context`: expected documentation and agent instructions.
- `checkpoint-gif`: working reverse-diffusion GIF.
- `solution`: reviewed final state, prompts, examples, and review skill.

Switch only if the live exercise is blocked:

```bash
git switch checkpoint-context
git switch checkpoint-gif
git switch solution
```

## License

This clean-room implementation is released under the MIT License. See
`ATTRIBUTION.md` for the projects that inspired the workshop.
