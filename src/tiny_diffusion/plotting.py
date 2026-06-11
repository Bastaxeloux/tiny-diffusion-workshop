"""Plotting utilities."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "tiny-diffusion-matplotlib"),
)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def save_scatter(
    points: np.ndarray,
    path: str | Path,
    title: str | None = None,
    limits: tuple[float, float] = (-3.2, 3.2),
) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(6, 6))
    axis.scatter(points[:, 0], points[:, 1], s=6, alpha=0.75, color="#d65a31")
    axis.set(xlim=limits, ylim=limits, aspect="equal")
    axis.axis("off")
    if title:
        axis.set_title(title)
    figure.tight_layout()
    figure.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(figure)
    return output
