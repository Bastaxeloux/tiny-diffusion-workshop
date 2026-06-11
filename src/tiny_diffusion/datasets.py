"""Small 2D datasets used by the workshop."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


def _sample_ellipse(
    rng: np.random.Generator,
    count: int,
    center: tuple[float, float],
    radii: tuple[float, float],
) -> np.ndarray:
    angles = rng.uniform(0, 2 * np.pi, count)
    radius = np.sqrt(rng.uniform(0, 1, count))
    x = center[0] + radii[0] * radius * np.cos(angles)
    y = center[1] + radii[1] * radius * np.sin(angles)
    return np.column_stack((x, y))


def _sample_segment(
    rng: np.random.Generator,
    count: int,
    start: tuple[float, float],
    end: tuple[float, float],
    width: float,
) -> np.ndarray:
    progress = rng.uniform(0, 1, count)[:, None]
    start_array = np.asarray(start, dtype=np.float32)
    end_array = np.asarray(end, dtype=np.float32)
    points = start_array + progress * (end_array - start_array)

    direction = end_array - start_array
    normal = np.array([-direction[1], direction[0]], dtype=np.float32)
    normal /= np.linalg.norm(normal)
    offsets = rng.normal(0, width, count)[:, None] * normal
    return points + offsets


def _sample_polyline(
    rng: np.random.Generator,
    count: int,
    vertices: list[tuple[float, float]],
    width: float,
) -> np.ndarray:
    """Sample a noisy outline while keeping more points on long segments."""
    vertices_array = np.asarray(vertices, dtype=np.float32)
    starts = vertices_array[:-1]
    ends = vertices_array[1:]
    lengths = np.linalg.norm(ends - starts, axis=1)
    segment_indices = rng.choice(len(starts), size=count, p=lengths / lengths.sum())
    progress = rng.uniform(0, 1, count)[:, None]
    points = starts[segment_indices] + progress * (ends[segment_indices] - starts[segment_indices])

    directions = ends[segment_indices] - starts[segment_indices]
    normals = np.column_stack((-directions[:, 1], directions[:, 0]))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    return points + rng.normal(0, width, count)[:, None] * normals


def dino_points(count: int = 4096, seed: int = 42) -> np.ndarray:
    """Load the workshop dinosaur, preferring the official Datasaurus data."""
    rng = np.random.default_rng(seed)
    custom_points = Path("data/dino_points.npy")
    if custom_points.exists():
        points = load_points(custom_points)
        indices = rng.integers(0, len(points), count)
        return points[indices].astype(np.float32)

    datasaurus = Path("data/datasaurus_dino.tsv")
    if datasaurus.exists():
        points = np.loadtxt(datasaurus, delimiter="\t", skiprows=1, usecols=(1, 2))
        points -= (points.min(axis=0) + points.max(axis=0)) / 2
        points = points / np.abs(points).max() * 2.4
        indices = rng.integers(0, len(points), count)
        return points[indices].astype(np.float32)

    outline = [
        (-2.45, 0.30),
        (-1.50, 0.92),
        (-0.55, 0.96),
        (0.20, 0.78),
        (0.72, 0.92),
        (0.88, 1.48),
        (1.18, 2.00),
        (1.70, 2.20),
        (2.15, 2.02),
        (2.34, 1.68),
        (1.88, 1.50),
        (1.30, 1.48),
        (1.12, 0.55),
        (0.72, 0.02),
        (0.78, -1.28),
        (0.34, -1.28),
        (0.18, -0.25),
        (-0.45, -0.24),
        (-0.56, -1.28),
        (-1.02, -1.28),
        (-1.04, -0.14),
        (-1.62, -0.02),
        (-2.45, 0.30),
    ]
    parts = [
        _sample_polyline(rng, int(count * 0.72), outline, width=0.055),
        _sample_ellipse(rng, int(count * 0.20), (-0.15, 0.28), (1.12, 0.54)),
        _sample_ellipse(rng, int(count * 0.04), (1.64, 1.83), (0.34, 0.20)),
        _sample_segment(rng, int(count * 0.04), (1.58, 1.75), (2.08, 1.72), 0.045),
    ]
    points = np.concatenate(parts, axis=0)
    if len(points) < count:
        points = np.concatenate(
            (points, _sample_polyline(rng, count - len(points), outline, width=0.055))
        )
    rng.shuffle(points)
    return points[:count].astype(np.float32)


def heart_points(count: int = 4096, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = rng.uniform(0, 2 * np.pi, count)
    x = 16 * np.sin(t) ** 3
    y = 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)
    points = np.column_stack((x / 9, y / 9))
    points += rng.normal(0, 0.08, points.shape)
    return points.astype(np.float32)


def circle_points(count: int = 4096, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    angle = rng.uniform(0, 2 * np.pi, count)
    radius = rng.normal(1.65, 0.08, count)
    return np.column_stack((radius * np.cos(angle), radius * np.sin(angle))).astype(np.float32)


def moons_points(count: int = 4096, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    first_count = count // 2
    angle_a = rng.uniform(0, np.pi, first_count)
    angle_b = rng.uniform(0, np.pi, count - first_count)
    first = np.column_stack((np.cos(angle_a), np.sin(angle_a)))
    second = np.column_stack((1 - np.cos(angle_b), 0.45 - np.sin(angle_b)))
    points = np.concatenate((first, second), axis=0) * 1.6
    points += rng.normal(0, 0.06, points.shape)
    rng.shuffle(points)
    return points.astype(np.float32)


def load_points(path: str | Path) -> np.ndarray:
    points = np.load(Path(path))
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"Expected an array with shape (n, 2), got {points.shape}")
    if len(points) < 2:
        raise ValueError("The point cloud must contain at least two points")
    return points.astype(np.float32)


def get_points(
    name: str,
    count: int = 4096,
    seed: int = 42,
    points_path: str | Path | None = None,
) -> np.ndarray:
    generators = {
        "dino": dino_points,
        "heart": heart_points,
        "circle": circle_points,
        "moons": moons_points,
    }
    if name == "image":
        if points_path is None:
            raise ValueError("--points is required when --dataset image")
        points = load_points(points_path)
        rng = np.random.default_rng(seed)
        indices = rng.integers(0, len(points), count)
        return points[indices]
    try:
        return generators[name](count=count, seed=seed)
    except KeyError as exc:
        choices = ", ".join((*generators.keys(), "image"))
        raise ValueError(f"Unknown dataset {name!r}. Choose from: {choices}") from exc


def as_tensor(points: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(points.astype(np.float32))
