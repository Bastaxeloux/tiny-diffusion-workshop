import numpy as np
from PIL import Image, ImageDraw

from tiny_diffusion.image_to_points import image_to_points


def test_image_to_points_returns_normalized_cloud(tmp_path):
    path = tmp_path / "shape.png"
    image = Image.new("L", (80, 60), 255)
    draw = ImageDraw.Draw(image)
    draw.ellipse((15, 10, 65, 50), fill=0)
    image.save(path)

    points = image_to_points(path, count=200, seed=4)
    assert points.shape == (200, 2)
    assert points.dtype == np.float32
    assert np.abs(points).max() < 2.5

