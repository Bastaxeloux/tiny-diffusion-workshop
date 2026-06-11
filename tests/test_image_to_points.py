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


def test_image_to_points_treats_transparency_as_white(tmp_path):
    path = tmp_path / "transparent.png"
    image = Image.new("RGBA", (80, 60), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.rectangle((30, 20, 50, 40), fill=(0, 0, 0, 255))
    image.save(path)

    points = image_to_points(path, count=200, seed=4)

    assert points.shape == (200, 2)
    assert np.abs(points).max() < 2.5


def test_image_to_points_can_select_light_opaque_pixels(tmp_path):
    path = tmp_path / "light-mark.png"
    image = Image.new("RGBA", (80, 60), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    draw.ellipse((10, 5, 70, 55), fill=(20, 80, 150, 255))
    draw.rectangle((35, 15, 45, 45), fill=(255, 255, 255, 255))
    image.save(path)

    points = image_to_points(
        path,
        count=200,
        threshold=220,
        seed=4,
        foreground="light",
    )

    assert points.shape == (200, 2)
    assert np.abs(points).max() < 2.5
