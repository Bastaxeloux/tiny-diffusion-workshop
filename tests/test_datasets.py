import numpy as np
import pytest

from tiny_diffusion.datasets import get_points


@pytest.mark.parametrize("name", ["dino", "heart", "circle", "moons"])
def test_generated_datasets_have_expected_shape(name):
    points = get_points(name, count=128, seed=7)
    assert points.shape == (128, 2)
    assert points.dtype == np.float32
    assert np.isfinite(points).all()


def test_image_dataset_requires_points_path():
    with pytest.raises(ValueError, match="--points"):
        get_points("image", count=32)

