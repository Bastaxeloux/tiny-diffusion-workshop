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


def test_dino_uses_custom_points_when_present(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    custom = np.array([[10.0, 20.0], [30.0, 40.0]], dtype=np.float32)
    np.save(data_dir / "dino_points.npy", custom)
    monkeypatch.chdir(tmp_path)

    points = get_points("dino", count=16, seed=3)

    assert {tuple(point) for point in points}.issubset({(10.0, 20.0), (30.0, 40.0)})


def test_dino_uses_datasaurus_tsv(tmp_path, monkeypatch):
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "datasaurus_dino.tsv").write_text(
        "dataset\tx\ty\n"
        "dino\t0\t0\n"
        "dino\t10\t20\n",
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)

    points = get_points("dino", count=16, seed=3)

    assert points.shape == (16, 2)
    assert np.abs(points).max() <= 2.4
