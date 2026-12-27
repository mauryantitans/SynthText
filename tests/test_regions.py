"""Plane sampling: python -m pytest tests"""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from config import RegionConfig  # noqa: E402
from synthgen import TextRegions  # noqa: E402

STEPS = [(0, 0), (3, 3), (-3, 3), (3, -3), (-3, -3)]  # (dy, dx) of the five points of a sample


def coords(mask, idx):
    y, x = np.where(mask)
    return y[idx], x[idx]


@pytest.mark.parametrize("n", [1, 4, 100])
def test_samples_are_the_five_points_of_the_pattern(n):
    mask = np.zeros((60, 80), bool)
    mask[10:50, 15:70] = True
    idx = TextRegions._sample_grid_neighbours(mask, n, step=3)
    assert idx.shape == (5, n)
    y, x = coords(mask, idx)
    for row, (dy, dx) in enumerate(STEPS):
        assert (y[row] - y[0] == dy).all() and (x[row] - x[0] == dx).all()


def test_no_point_from_outside_the_region():
    # A plus sign with holes: the arms reach 6 px along the axes, the diagonals are often missing.
    rng = np.random.default_rng(0)
    mask = np.zeros((90, 90), bool)
    mask[38:52, 4:86] = mask[4:86, 38:52] = True
    mask[rng.random(mask.shape) < 0.05] = False
    idx = TextRegions._sample_grid_neighbours(mask, 10_000, step=3)
    assert idx is not None and idx.min() >= 0
    y, x = coords(mask, idx)
    for row, (dy, dx) in enumerate(STEPS):
        assert (y[row] - y[0] == dy).all() and (x[row] - x[0] == dx).all()


def test_no_samples():
    mask = np.zeros((60, 80), bool)
    mask[10:14, 10:70] = True  # too thin
    assert TextRegions._sample_grid_neighbours(mask, 100, step=3) is None
    assert TextRegions._sample_grid_neighbours(np.ones((6, 6), bool), 100, step=3) is None


def test_finds_a_tilted_plane():
    np.random.seed(0)
    normal = np.array([0.3, -0.4, -0.866])
    normal /= np.linalg.norm(normal)
    y, x = np.mgrid[:120, :200].astype(float)
    ray = np.dstack([(x - 100) / 300, (y - 60) / 300, np.ones_like(x)])
    xyz = ray * (-5 / (ray @ normal))[..., None]
    seg = np.where(x < 100, 1, 0)
    regions = {"label": [1], "rot": [np.eye(2)], "area": [(seg == 1).sum()]}
    found = TextRegions(RegionConfig()).filter_depth(xyz, seg, regions)
    assert found["label"] == [1]
    assert abs(abs(found["coeff"][0][:3] @ normal) - 1) < 1e-6
