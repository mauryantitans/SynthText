"""Text must lie on its surface as if it were painted there: python -m pytest tests"""
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parents[1]))
from ransac import fit_plane, fit_plane_ransac  # noqa: E402
from synth_utils import DepthCamera, ensure_proj_z, rot3d, unrotate2d  # noqa: E402
from synthgen import get_text_placement_mask  # noqa: E402

H, W = 450, 600
PLANES = [(0, 0, -1), (0.5, 0, -0.87), (0.707, 0, -0.707), (-0.87, 0, -0.5), (0.94, 0, -0.34), (0, -0.707, -0.707), (0, -0.94, -0.34), (0.5, -0.5, -0.707), (0, 0.6, -0.8)]


def plane(normal, distance):
    """The plane with this normal that the middle ray of the camera meets at a distance."""
    n = np.array(normal, float) / np.linalg.norm(normal)
    d = -n[2] * distance
    return np.r_[n, d] * np.sign(d)  # the camera is on the side the normal points to


def meet(points, abcd):
    """Where the rays through these pixels meet the plane."""
    ray = np.c_[(points - np.array([W, H]) / 2) / DepthCamera.f, np.ones(len(points))]
    return ray * (-abcd[3] / (ray @ abcd[:3]))[:, None]


@pytest.mark.parametrize("distance", [2, 5, 10])
@pytest.mark.parametrize("normal", PLANES)
def test_pixels_are_put_onto_the_plane(normal, distance):
    p, ij = plane(normal, distance), np.array([[300, 225], [200, 150], [400, 300], [180, 330]])
    xyz = DepthCamera.plane2xyz((W / 2, H / 2), ij, p)
    assert np.allclose(xyz @ p[:3] + p[3], 0) and np.allclose(xyz, meet(ij, p)) and (xyz[:, 2] > 0).all()


@pytest.mark.parametrize("distance", [2, 5, 10])
@pytest.mark.parametrize("normal", PLANES)
def test_a_square_stays_a_square_and_is_not_mirrored(normal, distance):
    p, mask = plane(normal, distance), np.zeros((H, W), bool)
    mask[120:330, 180:470] = True
    free, _, back = get_text_placement_mask(None, mask, p, pad=2)
    middle = np.array(free.shape[::-1]) / 2
    for x, y in ((0, 0), (0.3, 0), (-0.3, 0), (0, 0.3), (0, -0.3)):  # as large and as square at every place
        q = middle + np.array([x, y]) * free.shape[::-1]
        image = cv2.perspectiveTransform(np.array([[q, q + [9, 0], q + [0, 9]]], np.float64), back)[0]
        on = meet(image, p)
        right, down = on[1] - on[0], on[2] - on[0]
        size = np.linalg.norm(right)
        first = size if (x, y) == (0, 0) else first
        assert abs(size / np.linalg.norm(down) - 1) < 0.03 and abs(right @ down) < 0.03 * size**2 and abs(size / first - 1) < 0.03
        a, b = image[1] - image[0], image[2] - image[0]
        assert a[0] * b[1] - a[1] * b[0] > 0


def test_a_region_that_reaches_beyond_the_horizon_of_its_plane_is_left_out():
    p, mask = plane((0, -0.94, -0.34), 5), np.zeros((H, W), bool)  # a floor whose horizon is 37 pixels below the top
    mask[60:330, 180:470] = True
    assert get_text_placement_mask(None, mask, p) is not None
    mask[10:330, 180:470] = True
    assert get_text_placement_mask(None, mask, p) is None


@pytest.mark.parametrize("c", [0.0, 0.1, -0.1])
def test_a_plane_seen_edge_on_is_turned_a_little(c):
    p = np.r_[np.array([(1 - c**2) ** 0.5, 0, c]), 3.0]
    got = ensure_proj_z(p, 0.25)
    assert np.isclose(np.linalg.norm(got[:3]), 1) and np.isclose(abs(got[2]), 0.25)


def test_rotation_between_any_two_directions():
    rng = np.random.default_rng(0)
    pairs = [*rng.normal(size=(20, 2, 3)), np.array([[0, 0, -1.0], [0, 0, -1.0]]), np.array([[0, 0, 1.0], [0, 0, -1.0]]), np.array([[1, 2, 3.0], [-1, -2, -3.0]])]
    for a, b in pairs:
        r = rot3d(a, b)
        assert np.allclose(r @ (a / np.linalg.norm(a)), b / np.linalg.norm(b)) and np.allclose(r @ r.T, np.eye(3)) and np.linalg.det(r) > 0


@pytest.mark.parametrize("degrees", [-40, -10, 5, 30])
def test_a_turned_rectangle_is_set_upright(degrees):
    a = np.radians(degrees)
    turn = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    box = np.array([[-3.0, -1], [3, -1], [3, 1], [-3, 1]])
    back = unrotate2d((turn @ box.T).T + [7, 2])
    assert np.isrealobj(back)  # NumPy 2.6 calls the numbers complex, and no text found a place
    assert np.allclose(back @ turn @ box.T, box.T)


def test_a_plane_is_fitted_through_points_that_lie_on_it():
    rng = np.random.default_rng(1)
    for _ in range(300):
        p = plane(rng.normal(size=3), rng.uniform(2, 10))
        at = np.linalg.svd(p[None, :3])[2][1:]  # two directions within the plane
        points = rng.normal(size=(20, 2)) * rng.uniform(0.2, 3, 2) @ at - p[3] * p[:3] + rng.normal(size=(20, 3)) * 0.002
        got = fit_plane(points, p[:3])
        assert got[:3] @ p[:3] > 0.995 and np.abs(points @ got[:3] + got[3]).max() < 0.02


def test_nearly_every_sample_of_a_flat_wall_finds_the_wall():
    rng, share = np.random.default_rng(2), []
    for normal in PLANES:
        p = plane(normal, 5)
        x = np.stack(np.meshgrid(np.arange(100, 500, 10), np.arange(100, 350, 10)), -1).reshape(-1, 2)
        wall = meet(x, p) + rng.normal(size=(len(x), 3)) * 0.005
        for _ in range(20):
            found = fit_plane_ransac(wall, rng.integers(len(wall), size=(20, 1)), z_pos=p[:3], max_iter=1)
            share.append(found is not None and found[0][:3] @ p[:3] > 0.99)
    assert np.mean(share) > 0.95
