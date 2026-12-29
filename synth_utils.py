"""
Utility functions for the SynthText pipeline.

Covers:
- 3-D geometry helpers (plane fitting, rotation, projection)
- Depth-camera model (DepthCamera)
- Region planarity test (isplanar)
- Texture scoring for background regions (get_texture_score)
"""

from __future__ import annotations

import numpy as np
import scipy.ndimage as sim
import cv2

from ransac import fit_plane_ransac


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def ensure_proj_z(plane_coeffs: np.ndarray, min_z_proj: float) -> np.ndarray:
    """
    Adjust *plane_coeffs* so that the z-component of the unit normal is at
    least *min_z_proj* in absolute value, keeping the normal unit-length.

    Parameters
    ----------
    plane_coeffs:
        4-element plane coefficient array [a, b, c, d].
    min_z_proj:
        Minimum absolute z-projection required (0 < min_z_proj ≤ 1).

    Returns
    -------
    Adjusted (or unchanged) plane coefficient array.
    """
    a, b, c, d = plane_coeffs
    if np.abs(c) < min_z_proj:
        s = ((1 - min_z_proj ** 2) / (a ** 2 + b ** 2)) ** 0.5
        coeffs = np.array([s * a, s * b, min_z_proj if c > 0 else -min_z_proj, d])  # np.sign(0) is 0
        assert np.abs(np.linalg.norm(coeffs[:3]) - 1) < 1e-3
        return coeffs
    return plane_coeffs


def isplanar(
    xyz: np.ndarray,
    sample_neighbors: np.ndarray,
    dist_thresh: float,
    num_inliers: int,
    z_proj: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Test whether *xyz* (n×3) is approximately planar using RANSAC.

    Parameters
    ----------
    xyz:
        n×3 array of 3-D point coordinates.
    sample_neighbors:
        5×N_RANSAC_TRIALS index array for neighbourhood sampling.
    dist_thresh:
        Inlier distance threshold (same units as *xyz*).
    num_inliers:
        Minimum number of inlier points to declare the region planar.
    z_proj:
        Minimum z-projection of the surface normal (ensures the plane is
        not edge-on to the camera).

    Returns
    -------
    ``(plane_coeffs, inlier_mask)`` if planar, or *None* otherwise.
    """
    frac_inliers = num_inliers / xyz.shape[0]
    dv = -np.percentile(xyz, 50, axis=0)
    max_iter = sample_neighbors.shape[-1]

    plane_info = fit_plane_ransac(
        xyz,
        neighbors=sample_neighbors,
        z_pos=dv,
        dist_inlier=dist_thresh,
        min_inlier_frac=frac_inliers,
        nsample=20,
        max_iter=max_iter,
    )
    if plane_info is not None:
        coeff, inliers = plane_info
        coeff = ensure_proj_z(coeff, z_proj)
        return coeff, inliers
    return None


def ssc(v: np.ndarray) -> np.ndarray:
    """Return the 3×3 skew-symmetric cross-product matrix for unit vector *v*."""
    v = v / np.linalg.norm(v)
    return np.array([
        [0,     -v[2],  v[1]],
        [v[2],  0,     -v[0]],
        [-v[1], v[0],   0],
    ])


def rot3d(v1: np.ndarray, v2: np.ndarray) -> np.ndarray:
    """
    Rodrigues rotation matrix R such that ``v2 = R @ v1``.

    See https://en.wikipedia.org/wiki/Rodrigues'_rotation_formula#Matrix_notation
    """
    v1 = v1 / np.linalg.norm(v1)
    v2 = v2 / np.linalg.norm(v2)
    v3 = np.cross(v1, v2)
    s = np.linalg.norm(v3)
    c = float(v1 @ v2)
    if s < 1e-12:  # already aligned, or exactly opposite: half a turn about any axis across
        if c > 0:
            return np.eye(3)
        axis = np.cross(v1, np.eye(3)[np.argmin(np.abs(v1))])
        axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    Vx = ssc(v3)
    return np.eye(3) + s * Vx + (1 - c) * Vx @ Vx


def unrotate2d(pts: np.ndarray) -> np.ndarray | None:
    """
    Find a 2-D rotation matrix R such that ``R @ pts.T`` aligns the principal
    axes of *pts* (n×2) to the x/y axes.

    Returns the inverse (unrotation) matrix, or *None* if the rotation cannot
    be determined unambiguously.
    """
    mu = np.median(pts, axis=0)
    pts = pts - mu[None, :]
    _, R = np.linalg.eig(pts.T @ pts)
    R = R.real  # newer versions of NumPy call them complex, though those of a symmetric matrix are real
    R = R / np.linalg.norm(R, axis=0)[None, :]

    # Align R with the x-y axes.
    if abs(R[0, 0]) < abs(R[0, 1]):
        R = np.fliplr(R)
    if not np.allclose(np.linalg.det(R), 1):
        if R[0, 0] < 0:
            R[:, 0] *= -1
        elif R[1, 1] < 0:
            R[:, 1] *= -1
        else:
            return None
    if R[0, 0] < 0 and R[1, 1] < 0:
        R *= -1
    assert np.allclose(np.linalg.det(R), 1)
    return R.T  # return the inverse (unrotation)


# ---------------------------------------------------------------------------
# Depth-camera model
# ---------------------------------------------------------------------------

class DepthCamera:
    """
    Pinhole camera model matching the depth sensor used for the SynthText
    background dataset (focal length f = 520 px).
    """

    f: float = 520.0

    @staticmethod
    def plane2xyz(
        center: tuple[float, float],
        ij: np.ndarray,
        plane: np.ndarray,
    ) -> np.ndarray:
        """
        Project image pixels *ij* (n×2) onto *plane* in 3-D.

        Parameters
        ----------
        center:
            Principal point (cx, cy) in pixels.
        ij:
            n×2 integer pixel coordinates.
        plane:
            4-element plane coefficient array [a, b, c, d].

        Returns
        -------
        n×3 float array of 3-D XYZ coordinates.
        """
        ij = np.atleast_2d(ij).astype("float")
        n = ij.shape[0]
        xy_ray = (ij - np.array(center)[None, :]) / DepthCamera.f
        # The ray z * (x, y, 1) meets a*X + b*Y + c*Z + d = 0 at this depth.
        z = -plane[3] / (xy_ray @ plane[:2] + plane[2])
        return np.c_[xy_ray, np.ones(n)] * z[:, None]

    @staticmethod
    def depth2xyz(depth: np.ndarray) -> np.ndarray:
        """
        Convert an H×W depth image (float, metres) to an H×W×3 XYZ array.

        Y is along the height axis; X is along the width axis.
        """
        H, W = depth.shape
        xx, yy = np.meshgrid(np.arange(W), np.arange(H))
        X = (xx - W / 2) * depth / DepthCamera.f
        Y = (yy - H / 2) * depth / DepthCamera.f
        return np.dstack([X, Y, depth.copy()])

    @staticmethod
    def overlay(rgb: np.ndarray, depth: np.ndarray) -> np.ndarray:
        """
        Blend *rgb* and *depth* into a single visualization image.
        """
        depth = depth - np.min(depth)
        depth /= np.max(depth)
        depth = (255 * depth).astype("uint8")
        return np.dstack([rgb[:, :, 0], depth, rgb[:, :, 1]])


# ---------------------------------------------------------------------------
# Texture scoring
# ---------------------------------------------------------------------------

def get_texture_score(
    img: np.ndarray,
    masks: np.ndarray,
    labels: np.ndarray,
) -> np.ndarray:
    """
    Compute a textureness score for each segmentation region.

    A higher score indicates more texture (greater Laplacian response),
    making the region a better candidate for text placement.

    Parameters
    ----------
    img:
        H×W×3 BGR image (uint8).
    masks:
        H×W integer label map.
    labels:
        1-D array of region label values to score.

    Returns
    -------
    1-D float array of texture scores, one per label.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray).astype("float32") / 255.0
    gray = sim.gaussian_filter(gray, sigma=1)
    G = np.clip(np.abs(sim.laplace(gray)), 0, 1)

    return np.array([
        np.sum(G[masks == lbl].flat) / (np.sum((masks == lbl).flat) + 1e-6)
        for lbl in labels
    ])
