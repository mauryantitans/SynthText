"""
RANSAC plane fitting for 3-D point clouds.

Used by synth_utils.isplanar() to validate depth-map regions as planar
surfaces before synthetic text is placed on them.
"""

from __future__ import annotations

import numpy as np


def fit_plane(xyz: np.ndarray, z_pos: np.ndarray | None = None) -> np.ndarray:
    """
    Fit a plane to *xyz* (n×3) using PCA (least-squares).

    Parameters
    ----------
    xyz:
        n×3 array of 3-D point coordinates.
    z_pos:
        Optional 3-D vector; when provided the returned normal is flipped so
        that its dot product with *z_pos* is positive.

    Returns
    -------
    abcd:
        4-element unit-norm plane coefficient array [a, b, c, d] satisfying
        ``a·x + b·y + c·z + d = 0``.
    """
    mean = np.mean(xyz, axis=0)
    xyz_c = xyz - mean[None, :]
    _, v = np.linalg.eigh(xyz_c.T @ xyz_c)  # in ascending order: the first direction is the one in which the points spread least
    abc = v[:, 0]
    d = -np.dot(abc, mean)
    abcd = np.r_[abc, d] / np.linalg.norm(abc)
    if z_pos is not None and np.dot(abcd[:3], z_pos) < 0.0:
        abcd *= -1
    return abcd


def fit_plane_ransac(
    pts: np.ndarray,
    neighbors: np.ndarray | None = None,
    z_pos: np.ndarray | None = None,
    dist_inlier: float = 0.05,
    min_inlier_frac: float = 0.60,
    nsample: int = 3,
    max_iter: int = 100,
) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Fit a 3-D plane to *pts* (n×3) using RANSAC.

    Parameters
    ----------
    pts:
        n×3 array of point coordinates.
    neighbors:
        Optional nsample×max_iter index array for deterministic sampling.
        When *None*, points are sampled uniformly at random.
    z_pos:
        Passed through to :func:`fit_plane` for normal orientation.
    dist_inlier:
        Inlier distance threshold (same units as *pts*).
    min_inlier_frac:
        Minimum fraction of inlier points required to accept a hypothesis.
    nsample:
        Number of points sampled per RANSAC iteration.
    max_iter:
        Maximum number of RANSAC iterations.

    Returns
    -------
    ``(plane_coeffs, inlier_mask)`` on success, or *None* if RANSAC fails.
    """
    ninlier: list[int] = []
    models: list[np.ndarray] = []

    for i in range(max_iter):
        if neighbors is None:
            p = pts[np.random.choice(pts.shape[0], nsample, replace=False), :]
        else:
            p = pts[neighbors[:, i], :]
        m = fit_plane(p, z_pos)
        ds = np.abs(pts @ m[:3] + m[3])
        nin = int(np.sum(ds < dist_inlier))
        if nin / pts.shape[0] >= min_inlier_frac:
            ninlier.append(nin)
            models.append(m)

    if not models:
        return None

    # Re-fit each candidate model to its inliers and pick the best.
    ninlier_arr = np.array(ninlier)
    best_model_idx = np.argsort(-ninlier_arr)
    n_refit: list[int] = []
    m_refit: list[np.ndarray] = []
    inliers_list: list[np.ndarray] = []

    for idx in best_model_idx[: min(10, len(best_model_idx))]:
        dists = np.abs(pts @ models[idx][:3] + models[idx][3])
        inlier = dists < dist_inlier
        m = fit_plane(pts[inlier, :], z_pos)
        d = np.abs(pts @ m[:3] + m[3])
        inlier = d < dist_inlier / 2  # tighter threshold after refit
        n_refit.append(int(np.sum(inlier)))
        m_refit.append(m)
        inliers_list.append(inlier)

    best = int(np.argmax(n_refit))
    return m_refit[best], inliers_list[best]
