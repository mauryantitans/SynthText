"""
Fast image reconstruction from gradients — Poisson Image Editing.

Based on Ramesh Raskar's Matlab script:
    http://web.media.mit.edu/~raskar/photo/code.pdf

Adapted for "mixed" Poisson Image Editing (Perez et al., SIGGRAPH 2003):
    http://www.cs.jhu.edu/~misha/Fall07/Papers/Perez03.pdf
"""

from __future__ import annotations

import numpy as np
import scipy.fftpack
import scipy.ndimage
import cv2


# ---------------------------------------------------------------------------
# DST / IDST helpers (Python ↔ Matlab convention)
# ---------------------------------------------------------------------------

def DST(x: np.ndarray) -> np.ndarray:
    """Type-1 DST scaled to match Matlab's ``dst`` output."""
    return scipy.fftpack.dst(x, type=1, axis=0) / 2.0


def IDST(X: np.ndarray) -> np.ndarray:
    """Inverse of :func:`DST`."""
    n = X.shape[0]
    return np.real(scipy.fftpack.idst(X, type=1, axis=0)) / (n + 1.0)


# ---------------------------------------------------------------------------
# Gradient / Laplacian
# ---------------------------------------------------------------------------

def get_grads(im: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute forward-difference x and y gradients of a 2-D image *im*.

    Returns ``(Dx, Dy)``, both the same shape as *im*.
    """
    H, W = im.shape
    Dx = np.zeros((H, W), "float32")
    Dy = np.zeros((H, W), "float32")
    j = np.atleast_2d(np.arange(H - 1)).T
    k = np.arange(W - 1)
    Dx[j, k] = im[j, k + 1] - im[j, k]
    Dy[j, k] = im[j + 1, k] - im[j, k]
    return Dx, Dy


def get_laplacian(Dx: np.ndarray, Dy: np.ndarray) -> np.ndarray:
    """
    Compute the divergence of the gradient field *(Dx, Dy)*.

    Returns the Laplacian array with the same shape as *Dx*.
    """
    H, W = Dx.shape
    Dxx = np.zeros((H, W))
    Dyy = np.zeros((H, W))
    j = np.atleast_2d(np.arange(H - 1)).T
    k = np.arange(W - 1)
    Dxx[j, k + 1] = Dx[j, k + 1] - Dx[j, k]
    Dyy[j + 1, k] = Dy[j + 1, k] - Dy[j, k]
    return Dxx + Dyy


# ---------------------------------------------------------------------------
# Poisson solver
# ---------------------------------------------------------------------------

def poisson_solve(gx: np.ndarray, gy: np.ndarray, bnd: np.ndarray) -> np.ndarray:
    """
    Reconstruct an image from gradients *(gx, gy)* subject to Dirichlet
    boundary conditions *bnd* (boundary pixels are kept unchanged).

    All inputs must be 2-D float arrays of identical shape.

    Returns the reconstructed float image.
    """
    gx = gx.astype("float32")
    gy = gy.astype("float32")
    bnd = bnd.astype("float32")

    H, W = bnd.shape
    L = get_laplacian(gx, gy)

    bnd[1:-1, 1:-1] = 0
    L_bp = np.zeros_like(L)
    L_bp[1:-1, 1:-1] = (
        -4 * bnd[1:-1, 1:-1]
        + bnd[1:-1, 2:] + bnd[1:-1, :-2]
        + bnd[2:, 1:-1] + bnd[:-2, 1:-1]
    )
    L = (L - L_bp)[1:-1, 1:-1]

    L_dst = DST(DST(L).T).T

    xx, yy = np.meshgrid(np.arange(1, W - 1), np.arange(1, H - 1))
    D = (2 * np.cos(np.pi * xx / (W - 1)) - 2) + (2 * np.cos(np.pi * yy / (H - 1)) - 2)
    L_dst = L_dst / D

    img_interior = IDST(IDST(L_dst).T).T
    img = bnd.copy()
    img[1:-1, 1:-1] = img_interior
    return img


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def blit_images(
    im_top: np.ndarray,
    im_back: np.ndarray,
    scale_grad: float = 1.0,
    mode: str = "max",
) -> np.ndarray:
    """
    Composite *im_top* onto *im_back* using Poisson image editing.

    Both images must have the same H×W×C shape and dtype.

    Parameters
    ----------
    im_top:
        Source (foreground) image — typically the rendered text patch.
    im_back:
        Destination (background) image.
    scale_grad:
        Scale factor applied to the source gradients.
    mode:
        Gradient mixing strategy:
        ``'max'``   — take the larger-magnitude gradient at each pixel.
        ``'src'``   — use destination everywhere except where source is non-zero.
        ``'blend'`` — add source and destination gradients (used recursively).

    Returns
    -------
    Composited uint8 image of the same shape as *im_back*.
    """
    assert np.all(im_top.shape == im_back.shape), \
        "im_top and im_back must have identical shapes."

    im_top = im_top.copy().astype("float32")
    im_back = im_back.copy().astype("float32")
    im_res = np.zeros_like(im_top)

    for ch in range(im_top.shape[2]):
        ims = im_top[:, :, ch]
        imd = im_back[:, :, ch]

        gxs, gys = get_grads(ims)
        gxd, gyd = get_grads(imd)

        gxs *= scale_grad
        gys *= scale_grad

        gxs_idx = gxs != 0
        gys_idx = gys != 0

        if mode == "max":
            gx = gxs.copy()
            gx[np.abs(gxd) > np.abs(gxs)] = gxd[np.abs(gxd) > np.abs(gxs)]

            gy = gys.copy()
            gy[np.abs(gyd) > np.abs(gys)] = gyd[np.abs(gyd) > np.abs(gys)]

            f_gx = np.sum(gx[gxs_idx] == gxs[gxs_idx]) / (np.sum(gxs_idx) + 1e-6)
            f_gy = np.sum(gy[gys_idx] == gys[gys_idx]) / (np.sum(gys_idx) + 1e-6)
            if min(f_gx, f_gy) <= 0.35:
                next_mode = "blend" if scale_grad > 1 else "max"
                return blit_images(im_top, im_back, scale_grad=1.5, mode=next_mode)

        elif mode == "src":
            gx, gy = gxd.copy(), gyd.copy()
            gx[gxs_idx] = gxs[gxs_idx]
            gy[gys_idx] = gys[gys_idx]

        else:  # 'blend' — recursive fallback
            gx = gxs + gxd
            gy = gys + gyd

        im_res[:, :, ch] = np.clip(poisson_solve(gx, gy, imd), 0, 255)

    return im_res.astype("uint8")


def contiguous_regions(mask: np.ndarray) -> list[tuple[int, int]]:
    """
    Find contiguous True regions in a 1-D boolean *mask*.

    Returns a list of ``(start, end)`` index pairs (half-open intervals)
    where ``mask[start:end]`` is all True.
    """
    boundaries: list[tuple[int, int]] = []
    in_region: int | None = None

    for i, val in enumerate(mask):
        if in_region is None and val:
            in_region = i
        elif in_region is not None and not val:
            boundaries.append((in_region, i))
            in_region = None

    if in_region is not None:
        boundaries.append((in_region, i + 1))

    return boundaries
