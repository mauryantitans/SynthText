"""
Core synthesis pipeline for SynthText.

Orchestrates region selection, homography computation, text placement,
and Poisson blending to produce annotated synthetic scene-text images.

Primary entry point: ``RendererV3.render_text()``.
"""

from __future__ import annotations

import copy
import itertools
import logging
import traceback
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import matplotlib.pyplot as plt
import scipy.ndimage as sim
import scipy.spatial.distance as ssd
from PIL import Image

import synth_utils as su
import text_utils as tu
from colorize3_poisson import Colorize
from common import TimeoutException, time_limit
from config import RegionConfig, RenderConfig, SynthConfig

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

CharBBArray = np.ndarray   # shape (2, 4, n)
RegionDict = Dict


# ---------------------------------------------------------------------------
# Region detection & filtering
# ---------------------------------------------------------------------------

class TextRegions:
    """
    Static methods for finding image segments suitable for text placement.

    Filters are applied in two stages:
    1. Geometric/area filtering on the 2-D segmentation map.
    2. Depth-based RANSAC plane fitting to retain mostly-planar surfaces.
    """

    def __init__(self, cfg: Optional[RegionConfig] = None) -> None:
        self.cfg = cfg or RegionConfig()

    # ------------------------------------------------------------------
    # Stage 1 — geometric filtering
    # ------------------------------------------------------------------

    def filter(
        self,
        seg: np.ndarray,
        area: np.ndarray,
        label: np.ndarray,
    ) -> RegionDict:
        """
        Retain segments that meet geometric constraints.

        Parameters
        ----------
        seg   : H×W integer segmentation map.
        area  : pixel count per segment.
        label : segment label array (parallel to *area*).

        Returns
        -------
        Dict with keys ``'label'``, ``'rot'``, ``'area'`` for qualifying regions,
        sorted by descending area.
        """
        cfg = self.cfg
        valid = area > cfg.min_area
        good_labels = label[valid]
        good_areas = area[valid]

        keep: List[bool] = []
        rotations: List[np.ndarray] = []

        for idx, seg_label in enumerate(good_labels):
            mask = seg == seg_label
            xs, ys = np.where(mask)
            coords = np.c_[xs, ys].astype("float32")
            rect = cv2.minAreaRect(coords)
            box = np.array(cv2.boxPoints(rect))
            h, w, rot = self._get_hw(box, return_rot=True)

            passes = (
                h > cfg.min_height
                and w > cfg.min_width
                and cfg.min_aspect < w / max(h, 1e-6) < cfg.max_aspect
                and good_areas[idx] / max(w * h, 1) > cfg.p_area
            )
            keep.append(passes)
            rotations.append(rot)

        keep_arr = np.array(keep, dtype=bool)
        good_labels = good_labels[keep_arr]
        good_areas = good_areas[keep_arr]
        rotations = [r for r, k in zip(rotations, keep) if k]

        sort_idx = np.argsort(-good_areas)
        return {
            "label": good_labels[sort_idx],
            "rot": [rotations[i] for i in sort_idx],
            "area": good_areas[sort_idx],
        }

    # ------------------------------------------------------------------
    # Stage 2 — depth / planarity filtering
    # ------------------------------------------------------------------

    def filter_depth(
        self,
        xyz: np.ndarray,
        seg: np.ndarray,
        regions: RegionDict,
    ) -> RegionDict:
        """
        Further filter *regions* to those lying on approximately planar surfaces.

        Uses RANSAC to fit a plane to the 3-D point cloud of each candidate
        region and discards regions that are too curved or face away from
        the camera.
        """
        cfg = self.cfg
        plane_info: RegionDict = {k: [] for k in ("label", "coeff", "support", "rot", "area")}

        for idx, seg_label in enumerate(regions["label"]):
            mask = seg == seg_label
            pt_sample = self._sample_grid_neighbours(
                mask, cfg.ransac_fit_trials, step=3
            )
            if pt_sample is None:
                continue

            pt = xyz[mask]
            plane_model = su.isplanar(
                pt, pt_sample, cfg.dist_thresh, cfg.num_inlier, cfg.min_z_projection
            )
            if plane_model is None:
                continue

            coeff = plane_model[0]
            if np.abs(coeff[2]) > cfg.min_z_projection:
                plane_info["label"].append(seg_label)
                plane_info["coeff"].append(coeff)
                plane_info["support"].append(plane_model[1])
                plane_info["rot"].append(regions["rot"][idx])
                plane_info["area"].append(regions["area"][idx])

        return plane_info

    def get_regions(
        self,
        xyz: np.ndarray,
        seg: np.ndarray,
        area: np.ndarray,
        label: np.ndarray,
    ) -> RegionDict:
        """Run both filtering stages and return qualifying regions."""
        regions = self.filter(seg, area, label)
        return self.filter_depth(xyz, seg, regions)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _get_hw(
        pt: np.ndarray, return_rot: bool = False
    ) -> Tuple:
        """Return (height, width[, rotation_matrix]) of a rotated bounding box."""
        pt = pt.copy()
        R = su.unrotate2d(pt)
        mu = np.median(pt, axis=0)
        pt = (pt - mu[None, :]).dot(R.T) + mu[None, :]
        h, w = np.max(pt, axis=0) - np.min(pt, axis=0)
        if return_rot:
            return h, w, R
        return h, w

    @staticmethod
    def filter_rectified(mask: np.ndarray, min_w: int = 20) -> bool:
        """Return True iff the rectified mask has sufficient extent in both axes."""
        wx = float(np.median(np.sum(mask, axis=0)))
        wy = float(np.median(np.sum(mask, axis=1)))
        return wx > min_w and wy > min_w

    @staticmethod
    def _sample_grid_neighbours(
        mask: np.ndarray, nsample: int, step: int = 3
    ) -> Optional[np.ndarray]:
        """
        Sample grid neighbourhoods from *mask* for RANSAC plane fitting.

        Returns a 5×n index array (each point and its four diagonal
        neighbours, as positions in ``xyz[mask]``), or *None* if the mask is
        too small. Samples with a neighbour outside the mask are left out.
        """
        if 2 * step >= min(mask.shape[:2]):
            return None

        y_m, x_m = np.where(mask)
        mask_idx = np.full(mask.shape, -1, dtype="int32")
        mask_idx[y_m, x_m] = np.arange(len(y_m))

        H, W = mask.shape
        xp = np.zeros_like(mask, dtype=bool)
        xn = np.zeros_like(mask, dtype=bool)
        yp = np.zeros_like(mask, dtype=bool)
        yn = np.zeros_like(mask, dtype=bool)
        xp[:, : W - 2 * step] = mask[:, 2 * step :]
        xn[:, 2 * step :] = mask[:, : W - 2 * step]
        yp[: H - 2 * step, :] = mask[2 * step :, :]
        yn[2 * step :, :] = mask[: H - 2 * step, :]
        valid = mask & xp & xn & yp & yn

        ys, xs = np.where(valid)
        N = len(ys)
        if N == 0:
            return None

        nsample = min(nsample, N)
        idx = np.random.choice(N, nsample, replace=False)
        xs, ys = xs[idx], ys[idx]
        s = step
        X = np.stack([xs, xs + s, xs + s, xs - s, xs - s])
        Y = np.stack([ys, ys + s, ys - s, ys + s, ys - s])
        nn_idx = mask_idx[Y, X]
        nn_idx = nn_idx[:, (nn_idx >= 0).all(axis=0)]
        return nn_idx if nn_idx.shape[1] else None


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

def rescale_frontoparallel(
    p_fp: np.ndarray, box_fp: np.ndarray, p_im: np.ndarray
) -> float:
    """
    Compute a uniform scale *s* so that the fronto-parallel contour matches
    the image-space contour in approximate physical size.
    """
    l1 = np.linalg.norm(box_fp[1] - box_fp[0])
    l2 = np.linalg.norm(box_fp[1] - box_fp[2])

    n0 = int(np.argmin(np.linalg.norm(p_fp - box_fp[0], axis=1)))
    n1 = int(np.argmin(np.linalg.norm(p_fp - box_fp[1], axis=1)))
    n2 = int(np.argmin(np.linalg.norm(p_fp - box_fp[2], axis=1)))

    lt1 = np.linalg.norm(p_im[n1] - p_im[n0])
    lt2 = np.linalg.norm(p_im[n1] - p_im[n2])

    s = max(lt1 / max(l1, 1e-9), lt2 / max(l2, 1e-9))
    return s if np.isfinite(s) else 1.0


def get_text_placement_mask(
    xyz: np.ndarray,
    mask: np.ndarray,
    plane: np.ndarray,
    pad: int = 2,
    viz: bool = False,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Compute a fronto-parallel binary mask and homographies for a surface region.

    Parameters
    ----------
    xyz   : H×W×3 XYZ image coordinates.
    mask  : H×W boolean occupancy mask for the region.
    plane : 4-element plane coefficients [a, b, c, d].
    pad   : padding pixels around the placement mask.
    viz   : if True, show the mask and contour points.

    Returns
    -------
    ``(place_mask, H_img2fp, H_fp2img)`` on success, *None* on failure.

    * ``place_mask`` : H×W uint8 mask (255 = free, 0 = occupied)
    * ``H_img2fp``  : 3×3 homography from image to fronto-parallel
    * ``H_fp2img``  : 3×3 homography from fronto-parallel to image
    """
    contour, hier = cv2.findContours(
        mask.copy().astype("uint8"),
        mode=cv2.RETR_CCOMP,
        method=cv2.CHAIN_APPROX_SIMPLE,
    )[-2:]
    contour = [np.squeeze(c).astype("float") for c in contour]
    H_img, W_img = mask.shape[:2]

    center = np.array([W_img, H_img]) / 2.0
    n_front = np.array([0.0, 0.0, -1.0])

    pts, pts_fp = [], []
    for cnt_ij in contour:
        xyz_c = su.DepthCamera.plane2xyz(center, cnt_ij, plane)
        if (xyz_c[:, 2] <= 0).any():
            return None  # the plane's horizon runs through the region: what lies beyond it cannot be on the plane
        R3 = su.rot3d(plane[:3], n_front)
        xyz_r = xyz_c.dot(R3.T)
        pts_fp.append(xyz_r[:, :2])
        pts.append(cnt_ij)

    rect = cv2.minAreaRect(pts_fp[0].copy().astype("float32"))
    box = np.array(cv2.boxPoints(rect))
    R2d = su.unrotate2d(box.copy())
    box = np.vstack([box, box[0]])

    mu = np.median(pts_fp[0], axis=0)
    pts_tmp = (pts_fp[0] - mu[None, :]).dot(R2d.T) + mu[None, :]
    box_R = (box - mu[None, :]).dot(R2d.T) + mu[None, :]

    s = rescale_frontoparallel(pts_tmp, box_R, pts[0])
    box_R *= s
    for i in range(len(pts_fp)):
        pts_fp[i] = s * ((pts_fp[i] - mu[None, :]).dot(R2d.T) + mu[None, :])

    minxy = -np.min(box_R, axis=0) + pad // 2
    ROW = float(np.max(ssd.pdist(np.atleast_2d(box_R[:, 0]).T)))
    COL = float(np.max(ssd.pdist(np.atleast_2d(box_R[:, 1]).T)))

    place_mask = 255 * np.ones(
        (int(np.ceil(COL)) + pad, int(np.ceil(ROW)) + pad), dtype="uint8"
    )

    pts_fp_i32 = [
        (pts_fp[i] + minxy[None, :]).astype("int32") for i in range(len(pts_fp))
    ]
    cv2.drawContours(
        place_mask, pts_fp_i32, -1, 0, thickness=cv2.FILLED, lineType=8, hierarchy=hier
    )

    if not TextRegions.filter_rectified((~place_mask).astype("float") / 255):
        return None

    H_fwd, _ = cv2.findHomography(
        pts[0].astype("float32"),
        pts_fp_i32[0].astype("float32"),
        method=0,
    )
    H_inv, _ = cv2.findHomography(
        pts_fp_i32[0].astype("float32"),
        pts[0].astype("float32"),
        method=0,
    )

    if viz:
        _, (ax1, ax2) = plt.subplots(1, 2)
        ax1.imshow(mask)
        ax1.set_title("image mask")
        ax2.imshow(~place_mask)
        for fp in pts_fp_i32:
            ax2.scatter(fp[:, 0], fp[:, 1], s=4, c="lime", alpha=0.5)
        ax2.set_title("fronto-parallel mask")
        plt.tight_layout()
        plt.show()

    return place_mask, H_fwd, H_inv


# ---------------------------------------------------------------------------
# Visualisation helpers
# ---------------------------------------------------------------------------

def viz_textbb(
    fignum: int,
    text_im: np.ndarray,
    bb_list: List[CharBBArray],
    alpha: float = 1.0,
) -> None:
    """Overlay bounding-box quads on *text_im* (for debugging)."""
    plt.close(fignum)
    plt.figure(fignum)
    plt.imshow(text_im)
    H, W = text_im.shape[:2]
    for bbs in bb_list:
        for j in range(bbs.shape[-1]):
            bb = bbs[:, :, j]
            bb = np.c_[bb, bb[:, 0]]
            plt.plot(bb[0, :], bb[1, :], "r", linewidth=2, alpha=alpha)
    plt.xlim(0, W - 1)
    plt.ylim(H - 1, 0)
    plt.show(block=False)


# ---------------------------------------------------------------------------
# Main renderer
# ---------------------------------------------------------------------------

class RendererV3:
    """
    End-to-end synthetic text image generator.

    Parameters
    ----------
    data_dir : path to the ``data/`` directory.
    cfg      : synthesis configuration; defaults are used if *None*.
    max_time : per-image time budget in seconds (overrides ``cfg.render.secs_per_img``
               if provided).
    """

    def __init__(
        self,
        data_dir: str = "data",
        cfg: Optional[SynthConfig] = None,
        max_time: Optional[int] = None,
    ) -> None:
        self.cfg = cfg or SynthConfig(data_dir=data_dir)
        self.cfg.data_dir = data_dir
        self.text_renderer = tu.RenderFont(data_dir, self.cfg.font)
        self.colorizer = Colorize(data_dir, self.cfg.color)
        self._region_filter = TextRegions(self.cfg.region)
        self.max_time = max_time if max_time is not None else self.cfg.render.secs_per_img

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def render_text(
        self,
        rgb: np.ndarray,
        depth: np.ndarray,
        seg: np.ndarray,
        area: np.ndarray,
        label: np.ndarray,
        ninstance: int = 1,
        viz: bool = False,
    ) -> List[Dict]:
        """
        Generate *ninstance* synthetic text overlays for one background image.

        Parameters
        ----------
        rgb       : H×W×3 uint8 RGB image.
        depth     : H×W float depth map.
        seg       : H×W integer segmentation map.
        area      : pixel count per region.
        label     : segment labels (parallel to *area*).
        ninstance : number of independent text placements to produce.
        viz       : if True, show intermediate visualisations.

        Returns
        -------
        List of dicts (one per instance), each containing:

        * ``'img'``    : H×W×3 uint8 composited image
        * ``'charBB'`` : 2×4×n float32 character bounding-box quads
        * ``'wordBB'`` : 2×4×m float32 word bounding-box quads
        * ``'txt'``    : list of placed text strings

        An empty list is returned if no suitable regions are found.
        """
        try:
            xyz = su.DepthCamera.depth2xyz(depth)
            regions = self._region_filter.get_regions(xyz, seg, area, label)
            regions = self._filter_for_placement(xyz, seg, regions)
            nregions = len(regions.get("place_mask", []))
            if nregions < 1:
                return []
        except Exception:
            logger.warning("Pre-placement failure:\n%s", traceback.format_exc())
            return []

        results = []
        for i in range(ninstance):
            place_masks = copy.deepcopy(regions["place_mask"])
            logger.debug("Rendering instance %d / %d", i + 1, ninstance)

            m = self._get_num_text_regions(nregions)
            region_pool = np.arange(min(2 * m, nregions))
            np.random.shuffle(region_pool)
            reg_idx = region_pool[:m]

            img = rgb.copy()
            texts: List[str] = []
            char_bbs: List[CharBBArray] = []

            NUM_REP = 5
            for idx in np.arange(NUM_REP * len(reg_idx)) % len(reg_idx):
                ireg = reg_idx[idx]
                try:
                    if self.max_time is None:
                        result = self.place_text(
                            img,
                            place_masks[ireg],
                            regions["homography"][ireg],
                            regions["homography_inv"][ireg],
                        )
                    else:
                        with time_limit(self.max_time):
                            result = self.place_text(
                                img,
                                place_masks[ireg],
                                regions["homography"][ireg],
                                regions["homography_inv"][ireg],
                            )
                except TimeoutException:
                    logger.debug("Timed out placing text on region %d", ireg)
                    continue
                except Exception:
                    logger.debug(
                        "Error placing text:\n%s", traceback.format_exc()
                    )
                    continue

                if result is not None:
                    img, text, bb, place_masks[ireg] = result
                    texts.append(text)
                    char_bbs.append(bb)

            if texts:
                char_bb_all = np.concatenate(char_bbs, axis=2)
                word_bb = self.char2wordBB(char_bb_all.copy(), " ".join(texts))
                results.append(
                    {
                        "img": img,
                        "charBB": char_bb_all,
                        "wordBB": word_bb,
                        "txt": texts,
                    }
                )
                if viz:
                    viz_textbb(1, img, [word_bb], alpha=1.0)
                    if i < ninstance - 1:
                        input("Press Enter to continue…")

        return results

    def place_text(
        self,
        rgb: np.ndarray,
        collision_mask: np.ndarray,
        H: np.ndarray,
        Hinv: np.ndarray,
    ) -> Optional[Tuple[np.ndarray, str, CharBBArray, np.ndarray]]:
        """
        Render one text instance and composite it onto *rgb*.

        Parameters
        ----------
        rgb            : H×W×3 background image (may already have text).
        collision_mask : H×W uint8 occupancy mask (255 = occupied).
        H              : 3×3 image→fronto-parallel homography.
        Hinv           : 3×3 fronto-parallel→image homography.

        Returns
        -------
        ``(composited_img, text, charBB, updated_collision_mask)`` or *None*.
        """
        font = self.text_renderer.font_state.sample()
        font = self.text_renderer.font_state.init_font(font)

        render_res = self.text_renderer.render_sample(font, collision_mask)
        if render_res is None:
            return None

        text_mask, loc, bb, text = render_res

        # Update collision mask
        collision_mask = collision_mask + (255 * (text_mask > 0)).astype("uint8")

        # Warp text mask and bounding boxes back to image space
        bb_fp = bb.copy()
        text_mask_img = self._warp_homography(
            text_mask, H, rgb.shape[:2][::-1]
        )
        bb_img = self._homography_bb(bb, Hinv)

        if not self._bb_filter(bb_fp, bb_img, text):
            return None

        min_h = self._get_min_char_h(bb_img, text)
        text_mask_img = self._feather(text_mask_img, min_h)
        im_final = self.colorizer.color(rgb, [text_mask_img], np.array([min_h]))

        return im_final, text, bb_img, collision_mask

    # ------------------------------------------------------------------
    # Word-level bounding boxes
    # ------------------------------------------------------------------

    def char2wordBB(self, char_bb: CharBBArray, text: str) -> CharBBArray:
        """
        Aggregate per-character bounding boxes into word-level quads.

        Parameters
        ----------
        char_bb : 2×4×n array of character quads.
        text    : the full text string (spaces separate words).

        Returns
        -------
        2×4×m float32 array, one quad per word.
        """
        words = text.split()
        # Count non-whitespace characters per word (matches what render stores)
        char_counts = [sum(1 for ch in w if not ch.isspace()) for w in words]
        bb_idx = np.r_[0, np.cumsum(char_counts)]
        word_bb = np.zeros((2, 4, len(words)), dtype="float32")

        for i, word in enumerate(words):
            cc = char_bb[:, :, bb_idx[i] : bb_idx[i + 1]]
            if cc.shape[-1] == 0:
                continue

            # Flatten all corner points for this word: shape (N, 2)
            cc_pts = cc.reshape(2, -1).T.astype("float32")
            rect = cv2.minAreaRect(cc_pts)
            box = np.array(cv2.boxPoints(rect))  # (4, 2)

            # Sort corners geometrically: TL, TR, BR, BL
            word_bb[:, :, i] = self._order_corners(box).T

        return word_bb

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _order_corners(box: np.ndarray) -> np.ndarray:
        """
        Sort 4 box corners into (top-left, top-right, bottom-right, bottom-left)
        order without an exhaustive permutation search.

        Uses the classic sum/difference trick:
        - TL has the smallest (x + y)
        - BR has the largest (x + y)
        - TR has the smallest (y − x)
        - BL has the largest (y − x)

        Returns
        -------
        (4, 2) array of ordered corners.
        """
        pts = box.copy()
        sums = pts[:, 0] + pts[:, 1]
        diffs = pts[:, 1] - pts[:, 0]

        ordered = np.zeros((4, 2), dtype="float32")
        ordered[0] = pts[np.argmin(sums)]   # top-left
        ordered[2] = pts[np.argmax(sums)]   # bottom-right
        ordered[1] = pts[np.argmin(diffs)]  # top-right
        ordered[3] = pts[np.argmax(diffs)]  # bottom-left
        return ordered

    def _filter_for_placement(
        self, xyz: np.ndarray, seg: np.ndarray, regions: RegionDict
    ) -> RegionDict:
        """Compute fronto-parallel masks and homographies for each region."""
        valid = np.zeros(len(regions["label"]), dtype=bool)
        masks, Hs, Hinvs = [], [], []

        for idx, seg_label in enumerate(regions["label"]):
            res = get_text_placement_mask(
                xyz, seg == seg_label, regions["coeff"][idx], pad=2
            )
            if res is not None:
                mask, H, Hinv = res
                masks.append(mask)
                Hs.append(H)
                Hinvs.append(Hinv)
                valid[idx] = True

        filtered: RegionDict = {
            k: [v for v, keep in zip(regions[k], valid) if keep]
            for k in regions
        }
        filtered["place_mask"] = masks
        filtered["homography"] = Hs
        filtered["homography_inv"] = Hinvs
        return filtered

    def _warp_homography(
        self, src: np.ndarray, H: np.ndarray, dst_size: Tuple[int, int]
    ) -> np.ndarray:
        return cv2.warpPerspective(
            src, H, dst_size, flags=cv2.WARP_INVERSE_MAP | cv2.INTER_LINEAR
        )

    def _homography_bb(
        self,
        bbs: CharBBArray,
        H: np.ndarray,
        offset: Optional[Tuple[float, float]] = None,
    ) -> CharBBArray:
        """
        Apply homography *H* to a 2×4×n bounding-box array.

        Parameters
        ----------
        bbs    : 2×4×n array.
        H      : 3×3 homography matrix.
        offset : optional ``(dx, dy)`` translation applied before transform.
        """
        eps = 1e-16
        _, _, n = bbs.shape

        # Homogeneous coordinates: (3, 4*n)
        bbs_h = np.reshape(
            np.r_[bbs, np.ones((1, 4, n))], (3, 4 * n), order="F"
        )
        if offset is not None:
            bbs_h[:2, :] += np.array(offset)[:, None]

        bbs_h = H.dot(bbs_h)
        bbs_h /= bbs_h[2:3, :] + eps
        return np.reshape(bbs_h[:2, :], (2, 4, n), order="F")

    def _bb_filter(
        self, bb0: CharBBArray, bb: CharBBArray, text: str
    ) -> bool:
        """
        Return True iff the perspective-warped bounding boxes are not too
        distorted relative to their fronto-parallel counterparts.
        """
        cfg = self.cfg.render
        text_stripped = "".join(text.split())
        assert len(text_stripped) == bb.shape[-1], (
            f"charBB count ({bb.shape[-1]}) != stripped text length ({len(text_stripped)})"
        )

        alnum = np.array([ch.isalnum() for ch in text_stripped])
        if not np.any(alnum):
            return False

        h0 = np.linalg.norm(bb0[:, 3, :] - bb0[:, 0, :], axis=0)[alnum]
        w0 = np.linalg.norm(bb0[:, 1, :] - bb0[:, 0, :], axis=0)[alnum]
        h = np.linalg.norm(bb[:, 3, :] - bb[:, 0, :], axis=0)[alnum]
        w = np.linalg.norm(bb[:, 1, :] - bb[:, 0, :], axis=0)[alnum]

        min_h = float(np.min(h))
        asp0 = float(np.median(h0 / np.maximum(w0, 1e-6)))
        asp = float(np.median(h / np.maximum(w, 1e-6)))
        asp_ratio = asp / max(asp0, 1e-6)

        return (
            min_h > cfg.min_char_height
            and cfg.min_asp_ratio < asp_ratio < 1.0 / cfg.min_asp_ratio
        )

    def _get_min_char_h(self, bb: CharBBArray, text: str) -> float:
        """Return the height of the smallest alphanumeric character."""
        text_stripped = "".join(text.split())
        alnum = np.array([ch.isalnum() for ch in text_stripped])
        h = np.linalg.norm(bb[:, 3, :] - bb[:, 0, :], axis=0)
        return float(np.min(h[alnum])) if np.any(alnum) else 1.0

    def _feather(self, text_mask: np.ndarray, min_h: float) -> np.ndarray:
        """Apply Gaussian blur to soften text mask edges."""
        if min_h <= 15:
            bsz, ksz = 0.25, 1
        elif min_h < 30:
            bsz = float(max(0.30, 0.5 + 0.1 * np.random.randn()))
            ksz = 3
        else:
            bsz = float(max(0.5, 1.5 + 0.5 * np.random.randn()))
            ksz = 5
        return cv2.GaussianBlur(text_mask, (ksz, ksz), bsz)

    def _get_num_text_regions(self, nregions: int) -> int:
        """Sample the number of text regions to use (biased toward more)."""
        nmax = min(self.cfg.render.max_text_regions, nregions)
        rnd = (
            np.random.rand()
            if np.random.rand() < 0.10
            else float(np.random.beta(5.0, 1.0))
        )
        return max(1, int(np.ceil(nmax * rnd)))
