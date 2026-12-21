"""
Text colorization and Poisson-blending compositing for SynthText.

Responsible for:
- Sampling plausible foreground/background colour pairs (``FontColor``)
- Applying text visual effects: border, drop-shadow, bevel (``Colorize``)
- Compositing text onto background images via Poisson image editing
"""

from __future__ import annotations

import logging
import os
import os.path as osp
import pickle
from typing import List, Optional, Tuple

import cv2
import numpy as np
import scipy.ndimage as scim
from PIL import Image
from scipy.ndimage import shift as sii

from poisson_reconstruct import blit_images
from config import ColorConfig

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Layer — thin wrapper around (alpha, color) image pairs
# ---------------------------------------------------------------------------

class Layer:
    """
    An image layer comprising an alpha mask and an RGB colour image.

    Parameters
    ----------
    alpha : H×W uint8 array (0 = transparent, 255 = opaque).
    color : scalar, (3,) array, H×W greyscale, or H×W×3 RGB array.
    """

    def __init__(self, alpha: np.ndarray, color: np.ndarray) -> None:
        assert alpha.ndim == 2, "alpha must be a 2-D array"
        self.alpha = alpha
        H, W = alpha.shape

        color = np.atleast_1d(np.array(color)).astype("uint8")
        if color.ndim == 1:
            n = color.size
            if n == 1:
                self.color = np.full((H, W, 3), int(color[0]), dtype="uint8")
            elif n == 3:
                self.color = np.ones((H, W, 3), dtype="uint8") * color[None, None, :]
            else:
                raise ValueError(f"1-D color must have length 1 or 3, got {n}")
        elif color.ndim == 2:
            self.color = np.repeat(color[:, :, None], 3, axis=2).astype("uint8")
        elif color.ndim == 3:
            self.color = color.astype("uint8")
        else:
            raise ValueError(f"Unsupported color ndim: {color.ndim}")


# ---------------------------------------------------------------------------
# FontColor — colour-pair sampling
# ---------------------------------------------------------------------------

class FontColor:
    """
    Samples foreground/background colour pairs consistent with real scene text.

    Colour statistics are loaded from a pickle file built offline from a
    corpus of text-word images.

    Parameters
    ----------
    col_file : path to the ``colors_new.cp`` pickle.
    """

    def __init__(self, col_file: str) -> None:
        # Pickled under Python 2; latin1 decodes its byte strings.
        with open(col_file, "rb") as f:
            self.colorsRGB: np.ndarray = pickle.load(f, encoding="latin1")

        self.ncol = self.colorsRGB.shape[0]

        # Convert colour cluster means to Lab for nearest-neighbour search
        lab_input = np.r_[self.colorsRGB[:, 0:3], self.colorsRGB[:, 6:9]].astype("uint8")
        self.colorsLAB: np.ndarray = np.squeeze(
            cv2.cvtColor(lab_input[None, :, :], cv2.COLOR_RGB2Lab)
        )

    def sample_normal(self, col_mean: np.ndarray, col_std: np.ndarray) -> np.ndarray:
        """Sample a colour from a normal distribution and clip to [0, 255]."""
        return np.clip(col_mean + col_std * np.random.randn(), 0, 255).astype("uint8")

    def sample_from_data(
        self, bg_mat: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Suggest a (foreground, background) colour pair conditioned on *bg_mat*.

        Parameters
        ----------
        bg_mat : H×W×3 uint8 RGB image patch.

        Returns
        -------
        ``(fg_color, bg_color)`` — each a length-3 uint8 RGB array.
        """
        bg_lab = cv2.cvtColor(bg_mat, cv2.COLOR_RGB2Lab)
        bg_mean = np.mean(bg_lab.reshape(-1, 3), axis=0)

        norms = np.linalg.norm(self.colorsLAB - bg_mean[None, :], axis=1)
        nn = int(np.argmin(norms))

        row = self.colorsRGB[nn % self.ncol, :]
        col1 = self.sample_normal(row[:3], row[3:6])
        col2 = self.sample_normal(row[6:9], row[9:12])

        # col1 is the text colour; col2 is the background colour if nn < ncol
        if nn < self.ncol:
            return col2, col1
        return col1, col2

    def mean_color(self, arr: np.ndarray) -> np.ndarray:
        """Return the mean HSV→RGB colour of *arr*."""
        hsv = cv2.cvtColor(arr, cv2.COLOR_RGB2HSV)
        mean_hsv = np.mean(hsv.reshape(-1, 3), axis=0).astype("uint8")
        return np.squeeze(cv2.cvtColor(mean_hsv[None, None, :], cv2.COLOR_HSV2RGB))

    def complement(self, rgb: np.ndarray) -> np.ndarray:
        """Return the complementary colour of *rgb*."""
        hsv = np.squeeze(cv2.cvtColor(rgb[None, None, :], cv2.COLOR_RGB2HSV))
        hsv[0] = hsv[0] + 128  # uint8 wraps at 255
        return np.squeeze(cv2.cvtColor(hsv[None, None, :], cv2.COLOR_HSV2RGB))

    def triangle_color(self, col1: np.ndarray, col2: np.ndarray) -> np.ndarray:
        """Return a colour roughly equidistant from *col1* and *col2* in hue."""
        h1 = np.squeeze(cv2.cvtColor(np.array(col1)[None, None, :], cv2.COLOR_RGB2HSV))[0]
        h2 = np.squeeze(cv2.cvtColor(np.array(col2)[None, None, :], cv2.COLOR_RGB2HSV))[0]
        if h2 < h1:
            h1, h2 = h2, h1
        dh = h2 - h1
        if dh < 127:
            dh = 255 - dh
        hsv = np.squeeze(cv2.cvtColor(np.array(col1)[None, None, :], cv2.COLOR_RGB2HSV)).copy()
        hsv[0] = h1 + dh // 2
        return np.squeeze(cv2.cvtColor(hsv[None, None, :], cv2.COLOR_HSV2RGB))

    def change_value(self, col_rgb: np.ndarray, v_std: float = 50) -> np.ndarray:
        """Randomly shift the Value channel of *col_rgb*."""
        hsv = np.squeeze(cv2.cvtColor(col_rgb[None, None, :], cv2.COLOR_RGB2HSV)).copy()
        vs = np.linspace(0.0, 1.0, 50)
        ps = np.abs(vs - hsv[2] / 255.0)
        ps /= ps.sum()
        v_rand = float(np.clip(np.random.choice(vs, p=ps) + 0.1 * np.random.randn(), 0.0, 1.0))
        hsv[2] = int(255 * v_rand)
        return np.squeeze(cv2.cvtColor(hsv[None, None, :], cv2.COLOR_HSV2RGB))


# ---------------------------------------------------------------------------
# Colorize — full compositing pipeline
# ---------------------------------------------------------------------------

class Colorize:
    """
    Composites text masks onto background images with realistic visual effects.

    The pipeline for each text region is:
    1. Sample a foreground colour conditioned on the background.
    2. Optionally add border, drop-shadow, or bevel layers.
    3. Merge layers with alpha compositing.
    4. Blend the composite into the background using Poisson image editing.

    Parameters
    ----------
    model_dir : path to the ``data/`` directory containing ``models/colors_new.cp``.
    cfg       : colour effect configuration; defaults are used if *None*.
    """

    def __init__(
        self,
        model_dir: str = "data",
        cfg: Optional[ColorConfig] = None,
    ) -> None:
        self.cfg = cfg or ColorConfig()
        self.font_color = FontColor(
            col_file=osp.join(model_dir, "models", "colors_new.cp")
        )

    # ------------------------------------------------------------------
    # Effects
    # ------------------------------------------------------------------

    def drop_shadow(
        self,
        alpha: np.ndarray,
        theta: float,
        shift: float,
        size: int,
        opacity: float = 0.80,
    ) -> np.ndarray:
        """
        Cast a Gaussian-blurred shadow from *alpha* in direction *theta*.

        Parameters
        ----------
        alpha   : H×W uint8 source alpha mask.
        theta   : shadow direction in radians [0, 2π].
        shift   : shadow offset in pixels.
        size    : Gaussian kernel size (forced odd).
        opacity : shadow opacity multiplier in [0, 1].

        Returns
        -------
        H×W uint8 shadow alpha mask.
        """
        size = max(1, size - 1 if size % 2 == 0 else size)
        shadow = cv2.GaussianBlur(alpha, (size, size), 0)
        dx = shift * (-np.sin(theta))
        dy = shift * np.cos(theta)
        shadow = opacity * sii(shadow, [dx, dy], mode="constant", cval=0)
        return shadow.astype("uint8")

    def border(
        self,
        alpha: np.ndarray,
        size: int,
        kernel_type: str = "RECT",
    ) -> np.ndarray:
        """
        Dilate *alpha* to create a border layer.

        Parameters
        ----------
        alpha       : H×W uint8 text alpha mask.
        size        : structuring element size in pixels.
        kernel_type : one of ``'RECT'``, ``'ELLIPSE'``, ``'CROSS'``.

        Returns
        -------
        H×W uint8 border alpha mask.
        """
        kernel_map = {
            "RECT": cv2.MORPH_RECT,
            "ELLIPSE": cv2.MORPH_ELLIPSE,
            "CROSS": cv2.MORPH_CROSS,
        }
        kernel = cv2.getStructuringElement(kernel_map[kernel_type], (size, size))
        return cv2.dilate(alpha, kernel, iterations=1)

    # ------------------------------------------------------------------
    # Alpha compositing
    # ------------------------------------------------------------------

    def _merge_two(
        self,
        fore: Layer,
        back: Layer,
        blend_type: Optional[str] = None,
    ) -> Layer:
        """
        Alpha-composite *fore* over *back* using the Porter-Duff "over" operator.
        """
        a_f = fore.alpha / 255.0
        a_b = back.alpha / 255.0

        a_r = a_f + a_b - a_f * a_b
        c_r = (1 - a_f)[:, :, None] * a_b[:, :, None] * back.color + a_f[:, :, None] * fore.color
        return Layer((255 * a_r).astype("uint8"), c_r.astype("uint8"))

    def _merge_down(self, layers: List[Layer]) -> Layer:
        """
        Flatten a layer stack (index 0 = top) to a single :class:`Layer`.

        Parameters
        ----------
        layers : list of Layer objects, top-most first.
        """
        if len(layers) == 1:
            return layers[0]
        result = layers[-1]
        for layer in reversed(layers[:-1]):
            result = self._merge_two(fore=layer, back=result)
        return result

    # ------------------------------------------------------------------
    # Colour helpers
    # ------------------------------------------------------------------

    def _color_border(
        self, col_text: np.ndarray, col_bg: np.ndarray
    ) -> np.ndarray:
        """Choose a border colour relative to text and background colours."""
        choice = np.random.randint(3)

        def _get_value_sample(x: float) -> float:
            vs = np.linspace(0.0, 1.0, 50)
            ps = np.abs(vs - x / 255.0)
            ps /= ps.sum()
            return float(np.clip(np.random.choice(vs, p=ps) + 0.1 * np.random.randn(), 0.0, 1.0))

        hsv_text = np.squeeze(cv2.cvtColor(col_text, cv2.COLOR_RGB2HSV))
        if hsv_text.ndim > 1:
            hsv_text = hsv_text.mean(axis=(0, 1)).astype("uint8")

        if choice == 0:
            hsv_text[0] = int(255 * _get_value_sample(hsv_text[0]))
            result = np.squeeze(cv2.cvtColor(hsv_text[None, None, :], cv2.COLOR_HSV2RGB))
        elif choice == 1:
            rgb = np.squeeze(cv2.cvtColor(hsv_text[None, None, :], cv2.COLOR_HSV2RGB))
            result = self.font_color.complement(rgb)
        else:
            rgb_text = np.squeeze(cv2.cvtColor(hsv_text[None, None, :], cv2.COLOR_HSV2RGB))
            mean_bg = np.mean(cv2.cvtColor(col_bg, cv2.COLOR_RGB2HSV).reshape(-1, 3), axis=0).astype("uint8")
            rgb_bg = np.squeeze(cv2.cvtColor(mean_bg[None, None, :], cv2.COLOR_HSV2RGB))
            result = self.font_color.triangle_color(rgb_text, rgb_bg)

        hsv_r = np.squeeze(cv2.cvtColor(result[None, None, :], cv2.COLOR_RGB2HSV)).copy()
        hsv_r[2] = int(255 * _get_value_sample(hsv_r[2]))
        return np.squeeze(cv2.cvtColor(hsv_r[None, None, :], cv2.COLOR_HSV2RGB))

    def _color_text(
        self,
        text_arr: np.ndarray,
        min_h: float,
        bg_arr: np.ndarray,
    ) -> Tuple[Layer, np.ndarray, np.ndarray]:
        """Sample a text colour conditioned on *bg_arr* and return the text layer."""
        fg_col, bg_col = self.font_color.sample_from_data(bg_arr)
        return Layer(alpha=text_arr, color=fg_col), fg_col, bg_col

    # ------------------------------------------------------------------
    # Main compositing entry points
    # ------------------------------------------------------------------

    def process(
        self,
        text_arr: np.ndarray,
        bg_arr: np.ndarray,
        min_h: float,
    ) -> np.ndarray:
        """
        Composite *text_arr* onto *bg_arr* with random visual effects.

        Parameters
        ----------
        text_arr : H×W uint8 alpha mask of the text region.
        bg_arr   : H×W×3 uint8 RGB background crop (same size as text_arr).
        min_h    : height in pixels of the smallest character (used to scale effects).

        Returns
        -------
        H×W×3 uint8 composited RGB image.
        """
        l_text, fg_col, _ = self._color_text(text_arr, min_h, bg_arr)
        bg_col = np.mean(bg_arr.reshape(-1, 3), axis=0).astype("uint8")

        # Randomise text opacity slightly
        l_text.alpha = (
            l_text.alpha * float(np.clip(0.88 + 0.1 * np.random.randn(), 0.72, 1.0))
        ).astype("uint8")

        layers: List[Layer] = [l_text]

        # Optional border
        if np.random.rand() < self.cfg.p_border:
            bsz = 1 if min_h <= 15 else (3 if min_h < 30 else 5)
            border_alpha = self.border(l_text.alpha, size=bsz)
            layers.append(Layer(border_alpha, self._color_border(l_text.color, bg_arr)))

        # Optional drop shadow
        if np.random.rand() < self.cfg.p_drop_shadow:
            bsz = 1 if min_h <= 15 else (3 if min_h < 30 else 5)
            theta = np.pi / 4 * np.random.choice([1, 3, 5, 7]) + 0.5 * np.random.randn()
            shift = 2 if min_h <= 15 else (7 + np.random.randn() if min_h < 30 else 15 + 3 * np.random.randn())
            op = float(np.clip(0.50 + 0.1 * np.random.randn(), 0.2, 0.9))
            shadow_alpha = self.drop_shadow(l_text.alpha, theta, shift, 3 * bsz, op)
            layers.append(Layer(shadow_alpha, np.zeros(3, dtype="uint8")))

        # Background layer
        layers.append(Layer(255 * np.ones_like(text_arr, dtype="uint8"), bg_col))

        composite = self._merge_down(layers)

        # Poisson blending for photorealism
        bg_layer = Layer(255 * np.ones_like(text_arr, dtype="uint8"), bg_arr)
        blended = blit_images(composite.color, bg_layer.color.copy())

        if blended is None:
            # Poisson produced imperceptible text — fall back to plain composite
            layers[-1] = bg_layer
            return self._merge_down(layers).color

        return blended

    def color(
        self,
        bg_arr: np.ndarray,
        text_arr: List[np.ndarray],
        hs: np.ndarray,
        place_order: Optional[np.ndarray] = None,
        pad: int = 20,
    ) -> np.ndarray:
        """
        Composite all text masks in *text_arr* onto *bg_arr*.

        Parameters
        ----------
        bg_arr      : H×W×3 uint8 background image.
        text_arr    : list of H×W uint8 alpha masks (one per text instance).
        hs          : array of minimum character heights, one per mask.
        place_order : rendering order (default: natural order).
        pad         : context padding in pixels around each text patch.

        Returns
        -------
        H×W×3 uint8 image with all text composited.
        """
        bg_arr = bg_arr.copy()
        if bg_arr.ndim == 2 or bg_arr.shape[2] == 1:
            bg_arr = np.repeat(bg_arr[:, :, None], 3, axis=2)

        canvas_sz = np.array(bg_arr.shape[:2])

        if place_order is None:
            place_order = np.arange(len(text_arr))

        for i in place_order[::-1]:
            loc = np.where(text_arr[i])
            if loc[0].size == 0 or loc[1].size == 0:
                continue

            lx, ly = int(np.min(loc[0])), int(np.min(loc[1]))
            mx, my = int(np.max(loc[0])), int(np.max(loc[1]))
            l = np.array([lx, ly])
            m = np.array([mx, my]) - l + 1

            text_patch = text_arr[i][l[0] : l[0] + m[0], l[1] : l[1] + m[1]]

            ext = canvas_sz - (l + m)
            num_pad = pad * np.ones(4, dtype="int32")
            num_pad[:2] = np.minimum(num_pad[:2], l)
            num_pad[2:] = np.minimum(num_pad[2:], ext)
            text_patch = np.pad(
                text_patch,
                pad_width=((num_pad[0], num_pad[2]), (num_pad[1], num_pad[3])),
                mode="constant",
            )
            l -= num_pad[:2]

            patch_h, patch_w = text_patch.shape
            bg_crop = bg_arr[l[0] : l[0] + patch_h, l[1] : l[1] + patch_w, :]

            rendered = self.process(text_patch, bg_crop, float(hs[i]))
            bg_arr[l[0] : l[0] + patch_h, l[1] : l[1] + patch_w, :] = rendered

        return bg_arr
