"""
Text rendering utilities for SynthText.

Responsible for:
- Sampling text from a newsgroup corpus (``TextSource``)
- Modelling font state and converting pixel heights to point sizes (``FontState``)
- Rasterising text into alpha masks with per-character bounding boxes (``RenderFont``)

Character bounding boxes are returned as proper rotated quads for curved text,
matching the visual tilt of each glyph on the curved baseline.
"""

from __future__ import annotations

import logging
import math
import os
import os.path as osp
import pickle
import random
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import pygame
import pygame.locals
import scipy.signal as ssig
import scipy.stats as sstat
from PIL import Image
from pygame import freetype

from config import FontConfig

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Type aliases
# ---------------------------------------------------------------------------

# 2×4×n array: axis 0 = (x, y), axis 1 = 4 corners, axis 2 = n characters
CharBBArray = np.ndarray


# ---------------------------------------------------------------------------
# Utility functions
# ---------------------------------------------------------------------------

def sample_weighted(options: Dict[str, float]) -> str:
    """
    Sample a key from *options* where each **value** is its probability.

    Parameters
    ----------
    options : dict mapping label → probability (values must sum to ≈ 1.0).

    Returns
    -------
    Sampled label string.

    Notes
    -----
    Probabilities are re-normalised defensively so minor floating-point
    drift (e.g. 0.25 + 0.25 + 0.50 = 1.0000000000000002) never crashes.
    """
    keys = list(options.keys())
    probs = np.array(list(options.values()), dtype="float64")
    probs /= probs.sum()
    return str(np.random.choice(keys, p=probs))


def move_bb(bbs: CharBBArray, t: np.ndarray) -> CharBBArray:
    """
    Translate a 2×4×n bounding-box array by vector *t* (shape ``(2,)``).
    """
    return bbs + t[:, None, None]


def crop_safe(
    arr: np.ndarray,
    rect: pygame.Rect,
    bbs: np.ndarray,
    pad: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Crop *arr* to *rect* (padded by *pad* pixels) and adjust bounding boxes.

    Parameters
    ----------
    arr  : 2-D array to crop (e.g. alpha channel from a pygame surface).
    rect : pygame.Rect — the crop window before padding.
    bbs  : n×4 bounding-box array in ``(x, y, w, h)`` format.
    pad  : extra pixels added around the crop window on every side.

    Returns
    -------
    ``(cropped_arr, adjusted_bbs)``
    """
    x0 = max(0, rect.x - pad)
    y0 = max(0, rect.y - pad)
    x1 = min(arr.shape[0], rect.x + rect.width + pad)
    y1 = min(arr.shape[1], rect.y + rect.height + pad)

    arr = arr[x0:x1, y0:y1, ...]

    if len(bbs) > 0:
        bbs = bbs.copy()
        bbs[:, 0] -= x0
        bbs[:, 1] -= y0

    return arr, bbs


# ---------------------------------------------------------------------------
# Character-quad geometry
# ---------------------------------------------------------------------------

def _build_char_quad(
    x: float,
    y: float,
    w: float,
    h: float,
    angle_deg: float = 0.0,
) -> np.ndarray:
    """
    Build a 2×4 quad for one character bounding box.

    For ``angle_deg == 0`` this produces an axis-aligned rectangle.
    For curved text each corner is rotated around the box centre by
    *angle_deg* degrees, giving a tight polygon that matches the glyph tilt.

    Corner order: top-left → top-right → bottom-right → bottom-left.

    Parameters
    ----------
    x, y       : top-left of the axis-aligned bounding box.
    w, h       : width and height of the bounding box.
    angle_deg  : clockwise rotation of the character in degrees.

    Returns
    -------
    ``np.ndarray`` of shape ``(2, 4)`` — row 0 is x-coords, row 1 is y-coords.
    """
    cx = x + w / 2.0
    cy = y + h / 2.0
    hw = w / 2.0
    hh = h / 2.0
    a = math.radians(angle_deg)
    cos_a = math.cos(a)
    sin_a = math.sin(a)

    # Offsets from centre: TL, TR, BR, BL
    offsets = [(-hw, -hh), (hw, -hh), (hw, hh), (-hw, hh)]
    corners = np.array(
        [
            [cx + dx * cos_a - dy * sin_a, cy + dx * sin_a + dy * cos_a]
            for dx, dy in offsets
        ],
        dtype="float32",
    )  # shape (4, 2)
    return corners.T  # shape (2, 4)


# ---------------------------------------------------------------------------
# Curved baseline state
# ---------------------------------------------------------------------------

class BaselineState:
    """Models a curved text baseline as a quadratic arc."""

    _a_mean: float = 0.50
    _a_std: float = 0.05

    def get_sample(self) -> Dict:
        """
        Return ``{'curve': f(x), 'diff': f'(x)}`` for a random quadratic.

        The sign of *a* is randomised so curves go up or down with equal
        probability.
        """
        sign = 1.0 if np.random.rand() >= 0.5 else -1.0
        a = self._a_std * np.random.randn() + sign * self._a_mean
        return {
            "curve": lambda x, _a=a: _a * x * x,
            "diff": lambda x, _a=a: 2 * _a * x,
        }


# ---------------------------------------------------------------------------
# Font renderer
# ---------------------------------------------------------------------------

class RenderFont:
    """
    Rasterises text samples into alpha masks with per-character bounding boxes.

    Parameters
    ----------
    data_dir : Path to the ``data/`` directory.
    cfg      : Font configuration; defaults are used if *None*.
    """

    def __init__(
        self,
        data_dir: str = "data",
        cfg: Optional[FontConfig] = None,
    ) -> None:
        self.cfg = cfg or FontConfig()
        self.data_dir = data_dir

        # Text-type sampling distribution: label → probability
        self.p_text: Dict[str, float] = {
            "WORD": self.cfg.p_word,
            "LINE": self.cfg.p_line,
            "PARA": self.cfg.p_para,
        }

        self._baseline_state = BaselineState()
        self.text_source = TextSource(
            min_nchar=self.cfg.min_nchar,
            fn=osp.join(data_dir, "newsgroup", "newsgroup.txt"),
        )
        self.font_state = FontState(data_dir)

        pygame.init()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def render_sample(
        self,
        font: freetype.Font,
        mask: np.ndarray,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, CharBBArray, str]]:
        """
        Place a randomly sampled text string on *mask*.

        *mask* encodes occupied pixels as 255 and free pixels as 0.

        Returns
        -------
        ``(text_mask, location, charBB, text)`` on success, ``None`` on failure.

        * ``text_mask`` : H×W uint8 alpha mask
        * ``location``  : ``(row, col)`` placement origin
        * ``charBB``    : 2×4×n quad array, one quad per non-space character
        * ``text``      : the rendered text string
        """
        H, W = self._robust_hw(mask)
        f_asp = self.font_state.get_aspect_ratio(font)

        max_font_h = min(
            0.9 * H,
            (1.0 / max(f_asp, 1e-6)) * W / (self.cfg.min_nchar + 1),
            float(self.cfg.max_font_h),
        )
        if max_font_h < self.cfg.min_font_h:
            return None

        for _ in range(self.cfg.max_shrink_trials):
            if max_font_h < self.cfg.min_font_h:
                break

            f_h_px = self._sample_font_height_px(self.cfg.min_font_h, max_font_h)
            f_h = self.font_state.get_font_size(font, f_h_px)
            max_font_h = f_h_px
            font.size = f_h

            nline, nchar = self._get_nline_nchar(mask.shape[:2], f_h, f_h * f_asp)
            if nline < 1 or nchar < self.cfg.min_nchar:
                continue

            text_type = sample_weighted(self.p_text)
            text = self.text_source.sample(nline, nchar, text_type)
            if not text or any(len(line) == 0 for line in text):
                continue

            txt_arr, txt, bb_xywh, angles = self.render_curved(font, text)
            char_bb = self._bb_xywh2coords(bb_xywh, angles)

            if np.any(np.array(txt_arr.shape[:2]) > np.array(mask.shape[:2])):
                continue

            text_mask, locs, char_bb, _ = self._place_text([txt_arr], mask, [char_bb])
            if locs:
                return text_mask, locs[0], char_bb[0], text

        return None

    # ------------------------------------------------------------------
    # Rendering — multiline (flat baseline)
    # ------------------------------------------------------------------

    def render_multiline(
        self,
        font: freetype.Font,
        text: str,
    ) -> Tuple[np.ndarray, str, np.ndarray, np.ndarray]:
        """
        Render *text* with ``\\n`` line breaks onto a flat baseline.

        Returns
        -------
        ``(surf_arr, words, bbs, angles)``

        * ``surf_arr`` : H×W uint8 alpha mask
        * ``words``    : whitespace-normalised text
        * ``bbs``      : n×4 array of ``(x, y, w, h)`` per non-space character
        * ``angles``   : n-length zero array (flat text has no per-char rotation)
        """
        lines = text.split("\n")
        line_spacing = font.get_sized_height() + 4
        longest = lines[int(np.argmax([len(l) for l in lines]))]
        line_bounds = font.get_rect(longest or "A")
        est_w = max(1, line_bounds.width)
        est_h = max(1, round(1.35 * line_spacing * max(1, len(lines))))
        grow = 1.5
        margin = 8
        # Start drawing inset from the top-left corner. If the pen started at
        # (0, 0), the text's left/top edge would sit inside the margin however
        # large the surface grew, and the fit check below could never pass.
        pad = margin + line_spacing // 2

        while True:
            fsize = (round(2.0 * est_w) + 2 * pad, est_h + 2 * pad)
            surf = pygame.Surface(fsize, pygame.locals.SRCALPHA, 32)
            bbs: List[np.ndarray] = []
            space_w = font.get_rect("O").width
            x = y = pad

            for line in lines:
                x = pad
                y += line_spacing
                for ch in line:
                    if ch.isspace():
                        x += space_w
                    else:
                        # pygame 2 returns the glyph's ink rect in absolute
                        # surface coordinates, so use it as-is. (pygame 1.x
                        # returned offsets relative to the pen position.)
                        cb = font.render_to(surf, (x, y), ch)
                        x += cb.width
                        bbs.append(np.array(cb))

            if not bbs:
                return (
                    np.zeros((1, 1), dtype="uint8"),
                    "",
                    np.zeros((0, 4), dtype="float32"),
                    np.zeros(0, dtype="float32"),
                )

            r0 = pygame.Rect(bbs[0])
            rect_union = r0.unionall(bbs)
            fits = (
                rect_union.left > margin
                and rect_union.top > margin
                and rect_union.right < fsize[0] - margin
                and rect_union.bottom < fsize[1] - margin
            )
            if fits:
                break
            est_w = max(est_w + 32, int(est_w * grow))
            est_h = max(est_h, int(est_h * 1.05))

        words = " ".join(text.split())
        bbs_arr = np.array(bbs)
        surf_arr, bbs_arr = crop_safe(
            pygame.surfarray.pixels_alpha(surf), rect_union, bbs_arr, pad=10
        )
        surf_arr = surf_arr.swapaxes(0, 1)
        angles = np.zeros(len(bbs_arr), dtype="float32")
        return surf_arr, words, bbs_arr, angles

    # ------------------------------------------------------------------
    # Rendering — curved baseline
    # ------------------------------------------------------------------

    def render_curved(
        self,
        font: freetype.Font,
        word_text: str,
    ) -> Tuple[np.ndarray, str, np.ndarray, np.ndarray]:
        """
        Render *word_text* with a curved baseline for short single words.

        Falls back to :meth:`render_multiline` for multi-word or long strings.

        Returns
        -------
        ``(surf_arr, text, bbs, angles)``

        * ``surf_arr`` : H×W uint8 alpha mask
        * ``text``     : the (unchanged) input text
        * ``bbs``      : n×4 ``(x, y, w, h)`` per character (axis-aligned bbox)
        * ``angles``   : n-length float array of per-character tilt in degrees
                         (non-zero only for genuinely curved renders)
        """
        wl = len(word_text)
        is_single_word = len(word_text.split()) == 1

        if not is_single_word or wl > 10 or np.random.rand() > self.cfg.p_curved:
            return self.render_multiline(font, word_text)

        lspace = font.get_sized_height() + 1
        lbound = font.get_rect(word_text or "A")
        est_w = max(1, lbound.width)
        est_h = max(1, round(3 * lspace))
        grow = 1.5

        while True:
            fsize = (round(2.5 * est_w), est_h)
            surf = pygame.Surface(fsize, pygame.locals.SRCALPHA, 32)

            mid_idx = wl // 2
            bs = self._baseline_state.get_sample()
            curve = [bs["curve"](i - mid_idx) for i in range(wl)]
            # Force the baseline mean to zero so the word stays centred
            curve[mid_idx] = -sum(curve) / max(wl - 1, 1)
            rots = [
                -int(
                    math.degrees(
                        math.atan(bs["diff"](i - mid_idx) / max(font.size / 2, 1e-6))
                    )
                )
                for i in range(wl)
            ]

            bbs: List[Optional[np.ndarray]] = [None] * wl
            rot_angles: List[float] = [0.0] * wl

            # ---- Middle character (anchor) --------------------------------
            mid_rect = font.get_rect(word_text[mid_idx])
            cx = surf.get_rect().centerx
            cy = surf.get_rect().centery + mid_rect.height
            mid_rect.centerx = cx
            mid_rect.centery = cy + int(curve[mid_idx])
            # render_to returns the ink rect in absolute surface coordinates
            # (see render_multiline), so it is stored without adjustment.
            cb = font.render_to(surf, mid_rect, word_text[mid_idx], rotation=rots[mid_idx])
            bbs[mid_idx] = np.array(cb)
            rot_angles[mid_idx] = float(rots[mid_idx])

            # ---- Right side (mid+1 … wl-1) --------------------------------
            last_rect = mid_rect
            for i in range(mid_idx + 1, wl):
                ch = word_text[i]
                newrect = font.get_rect(ch)
                newrect.topleft = (last_rect.topright[0] + 2, last_rect.topleft[1])
                newrect.centery = max(
                    newrect.height,
                    min(fsize[1] - newrect.height, newrect.centery + int(curve[i])),
                )
                try:
                    cb = font.render_to(surf, newrect, ch, rotation=rots[i])
                except ValueError:
                    cb = font.render_to(surf, newrect, ch)
                bbs[i] = np.array(cb)
                rot_angles[i] = float(rots[i])
                last_rect = newrect

            # ---- Left side (mid-1 … 0) ------------------------------------
            last_rect = mid_rect
            for i in range(mid_idx - 1, -1, -1):
                ch = word_text[i]
                newrect = font.get_rect(ch)
                newrect.topright = (last_rect.topleft[0] - 2, last_rect.topleft[1])
                newrect.centery = max(
                    newrect.height,
                    min(fsize[1] - newrect.height, newrect.centery + int(curve[i])),
                )
                try:
                    cb = font.render_to(surf, newrect, ch, rotation=rots[i])
                except ValueError:
                    cb = font.render_to(surf, newrect, ch)
                bbs[i] = np.array(cb)
                rot_angles[i] = float(rots[i])
                last_rect = newrect

            # ---- Check all characters were placed -------------------------
            if any(b is None for b in bbs):
                est_w = max(est_w + 32, int(est_w * grow))
                est_h = max(est_h, int(est_h * 1.05))
                continue

            r0 = pygame.Rect(bbs[0])
            rect_union = r0.unionall(bbs)
            margin = 10
            fits = (
                rect_union.left > margin
                and rect_union.top > margin
                and rect_union.right < fsize[0] - margin
                and rect_union.bottom < fsize[1] - margin
            )
            if fits:
                bbs_arr = np.array(bbs)
                surf_arr, bbs_arr = crop_safe(
                    pygame.surfarray.pixels_alpha(surf),
                    rect_union,
                    bbs_arr,
                    pad=15,
                )
                surf_arr = surf_arr.swapaxes(0, 1)
                angles_arr = np.array(rot_angles, dtype="float32")
                return surf_arr, word_text, bbs_arr, angles_arr

            est_w = max(est_w + 32, int(est_w * grow))
            est_h = max(est_h, int(est_h * 1.05))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _bb_xywh2coords(
        self,
        bbs: np.ndarray,
        angles: Optional[np.ndarray] = None,
    ) -> CharBBArray:
        """
        Convert an n×4 ``(x, y, w, h)`` bounding-box array to 2×4×n quads.

        When *angles* is provided (curved text), each quad's corners are
        rotated around the box centre by the corresponding angle, producing
        tight polygons that match the visual tilt of the glyph.

        Parameters
        ----------
        bbs    : n×4 array with columns ``[x, y, w, h]``.
        angles : n-length float array of rotation angles in degrees, or *None*
                 for axis-aligned (flat) text.

        Returns
        -------
        2×4×n float32 array.
        """
        n = len(bbs)
        coords = np.zeros((2, 4, n), dtype="float32")
        for i in range(n):
            x, y, w, h = float(bbs[i, 0]), float(bbs[i, 1]), float(bbs[i, 2]), float(bbs[i, 3])
            angle = float(angles[i]) if angles is not None else 0.0
            coords[:, :, i] = _build_char_quad(x, y, w, h, angle)
        return coords

    def _place_text(
        self,
        text_arrs: List[np.ndarray],
        back_arr: np.ndarray,
        bbs: List[CharBBArray],
    ) -> Tuple[np.ndarray, List, List[CharBBArray], np.ndarray]:
        """
        Find a collision-free position for each text array within *back_arr*.

        Uses FFT-based convolution to find valid placements quickly.
        Returns the painted canvas, placement locations, updated bounding
        boxes, and the placement order.
        """
        areas = [-np.prod(ta.shape) for ta in text_arrs]
        order = np.argsort(areas)

        locs: List = [None] * len(text_arrs)
        out_arr = np.zeros_like(back_arr)

        for i in order:
            ba = np.clip(back_arr.copy().astype(float), 0, 255)
            ta = np.clip(text_arrs[i].copy().astype(float), 0, 255)
            ba[ba > 127] = 1e8
            intersect = ssig.fftconvolve(ba, ta[::-1, ::-1], mode="valid")
            safemask = intersect < 1e8

            if not np.any(safemask):
                return back_arr, locs[:i], bbs[:i], order[:i]

            valid_positions = np.transpose(np.nonzero(safemask))
            loc = valid_positions[np.random.choice(len(valid_positions)), :]
            locs[i] = loc
            bbs[i] = move_bb(bbs[i], loc[::-1])

            r, c = loc
            h_t, w_t = text_arrs[i].shape
            out_arr[r : r + h_t, c : c + w_t] += text_arrs[i]

        return out_arr, locs, bbs, order

    def _robust_hw(self, mask: np.ndarray) -> Tuple[float, float]:
        """Return (median_height, median_width) of the free region in *mask*."""
        free = (~mask.astype(bool)).astype("float")
        rH = float(np.median(np.sum(free, axis=0)))
        rW = float(np.median(np.sum(free, axis=1)))
        return rH, rW

    def _sample_font_height_px(self, h_min: float, h_max: float) -> float:
        """Sample a font height in pixels from [h_min, h_max]."""
        if np.random.rand() < self.cfg.p_flat:
            rnd = np.random.rand()
        else:
            rnd = np.random.beta(2.0, 2.0)
        return float(np.floor(h_min + (h_max - h_min) * rnd))

    def _get_nline_nchar(
        self, mask_size: Tuple[int, int], font_height: float, font_width: float
    ) -> Tuple[int, int]:
        """Return maximum (n_lines, n_chars_per_line) that fit in *mask_size*."""
        H, W = mask_size
        nline = int(np.ceil(H / (2 * max(font_height, 1))))
        nchar = int(np.floor(W / max(font_width, 1)))
        return nline, nchar

    def visualize_bb(self, text_arr: np.ndarray, bbs: np.ndarray) -> None:
        """Debug helper: draw bounding boxes on *text_arr* and display."""
        import matplotlib.pyplot as plt

        ta = text_arr.copy()
        for r in bbs:
            cv2.rectangle(ta, (r[0], r[1]), (r[0] + r[2], r[1] + r[3]), color=128, thickness=1)
        plt.imshow(ta, cmap="gray")
        plt.show()


# ---------------------------------------------------------------------------
# Font state
# ---------------------------------------------------------------------------

class FontState:
    """
    Models the random appearance state of a rendered font.

    Loads character-frequency and pixel-to-point-size models from *data_dir*,
    and provides methods to sample a random font configuration and convert
    between pixel heights and freetype point sizes.
    """

    # Statistical font parameters
    size = [50, 10]                     # normal: (mean_px, std_px)
    underline = 0.05                    # probability
    strong = 0.5
    oblique = 0.2
    wide = 0.5
    strength = [0.05, 0.1]             # uniform in [lo, hi]
    underline_adjustment = [1.0, 2.0]  # normal: (mean, std)
    kerning = [2, 5, 0, 20]            # beta: (alpha, beta, offset, range)
    border = 0.25
    random_caps = -1                    # < 0 → keep original capitalisation
    capsmode = [str.lower, str.upper, str.capitalize]
    curved = 0.2
    random_kerning = 0.2
    random_kerning_amount = 0.1

    def __init__(self, data_dir: str = "data") -> None:
        char_freq_path = osp.join(data_dir, "models", "char_freq.cp")
        font_model_path = osp.join(data_dir, "models", "font_px2pt.cp")

        # Models were pickled under Python 2; latin1 decodes their byte strings.
        with open(char_freq_path, "rb") as f:
            self.char_freq: Dict = pickle.load(f, encoding="latin1")

        with open(font_model_path, "rb") as f:
            self.font_model: Dict = pickle.load(f, encoding="latin1")

        font_list_path = osp.join(data_dir, "fonts", "fontlist.txt")
        self.fonts: List[str] = [
            osp.join(data_dir, "fonts", line.strip())
            for line in open(font_list_path)
            if line.strip()
        ]

    def get_aspect_ratio(self, font: freetype.Font, size: Optional[int] = None) -> float:
        """
        Return the median width/height aspect ratio for *font* at *size* pt.

        The result is cached per ``(font_name, size)`` pair since font metrics
        are constant and computing them on every image is wasteful.
        """
        return self._cached_aspect_ratio(font.name, size or 12)

    @lru_cache(maxsize=256)
    def _cached_aspect_ratio(self, font_name: str, size: int) -> float:
        """Cached implementation of get_aspect_ratio keyed on (name, size)."""
        # We need the actual font object — look it up by name from the font list
        # Fall back to 1.0 if the font cannot be found or metrics fail
        font_path = next(
            (p for p in self.fonts if font_name in osp.basename(p)), None
        )
        if font_path is None:
            return 1.0

        try:
            font = freetype.Font(font_path, size=size)
            chars = "".join(self.char_freq.keys())
            weights = np.array(list(self.char_freq.values()), dtype="float64")
            metrics = font.get_metrics(chars, size)
            valid = [(m, w) for m, w in zip(metrics, weights) if m is not None]
            if not valid:
                return 1.0
            sizes_arr = np.array([m for m, _ in valid], dtype="float64")[:, [3, 4]]
            w_arr = np.array([w for _, w in valid], dtype="float64")
            high, wide = sizes_arr.T
            good = high > 0  # "_" lies below the line: it has no height to compare its width with
            ratios, w_arr = np.abs(wide[good] / high[good]), w_arr[good]
            if len(ratios) == 0:
                return 1.0
            w_arr /= w_arr.sum()
            return float(np.sum(w_arr * ratios))
        except Exception:
            return 1.0

    def get_font_size(self, font: freetype.Font, font_size_px: float) -> float:
        """
        Convert *font_size_px* pixels to the corresponding freetype point size.

        Uses a per-font linear model trained offline.
        """
        m = self.font_model[font.name]
        return float(m[0] * font_size_px + m[1])

    def sample(self) -> Dict:
        """Sample a random font configuration dictionary."""
        return {
            "font": self.fonts[int(np.random.randint(0, len(self.fonts)))],
            "size": self.size[1] * np.random.randn() + self.size[0],
            "underline": np.random.rand() < self.underline,
            "underline_adjustment": float(
                np.clip(
                    self.underline_adjustment[1] * np.random.randn()
                    + self.underline_adjustment[0],
                    -2.0,
                    2.0,
                )
            ),
            "strong": np.random.rand() < self.strong,
            "oblique": np.random.rand() < self.oblique,
            "strength": (self.strength[1] - self.strength[0]) * np.random.rand()
            + self.strength[0],
            "char_spacing": int(
                self.kerning[3] * np.random.beta(self.kerning[0], self.kerning[1])
                + self.kerning[2]
            ),
            "border": np.random.rand() < self.border,
            "random_caps": np.random.rand() < self.random_caps,
            "capsmode": random.choice(self.capsmode),
            "curved": np.random.rand() < self.curved,
            "random_kerning": np.random.rand() < self.random_kerning,
            "random_kerning_amount": self.random_kerning_amount,
        }

    def init_font(self, fs: Dict) -> freetype.Font:
        """
        Initialise a :class:`pygame.freetype.Font` from a sampled state dict.

        Parameters
        ----------
        fs : Font-state dictionary from :meth:`sample`.

        Returns
        -------
        Configured ``freetype.Font`` object.
        """
        font = freetype.Font(fs["font"], size=fs["size"])
        font.underline = fs["underline"]
        font.underline_adjustment = fs["underline_adjustment"]
        font.strong = fs["strong"]
        font.oblique = fs["oblique"]
        font.strength = fs["strength"]
        font.antialiased = True
        font.origin = True
        return font


# ---------------------------------------------------------------------------
# Text source
# ---------------------------------------------------------------------------

class TextSource:
    """
    Provides text strings (words, lines, paragraphs) sampled from a corpus.

    Parameters
    ----------
    min_nchar : minimum number of characters a valid text line must have.
    fn        : path to the plain-text corpus file.
    """

    def __init__(self, min_nchar: int, fn: str) -> None:
        self.min_nchar = min_nchar
        self._samplers = {
            "WORD": self._sample_word,
            "LINE": self._sample_line,
            "PARA": self._sample_para,
        }

        with open(fn, "r", encoding="utf-8", errors="replace") as f:
            self.txt = [line.strip() for line in f if line.strip()]

        # Sampling distributions
        self.p_line_nline = np.array([0.85, 0.10, 0.05])
        self.p_line_nword = [4, 3, 12]        # normal (mu, std, max)
        self.p_para_nline = [1.0, 1.0]        # beta (a, b)
        self.p_para_nword = [1.7, 3.0, 10]    # beta (a, b, max)
        self.center_para = 0.5                 # probability of centre alignment

    # ------------------------------------------------------------------
    # Public
    # ------------------------------------------------------------------

    def sample(self, nline_max: int, nchar_max: int, kind: str = "WORD") -> str:
        """
        Sample text of type *kind* fitting within *nline_max* lines and
        *nchar_max* characters per line.
        """
        return self._samplers[kind](nline_max, nchar_max)

    # ------------------------------------------------------------------
    # Validity checks
    # ------------------------------------------------------------------

    def check_symb_frac(self, txt: str, f: float = 0.35) -> bool:
        """Return True iff the symbol fraction in *txt* is ≤ *f*."""
        return sum(not ch.isalnum() for ch in txt) / (len(txt) + 1e-6) <= f

    def is_good(self, txt_lines: List[str], f: float = 0.35) -> List[bool]:
        """
        Validate a list of text lines.

        A line is valid iff it is non-empty, long enough, has a low symbol
        fraction, and is not composed entirely of visually similar characters.
        """
        _boring = {"i", "I", "o", "O", "0", "-"}

        def _valid(line: str) -> bool:
            if len(line) <= self.min_nchar:
                return False
            if not self.check_symb_frac(line, f):
                return False
            return not all(ch in _boring for ch in line)

        return [_valid(l) for l in txt_lines]

    # ------------------------------------------------------------------
    # Samplers
    # ------------------------------------------------------------------

    def _sample_word(self, nline_max: int, nchar_max: int, niter: int = 100) -> str:
        for _ in range(niter):
            line = self.txt[np.random.randint(len(self.txt))]
            words = line.split()
            if not words:
                continue
            word = random.choice(words)
            if self.is_good([word])[0] and len(word) <= nchar_max:
                return word
        return ""

    def _sample_line(self, nline_max: int, nchar_max: int) -> str:
        nline = nline_max + 1
        while nline > nline_max:
            nline = int(np.random.choice([1, 2, 3], p=self.p_line_nline))
        nword = [
            max(
                1,
                int(
                    np.ceil(
                        self.p_line_nword[2]
                        * sstat.beta.rvs(
                            a=self.p_line_nword[0], b=self.p_line_nword[1]
                        )
                    )
                ),
            )
            for _ in range(nline)
        ]
        lines = self._get_lines(nline, nword, nchar_max)
        return "\n".join(lines) if lines else ""

    def _sample_para(self, nline_max: int, nchar_max: int) -> str:
        nline = max(
            1,
            int(
                np.ceil(
                    nline_max * sstat.beta.rvs(a=self.p_para_nline[0], b=self.p_para_nline[1])
                )
            ),
        )
        nword = [
            max(
                1,
                int(
                    np.ceil(
                        self.p_para_nword[2]
                        * sstat.beta.rvs(a=self.p_para_nword[0], b=self.p_para_nword[1])
                    )
                ),
            )
            for _ in range(nline)
        ]
        lines = self._get_lines(nline, nword, nchar_max)
        if lines is None:
            return ""
        if np.random.rand() < self.center_para:
            lines = self._center_align(lines)
        return "\n".join(lines)

    def _get_lines(
        self,
        nline: int,
        nword: List[int],
        nchar_max: int,
        f: float = 0.35,
        niter: int = 100,
    ) -> Optional[List[str]]:
        """Sample *nline* lines each with roughly *nword[i]* words."""
        for _ in range(niter):
            start = np.random.randint(max(1, len(self.txt) - nline))
            lines = [self.txt[start + i] for i in range(nline)]
            for i in range(nline):
                words = lines[i].split()
                target = nword[i]
                if len(words) > target:
                    first = random.randrange(len(words) - target + 1)
                    lines[i] = " ".join(words[first : first + target])
                # Trim to nchar_max
                while len(lines[i]) > nchar_max:
                    if " " not in lines[i]:
                        lines[i] = ""
                        break
                    lines[i] = lines[i][: lines[i].rfind(" ")].strip()
            if all(self.is_good(lines, f)):
                return lines
        return None

    def _center_align(self, lines: List[str]) -> List[str]:
        """Pad lines with spaces to centre-align them."""
        max_len = max(len(l) for l in lines)
        result = []
        for line in lines:
            dl = max_len - len(line)
            lspace = dl // 2
            result.append(" " * lspace + line.strip() + " " * (dl - lspace))
        return result
