"""
Centralized configuration for SynthText.

All hyperparameters, thresholds, and probabilities that were previously
scattered as class-level constants are gathered here into typed dataclasses.
Pass a ``SynthConfig`` instance to ``RendererV3``, ``Colorize``, and
``RenderFont`` to override defaults without editing source files.

Example
-------
>>> from config import SynthConfig, FontConfig
>>> cfg = SynthConfig(font=FontConfig(p_word=0.4, p_line=0.4, p_para=0.2))
"""

from __future__ import annotations

from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# Region / geometry config
# ---------------------------------------------------------------------------

@dataclass
class RegionConfig:
    """Parameters controlling which image segments are eligible for text."""

    # Minimum pixel dimensions of a candidate region
    min_width: int = 30
    min_height: int = 30

    # Acceptable width/height aspect-ratio range
    min_aspect: float = 0.3
    max_aspect: float = 7.0

    # Minimum region area in pixels
    min_area: int = 100

    # Minimum ratio of region pixels to min-area-rect pixels
    p_area: float = 0.60

    # RANSAC plane-fitting parameters
    dist_thresh: float = 0.10   # metres — inlier distance threshold
    num_inlier: int = 90        # minimum inliers for a valid plane
    ransac_fit_trials: int = 100
    min_z_projection: float = 0.25  # cosine of max tilt from camera axis

    # Minimum rectified-region width (post homography)
    min_rectified_w: int = 20


# ---------------------------------------------------------------------------
# Font / text rendering config
# ---------------------------------------------------------------------------

@dataclass
class FontConfig:
    """Parameters controlling font selection and text layout."""

    # Font height bounds (pixels)
    min_font_h: int = 16
    max_font_h: int = 120

    # Probability of sampling font height uniformly (vs. beta distribution)
    p_flat: float = 0.10

    # Probability of using a curved baseline (for single short words)
    p_curved: float = 1.0

    # Minimum characters required to attempt text placement
    min_nchar: int = 2

    # How many times to retry with a smaller font before giving up
    max_shrink_trials: int = 5

    # Factor by which font height shrinks each trial
    f_shrink: float = 0.90

    # Text-type sampling distribution (must sum to 1.0)
    p_word: float = 0.25
    p_line: float = 0.25
    p_para: float = 0.50


# ---------------------------------------------------------------------------
# Colorization / effects config
# ---------------------------------------------------------------------------

@dataclass
class ColorConfig:
    """Probabilities of applying each visual text effect."""

    p_bevel: float = 0.05
    p_outline: float = 0.05
    p_drop_shadow: float = 0.15
    p_border: float = 0.15
    p_displacement: float = 0.30
    p_texture: float = 0.00


# ---------------------------------------------------------------------------
# Renderer / placement config
# ---------------------------------------------------------------------------

@dataclass
class RenderConfig:
    """High-level rendering and placement parameters."""

    # Minimum rendered character height to accept a placement
    min_char_height: int = 8  # pixels

    # Minimum acceptable aspect-ratio change after perspective warp
    min_asp_ratio: float = 0.4

    # Maximum number of text regions to attempt per image
    max_text_regions: int = 7

    # Per-image time budget in seconds (None = unlimited)
    secs_per_img: int = 5


# ---------------------------------------------------------------------------
# Top-level config
# ---------------------------------------------------------------------------

@dataclass
class SynthConfig:
    """
    Root configuration object passed to ``RendererV3``.

    Aggregate all sub-configs so callers only need to import and
    instantiate one object.

    Example
    -------
    >>> cfg = SynthConfig()                          # all defaults
    >>> cfg = SynthConfig(data_dir='my_data')        # custom data path
    >>> cfg.font.p_para = 0.70                       # tweak after creation
    """

    # Path to the ``data/`` directory (fonts, corpus, models, dset.h5)
    data_dir: str = "data"

    region: RegionConfig = field(default_factory=RegionConfig)
    font: FontConfig = field(default_factory=FontConfig)
    color: ColorConfig = field(default_factory=ColorConfig)
    render: RenderConfig = field(default_factory=RenderConfig)

    def __post_init__(self) -> None:
        total = self.font.p_word + self.font.p_line + self.font.p_para
        if abs(total - 1.0) > 1e-6:
            raise ValueError(
                f"FontConfig text-type probabilities must sum to 1.0, got {total:.4f}. "
                "Check p_word + p_line + p_para."
            )
