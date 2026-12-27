# Contributing to SynthText

This document is for anyone who wants to understand the codebase deeply,
extend its functionality, or contribute fixes.

---

## Table of Contents

1. [Codebase map](#codebase-map)
2. [Pipeline walkthrough](#pipeline-walkthrough)
3. [Key classes and responsibilities](#key-classes-and-responsibilities)
4. [Configuration system](#configuration-system)
5. [Data flow and array conventions](#data-flow-and-array-conventions)
6. [Adding custom renderers or effects](#adding-custom-renderers-or-effects)
7. [Testing your changes](#testing-your-changes)
8. [Code style](#code-style)

---

## Codebase map

```
SynthText/
├── generate.py            # ← Start here. Public API + CLI entry point.
├── config.py              # Centralized hyperparameters (dataclasses).
├── common.py              # Logging setup, data-loading, SIGALRM timeout.
│
├── synthgen.py            # Core pipeline: region selection, homography,
│                          #   text placement, annotation assembly.
├── text_utils.py          # Text sampling, font management, glyph rendering,
│                          #   character bounding-box generation.
├── colorize3_poisson.py   # Color model, text effects (shadow/border/bevel),
│                          #   per-pixel compositing.
├── poisson_reconstruct.py # Gradient-domain Poisson image solver.
│
├── ransac.py              # RANSAC plane fitting (used by synth_utils).
├── synth_utils.py         # Geometry helpers, DepthCamera model, planarity
│                          #   test, texture scoring.
│
├── gen.py                 # Classic HDF5-output entry point (thin wrapper
│                          #   around RendererV3, kept for compatibility).
├── GenV2.py               # Extended entry point with folder/h5 outputs and
│                          #   raw-image background support.
│
├── visualize_results.py   # Interactive HDF5 annotation browser.
│
├── data/                  # Runtime assets (auto-downloaded on first run).
│   ├── dset.h5            # Background image database (depth + segmentation).
│   ├── fonts/             # TTF font files.
│   ├── newsgroup/         # Text corpus.
│   └── models/            # Learned color/font models (pickle files).
│
└── prep_scripts/          # One-off utilities for building custom dset.h5.
```

---

## Pipeline walkthrough

### Entry point → `RendererV3.render_text()`

`generate.py` (or `gen.py`) calls `RendererV3.render_text(img, depth, seg, area, label)`.
Everything else flows from there.

```
RendererV3.render_text()
│
├── TextRegions.get_regions()          # Rank segmentation regions by suitability
│   ├── filter by area / aspect ratio
│   ├── get_depth_region()             # Sample xyz points from depth map
│   ├── isplanar()  [synth_utils]      # RANSAC plane fit
│   └── get_homography()              # Fronto-parallel homography
│
└── (for each valid region)
    ├── RenderFont.render_sample()     # Rasterize text → mask + charBBs
    │   ├── TextSource.get_sample()   # Sample word/line/paragraph from corpus
    │   ├── render_curved()           # Place glyphs along curved baseline
    │   └── _bb_xywh2coords()        # Convert rects → rotated quad corners
    │
    ├── Colorize.color()              # Apply color model + effects
    │   ├── FontColor.sample_color()  # Pick foreground / background colors
    │   └── blit_images()  [poisson]  # Poisson compositing
    │
    └── char2wordBB()                 # Aggregate charBBs into word quads
```

### Region selection

`TextRegions.get_regions()` returns a list of `(seg_mask, homography, plane_coeffs)`
tuples. Regions are ranked by a weighted combination of:
- **area** — larger is better
- **aspect ratio** — tall, thin regions are penalised
- **texture score** — high-texture backgrounds make text harder to read, so
  they are down-ranked

### Homography computation

Given the fitted plane and the camera intrinsics (focal length `f = 520` px,
principal point at image centre), a fronto-parallel homography is computed
with `TextRegions.get_homography()`. This maps image pixels to a rectified
coordinate frame in which text can be rendered axis-aligned and then warped
back onto the background.

### Glyph rendering and charBBs

`RenderFont.render_curved()` renders each character with pygame's freetype
module, including an optional per-character rotation angle `rots[i]`. The
function returns:

- `surf_arr` — H×W×4 RGBA numpy array of the rendered text
- `word_text` — the full text string
- `bbs` — n×4 array of axis-aligned XYWH rects (one per character)
- `angles` — n float array of per-character rotation angles (degrees)

`_bb_xywh2coords()` converts these into proper rotated quadrilaterals via
`_build_char_quad(x, y, w, h, angle_deg)`, which rotates the four axis-aligned
corners around the glyph centre. The result is the `2×4×n` charBB array.

### Poisson compositing

`blit_images(im_top, im_back)` in `poisson_reconstruct.py` uses a mixed
gradient strategy:

1. Compare source (text) and destination (background) gradients per pixel.
2. Take the larger-magnitude gradient at each pixel ("max" mode).
3. If the text gradient is too small (text would be invisible), retry with
   scaled-up gradients or fall back to additive blending.
4. Reconstruct the composited image by solving a 2-D Poisson equation using
   the DCT (via `poisson_solve()`).

---

## Key classes and responsibilities

### `RendererV3` (`synthgen.py`)

Top-level orchestrator. Owns a `TextRegions`, a `RenderFont`, and a
`Colorize` instance. The public method is `render_text()`.

### `TextRegions` (`synthgen.py`)

Stateless geometry class. All methods are called via `self` but contain no
mutable state. Key methods:

| Method | Purpose |
|---|---|
| `get_regions(img, depth, seg, area, label)` | Full region-selection pipeline |
| `get_homography(plane, xyz, region_mask, img_sz)` | Compute warp matrix |
| `char2wordBB(charBB, text)` | Aggregate char quads into word quads |

### `RenderFont` (`text_utils.py`)

Manages fonts and rasterizes text. Key methods:

| Method | Purpose |
|---|---|
| `render_sample(H, W, font)` | Render one text sample into a region |
| `render_curved(font, text, h, ...)` | Render with optional curved baseline |
| `get_aspect_ratio(font, size)` | Cached character aspect ratio estimate |

### `Colorize` (`colorize3_poisson.py`)

Applies color and effects. Key method: `color(bg_arr, bbs_list, text_list, ...)`.

### `TextSource` (`text_utils.py`)

Corpus sampler. Reads `data/newsgroup/newsgroup.txt` and samples words,
lines, and paragraphs. `get_sample(nline, nchar)` returns a list of strings.

---

## Configuration system

All hyperparameters live in `config.py` as frozen-style dataclasses. Pass a
`SynthConfig` to `RendererV3` to override any default.

```python
from config import SynthConfig, FontConfig, RegionConfig, RenderConfig, ColorConfig

cfg = SynthConfig(
    data_dir="data",
    font=FontConfig(
        min_font_h=24,
        max_font_h=96,
        p_curved=0.8,      # 80% of words use a curved baseline
        p_word=0.4,
        p_line=0.4,
        p_para=0.2,
    ),
    region=RegionConfig(
        min_area=200,
        dist_thresh=0.08,
    ),
    render=RenderConfig(
        max_text_regions=5,
        secs_per_img=10,
    ),
    color=ColorConfig(
        p_drop_shadow=0.3,
        p_border=0.2,
    ),
)
```

The full schema is documented with inline comments in `config.py`.

---

## Data flow and array conventions

### Bounding boxes

| Name | Shape | Axes |
|---|---|---|
| `charBB` | `(2, 4, n)` | `[xy, corner, char_idx]` |
| `wordBB` | `(2, 4, m)` | `[xy, corner, word_idx]` |

Corner order: `0 = TL, 1 = TR, 2 = BR, 3 = BL` (consistent with
the sum/difference ordering in `_order_corners()`).

### Images

All images are `H×W×3 uint8 RGB` in memory. OpenCV is used internally
(BGR convention) but results are always converted to RGB before being
returned to the caller.

### Depth maps

The background database stores two depth channels per image. The pipeline
uses only the second channel (`depth[:, :, 1]`) which contains the metric
depth estimates.

---

## Adding custom renderers or effects

### New text effect

Effects are applied in `Colorize.color()` in `colorize3_poisson.py`. To add
a new effect:

1. Add a probability parameter to `ColorConfig` in `config.py`.
2. Implement the effect as a function `apply_my_effect(layer, ...)`.
3. Call it inside the `color()` method's compositing loop, gated by the
   probability you defined.

### New font model

To use a completely custom glyph renderer, subclass `RenderFont` and
override `render_curved()`. Pass your subclass to `RendererV3.__init__()`.

### New background source

Implement a generator that yields `(img, depth, seg, area, label)` tuples
and pass results directly to `RendererV3.render_text()`.

---

## Testing your changes

`python -m pytest tests` checks the plane sampling. For the rest there is no formal test
suite; the recommended validation workflow:

```bash
# 1. Quick smoke test — generate 5 images and check they look sane
python generate.py --num 5 --output /tmp/synth_test/

# 2. Inspect annotations visually
python visualize_results.py /tmp/synth_test.h5   # if using HDF5

# 3. Check charBB sanity (all corners should be inside the image)
python - <<'EOF'
import json, glob, numpy as np
for f in glob.glob('/tmp/synth_test/annotations/*.json'):
    d = json.load(open(f))
    bb = np.array(d['charBB'])   # list of [[x0..x3],[y0..y3]]
    assert bb.ndim == 3 and bb.shape[1] == 2 and bb.shape[2] == 4, f
    print(f, "OK — chars:", bb.shape[0])
EOF
```

---

## Code style

- **Python 3.9+** with type hints on all public functions and class attributes.
- **PEP 8** formatting; line length ≤ 99 characters.
- **Logging** via the standard `logging` module (no `print()` in library code).
  Get a logger with `from common import get_logger; logger = get_logger(__name__)`.
- **No mutable module-level state** outside of `config.py` dataclass defaults.
- **NumPy docstrings** for all public methods (Parameters / Returns sections).
