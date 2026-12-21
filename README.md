# SynthText

A toolkit for **generating synthetic scene-text images** — realistic photographs with text overlaid at plausible positions, complete with character- and word-level polygon annotations.

SynthText is widely used for pre-training OCR, text detection, and scene-understanding models. The method is described in:

> *Synthetic Data for Text Localisation in Natural Images*, Ankush Gupta, Andrea Vedaldi, Andrew Zisserman — CVPR 2016.  
> [Paper](http://www.robots.ox.ac.uk/~vgg/data/scenetext/) · [Original repo](https://github.com/ankush-me/SynthText)

![Synthetic scene-text samples](samples.png)

---

## Table of Contents

1. [How it works](#how-it-works)
2. [Requirements](#requirements)
3. [Installation](#installation)
4. [Getting the data](#getting-the-data)
5. [Quickstart](#quickstart)
6. [CLI reference](#cli-reference)
7. [Python API](#python-api)
8. [Output format](#output-format)
9. [Customization](#customization)
10. [Troubleshooting](#troubleshooting)
11. [Citation](#citation)

---

## How it works

The pipeline runs in six stages for every background image:

1. **Region extraction** — the background is over-segmented; candidate regions are ranked by area, aspect ratio, and texture score.
2. **Planarity test** — each candidate region is validated as approximately planar using RANSAC on the depth map.
3. **Homography** — a fronto-parallel homography is estimated so text can be placed on the 3-D surface naturally.
4. **Text rendering** — words, lines, or paragraphs are rasterized with a random font, size, and (optionally) curved baseline. Each character is tracked as a rotated quadrilateral.
5. **Colorization** — the rendered text mask is colored using a learned color model; optional effects (drop shadow, border, bevel) are applied.
6. **Poisson compositing** — the text patch is blended onto the background with gradient-domain Poisson editing for photorealistic results.

---

## Requirements

| Dependency | Minimum version |
|---|---|
| Python | 3.9 |
| numpy | 1.22 |
| Pillow | 9.0 |
| pygame | 2.1 |
| scipy | 1.8 |
| h5py | 3.6 |
| opencv-python | 4.5 |
| matplotlib | 3.5 |
| wget | 3.2 |

---

## Installation

```bash
# 1. Clone the repository
git clone https://github.com/your-org/SynthText.git
cd SynthText

# 2. Create and activate a virtual environment (recommended)
python -m venv env
source env/bin/activate        # Windows: env\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Getting the data

On first run, the data loader automatically downloads a pre-built background dataset
(`data/dset.h5`) containing ~800 depth-segmented scene images. The download is ~2 GB;
it happens once and is cached in `data/`.

If you are offline or want to use your own backgrounds, see [Customization](#customization).

---

## Quickstart

**Generate 100 images (PNG + JSON annotations):**

```bash
python generate.py --num 100 --output output/
```

**Generate from your own background photos:**

```bash
python generate.py --num 100 --images path/to/backgrounds/ --output output/
```

**Save as a single HDF5 file (classic format):**

```bash
python generate.py --num 500 --output results.h5 --format h5
```

**Visualize an existing HDF5 database:**

```bash
python visualize_results.py results/SynthText.h5
```

---

## CLI reference

```
python generate.py [OPTIONS]
```

| Option | Default | Description |
|---|---|---|
| `--num N` | `10` | Number of images to generate |
| `--output PATH` | `results_v2` | Output directory (folders mode) or `.h5` path |
| `--format {folders,h5}` | `folders` | Output format |
| `--images DIR` | *(auto)* | Folder of raw JPEG/PNG backgrounds (skips dset.h5) |
| `--fonts F1,F2,...` | *(auto)* | Comma-separated TTF font paths |
| `--data-dir DIR` | `data` | Path to the `data/` directory |
| `--p-word F` | `0.25` | Probability of generating a single word |
| `--p-line F` | `0.25` | Probability of generating a single line |
| `--p-para F` | `0.50` | Probability of generating a paragraph |
| `--extract FILE` | *(off)* | Extract an existing HDF5 to PNG + JSON |
| `--verbose` | *(off)* | Enable DEBUG logging |

### Examples

```bash
# Tune text layout mix
python generate.py --num 200 --p-word 0.6 --p-line 0.3 --p-para 0.1

# Custom fonts
python generate.py --num 50 \
    --fonts data/fonts/ubuntu/Ubuntu-Bold.ttf,data/fonts/ubuntu/Ubuntu-Regular.ttf

# Extract existing database
python generate.py --extract results/SynthText.h5 --output extracted/
```

---

## Python API

```python
from generate import SynthTextGenerator

# ── Minimal usage ──────────────────────────────────────────────────────────
gen = SynthTextGenerator(data_dir="data")

# Save PNG + JSON to output/
gen.generate(num=100, output_dir="output/")

# Save to a single HDF5 file
gen.generate(num=100, output_dir="output.h5", fmt="h5")

# ── Custom config ──────────────────────────────────────────────────────────
from config import SynthConfig, FontConfig

cfg = SynthConfig(
    font=FontConfig(
        p_word=0.50,
        p_line=0.30,
        p_para=0.20,
        min_font_h=20,
        max_font_h=80,
    )
)
gen = SynthTextGenerator(data_dir="data", config=cfg)

# ── Single image ───────────────────────────────────────────────────────────
result = gen.generate_one(background_path="photo.jpg")
# result.image   → H×W×3 uint8 numpy array
# result.texts   → list of strings
# result.char_bb → 2×4×n float32 — character quads
# result.word_bb → 2×4×m float32 — word quads

# ── Streaming iterator (memory-efficient) ─────────────────────────────────
for result in gen.stream(num=1000):
    process(result.image, result.char_bb, result.word_bb, result.texts)
```

### `GenerationResult` fields

| Field | Type | Description |
|---|---|---|
| `image` | `np.ndarray` H×W×3 uint8 | Composited RGB image |
| `texts` | `list[str]` | Text strings placed on the image |
| `char_bb` | `np.ndarray` 2×4×n float32 | Per-character rotated quad corners |
| `word_bb` | `np.ndarray` 2×4×m float32 | Per-word quad corners |

The bounding-box layout for a single quad at index `i`:

```
char_bb[:, :, i]  →  [[x0, x1, x2, x3],   # x coordinates (TL, TR, BR, BL)
                       [y0, y1, y2, y3]]   # y coordinates
```

---

## Output format

### Folder structure (default)

```
output/
├── img/
│   ├── scene001_00000.png
│   ├── scene001_00001.png
│   └── ...
└── annotations/
    ├── scene001_00000.json
    ├── scene001_00001.json
    └── ...
```

Each JSON annotation:

```json
{
  "image": "scene001_00000.png",
  "text": ["Hello", "World"],
  "charBB": [[[x0, x1, x2, x3], [y0, y1, y2, y3]], ...],
  "wordBB": [[[x0, x1, x2, x3], [y0, y1, y2, y3]], ...]
}
```

### HDF5 format

Each entry is stored under `/data/<key>`:

```python
import h5py
with h5py.File("results/SynthText.h5", "r") as f:
    key = list(f["data"].keys())[0]
    img    = f["data"][key][...]                # H×W×3 uint8
    charBB = f["data"][key].attrs["charBB"]    # 2×4×n float32
    wordBB = f["data"][key].attrs["wordBB"]    # 2×4×m float32
    txt    = f["data"][key].attrs["txt"]        # list of strings
```

---

## Customization

### Custom fonts

Drop `.ttf` files anywhere and pass them via `--fonts` or the Python API:

```bash
python generate.py --fonts my_fonts/Font1.ttf,my_fonts/Font2.ttf --num 100
```

Or place them in `data/fonts/` — they are picked up automatically.

### Custom backgrounds (with depth)

Prepare your images as a `dset.h5` file with the following groups:

```
dset.h5
├── image/<name>    HDF5 dataset — H×W×3 uint8
├── depth/<name>    HDF5 dataset — H×W×2 float32 (two depth channels)
└── seg/<name>      HDF5 dataset — H×W float32  (segment label map)
    attrs:  area  (list of pixel counts per segment)
            label (list of segment label values)
```

See `prep_scripts/` for helper scripts.

### Raw background images (no depth)

If you don't have depth data, use `--images` to point at a folder of plain
JPEG/PNG files. The pipeline falls back to single-line text and identity
homographies:

```bash
python generate.py --num 200 --images my_backgrounds/ --output output/
```

### Text content / corpus

Replace or extend `data/newsgroup/newsgroup.txt` with text in any language.
The sampler draws random lines, words, and paragraphs from this file.

---

## Troubleshooting

**`ModuleNotFoundError`** — run `pip install -r requirements.txt`.

**`No module named 'pygame'`** on a headless server — pygame requires SDL.
Install SDL system dependencies first:
```bash
sudo apt-get install libsdl2-dev libsdl2-ttf-dev   # Ubuntu/Debian
```

**Slow generation** — each image has a 5-second budget by default.
On a CPU-only machine, expect ~2–5 images/min. The bottleneck is Poisson
solving; it scales with image resolution.

**`ValueError: probabilities do not sum to 1`** — check that
`--p-word + --p-line + --p-para` equals exactly `1.0`.

**Windows + SIGALRM** — the per-image timeout uses SIGALRM which is
Linux/macOS only. On Windows the timeout is automatically disabled and
generation continues without a time limit per image.

---

## Citation

If you use this code in your research, please cite the original paper:

```bibtex
@InProceedings{Gupta16,
  author    = {Gupta, Ankush and Vedaldi, Andrea and Zisserman, Andrew},
  title     = {Synthetic Data for Text Localisation in Natural Images},
  booktitle = {IEEE Conference on Computer Vision and Pattern Recognition},
  year      = {2016},
}
```
