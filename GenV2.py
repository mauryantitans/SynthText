"""
GenV2 — Enhanced SynthText generator with flexible output formats.

Supports:
- Generating from the HDF5 background database (same as gen.py)
- Generating from a folder of raw background images (no depth/segmentation required)
- Saving results as either HDF5 or PNG + JSON folder structure
- Extracting an existing HDF5 database into PNG + JSON

Usage
-----
Generate PNG + JSON from H5 database (recommended):
    python GenV2.py --num 1000 --output results_v2 --output_type folders

Generate from a folder of raw background images:
    python GenV2.py --num 100 --images_dir my_backgrounds --output results_v2

Use custom fonts:
    python GenV2.py --num 100 --fonts data/fonts/ubuntu/Ubuntu-Bold.ttf,data/fonts/ubuntu/Ubuntu-Regular.ttf

Extract an existing HDF5 into PNG + JSON:
    python GenV2.py --extract results/SynthText.h5 --output extracted
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import io
import json
import logging
import os
import os.path as osp
from typing import List, Optional

import h5py
import numpy as np
from PIL import Image

from common import configure_logging, get_data, get_logger
from synthgen import RendererV3

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def ensure_dir(path: str) -> None:
    """Create *path* (and parents) if it does not exist."""
    os.makedirs(path, exist_ok=True)


def get_font_paths(font_dirs: List[str]) -> List[str]:
    """Collect all TTF files under *font_dirs*."""
    paths: List[str] = []
    for d in font_dirs:
        paths.extend(glob.glob(osp.join(d, "*.ttf")))
    return sorted(paths)


def save_json(path: str, data: dict) -> None:
    """Serialise *data* to a JSON file at *path*."""
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _save_result(
    save_id: str,
    im_final: np.ndarray,
    char_bb: np.ndarray,
    word_bb: np.ndarray,
    texts: List[str],
    output_type: str,
    img_dir: str,
    ann_dir: str,
    out_db: Optional[h5py.File],
) -> None:
    """Persist one generation result in the chosen format."""
    if output_type == "h5" and out_db is not None:
        out_db["data"].create_dataset(save_id + "/img", data=im_final)
        out_db["data"][save_id].attrs["charBB"] = char_bb
        out_db["data"][save_id].attrs["wordBB"] = word_bb
        out_db["data"][save_id].attrs["txt"] = texts
    else:
        img_path = osp.join(img_dir, save_id + ".png")
        Image.fromarray(im_final).save(img_path)
        ann = {
            "image": osp.basename(img_path),
            "text": texts,
            "charBB": char_bb.tolist() if char_bb is not None else None,
            "wordBB": word_bb.tolist() if word_bb is not None else None,
        }
        save_json(osp.join(ann_dir, save_id + ".json"), ann)


# ---------------------------------------------------------------------------
# Generation — from raw background images (no depth/seg required)
# ---------------------------------------------------------------------------

def _generate_from_images_dir(
    renderer: RendererV3,
    images_dir: str,
    num_images: int,
    output_type: str,
    img_dir: str,
    ann_dir: str,
    out_db: Optional[h5py.File],
    instances_per_image: int,
    visualize: bool,
) -> None:
    """Generate synthetic text images using raw backgrounds from *images_dir*."""
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
    raw_images = sorted(
        osp.join(images_dir, f)
        for f in os.listdir(images_dir)
        if f.lower().endswith(exts)
    )
    if not raw_images:
        raise RuntimeError(f"No images found in {images_dir!r}")

    # Force single-line text for backgrounds without depth/segmentation
    try:
        renderer.text_renderer.p_text = {"LINE": 1.0}
        renderer.text_renderer.text_source.p_line_nline = np.array([1.0, 0.0, 0.0])
    except Exception:
        pass

    identity = np.eye(3, dtype="float64")
    saved = 0
    img_idx = 0

    while saved < num_images:
        bg_path = raw_images[img_idx % len(raw_images)]
        img_idx += 1

        bg = np.array(Image.open(bg_path).convert("RGB"))
        H_img, W_img = bg.shape[:2]
        collision_mask = np.zeros((H_img, W_img), dtype="uint8")

        texts: List[str] = []
        char_bbs = []
        img_work = bg.copy()
        tries = 0

        while len(texts) < instances_per_image and tries < instances_per_image * 5:
            tries += 1
            with contextlib.redirect_stdout(io.StringIO()):
                res = renderer.place_text(img_work, collision_mask, identity, identity)
            if res is None:
                continue
            img_work, text, bb, collision_mask = res
            texts.append(text)
            char_bbs.append(bb)

        if not texts:
            continue

        char_bb_all = char_bbs[0] if len(char_bbs) == 1 else np.concatenate(char_bbs, axis=2)
        word_bb = renderer.char2wordBB(char_bb_all.copy(), " ".join(texts))

        base = osp.splitext(osp.basename(bg_path))[0]
        save_id = f"{base}_{saved:05d}"
        _save_result(save_id, img_work, char_bb_all, word_bb, texts, output_type, img_dir, ann_dir, out_db)

        saved += 1
        logger.info("Generated %d / %d", saved, num_images)


# ---------------------------------------------------------------------------
# Generation — from HDF5 background database
# ---------------------------------------------------------------------------

def _generate_from_h5(
    renderer: RendererV3,
    num_images: int,
    output_type: str,
    img_dir: str,
    ann_dir: str,
    out_db: Optional[h5py.File],
    visualize: bool,
    data_dir: str,
) -> None:
    """Generate synthetic text images using the HDF5 background database."""
    db = get_data(data_dir)
    imnames = sorted(db["image"].keys())
    n_available = len(imnames)

    saved = 0
    attempts = 0
    max_attempts = max(n_available * 10, num_images * 10)
    idx = 0

    while saved < num_images and attempts < max_attempts:
        imname = imnames[idx % n_available]
        idx += 1
        attempts += 1

        img = np.array(Image.fromarray(db["image"][imname][:]))
        depth = db["depth"][imname][:].T[:, :, 1]
        seg = db["seg"][imname][:].astype("float32")
        area = db["seg"][imname].attrs["area"]
        label = db["seg"][imname].attrs["label"]

        sz = depth.shape[:2][::-1]
        img = np.array(Image.fromarray(img).resize(sz, Image.Resampling.LANCZOS))
        seg = np.array(Image.fromarray(seg).resize(sz, Image.NEAREST))

        with contextlib.redirect_stdout(io.StringIO()):
            results = renderer.render_text(
                img, depth, seg, area, label, ninstance=1, viz=visualize
            )

        if not results:
            continue

        res = results[0]
        base = osp.splitext(osp.basename(imname))[0]
        save_id = f"{base}_{saved:05d}"
        _save_result(
            save_id,
            res["img"],
            res["charBB"],
            res["wordBB"],
            res["txt"],
            output_type,
            img_dir,
            ann_dir,
            out_db,
        )

        saved += 1
        logger.info("Generated %d / %d", saved, num_images)

    db.close()
    if saved < num_images:
        logger.warning(
            "Only %d of %d images made: %d of %d attempts found no place for text",
            saved, num_images, attempts - saved, attempts,
        )


# ---------------------------------------------------------------------------
# Public generation entry point
# ---------------------------------------------------------------------------

def generate_images(
    num_images: int,
    output_base: str,
    fonts: Optional[List[str]] = None,
    output_type: str = "folders",
    visualize: bool = False,
    h5_filename: str = "results/SynthTextV2.h5",
    data_path: str = "data",
    images_dir: Optional[str] = None,
    instances_per_image: int = 3,
) -> None:
    """
    Generate *num_images* synthetic text images and save them.

    Parameters
    ----------
    num_images         : number of output images to produce.
    output_base        : root directory for output (folders mode) or unused (h5 mode).
    fonts              : list of TTF font paths; if *None*, uses fonts from *data_path*.
    output_type        : ``'folders'`` (PNG + JSON) or ``'h5'`` (single HDF5 file).
    visualize          : if True, display each result during generation.
    h5_filename        : output path when ``output_type == 'h5'``.
    data_path          : path to the ``data/`` directory.
    images_dir         : if set, use raw images from this directory as backgrounds.
    instances_per_image: number of text placements per background (images_dir mode).
    """
    renderer = RendererV3(data_dir=data_path)
    if fonts is not None:
        renderer.text_renderer.font_state.fonts = fonts

    img_dir = ann_dir = ""
    out_db: Optional[h5py.File] = None

    if output_type == "h5":
        ensure_dir(osp.dirname(h5_filename) or ".")
        out_db = h5py.File(h5_filename, "w")
        out_db.create_group("/data")
        logger.info("Saving to HDF5: %s", h5_filename)
    else:
        img_dir = osp.join(output_base, "img")
        ann_dir = osp.join(output_base, "annotations")
        ensure_dir(img_dir)
        ensure_dir(ann_dir)
        logger.info("Saving PNG + JSON to: %s", output_base)

    try:
        if images_dir:
            _generate_from_images_dir(
                renderer, images_dir, num_images, output_type,
                img_dir, ann_dir, out_db, instances_per_image, visualize,
            )
        else:
            _generate_from_h5(
                renderer, num_images, output_type,
                img_dir, ann_dir, out_db, visualize, data_path,
            )
    finally:
        if out_db is not None:
            out_db.close()


# ---------------------------------------------------------------------------
# Extraction utility
# ---------------------------------------------------------------------------

def extract_h5_to_folder(h5file: str, output_base: str) -> None:
    """
    Extract all images and annotations from an HDF5 file into PNG + JSON.

    Parameters
    ----------
    h5file      : path to the source ``.h5`` file.
    output_base : root directory; images go to ``img/``, annotations to ``annotations/``.
    """
    img_dir = osp.join(output_base, "img")
    ann_dir = osp.join(output_base, "annotations")
    ensure_dir(img_dir)
    ensure_dir(ann_dir)

    with h5py.File(h5file, "r") as f:
        entries = list(f["data"].keys())
        logger.info("Extracting %d entries from %s", len(entries), h5file)
        for d in entries:
            rec = f["data"][d]
            img = rec["img"][...]
            Image.fromarray(img).save(osp.join(img_dir, d + ".png"))
            ann = {
                "image": d + ".png",
                "text": list(rec.attrs["txt"]),
                "charBB": rec.attrs["charBB"].tolist(),
                "wordBB": rec.attrs["wordBB"].tolist(),
            }
            save_json(osp.join(ann_dir, d + ".json"), ann)

    logger.info("Extraction complete → %s", output_base)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="SynthText GenV2 — flexible synthetic text image generator.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--num", type=int, default=10, help="Number of images to generate.")
    p.add_argument("--output", type=str, default="results_v2", help="Output directory or .h5 path.")
    p.add_argument(
        "--output_type",
        choices=["folders", "h5"],
        default="folders",
        help="Save as folder structure (PNG + JSON) or single HDF5 file.",
    )
    p.add_argument(
        "--fonts",
        type=str,
        default=None,
        help="Comma-separated list of TTF font paths (default: Ubuntu fonts in data/fonts/).",
    )
    p.add_argument(
        "--extract",
        type=str,
        default=None,
        help="If set, extract this HDF5 file to --output instead of generating.",
    )
    p.add_argument("--viz", action="store_true", help="Visualise results during generation.")
    p.add_argument(
        "--images_dir",
        type=str,
        default=None,
        help="Folder of background images to use instead of the HDF5 database.",
    )
    p.add_argument(
        "--instances_per_image",
        type=int,
        default=3,
        help="Text instances per background (--images_dir mode only).",
    )
    p.add_argument("--data_dir", type=str, default="data", help="Path to data/ directory.")
    p.add_argument("--verbose", action="store_true", help="Enable DEBUG logging.")
    return p


def main() -> None:
    configure_logging()
    parser = _build_parser()
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    if args.extract:
        extract_h5_to_folder(args.extract, args.output)
        return

    # Resolve fonts
    if args.fonts:
        fonts = [f.strip() for f in args.fonts.split(",") if f.strip()]
    else:
        default_font_dirs = [
            osp.join(args.data_dir, "fonts", "ubuntu"),
            osp.join(args.data_dir, "fonts", "ubuntucondensed"),
            osp.join(args.data_dir, "fonts", "ubuntumono"),
        ]
        fonts = get_font_paths(default_font_dirs)

    generate_images(
        num_images=args.num,
        output_base=args.output,
        fonts=fonts,
        output_type=args.output_type,
        visualize=args.viz,
        h5_filename=args.output if args.output.endswith(".h5") else "results/SynthTextV2.h5",
        data_path=args.data_dir,
        images_dir=args.images_dir,
        instances_per_image=args.instances_per_image,
    )
    logger.info("Done. Outputs in: %s", args.output)


if __name__ == "__main__":
    main()
