"""
generate.py — Simple entry point for SynthText.

Provides both a clean Python API and a one-command CLI so you can generate
synthetic text images without reading any other source files.

Python API
----------
>>> from generate import SynthTextGenerator
>>>
>>> gen = SynthTextGenerator(data_dir="data")
>>> gen.generate(num=100, output_dir="output")          # PNG + JSON
>>> gen.generate(num=100, output_dir="out.h5", fmt="h5")  # HDF5

>>> # Custom config
>>> from config import SynthConfig, FontConfig
>>> cfg = SynthConfig(font=FontConfig(p_word=0.5, p_line=0.3, p_para=0.2))
>>> gen = SynthTextGenerator(data_dir="data", config=cfg)

CLI
---
    # Quickstart (PNG + JSON):
    python generate.py --num 100 --output output/

    # From your own background images:
    python generate.py --num 100 --images path/to/backgrounds/ --output output/

    # HDF5 output:
    python generate.py --num 100 --output results.h5 --format h5

    # Custom fonts:
    python generate.py --num 50 --fonts data/fonts/ubuntu/Ubuntu-Bold.ttf

    # Extract existing HDF5 to PNG + JSON:
    python generate.py --extract results/SynthText.h5 --output extracted/

    # Tune appearance:
    python generate.py --num 100 --p-word 0.5 --p-line 0.3 --p-para 0.2

    # See all options:
    python generate.py --help
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import logging
import os
import os.path as osp
import traceback
from typing import Dict, Iterator, List, Optional, Tuple

import h5py
import numpy as np
from PIL import Image

from common import configure_logging, get_data, get_logger
from config import ColorConfig, FontConfig, RenderConfig, RegionConfig, SynthConfig
from synthgen import RendererV3

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Result type
# ---------------------------------------------------------------------------

class GenerationResult:
    """
    Holds the output of one synthetic image generation.

    Attributes
    ----------
    image   : H×W×3 uint8 RGB composited image.
    texts   : list of text strings placed on the image.
    char_bb : 2×4×n float32 array of character bounding-box quads.
    word_bb : 2×4×m float32 array of word bounding-box quads.
    """

    def __init__(
        self,
        image: np.ndarray,
        texts: List[str],
        char_bb: np.ndarray,
        word_bb: np.ndarray,
    ) -> None:
        self.image = image
        self.texts = texts
        self.char_bb = char_bb
        self.word_bb = word_bb

    def __repr__(self) -> str:
        n_chars = self.char_bb.shape[-1] if self.char_bb is not None else 0
        return (
            f"GenerationResult(texts={self.texts!r}, "
            f"n_chars={n_chars}, "
            f"image_shape={self.image.shape})"
        )


# ---------------------------------------------------------------------------
# Main API class
# ---------------------------------------------------------------------------

class SynthTextGenerator:
    """
    High-level interface for generating synthetic text images.

    Parameters
    ----------
    data_dir : path to the ``data/`` directory containing fonts, corpus, models.
    config   : optional :class:`~config.SynthConfig`; defaults are used if *None*.
    fonts    : optional list of TTF font paths to override the default font set.

    Example
    -------
    >>> gen = SynthTextGenerator(data_dir="data")
    >>> result = gen.generate_one(background_image=my_rgb_array)
    >>> print(result.texts)
    >>> gen.generate(num=500, output_dir="my_dataset")
    """

    def __init__(
        self,
        data_dir: str = "data",
        config: Optional[SynthConfig] = None,
        fonts: Optional[List[str]] = None,
    ) -> None:
        self.data_dir = data_dir
        self.config = config or SynthConfig(data_dir=data_dir)
        self.renderer = RendererV3(data_dir=data_dir, cfg=self.config)
        if fonts:
            self.renderer.text_renderer.font_state.fonts = fonts

    # ------------------------------------------------------------------
    # Single-image API
    # ------------------------------------------------------------------

    def generate_one(
        self,
        background_image: Optional[np.ndarray] = None,
        background_path: Optional[str] = None,
    ) -> Optional[GenerationResult]:
        """
        Generate synthetic text on one background image.

        Provide either *background_image* (an H×W×3 uint8 NumPy array) or
        *background_path* (a file path).  If neither is given, a background
        is drawn randomly from the HDF5 database.

        Returns
        -------
        :class:`GenerationResult` on success, or *None* if text placement fails.
        """
        if background_path is not None:
            background_image = np.array(Image.open(background_path).convert("RGB"))

        if background_image is not None:
            return self._generate_one_raw(background_image)

        # Fall back to HDF5 database
        return self._generate_one_from_db()

    # ------------------------------------------------------------------
    # Batch generation
    # ------------------------------------------------------------------

    def generate(
        self,
        num: int,
        output_dir: str = "output",
        fmt: str = "folders",
        images_dir: Optional[str] = None,
        instances_per_image: int = 3,
        visualize: bool = False,
    ) -> None:
        """
        Generate *num* synthetic images and save them to *output_dir*.

        Parameters
        ----------
        num                 : number of output images to produce.
        output_dir          : destination directory (or ``.h5`` path for *fmt='h5'*).
        fmt                 : ``'folders'`` (PNG + JSON) or ``'h5'`` (HDF5 file).
        images_dir          : optional folder of raw background images.  If *None*,
                              uses the HDF5 database in *data_dir*.
        instances_per_image : text placements per image (raw-image mode only).
        visualize           : show each result in a matplotlib window.
        """
        logger.info(
            "Generating %d images → %s (format: %s)", num, output_dir, fmt
        )

        if fmt == "h5":
            self._generate_batch_h5(
                num, output_dir, images_dir, instances_per_image, visualize
            )
        else:
            img_dir = osp.join(output_dir, "img")
            ann_dir = osp.join(output_dir, "annotations")
            os.makedirs(img_dir, exist_ok=True)
            os.makedirs(ann_dir, exist_ok=True)
            self._generate_batch_folders(
                num, img_dir, ann_dir, images_dir, instances_per_image, visualize
            )

        logger.info("Done. Results in: %s", output_dir)

    # ------------------------------------------------------------------
    # Iterator API — yields results one by one
    # ------------------------------------------------------------------

    def stream(
        self,
        num: int,
        images_dir: Optional[str] = None,
    ) -> Iterator[GenerationResult]:
        """
        Yield up to *num* :class:`GenerationResult` objects lazily.

        Useful when you want to process results immediately rather than
        saving them all to disk first.

        Example
        -------
        >>> for result in gen.stream(num=10):
        ...     print(result.texts)
        """
        if images_dir:
            yield from self._stream_raw(num, images_dir)
        else:
            yield from self._stream_db(num)

    # ------------------------------------------------------------------
    # Internal: raw image generation
    # ------------------------------------------------------------------

    def _generate_one_raw(
        self, bg: np.ndarray, instances: int = 1
    ) -> Optional[GenerationResult]:
        identity = np.eye(3, dtype="float64")
        H_img, W_img = bg.shape[:2]
        collision_mask = np.zeros((H_img, W_img), dtype="uint8")

        # Force single-line for raw images (no depth/seg to guide placement)
        saved_p_text = self.renderer.text_renderer.p_text.copy()
        self.renderer.text_renderer.p_text = {"LINE": 1.0}

        texts: List[str] = []
        char_bbs = []
        img_work = bg.copy()

        for _ in range(instances * 5):
            if len(texts) >= instances:
                break
            with contextlib.redirect_stdout(io.StringIO()):
                res = self.renderer.place_text(img_work, collision_mask, identity, identity)
            if res is None:
                continue
            img_work, text, bb, collision_mask = res
            texts.append(text)
            char_bbs.append(bb)

        self.renderer.text_renderer.p_text = saved_p_text

        if not texts:
            return None

        char_bb = char_bbs[0] if len(char_bbs) == 1 else np.concatenate(char_bbs, axis=2)
        word_bb = self.renderer.char2wordBB(char_bb.copy(), " ".join(texts))
        return GenerationResult(img_work, texts, char_bb, word_bb)

    def _generate_one_from_db(self) -> Optional[GenerationResult]:
        db = get_data(self.data_dir)
        imnames = sorted(db["image"].keys())
        imname = imnames[np.random.randint(len(imnames))]

        img = np.array(Image.fromarray(db["image"][imname][:]))
        depth = db["depth"][imname][:].T[:, :, 1]
        seg = db["seg"][imname][:].astype("float32")
        area = db["seg"][imname].attrs["area"]
        label = db["seg"][imname].attrs["label"]

        sz = depth.shape[:2][::-1]
        img = np.array(Image.fromarray(img).resize(sz, Image.Resampling.LANCZOS))
        seg = np.array(Image.fromarray(seg).resize(sz, Image.NEAREST))

        with contextlib.redirect_stdout(io.StringIO()):
            results = self.renderer.render_text(img, depth, seg, area, label, ninstance=1)

        db.close()
        if not results:
            return None
        r = results[0]
        return GenerationResult(r["img"], r["txt"], r["charBB"], r["wordBB"])

    # ------------------------------------------------------------------
    # Internal: batch to folders
    # ------------------------------------------------------------------

    def _generate_batch_folders(
        self,
        num: int,
        img_dir: str,
        ann_dir: str,
        images_dir: Optional[str],
        instances_per_image: int,
        visualize: bool,
    ) -> None:
        saved = 0
        for result in self._stream_raw(num, images_dir) if images_dir else self._stream_db(num):
            save_id = f"{saved:06d}"
            img_path = osp.join(img_dir, save_id + ".png")
            Image.fromarray(result.image).save(img_path)
            ann = {
                "image": osp.basename(img_path),
                "text": result.texts,
                "charBB": result.char_bb.tolist(),
                "wordBB": result.word_bb.tolist(),
            }
            with open(osp.join(ann_dir, save_id + ".json"), "w") as f:
                json.dump(ann, f, indent=2)
            saved += 1
            logger.info("Saved %d / %d", saved, num)

    def _generate_batch_h5(
        self,
        num: int,
        h5_path: str,
        images_dir: Optional[str],
        instances_per_image: int,
        visualize: bool,
    ) -> None:
        os.makedirs(osp.dirname(h5_path) or ".", exist_ok=True)
        with h5py.File(h5_path, "w") as out_db:
            out_db.create_group("/data")
            saved = 0
            stream = (
                self._stream_raw(num, images_dir)
                if images_dir
                else self._stream_db(num)
            )
            for result in stream:
                key = f"{saved:06d}"
                out_db["data"].create_dataset(key + "/img", data=result.image)
                out_db["data"][key].attrs["charBB"] = result.char_bb
                out_db["data"][key].attrs["wordBB"] = result.word_bb
                out_db["data"][key].attrs["txt"] = result.texts
                saved += 1
                logger.info("Saved %d / %d", saved, num)

    # ------------------------------------------------------------------
    # Internal: stream helpers
    # ------------------------------------------------------------------

    def _stream_raw(self, num: int, images_dir: str) -> Iterator[GenerationResult]:
        exts = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")
        paths = sorted(
            osp.join(images_dir, f)
            for f in os.listdir(images_dir)
            if f.lower().endswith(exts)
        )
        if not paths:
            raise RuntimeError(f"No images found in {images_dir!r}")

        yielded = 0
        idx = 0
        while yielded < num:
            bg = np.array(Image.open(paths[idx % len(paths)]).convert("RGB"))
            idx += 1
            result = self._generate_one_raw(bg)
            if result is not None:
                yield result
                yielded += 1

    def _stream_db(self, num: int) -> Iterator[GenerationResult]:
        db = get_data(self.data_dir)
        imnames = sorted(db["image"].keys())
        n = len(imnames)
        yielded = 0
        attempts = 0
        idx = 0

        while yielded < num and attempts < num * 10:
            imname = imnames[idx % n]
            idx += 1
            attempts += 1
            try:
                img = np.array(Image.fromarray(db["image"][imname][:]))
                depth = db["depth"][imname][:].T[:, :, 1]
                seg = db["seg"][imname][:].astype("float32")
                area = db["seg"][imname].attrs["area"]
                label = db["seg"][imname].attrs["label"]
                sz = depth.shape[:2][::-1]
                img = np.array(Image.fromarray(img).resize(sz, Image.Resampling.LANCZOS))
                seg = np.array(Image.fromarray(seg).resize(sz, Image.NEAREST))

                with contextlib.redirect_stdout(io.StringIO()):
                    results = self.renderer.render_text(img, depth, seg, area, label, ninstance=1)

                if results:
                    r = results[0]
                    yield GenerationResult(r["img"], r["txt"], r["charBB"], r["wordBB"])
                    yielded += 1
            except Exception:
                logger.warning("Skipping %s:\n%s", imname, traceback.format_exc())

        db.close()
        if yielded < num:
            logger.warning(
                "Only %d of %d images made: %d of %d attempts found no place for text",
                yielded, num, attempts - yielded, attempts,
            )


# ---------------------------------------------------------------------------
# Extraction helper
# ---------------------------------------------------------------------------

def extract(h5_path: str, output_dir: str) -> None:
    """
    Extract all images and annotations from *h5_path* into *output_dir*.

    Creates ``output_dir/img/`` and ``output_dir/annotations/``.
    """
    img_dir = osp.join(output_dir, "img")
    ann_dir = osp.join(output_dir, "annotations")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(ann_dir, exist_ok=True)

    with h5py.File(h5_path, "r") as f:
        entries = list(f["data"].keys())
        logger.info("Extracting %d entries…", len(entries))
        for d in entries:
            rec = f["data"][d]
            Image.fromarray(rec["img"][...]).save(osp.join(img_dir, d + ".png"))
            ann = {
                "image": d + ".png",
                "text": list(rec.attrs["txt"]),
                "charBB": rec.attrs["charBB"].tolist(),
                "wordBB": rec.attrs["wordBB"].tolist(),
            }
            with open(osp.join(ann_dir, d + ".json"), "w") as jf:
                json.dump(ann, jf, indent=2)
    logger.info("Extracted → %s", output_dir)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="SynthText — generate synthetic scene-text training images.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    mode = p.add_argument_group("Mode")
    mode.add_argument(
        "--extract", metavar="H5_FILE",
        help="Extract H5_FILE to --output instead of generating.",
    )

    gen = p.add_argument_group("Generation")
    gen.add_argument("--num", type=int, default=10, metavar="N",
                     help="Number of images to generate.")
    gen.add_argument("--output", default="output", metavar="PATH",
                     help="Output directory (or .h5 file when --format h5).")
    gen.add_argument("--format", choices=["folders", "h5"], default="folders",
                     dest="fmt", help="Output format.")
    gen.add_argument("--images", metavar="DIR", dest="images_dir",
                     help="Background images folder (uses H5 database if omitted).")
    gen.add_argument("--data-dir", default="data", metavar="DIR",
                     help="Path to data/ directory.")
    gen.add_argument("--fonts", metavar="TTF[,TTF…]",
                     help="Comma-separated font paths.")
    gen.add_argument("--instances", type=int, default=3, metavar="N",
                     dest="instances_per_image",
                     help="Text instances per image (--images mode).")
    gen.add_argument("--viz", action="store_true",
                     help="Show each result in a window.")

    appearance = p.add_argument_group("Appearance (text-type distribution, must sum to 1.0)")
    appearance.add_argument("--p-word", type=float, default=0.25, metavar="P")
    appearance.add_argument("--p-line", type=float, default=0.25, metavar="P")
    appearance.add_argument("--p-para", type=float, default=0.50, metavar="P")

    p.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    return p


def main() -> None:
    configure_logging()
    parser = _build_parser()
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    if args.extract:
        extract(args.extract, args.output)
        return

    cfg = SynthConfig(
        data_dir=args.data_dir,
        font=FontConfig(
            p_word=args.p_word,
            p_line=args.p_line,
            p_para=args.p_para,
        ),
    )

    fonts: Optional[List[str]] = None
    if args.fonts:
        fonts = [f.strip() for f in args.fonts.split(",") if f.strip()]

    gen = SynthTextGenerator(
        data_dir=args.data_dir,
        config=cfg,
        fonts=fonts,
    )
    gen.generate(
        num=args.num,
        output_dir=args.output,
        fmt=args.fmt,
        images_dir=args.images_dir,
        instances_per_image=args.instances_per_image,
        visualize=args.viz,
    )


if __name__ == "__main__":
    main()
