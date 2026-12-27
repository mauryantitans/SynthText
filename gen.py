"""
gen.py — Classic SynthText entry point.

Generates ``results/SynthText.h5`` containing composited images and
character/word bounding-box annotations.

For a more flexible interface (PNG + JSON output, custom fonts, raw-image
backgrounds), use ``generate.py`` or ``GenV2.py`` instead.

Usage
-----
    python gen.py           # generate all background images
    python gen.py --viz     # same, with per-image visualisation
"""

from __future__ import annotations

import argparse
import logging
import os
import os.path as osp
import traceback

import numpy as np
from PIL import Image

from common import configure_logging, get_data, get_logger
from synthgen import RendererV3

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

NUM_IMG = -1               # -1 = use all available background images
INSTANCE_PER_IMAGE = 1    # independent text placements per background
SECS_PER_IMG = 5          # time budget per image in seconds

DATA_PATH = "data"
OUT_FILE = "results/SynthText.h5"


# ---------------------------------------------------------------------------
# HDF5 write helper
# ---------------------------------------------------------------------------

def add_res_to_db(imgname: str, res: list, db: "h5py.File") -> None:  # noqa: F821
    """Write one image's results (all instances) into the output HDF5 *db*."""
    import h5py  # noqa: F401  (imported for type)

    for i, instance in enumerate(res):
        key = f"{imgname}_{i}"
        db["data"].create_dataset(key, data=instance["img"])
        db["data"][key].attrs["charBB"] = instance["charBB"]
        db["data"][key].attrs["wordBB"] = instance["wordBB"]
        # Encode text as ASCII bytes for HDF5 compatibility
        db["data"][key].attrs["txt"] = [
            s.encode("ascii", "ignore") for s in instance["txt"]
        ]


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(viz: bool = False) -> None:
    import h5py

    configure_logging()
    logger.info("Loading background data…")
    db = get_data(DATA_PATH)

    out_dir = osp.dirname(OUT_FILE)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    out_db = h5py.File(OUT_FILE, "w")
    out_db.create_group("/data")
    logger.info("Output → %s", OUT_FILE)

    imnames = sorted(db["image"].keys())
    n_total = len(imnames)
    n_use = n_total if NUM_IMG < 0 else min(NUM_IMG, n_total)
    logger.info("Processing %d / %d background images", n_use, n_total)

    renderer = RendererV3(data_dir=DATA_PATH, max_time=SECS_PER_IMG)
    n_with_text = 0

    for i, imname in enumerate(imnames[:n_use]):
        try:
            img = Image.fromarray(db["image"][imname][:])
            depth = db["depth"][imname][:].T[:, :, 1]
            seg = db["seg"][imname][:].astype("float32")
            area = db["seg"][imname].attrs["area"]
            label = db["seg"][imname].attrs["label"]

            sz = depth.shape[:2][::-1]
            img = np.array(img.resize(sz, Image.Resampling.LANCZOS))
            seg = np.array(Image.fromarray(seg).resize(sz, Image.NEAREST))

            logger.info("[%d / %d] %s", i + 1, n_use, imname)
            res = renderer.render_text(
                img, depth, seg, area, label,
                ninstance=INSTANCE_PER_IMAGE, viz=viz,
            )

            if res:
                add_res_to_db(imname, res, out_db)
                n_with_text += 1

            if viz:
                user_input = input("Continue? [Enter / q]: ")
                if user_input.strip().lower() == "q":
                    break

        except Exception:
            logger.warning("Skipping %s:\n%s", imname, traceback.format_exc())

    db.close()
    out_db.close()
    logger.info("Text placed on %d of %d images → %s", n_with_text, n_use, OUT_FILE)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic scene-text images.")
    parser.add_argument(
        "--viz", action="store_true", default=False,
        help="Show visualisation after each image.",
    )
    args = parser.parse_args()
    main(viz=args.viz)
