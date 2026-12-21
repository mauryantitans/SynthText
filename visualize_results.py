"""
Visualize annotations stored in a SynthText HDF5 database.

Usage
-----
    python visualize_results.py                         # default: results/SynthText.h5
    python visualize_results.py results/SynthText.h5   # explicit path
    python visualize_results.py --help
"""

from __future__ import annotations

import argparse
import sys

import h5py
import matplotlib.pyplot as plt
import numpy as np

from common import configure_logging, get_logger

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Visualization helpers
# ---------------------------------------------------------------------------

def viz_textbb(
    text_im: np.ndarray,
    char_bbs: list[np.ndarray],
    word_bb: np.ndarray,
    alpha: float = 1.0,
) -> None:
    """
    Display *text_im* with character and word bounding-box overlays.

    Parameters
    ----------
    text_im:
        H×W×3 RGB image array.
    char_bbs:
        List of 2×4×n_i character bounding-box arrays.
    word_bb:
        2×4×m word bounding-box array.
    alpha:
        Opacity for the drawn bounding boxes.
    """
    plt.close(1)
    plt.figure(1)
    plt.imshow(text_im)
    H, W = text_im.shape[:2]

    # Character bounding boxes (red)
    for bbs in char_bbs:
        for j in range(bbs.shape[-1]):
            bb = bbs[:, :, j]
            bb = np.c_[bb, bb[:, 0]]  # close the polygon
            plt.plot(bb[0, :], bb[1, :], "r", alpha=alpha / 2)

    # Word bounding boxes (green) with corner markers
    vcol = ["r", "g", "b", "k"]
    for i in range(word_bb.shape[-1]):
        bb = word_bb[:, :, i]
        bb = np.c_[bb, bb[:, 0]]
        plt.plot(bb[0, :], bb[1, :], "g", alpha=alpha)
        for j in range(4):
            plt.scatter(bb[0, j], bb[1, j], color=vcol[j])

    plt.gca().set_xlim([0, W - 1])
    plt.gca().set_ylim([H - 1, 0])
    plt.show(block=False)


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def main(db_fname: str) -> None:
    """
    Interactively browse all images in the SynthText HDF5 database *db_fname*.
    """
    db = h5py.File(db_fname, "r")
    dsets = sorted(db["data"].keys())
    logger.info("Total images in database: %d", len(dsets))

    for k in dsets:
        rgb = db["data"][k][...]
        char_bb = db["data"][k].attrs["charBB"]
        word_bb = db["data"][k].attrs["wordBB"]
        txt = db["data"][k].attrs["txt"]

        viz_textbb(rgb, [char_bb], word_bb)
        logger.info("Image : %s", k)
        logger.info("  chars : %d", char_bb.shape[-1])
        logger.info("  words : %d", word_bb.shape[-1])
        logger.info("  text  : %s", [t.decode() if isinstance(t, bytes) else t for t in txt])

        if "q" in input("next? ('q' to exit): "):
            break

    db.close()


if __name__ == "__main__":
    configure_logging()
    parser = argparse.ArgumentParser(description="Visualize a SynthText HDF5 database.")
    parser.add_argument(
        "db_file",
        nargs="?",
        default="results/SynthText.h5",
        help="Path to the .h5 database file (default: results/SynthText.h5).",
    )
    args = parser.parse_args()
    main(args.db_file)
