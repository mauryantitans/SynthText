"""
Shared utilities for SynthText.

Provides:
- Structured logging helpers
- Per-operation timeout context manager (SIGALRM on POSIX, no-op on Windows)
- Data download helper
"""

from __future__ import annotations

import logging
import os
import os.path as osp
import platform
import signal
import sys
import tarfile
from contextlib import contextmanager
from typing import Generator

import wget

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

_LOG_FORMAT = "%(asctime)s [%(levelname)-8s] %(name)s: %(message)s"
_DATE_FORMAT = "%H:%M:%S"


def configure_logging(level: int = logging.INFO) -> None:
    """
    Configure root logger with a consistent format.

    Call once at application startup (``gen.py``, ``generate.py``, etc.).
    Subsequent calls are idempotent.
    """
    logging.basicConfig(format=_LOG_FORMAT, datefmt=_DATE_FORMAT, level=level)


def get_logger(name: str) -> logging.Logger:
    """Return a module-scoped logger by *name* (typically ``__name__``)."""
    return logging.getLogger(name)


# ---------------------------------------------------------------------------
# Timeout context manager
# ---------------------------------------------------------------------------

class TimeoutException(Exception):
    """Raised when a time-limited block exceeds its budget."""


@contextmanager
def time_limit(seconds: int) -> Generator[None, None, None]:
    """
    Context manager that raises :class:`TimeoutException` after *seconds*.

    On Windows ``SIGALRM`` is unavailable; the block runs without a time
    limit and a debug message is logged instead.

    Example
    -------
    >>> with time_limit(5):
    ...     slow_operation()
    """
    if platform.system() == "Windows":
        logging.getLogger(__name__).debug(
            "time_limit: SIGALRM unavailable on Windows — running without timeout."
        )
        yield
        return

    def _handler(signum: int, frame: object) -> None:  # noqa: ARG001
        raise TimeoutException("Operation timed out.")

    original_handler = signal.signal(signal.SIGALRM, _handler)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, original_handler)


# ---------------------------------------------------------------------------
# Data download helper
# ---------------------------------------------------------------------------

_DATA_URL = "http://www.robots.ox.ac.uk/~ankush/data.tar.gz"
_logger = get_logger(__name__)


def get_data(data_dir: str = "data") -> "h5py.File":  # type: ignore[name-defined]  # noqa: F821
    """
    Ensure the background-image database exists, downloading it if needed.

    Parameters
    ----------
    data_dir : path to the ``data/`` directory.

    Returns
    -------
    Open (read-only) :class:`h5py.File` handle to ``dset.h5``.
    """
    import h5py  # local import — only needed at generation time

    db_path = osp.join(data_dir, "dset.h5")
    if not osp.exists(db_path):
        _logger.info("Dataset not found — downloading from %s", _DATA_URL)
        archive = "data.tar.gz"
        try:
            wget.download(_DATA_URL, out=archive)
            print()  # newline after wget progress bar
            with tarfile.open(archive) as tar:
                tar.extractall()
            os.remove(archive)
            _logger.info("Dataset saved to %s", db_path)
        except Exception as exc:
            _logger.error("Failed to download dataset: %s", exc)
            sys.exit(1)

    return h5py.File(db_path, "r")
