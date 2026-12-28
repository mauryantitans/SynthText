"""The width of a font's letters decides how much text fits on a surface: python -m pytest tests"""
import os
import sys
from pathlib import Path

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame  # noqa: E402
import pytest  # noqa: E402
from pygame import freetype  # noqa: E402

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))
from text_utils import FontState  # noqa: E402


@pytest.fixture
def state(tmp_path):
    """The models of the data folder with one font, the one that comes with pygame."""
    freetype.init()
    file = Path(pygame.__file__).parent / "freesansbold.ttf"
    name = freetype.Font(str(file), size=12).name
    (tmp_path / "models").mkdir()
    (tmp_path / "fonts").mkdir()
    for f in ("char_freq.cp", "font_px2pt.cp"):
        (tmp_path / "models" / f).symlink_to(ROOT / "data/models" / f)
    (tmp_path / "fonts" / f"{name}.ttf").symlink_to(file)
    (tmp_path / "fonts/fontlist.txt").write_text(f"{name}.ttf")
    return FontState(str(tmp_path))


def test_characters_below_the_line_do_not_make_a_font_endlessly_wide(state):
    font = freetype.Font(state.fonts[0], size=12)
    assert "_" in state.char_freq and font.get_metrics("_", 12)[0][3] <= 0
    assert 0.5 < state.get_aspect_ratio(font) < 1.5
