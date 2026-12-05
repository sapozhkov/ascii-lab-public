"""Resolve a monospace font that is already installed on this machine."""

from functools import lru_cache
import os
from pathlib import Path

from PIL import ImageFont


@lru_cache(maxsize=None)
def mono_font(size):
    chosen = os.environ.get("ASCII_MONO_FONT")
    if chosen:
        return ImageFont.truetype(chosen, size)

    windows = Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"
    candidates = (
        "Menlo.ttc",
        "DejaVuSansMono.ttf",
        "LiberationMono-Regular.ttf",
        str(windows / "consola.ttf"),
        "Andale Mono.ttf",
    )
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default(size=size)
