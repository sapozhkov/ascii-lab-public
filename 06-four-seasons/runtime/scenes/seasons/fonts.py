"""Load the master typeface, with a portable monospace fallback."""

from functools import lru_cache
import os
from pathlib import Path

from PIL import ImageFont


MENLO = Path("/System/Library/Fonts/Menlo.ttc")


@lru_cache(maxsize=16)
def mono_font(size, *, bold=False):
    regular_override = os.environ.get("ASCII_LAB_FONT")
    bold_override = os.environ.get("ASCII_LAB_BOLD_FONT")
    override = (bold_override or regular_override) if bold else regular_override
    if override:
        return ImageFont.truetype(override, size)
    if MENLO.is_file():
        return ImageFont.truetype(str(MENLO), size, index=int(bold))
    family = "DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf"
    try:
        return ImageFont.truetype(family, size)
    except OSError as error:
        raise OSError(
            "Install DejaVu Sans Mono or set ASCII_LAB_FONT and ASCII_LAB_BOLD_FONT."
        ) from error
