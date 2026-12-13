"""Printable ASCII glyphs as fixed-size coverage masks, indexed by ord(c) - 32."""

from functools import lru_cache

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def glyph_atlas(font, cell_width, cell_height):
    out = np.zeros((96, cell_height, cell_width), np.float32)
    for code in range(32, 127):
        tile = Image.new("L", (cell_width, cell_height))
        lift = 5 if code == ord("_") else 3
        ImageDraw.Draw(tile).text((0, -lift), chr(code), font=font, fill=255)
        out[code - 32] = np.asarray(tile, np.float32) / 255
    return out


@lru_cache(maxsize=8)
def mono_font(size, *, bold=False):
    for name, index in (("Menlo.ttc", int(bold)),
                        ("DejaVuSansMono-Bold.ttf" if bold else "DejaVuSansMono.ttf", 0)):
        try:
            return ImageFont.truetype(name, size, index=index)
        except OSError:
            continue
    raise OSError("Install DejaVu Sans Mono (Regular and Bold) or Menlo.")


SHARK_RAMP = np.frombuffer(b" .:;i!l|/txcoahkO8B%#@", dtype=np.uint8)


def shark_fill(strength):
    """Map normalized surface light to ASCII with the release shark's curve."""
    position = .12 + .88 * np.clip(strength, 0, 1) ** .82
    return SHARK_RAMP[np.rint(position * (len(SHARK_RAMP) - 1)).astype(int)]
