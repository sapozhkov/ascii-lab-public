"""Opening source panel and its matching camera gate (720 × 1280 master)."""

from functools import lru_cache
from pathlib import Path
import textwrap

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import os

HANDLE = "@ascii.lab"


def visibility(t):
    u = min(1.0, max(0.0, t - 2.2))
    return 1 - u * u * (3 - 2 * u)


FONT_PATH = os.environ.get("LAKE_FONT", "/System/Library/Fonts/Menlo.ttc")


@lru_cache(maxsize=1)
def listing():
    path = Path(__file__).with_name("crossing_motion.py")
    source = path.read_text().splitlines()
    first = next(
        i for i, line in enumerate(source) if line.lstrip().startswith("def water(")
    )
    last = next(
        i for i in range(first, len(source)) if "stern,bow = water(" in source[i]
    )
    lines = textwrap.dedent("\n".join(source[first : last + 1])).splitlines()
    pane = Image.new("RGB", (720, 416), (8, 10, 14))
    draw = ImageDraw.Draw(pane)
    font = ImageFont.truetype(FONT_PATH, 17)
    draw.text((58, 20), path.name, font=font, fill="#798e96")
    y = 66
    for row, line in enumerate(lines, first):
        draw.text((47, y), str(row + 1), anchor="ra", font=font, fill="#5e7080")
        color = "#9fb9ad" if row == first else "#a7b3c0"
        for part in textwrap.wrap(
            line, width=61, drop_whitespace=False, subsequent_indent="    "
        ) or [""]:
            draw.text((58, y), part, font=font, fill=color)
            y += 26
    return pane


def with_panel(image, t, roll):
    weight = visibility(t)
    if weight == 0:
        return image
    overlay = image.copy()
    overlay.paste(listing(), (0, 864))
    draw = ImageDraw.Draw(overlay)
    font = ImageFont.truetype(FONT_PATH, 16)
    style = dict(font=font, fill="#9aa9b7", stroke_width=1, stroke_fill="#121b24")
    draw.text((64, 87), f"roll {np.degrees(roll):+.1f}°", **style)
    draw.text((656, 87), HANDLE, anchor="ra", **style)
    return Image.blend(image, overlay, weight)
