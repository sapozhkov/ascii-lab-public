"""Render the castle, boats and light particles on a character grid."""

import numpy as np

from .framing import TOP, SCALE, LEFT
from .veil import setup, FPS
from .reveal import typeset_view, mark
from scenes.castle_lake.night_print import png


def print_frame(i):
    t = i / FPS
    pic, _, points, _ = setup().frame(t)
    values = typeset_view(png(pic))
    # Sub-cell distribution prevents sparks from snapping to a neighbour.
    star = mark(True)[..., None]
    for x, y, k, z in points:
        if k <= 0.1 or not (
            4 < x < 536
            and LEFT + 4 * SCALE < x < LEFT + 536 * SCALE
            and TOP + 5 * SCALE < y < TOP + 490 * SCALE
        ):
            continue
        a, b = round(2 * x) - 4, round(2 * y) - 6
        layer = values[b : b + 12, a : a + 8]
        layer[:] = layer * (1 - 0.4 * k) + star * np.float32([1.5, 1.38, 0.91]) * k
    return png(values)
