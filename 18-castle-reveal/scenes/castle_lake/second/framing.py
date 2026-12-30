"""Projection offsets in the 540 × 960 working image, before glyph selection."""

import numpy as np

TOP, HORIZON, SCALE, LEFT = 132, 753, 1.0, 0
BOATS = (125, 299, 423)
WATER = HORIZON + 4


def _ease(t):
    a = np.clip(t, 0, 1)
    return a * a * (3 - 2 * a)
