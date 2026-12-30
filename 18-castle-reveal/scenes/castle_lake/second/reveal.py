"""Print the castle and warm windows on a grid of 135 × 160 characters."""

from pathlib import Path

import cv2
import numpy as np

from scenes.castle_lake.night_print import A, W, H, tiles, typeset
from .framing import TOP, WATER


FONT = "/System/Library/Fonts/Menlo.ttc"
OUT = Path(__file__).resolve().parents[3] / "assets"


# The opening panel prints the next function with its actual line numbers.
# A star follows a flying spark. A vertical stroke lights a window.


def mark(flying):
    glyph = "*" if flying else "|"
    return A[ord(glyph) - 32].astype(np.float32) / 255


def typeset_view(ref):
    rgb = np.asarray(ref, dtype=np.float32) / 255
    wet = np.indices(rgb.shape[:2])[0] >= WATER
    data, support = typeset(rgb, wet, plates=True)
    view = data * np.exp2(-0.52 * support)[..., None]
    cells = tiles(view)
    src = tiles(cv2.resize(rgb, (W, H), interpolation=cv2.INTER_CUBIC))
    mean = src.mean((2, 3))
    red, green, blue = cv2.split(mean)
    y, _ = np.indices(blue.shape)
    # Preserve the deep sky, without a repeating texture in the clouds.
    rng = np.random.default_rng(52)
    sky = (
        (blue - red > 0.085)
        & (src[..., 2].std((2, 3)) < 0.034)
        & (y < (WATER + 5) // 6)
    )
    ramp = np.array([ord(c) - 32 for c in ".,'`:;i+ox*"])
    density = np.digitize(
        blue + rng.normal(0, 0.08, sky.shape), np.arange(0.14, 0.64, 0.05)
    )
    ink = A[ramp[density[sky]]].astype(np.float32) / 255
    cells[sky] = mean[sky, None, None, :] * (0.4 + ink[..., None] * 0.94)
    peak = src[..., 0].max((2, 3))
    # Tall hot openings read as contiguous strokes rather than blocks of white ink.
    windows = (red > blue * 1.4) & (green > 0.49) & (y < 64 + TOP // 6)
    windows &= cv2.filter2D(windows.astype("uint8"), -1, np.ones((3, 1), np.uint8)) >= 2
    bars = mark(False)[..., None]
    cells[windows] = cells[windows] * 0.51 + mean[windows, None, None, :] * (
        0.27 + 1.41 * bars
    )
    # Isolated lanterns and the leading sparks need a warm edge on a small screen.
    warm = np.clip((red - blue) * 5, 0, 1)
    heat = warm
    cells *= 1 + heat[..., None, None, None] * np.float32([0.27, 0.01, -0.21])
    bright = np.maximum(peak - 0.59, 0) * heat
    bloom = cv2.GaussianBlur(bright * (1.0 + 2.0 * (y > WATER // 6 - 11)), (0, 0), 1.15)
    cells += bloom[..., None, None, None] * np.float32([0.53, 0.26, 0.06])
    return view
