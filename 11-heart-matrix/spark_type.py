"""Match the outline of each letter to a grid of Menlo glyphs."""

from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import stage


def tiles(field, rows, cols):
    height, width = field.shape
    return field.reshape(rows, height // rows, cols, width // cols).transpose(
        0, 2, 1, 3
    )


def _pixel_loss(target, stamps):
    """Mean squared error, omitting the target-only constant."""
    pixels = stamps.shape[1]
    overlap = np.einsum("ij,kj->ik", target, stamps, optimize=False)
    return (np.square(stamps).sum(axis=1) - 2 * overlap) / pixels


def _soften(patches):
    return np.stack(
        [
            cv2.GaussianBlur(p, (7, 7), 1.4, borderType=cv2.BORDER_CONSTANT)
            for p in patches
        ]
    )


def pixel_choose(mask, tone, atlas):
    """Fit glyphs to the outline, minimizing spill outside the letter first."""
    cell_h, cell_w = atlas.shape[1:]
    height, width = mask.shape
    if height % cell_h or width % cell_w:
        raise ValueError("Image must contain an integer number of font cells")
    if not np.isfinite(tone).all() or np.any((tone < 0) | (tone > 1)):
        raise ValueError("Tone must be finite and in the range 0..1")
    rows, cols = height // cell_h, width // cell_w
    support = tiles(np.asarray(mask, dtype=bool) & (tone > 0), rows, cols)
    included = np.any(support, axis=(2, 3))
    result = np.full((rows, cols), 32, dtype=np.uint8)
    if not included.any():
        return result

    codes = np.flatnonzero(atlas[1:].any(axis=(1, 2))) + 33
    if 36 not in codes:
        raise ValueError("The atlas must include a visible dollar for tone calibration")
    stamps = atlas[codes - 32].astype(np.float32) / 255
    white = atlas[ord("$") - 32].mean() / 255
    patches = (tiles(tone, rows, cols)[included] * support[included]).astype(np.float32)
    flat = stamps.reshape(len(stamps), -1)
    wanted = patches.reshape(len(patches), -1)
    black = (~support[included]).reshape(len(patches), -1).astype(np.float32)
    # Compare the target and the ink at two scales.
    target = white * wanted
    score = 0.10 * _pixel_loss(wanted, flat)
    blurred = _soften(stamps).reshape(len(stamps), -1)
    soft_target = _soften(white * patches).reshape(len(patches), -1)
    score += _pixel_loss(soft_target, blurred)
    score += 3.0 * np.square(target.mean(axis=1)[:, None] - flat.mean(axis=1))
    overflow = np.einsum("ij,kj->ik", black, flat, optimize=False) / flat.shape[1]
    score += 2.0 * overflow
    score[overflow > overflow.min(axis=1, keepdims=True) + 1e-8] = np.inf
    result[included] = codes[np.argmin(score, axis=1)]
    return result


def fill(grid, interior, tone, atlas):
    """Use a dense stroke for the brightest two thirds of the interior."""
    levels = tiles(tone, *grid.shape).mean((2, 3)).ravel()
    positions = np.flatnonzero(interior)
    brightest = positions[np.argsort(-levels[positions], kind="stable")]
    count = int(np.floor(len(positions) * 66 / 100 + 0.5))
    ink = (atlas > 0).sum(axis=(1, 2))
    codes = np.array([ord(c) for c in " :iI?S"])
    shadows = brightest[count:]
    target = levels[shadows, None] * float(ink[ord("$") - 32])
    grid.flat[shadows] = codes[np.abs(target - ink[codes - 32]).argmin(axis=1)]
    grid.flat[brightest[:count]] = ord("$")


class Shape(NamedTuple):
    columns: int
    rows: int


def dimensions(ch, shape=None):
    return (6, 6) if shape is None else shape


@lru_cache(None)
def font_outline(ch, shape):
    fonts = Path("/System/Library/Fonts/Supplemental")
    font = ImageFont.truetype(str(fonts / "Georgia Bold.ttf"), 280)
    left, top, right, bottom = font.getbbox(ch)
    image = Image.new("L", (right - left, bottom - top))
    ImageDraw.Draw(image).text((-left, -top), ch, font=font, fill=255)
    return (
        np.asarray(
            image.resize(
                (12 * shape.columns, 19 * shape.rows), Image.Resampling.LANCZOS
            )
        )
        >= 128
    )


def first_l():
    # The first attempt uses a simple L with a square foot.
    y, x = np.mgrid[:114, :72].astype(float) + 0.5
    return (x < 24) | (y > 114 - 22)


@lru_cache(None)
def typeface(ch, shape=None):
    mask = first_l() if shape is None else font_outline(ch, shape)
    columns, rows = dimensions(ch, shape)
    # Soft bevel facing up and left. Pad so straight edges also catch light.
    d = cv2.distanceTransform(np.pad(mask.astype("uint8"), 1), cv2.DIST_L2, 5)
    dy, dx = np.gradient(cv2.GaussianBlur(d, (9, 9), 2))
    tone = np.clip(0.83 + 0.13 * dx[1:-1, 1:-1] + 0.16 * dy[1:-1, 1:-1], 0.45, 1) * mask
    atlas = stage.atlas()[32:127].copy()
    atlas[ord("@") - 32] = 0
    coverage = tiles(mask, rows, columns).mean((2, 3))
    grid = pixel_choose(mask, tone, atlas)
    fill(grid, coverage == 1, tone, atlas)
    grid[coverage < 0.13] = 32
    assert 64 not in grid
    light = tiles(tone, *grid.shape).mean((2, 3))
    return grid, light


def stamps(ch, shape=None):
    grid, light = typeface(ch, shape)
    j, i = np.where(grid != 32)
    offsets = np.column_stack(
        (i - (grid.shape[1] - 1) / 2, j - (grid.shape[0] - 1) / 2)
    )
    return offsets, grid[j, i], light[j, i]
