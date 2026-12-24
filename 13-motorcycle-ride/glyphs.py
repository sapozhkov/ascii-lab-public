"""Match a clean grayscale drawing to the supplied font's native bitmaps."""

import cv2
import numpy as np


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


def pixel_choose(mask, tone, atlas, strict=False, *, optical=True, black_first=False):
    """Return printable ASCII codes. Positive pixels belong to the drawing.

    An occupied cell must print something unless strict mode finds no fitting
    glyph. Strict mode forbids even a single antialias pixel in protected black.
    With black_first, use a fitting glyph wherever possible. Otherwise pick
    among glyphs that add the least possible light to protected pixels.
    No glyph is moved, cropped or redrawn to obtain a fit.
    """
    if (
        atlas.ndim != 3
        or atlas.shape[0] != 95
        or mask.ndim != 2
        or mask.shape != tone.shape
    ):
        raise ValueError(
            "Expected matching image planes and a printable ASCII bitmap atlas"
        )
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
    # Literal comparison of the grayscale drawing to white strokes on black.
    score = _pixel_loss(wanted, flat)
    if optical:
        # A solid white patch in the drawing represents the average light of
        # a dense printed cell. Compare at two scales and preserve that light.
        target = white * wanted
        score = 0.10 * _pixel_loss(wanted, flat)
        blurred = _soften(stamps).reshape(len(stamps), -1)
        soft_target = _soften(white * patches).reshape(len(patches), -1)
        score += _pixel_loss(soft_target, blurred)
        score += 3.0 * np.square(target.mean(axis=1)[:, None] - flat.mean(axis=1))

    overflow = np.einsum("ij,kj->ik", black, flat, optimize=False) / flat.shape[1]
    score += 2.0 * overflow
    if strict:
        score[overflow > 0] = np.inf
    elif black_first:
        score[overflow > overflow.min(axis=1, keepdims=True) + 1e-8] = np.inf
    chosen = np.argmin(score, axis=1)
    possible = np.isfinite(score[np.arange(len(chosen)), chosen])
    result[included] = np.where(possible, codes[chosen], 32)
    return result


import os
from pathlib import Path
from PIL import Image, ImageFont, ImageDraw


def font(size, bold=True):
    local = Path("/System/Library/Fonts/Menlo.ttc")
    if os.environ.get("RIDE_FONT"):
        return ImageFont.truetype(os.environ["RIDE_FONT"], size)
    if local.exists():
        return ImageFont.truetype(str(local), size, int(bold))
    return ImageFont.truetype("DejaVuSansMono-Bold.ttf", size)


def stamp(c):
    tile = Image.new("L", (15, 24))
    ImageDraw.Draw(tile).text((1, 18), c, font=font(22), fill=255, anchor="ls")
    return np.asarray(tile)


atlas = np.stack([stamp(chr(j)) for j in range(32, 127)])


def blocks(a):
    return a.reshape(80, 24, 72, 15, *a.shape[2:]).swapaxes(1, 2)


def unfold(a):
    return a.swapaxes(1, 2).reshape(1920, 1080, *a.shape[4:])
