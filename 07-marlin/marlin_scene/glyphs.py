"""Match simulated light and silhouettes to printable ASCII."""
from pathlib import Path

import cv2
import numpy as np


def vga_font():
    """Return the 8 × 16 SeaBIOS bitmaps for printable ASCII."""
    bitmap = bytes.fromhex(Path(__file__).with_name("vga_ascii.hex").read_text(encoding="ascii"))
    cells = np.frombuffer(bitmap, dtype=np.uint8).reshape(95, 16, 1)
    return np.unpackbits(cells, axis=2) * 255


def tiles(field, rows, cols):
    height, width = field.shape
    return field.reshape(rows, height // rows, cols, width // cols).transpose(0, 2, 1, 3)


def _pixel_loss(target, stamps):
    """Mean squared error, omitting the target-only constant."""
    pixels = stamps.shape[1]
    overlap = np.einsum("ij,kj->ik", target, stamps, optimize=False)
    return (np.square(stamps).sum(axis=1) - 2 * overlap) / pixels


def _soften(patches):
    return np.stack([cv2.GaussianBlur(p, (7, 7), 1.4, borderType=cv2.BORDER_CONSTANT)
                     for p in patches])


def pixel_choose(mask, tone, atlas, strict=False, *, optical=True, black_first=False):
    """Return printable ASCII codes. Positive pixels belong to the drawing.

    An occupied cell must print something unless strict mode finds no fitting
    glyph. Strict mode forbids even a single antialias pixel in protected black.
    With black_first, use a fitting glyph wherever possible. Otherwise pick
    among glyphs that add the least possible light to protected pixels.
    No glyph is moved, cropped or redrawn to obtain a fit.
    """
    if atlas.ndim != 3 or atlas.shape[0] != 95 or mask.ndim != 2 or mask.shape != tone.shape:
        raise ValueError("Expected matching image planes and a printable ASCII bitmap atlas")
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
        score = .10 * _pixel_loss(wanted, flat)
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


def balance_fill(limited, interior, tone, percent, *, atlas):
    if not 0 <= percent <= 100:
        raise ValueError("dollar percent must be between 0 and 100")
    levels = tiles(tone, *limited.shape).mean((2, 3)).ravel()
    positions = np.flatnonzero(interior)
    brightest = positions[np.argsort(-levels[positions], kind="stable")]
    count = int(np.floor(len(positions) * percent / 100 + .5))
    result = limited.copy()
    ink = (atlas > 0).sum(axis=(1, 2))
    max_ink = ink[ord("$") - 32]
    codes = np.flatnonzero(ink < max_ink) + 32
    shadows = brightest[count:]
    target = levels[shadows, None] * float(max_ink)
    result.flat[shadows] = codes[np.abs(target - ink[codes - 32]).argmin(axis=1)]
    result.flat[brightest[:count]] = ord("$")
    return result


def contour_grid(rgba, atlas, cols, rows, *, dollar_percent):
    size = cols * 8, rows * 16
    support = rgba[..., 3] != 0
    gray = cv2.cvtColor(rgba[..., :3], cv2.COLOR_RGB2GRAY)
    # Gill slits and the mouth seam are drawn by the release shader.
    # Treat these dark strokes as holes so a fill glyph cannot bridge them.
    markings = np.zeros(support.shape, bool)
    for color in [(29, 44, 50), (40, 49, 52)]:
        markings |= (rgba[..., :3] == color).all(axis=2)
    mask = cv2.resize((support & ~markings).astype('uint8'), size,
                      interpolation=cv2.INTER_NEAREST).astype(bool)
    light = np.clip((gray.astype('float32') - 15.) / 195., 0, 1)**.63
    tone = cv2.resize(light, size, interpolation=cv2.INTER_LINEAR) * mask
    patches = tiles(mask, rows, cols)
    grid = pixel_choose(mask, tone, atlas, black_first=True)
    hit = (patches & (atlas[grid-32] > 0)).any((2, 3))
    grid[~hit] = 32
    interior = patches.all((2, 3))
    return balance_fill(grid, interior, tone, dollar_percent, atlas=atlas)
