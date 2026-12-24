"""The scene's 72 by 54 letterpress. Match the locally rendered font."""

from functools import lru_cache
from pathlib import Path
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

SH = (1296, 1080)


@lru_cache(None)
def font(size, bold=False):
    # No font data is distributed. DRIFT_FONT can name a local monospace TTF.
    path = os.environ.get("DRIFT_FONT")
    if path:
        return ImageFont.truetype(path, size)
    menlo = Path("/System/Library/Fonts/Menlo.ttc")
    if menlo.exists():
        return ImageFont.truetype(str(menlo), size, index=int(bold))
    names = (
        ("DejaVuSansMono-Bold.ttf", "consolab.ttf")
        if bold
        else ("DejaVuSansMono.ttf", "consola.ttf")
    )
    for name in names:
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            pass
    raise OSError("Install DejaVu Sans Mono or set DRIFT_FONT to a monospace TTF file.")


w, h = 15, 24
cols, rows = 72, 54


def stamp(c):
    tile = Image.new("L", (w, h))
    ImageDraw.Draw(tile).text((1, 18), c, font=font(22, True), fill=255, anchor="ls")
    return np.asarray(tile)


atlas = np.stack([stamp(chr(j)) for j in range(32, 127)])


def blocks(a):
    return a.reshape(rows, h, cols, w, *a.shape[2:]).swapaxes(1, 2)


def unfold(a):
    return a.swapaxes(1, 2).reshape(h * rows, w * cols, *a.shape[4:])


def orientation(gray):
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1)

    def mean(a):
        return blocks(a).mean(axis=(2, 3))

    xx, yy, xy = mean(dx * dx), mean(dy * dy), mean(dx * dy)
    strength = np.hypot(xx - yy, 2 * xy) / (xx + yy + 1e-6)
    tangent = 0.5 * np.arctan2(-2 * xy, yy - xx)
    return tangent, strength


def align(gray, focus=False):
    # Match actual native glyph shapes, including baseline position.
    # Thin lines may traverse a cell near its top, middle or bottom.
    stroke = atlas.astype(np.float32) / 255
    blur = np.stack([cv2.GaussianBlur(s, (7, 7), 1.65) for s in stroke])
    t = blocks(cv2.GaussianBlur(gray, (7, 7), 1.6))

    def center(a):
        v = a.reshape(-1, h * w)
        v = v - v.mean(axis=1, keepdims=True)
        return v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-5)

    corr = np.einsum("ij,kj->ik", center(t), center(blur))
    # penalize a glyph leaning away from the feature
    angle, weight = orientation(gray)
    y, x = np.indices((h, w), dtype=np.float32)
    g = stroke / (stroke.sum(axis=(1, 2))[:, None, None] + 1e-6)
    x = x - (x * g).sum((1, 2))[:, None, None]
    y = y - (y * g).sum((1, 2))[:, None, None]
    a, b, c = [(g * v).sum((1, 2)) for v in (x * x, y * y, x * y)]
    theta = 0.5 * np.arctan2(2 * c, a - b)
    elongated = np.hypot(a - b, 2 * c) / (a + b + 1e-5)
    diff = angle.ravel()[:, None] - theta[None, :]
    corr += 0.29 * weight.ravel()[:, None] * np.cos(2 * diff) * elongated
    if focus:
        valid = set(map(ord, "_-=.`',~|/\\()!;:"))
        for j in range(95):
            if j + 32 not in valid:
                corr[:, j] = -10
        corr += 0.4 * np.cos(2 * diff) * elongated
    corr[:, 0] = -10
    return corr.argmax(1).reshape(rows, cols) + 32


def expose(image):
    raw = np.array(image, dtype=np.float32) / 255.0
    gray = raw.max(axis=-1) * 0.5 + raw.mean(axis=-1) * 0.5
    b = blocks(raw)
    m = b.mean(axis=(2, 3))
    bright = blocks(gray).max(axis=(2, 3))
    low = blocks(gray).min(axis=(2, 3))
    span = bright - low
    local = cv2.GaussianBlur(m, (5, 5), 0.93)
    rgb = (m + 0.35 * (m - local)).clip(0, 1)
    hot = (b * (blocks(gray) ** 3)[..., None]).sum(axis=(2, 3))
    hot /= (blocks(gray) ** 3).sum(axis=(2, 3))[..., None] + 1e-5
    return gray, rgb, hot, span, bright


def print_photo(pic):
    gray, rgb, hot, span, bright = expose(pic)
    line = align(gray)
    tone = rgb.max(axis=-1) * 0.68 + rgb.mean(axis=-1) * 0.32
    ramp = np.frombuffer(b"  .,:;!irxcoahO8B%#@", np.uint8)
    body = ramp[np.minimum(len(ramp) - 1, (tone**0.67 * 22).astype(int))]
    edge = (span > 0.13) & (span > 0.55 * tone)
    marks = np.where(edge, line, body)
    ink = np.clip((0.42 * rgb + 0.58 * hot) ** 0.67 * 1.55, 0, 1)
    paper = (rgb**1.2) * 0.55 + [0.005, 0.009, 0.018]
    paper = np.where(edge[..., None], paper * 0.57, paper)
    return marks, ink, paper


def render(marks, ink, paper):
    alpha = atlas[marks - 32][..., None] / 255.0
    grid = paper[:, :, None, None] + (ink - paper)[:, :, None, None] * alpha
    return np.uint8(np.clip(grid * 255, 0, 255))


def _pixel_loss(target, stamps):
    """Mean squared error, omitting the target-only constant."""
    pixels = stamps.shape[1]
    overlap = np.einsum("ij,kj->ik", target, stamps, optimize=False)
    return (np.square(stamps).sum(axis=1) - 2 * overlap) / pixels


def pixel_choose(mask, tone, stamps):
    support = blocks(mask & (tone > 0))
    included = np.any(support, axis=(2, 3))
    result = np.full((rows, cols), 32, dtype=np.uint8)
    if not included.any():
        return result
    codes = np.flatnonzero(stamps[1:].any(axis=(1, 2))) + 33
    patches = (blocks(tone)[included] * support[included]).astype(np.float32)
    flat = (stamps[codes - 32].astype(np.float32) / 255).reshape(len(codes), -1)
    black = (~support[included]).reshape(len(patches), -1).astype(np.float32)
    score = _pixel_loss(patches.reshape(len(patches), -1), flat)
    overflow = np.einsum("ij,kj->ik", black, flat, optimize=False) / flat.shape[1]
    score += 2.0 * overflow
    result[included] = codes[np.argmin(score, axis=1)]
    return result


strokes = np.zeros_like(atlas)
for c in "-_=,.`'|/\\()~:!;$":
    strokes[ord(c) - 32] = atlas[ord(c) - 32]


def soft(a, r):
    lo = cv2.resize(a, (360, 432), interpolation=cv2.INTER_AREA)
    blur = cv2.GaussianBlur(lo, (0, 0), r / 3)
    return cv2.resize(blur, (1080, 1296), interpolation=cv2.INTER_LINEAR)


def glyphs(line, fade=None):
    # Start with a pixel match. The tangent breaks ties on long strokes.
    line = np.ascontiguousarray(line, dtype="float32")
    score = blocks(line).mean((2, 3))
    spread = cv2.GaussianBlur(line, (13, 13), 2.1)
    match = pixel_choose(spread > 0.025, np.maximum(spread, line), strokes)
    tilt = align(line, True)
    chosen = np.where((score > 0.08) | (match == 36), tilt, match)
    # Place shallow runs on the nearest native baseline instead of
    # repeatedly printing dashes at the centre of the row.
    cells = blocks(line)
    y, x = np.indices((24, 15), dtype=np.float32)
    w = cells / (cells.sum((2, 3))[:, :, None, None] + 1e-6)
    mean_y = (y * w).sum((2, 3))
    mean_x = (x * w).sum((2, 3))
    vx = (x * x * w).sum((2, 3)) - mean_x**2
    vy = (y * y * w).sum((2, 3)) - mean_y**2
    cov = (x * y * w).sum((2, 3)) - mean_x * mean_y
    shallow = (vx > vy * 1.02) & (score > 0.043)
    ordinate = mean_y + cov / np.maximum(vx, 1) * (7 - mean_x)
    palette = np.array([ord(c) for c in "`'~.,_"])
    level = np.searchsorted([2.7, 7.65, 13.6, 16.1, 18.7], ordinate)
    chosen[shallow] = palette[level[shallow]]
    levelled = shallow & (abs(cov) < 0.23 * vx) & (level == 2)
    chosen[levelled] = ord("-")
    chosen[(cov < -4) & (vy >= vx * 0.95) & (score > 0.12)] = ord("/")
    use = score > 0.026
    weight = np.minimum(1, score / 0.115) ** 0.6
    weight *= use
    if fade is not None:
        weight *= fade
    ink = unfold((atlas[chosen - 32].astype("float32") / 255) * weight[:, :, None, None])
    return ink, use, chosen


def light(road, ink, glow=True):
    core = ink
    out = road.astype("float32")
    if glow:
        # Conserve the emitted energy of short punctuation.
        energy = blocks(core).sum((2, 3))
        gain = np.minimum(1.85, 34 / np.maximum(energy, 13))
        emitter = unfold(blocks(core) * np.maximum(1, gain)[:, :, None, None])
        near = soft(emitter, 3.5)
        mid = soft(emitter, 8)
        far = soft(emitter, 19)
        out[:, :, 0] += near * 300 + mid * 580 + far * 260
        out[:, :, 1] += near * 39 + mid * 12
        out[:, :, 2] += near * 12 + mid * 6
    out[:, :, 0] += core * 254
    out[:, :, 1] += core * 104
    out[:, :, 2] += core * 67
    return out.clip(0, 255).astype("uint8")
