"""Map scene radiance to 135 × 160 Menlo glyphs at fixed exposure."""

import numpy as np
import cv2
from PIL import Image, ImageDraw, ImageFont
from .pixel_glyphs import pixel_choose


w, h = 8, 12
W, H = 1080, 1920
cols, rows = W // w, H // h


def atlas():
    table = []
    font = ImageFont.truetype("/System/Library/Fonts/Menlo.ttc", 13, index=1)
    for i in range(32, 127):
        im = Image.new("L", (w, h))
        ImageDraw.Draw(im).text(
            (w / 2, h - 2), chr(i), anchor="ms", fill=255, font=font
        )
        table.append(np.array(im))
    return np.stack(table)


A = atlas()


def tiles(a):
    return a.reshape(rows, h, cols, w, *a.shape[2:]).swapaxes(1, 2)


def blur(a, s):
    return cv2.GaussianBlur(a, (0, 0), s)


def png(x):
    return Image.fromarray(np.clip(x * 255 + 0.5, 0, 255).astype("uint8"))


def typeset(im, wet, *, plates=False, terminal=False):
    rgb = cv2.resize(
        np.asarray(im, dtype="float32"), (W, H), interpolation=cv2.INTER_CUBIC
    ).clip(0, 1)
    lum = rgb.max(2)
    weight = lum**1.6
    avg = tiles(rgb).mean((2, 3))
    signal = tiles(lum)
    high = signal.max((2, 3))
    mean = signal.mean((2, 3))
    pigment = tiles(rgb * weight[:, :, None]).sum((2, 3)) / (
        tiles(weight).sum((2, 3))[:, :, None] + 0.0001
    )
    tone = (lum / np.maximum(0.15, high.repeat(h, axis=0).repeat(w, axis=1))) ** 1.35
    glyph = pixel_choose(tone > 0.12, tone, A, optical=False)
    # Orientation of the highlights, using neighbouring cells at every edge.
    gx = cv2.Sobel(lum, cv2.CV_32F, 1, 0)
    gy = cv2.Sobel(lum, cv2.CV_32F, 0, 1)

    def grid(a):
        return cv2.resize(blur(a, 3), (cols, rows))

    rx, ry, xy = grid(gx * gx), grid(gy * gy), grid(gx * gy)
    aniso = np.hypot(rx - ry, 2 * xy) / (rx + ry + 0.002)
    ang = np.arctan2(-2 * xy, ry - rx) / 2
    strokes = np.array(list(map(ord, "|//-\\\\|")))
    levels = np.digitize(ang, [-1.35, -0.75, -0.32, 0.32, 0.75, 1.35])
    direct = strokes[levels]
    edge = (aniso > 0.54) & (mean < 0.6) & (high > 0.105)
    glyph[edge] = direct[edge]
    # The bright crown of a wave is narrower than the fading bands behind.
    water = (
        cv2.resize(wet.astype(np.uint8), (cols, rows), interpolation=cv2.INTER_NEAREST)
        > 0
    ) & (pigment[:, :, 2] > pigment[:, :, 0] * 1.12)
    sparkle = (
        (high > 0.55)
        & (mean < 0.3)
        & (high >= cv2.dilate(high, np.ones((3, 3), "uint8")))
    )
    # Keep solid gradients from printing as rows of @.
    broad = (mean > 0.065) & (mean > 0.55 * high) & (~edge)
    ramp = np.array(list(map(ord, ".,:;oO8#@")))
    glyph[broad] = ramp[
        np.digitize(mean[broad], [0.083, 0.12, 0.18, 0.24, 0.35, 0.48, 0.61, 0.75])
    ]
    if plates:
        # Keep the horizontal glints and the point sources on separate inks.
        glyph[water & (mean < 0.33) & (high > 0.21) & (ry > rx * 1.18)] = ord("-")
        sparkle &= (~water) | (aniso < 0.36)
    glyph[sparkle] = ord("*")
    glyph[(high < 0.10) & (mean < 0.07)] = ord(".")
    glyph[(high < 0.038)] = 32
    glyph[(mean > 0.67)] = ord("#")
    glyph[(mean > 0.84)] = ord("@")
    glyph[(mean < 0.14) & (high > 0.14) & water & (~edge) & (~sparkle)] = ord("~")
    # Exposure depends only on the light per cell and the selected ink.
    lit = avg * 0.60 + pigment * 0.4
    lit = (lit - 0.013).clip(0, 1) ** 0.88
    ink = A[glyph - 32].astype("float32") / 255
    # Keep dark separators below the lamp glass. The warm emissive objects
    # should have a narrow hot core and a soft, much dimmer halo.
    warm = (avg[:, :, 0] > avg[:, :, 2] * 1.32) & (mean > 0.1)
    lit[warm] *= (0.57 + 0.48 * mean[warm])[:, None]
    halo = (
        blur(np.maximum(lit - 0.24, 0), 1.05) * 0.34
        + blur(np.maximum(lit - 0.18, 0), 3.2) * 0.41
    )
    halo += blur(np.maximum(lit - 0.54, 0), 0.67) * 0.26
    bg = lit * 0.33 + halo
    fg = lit * 2.25 + pigment * 0.35
    fg[warm] *= (0.56 + 0.65 * mean[warm])[:, None]
    fg += np.maximum(high - 0.67, 0)[:, :, None] * 0.5
    if plates:
        # A luminous core may remain white. Reduce the broad veil between
        # glyphs. The edge response keeps small, isolated stars visible.
        bg = lit * 0.207 + halo * 0.50
        fg *= 0.88
        fg[sparkle] *= 1.17
    # Set the response of the typesetter, leaving the 135 x 160 layout fixed.
    # One gain for all channels. At and above the knee leave the ink identical.
    if terminal:
        return glyph - 32, fg, bg
    values = bg[:, :, None, None, :] + ink[:, :, :, :, None] * fg[:, :, None, None, :]
    values = values.swapaxes(1, 2).reshape(H, W, 3)
    if plates:
        # Soft shoulder instead of clipping broad bands of saturated ink.
        values = np.minimum(values, 0.73) + 0.27 * (
            1 - np.exp(-np.maximum(values - 0.73, 0) / 0.32)
        )
    else:
        values = values.clip(0, 1)
    y = values @ np.float32([0.2126, 0.7152, 0.0722])
    peak = values.max(2)
    exposure = np.maximum(0.77 * y + 0.23 * peak, 0.635 * peak)
    support = np.maximum(0, 1 - (exposure / 0.765) ** 2) ** 2
    # Preserve compact halos near groups of bright characters.
    hot = blur(np.clip((y - 0.50) * 3, 0, 1), 13)
    support *= 1 - 0.94 * np.minimum(1.0, hot * 3.2)
    if plates:
        # Lift the finest ink over dark stone even in the last print.
        return values, support * (1 - 0.40 * ink.swapaxes(1, 2).reshape(H, W))
    return png(values * np.exp2(-6.0 * support)[:, :, None])
