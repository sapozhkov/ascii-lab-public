"""Signed distances in character cells and soft, directional edge marks."""

from functools import lru_cache
import cv2
import numpy as np
from stage import bold, noise, seed


def clamp(x):
    return np.clip(x, 0, 1)


@lru_cache(None)
def stamp():
    t = np.linspace(0, 2 * np.pi, 1600)
    u = np.sin(t) ** 3
    h = -(13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))
    v = 2 * (h - h.min()) / np.ptp(h) - 1
    mask = np.zeros((801, 801), np.uint8)
    cv2.fillPoly(
        mask, [np.rint(400 + 300 * np.column_stack((u, v))).astype("int32")], 1
    )
    return (
        cv2.distanceTransform(mask, 2, 5) - cv2.distanceTransform(1 - mask, 2, 5)
    ) / 300


def heart(x, y, rx, ry):
    u = (400 + x * (300 / rx)).astype("f")
    v = (400 + y * (300 / ry)).astype("f")
    return cv2.remap(stamp(), u, v, cv2.INTER_LINEAR, borderValue=-2) * rx


def engrave(chars, d, weight=1):
    dy, dx = np.gradient(d)
    mask = (abs(d) < 0.82) & (noise < weight)
    stroke = np.where(
        abs(dy) > 3 * abs(dx),
        ord("_"),
        np.where(abs(dx) > 2 * abs(dy), ord("|"), np.where(dx * dy < 0, 92, 47)),
    )
    chars[mask] = stroke[mask]


def dense(chars, mask):
    chars[mask] = bold[seed[mask] % len(bold)]


def line(rgb, chars, x0, y0, x1, y1, color, glyph="@"):
    x = (
        np.linspace(x0, x1, max(2, int(2 * np.hypot(x1 - x0, y1 - y0))))
        .round()
        .astype(int)
    )
    y = np.linspace(y0, y1, x.size).round().astype(int)
    good = (x >= 0) & (x < 90) & (y >= 0) & (y < 66)
    rgb[y[good], x[good]] = color
    chars[y[good], x[good]] = ord(glyph)
