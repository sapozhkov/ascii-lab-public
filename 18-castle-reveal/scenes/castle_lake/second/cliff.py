"""Project the cliff and extend the sky above the towers."""

from functools import lru_cache

import cv2
import numpy as np

from .framing import TOP, LEFT, SCALE, WATER, _ease


@lru_cache(maxsize=1)
def background():
    rng = np.random.default_rng(3252)
    y, x = np.indices((WATER + 1, 540), dtype="f")
    u, v = (x - LEFT) / SCALE, (y - TOP) / SCALE

    def noise(falloff):
        return sum(
            falloff**i
            * cv2.resize(
                rng.standard_normal((6 << i, 4 << i)).astype("f"),
                (540, WATER + 1),
                interpolation=cv2.INTER_CUBIC,
            )
            for i in range(7)
        )

    air = noise(0.61)
    stone = noise(0.90)
    # A chain of overlapping, receding ridges beyond the near cliff.
    sky = np.float32([0.065, 0.119, 0.202]) + _ease(y / 560)[..., None] * np.float32(
        [0.18, 0.245, 0.31]
    )
    sky *= 1 + 0.12 * air[..., None]
    for j, level in enumerate((0.55, 0.635, 0.736)):
        edge = (
            WATER * level
            + 47 * np.sin(x / (54 + 19 * j) + 2.8 * j)
            + 11 * air
            + 1.24 * stone
        )
        edge -= 32 * _ease((x - 408) / 140)
        a = _ease((y - edge) / 4)
        shade = np.float32([0.125, 0.203, 0.29]) * (1 - 0.32 * j)
        mountain = shade * (1 + 0.09 * air + 0.032 * stone)[..., None]
        sky += (mountain - sky) * a[..., None]
    # The outcrop widens at its toe. Mask only side returns of the set;
    # masonry, switchbacks, and buttresses keep their original proportions.
    right = np.interp(
        v,
        [0, 285, 330, 410, 441, 466, 490, 515, 592, 640, 698, 756, 800],
        [531, 531, 531, 531, 534, 515, 520, 493, 490, 501, 486, 477, 497],
    ).astype("f")
    left = np.interp(
        v,
        [0, 195, 217, 327, 362, 389, 411, 468, 528, 562, 610, 670, 738, 771],
        [4, 4, 4, 4, 4, 11, 17, 19, 37, 32, 36, 42, 27, 33],
    ).astype("f")
    rough = _ease((v - 399) / 45) * (1.88 * stone + 4 * air)
    margin = np.minimum(u - left, right - u) + rough
    # Only the projecting skyline needs hard contours. Clouds blend over
    # a wider area than the thin finials and the edge of the masonry.
    side = np.minimum(u, 539 - u)
    outer = _ease((side - 2) / 104)
    wall_l = 230 - _ease((u - 13) / 18) * 148
    wall_r = 285 - _ease((517 - u) / 25) * 225 - _ease((497 - u) / 14) * 50
    protect = _ease((v - np.where(u < 270, wall_l, wall_r) + 22) / 20)
    skyband = np.maximum(outer, protect)
    rock = _ease((margin + 0.7) / 1.8)
    if SCALE == 1:
        rock.fill(1)
        skyband = np.ones_like(v)
    fog = _ease((WATER - y - 3) / 56)
    veil = _ease((68 - (WATER - y) + 3.1 * air + 4 * np.cos(x / 47)) / 50)
    haze = (0.94 + 0.078 * air - 0.20 * fog)[..., None] * np.float32(
        [0.205, 0.29, 0.399]
    )
    return u, v, sky, air, stone, rock, skyband, veil, haze


def shore(land):
    u, v, sky, air, stone, rock, skyband, veil, haze = background()
    # Outside the wall footprint only rock texture is needed. The far ridge
    # and the facet at its foot are separate layers in the fixed composition.
    # Use the original plate up to the last dry rock. Extend upper air
    # with progressively smoother cloud radiance into the extra headroom.
    cliff = cv2.remap(land, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # Retain the blue edge light on the strata when the glyphs are printed.
    weight = _ease((v - 386) / 68) * (1 - veil)
    cliff *= 1 + (weight * 0.29)[..., None]
    # Match the upper clouds to the sky over the original spires.
    sky_px = sky * (1 + 0.06 * air[..., None])
    band = np.s_[: TOP + 1]
    # Above the topmost ray, propagate cloud patches rather than stretching
    # the last texture row. Decay distance varies with the cloud field.
    d = np.maximum(TOP - np.arange(TOP + 1, dtype="f"), 0)[:, None]
    shore = sky_px + (cliff - sky_px) * (rock * skyband)[..., None]
    # Start on the actual blended boundary so there is no horizontal seam.
    base = shore[TOP : TOP + 1] - sky_px[TOP : TOP + 1]
    smooth = cv2.GaussianBlur(base, (0, 0), 6)
    shore[band] = (
        sky_px[band]
        + (base + (smooth - base) * _ease(d / 12)[..., None])
        * (np.exp(-d / np.maximum(7, 27 + 7 * air[band])))[..., None]
    )
    shore += (haze - shore) * veil[..., None]
    frame = np.empty_like(land)
    frame[: WATER + 1] = shore
    return frame
