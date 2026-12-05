"""A patch of sediment gives way at the edge of the basalt shelf."""

import numpy as np
from PIL import Image

from . import render as shot


CROP_TOP = 160
FIRST_FRAME = 12
LAST_FRAME = 119
SOURCE = np.array([-3.83, 7.47, 5.73])
CELL_HEIGHT = shot.HEIGHT / shot.ROWS
rng = np.random.default_rng(5101)


def settling_speed(diameter):
    """Ferguson and Church (2004), eq. 4, for angular grains in water."""
    relative_weight = 1.65 * 9.81
    viscosity = 1.3e-6
    return relative_weight * diameter**2 / (
        24 * viscosity + np.sqrt(0.75 * 1.2 * relative_weight * diameter**3)
    )


def grains():
    batches = []
    for count, start, stop, diameter_min, diameter_max, strength in (
        (37, 0.75, 1.52, 0.014, 0.055, 1.0),
        (154, 0.97, 2.70, 0.0008, 0.009, 0.90),
        (183, 1.17, 3.07, 0.00015, 0.0011, 0.64),
    ):
        release = start + (stop - start) * rng.beta(1.25, 2.5, count)
        diameter = rng.uniform(diameter_min, diameter_max, count)
        origin = SOURCE + rng.normal(0, [0.12, 0.09, 0.065], (count, 3))
        velocity = rng.normal([0.10, -0.20, 0], [0.19, 0.15, 0.02], (count, 3))
        advection = rng.uniform(0.49, 0.90, count)
        strength = strength * rng.uniform(0.59, 1.0, count)
        batches.append((release, diameter, origin, velocity, advection, strength))
    return tuple(np.concatenate(parts) for parts in zip(*batches))


RELEASE, DIAMETER, ORIGIN, VELOCITY, ADVECTION, STRENGTH = grains()
SETTLING = settling_speed(DIAMETER)

# Individual protrusions on the pocket surface disappear in order of support.
SHELF = SOURCE + rng.normal(0, [0.091, 0.046, 0.046], (20, 3))
SHELF_RELEASE = rng.uniform(0.92, 1.43, len(SHELF))
SHELF_STRENGTH = rng.uniform(0.63, 1.0, len(SHELF))
GLYPHS = {char: shot.MASKS[shot.CHARS.index(char)] for char in ".:;,|/\\+*#"}
SILT = np.array([172, 172, 145])
CHIP = np.array([247, 203, 124])
# The tab appears as a set of touching facets and opens into three fragments.
TAB = SOURCE + np.array([[-.105, -.055, 0.095], [-.009, -.069, .105],
                         [.062, -.008, .068], [-.034, -.091, -.027],
                         [.081, -.069, -.050], [.125, -.055, .021]])
TAB_DRIFT = np.array([[-.18, -.18, -.14], [-.16, -.17, -.12],
                      [.045, -.22, .065], [.076, -.19, .073],
                      [.20, -.29, .015], [.25, -.27, -.022]])



def positions(t):
    age = t - RELEASE
    active = age >= 0
    age = age[active]
    points = ORIGIN[active] + VELOCITY[active] * age[:, None]
    points[:, 2] -= SETTLING[active] * age + ADVECTION[active] * 1.45 * (
        1 - np.exp(-age / 1.45)
    )
    points[:, 0] += 0.067 * age**1.75
    size = DIAMETER[active]
    strength = STRENGTH[active] * np.exp(-0.41 * age)
    return points, size, strength


def mark_for(size, salt):
    if size >= 0.070:
        return ("+", "*", "#")[salt % 3]
    if size >= 0.016:
        return (";", "/", "|", "\\", "+")[salt % 5]
    if size >= 0.0040:
        return (".", ",", ":")[salt % 3]
    return (".", ".", ":")[salt % 3]


def apply(image, index):
    if not FIRST_FRAME <= index <= LAST_FRAME:
        return image

    t = index / shot.FPS
    points, sizes, strength = positions(t)
    shelf = np.clip((SHELF_RELEASE - t) / 0.14, 0, 1) * np.clip((t - 0.46) / 0.31, 0, 1)
    tab_age = max(0, t - 0.79)
    split_age = max(0, tab_age - 0.42)
    tab = TAB + tab_age * np.array([0.14, -0.20, -0.77]) + split_age * TAB_DRIFT
    tab[:, 2] -= 0.56 * (tab_age - 0.28 * (1 - np.exp(-tab_age / 0.28)))
    tab_strength = np.clip((t - 0.48) / 0.32, 0, 1) * np.clip((3.41 - t) / 1.05, 0, 1)
    points = np.concatenate((points, SHELF, tab))
    sizes = np.concatenate((sizes, np.full(len(SHELF), 0.026), np.full(len(tab), .09)))
    strength = np.concatenate((strength, shelf * SHELF_STRENGTH, np.full(len(tab), tab_strength)))

    state = shot.pose(index)
    eye, forward, right, up = shot.camera(index, state[0])
    view = points - eye
    depth = shot.dot(view, forward)
    x = np.floor(shot.dot(view, right) / (depth * shot.LENS) * shot.COLS + shot.COLS / 2).astype(int)
    y = np.floor((-shot.dot(view, up) * shot.WIDTH / (depth * shot.LENS) + shot.HEIGHT / 2)
                 / CELL_HEIGHT).astype(int)
    top = np.floor(y * CELL_HEIGHT).astype(int) - CROP_TOP
    bottom = np.floor((y + 1) * CELL_HEIGHT).astype(int) - CROP_TOP
    in_frame = (depth > 0.2) & (x >= 0) & (x < shot.COLS) & (top >= 138) & (bottom <= 864)
    active = (strength > 0.025) & in_frame & (shot.terrain(points) > 0.025)
    if not active.any():
        return image

    x, y, top, bottom, points, sizes, strength, view = [
        values[active] for values in (x, y, top, bottom, points, sizes, strength, view)
    ]
    offsets = shot.SCREEN[y * shot.COLS + x]
    rays = shot.unit(forward + offsets[:, :1] * right * shot.LENS + offsets[:, 1:] * up * shot.LENS)
    obstruction, material = shot.trace(eye, rays, state)
    visible = (obstruction > shot.norm(view) + 0.026) & ~((0 < material) & (material < 9))
    light = np.zeros(len(x))
    for lamp, (source, axis) in enumerate(zip(*state[2:])):
        phase, distance = shot.phase_term(axis, points - source, lamp)
        light += phase * 62 / (1.3 + distance**2)
    lit = np.clip(light / 1.05, 0, 1)
    ambient = np.where(sizes >= .070, .34, .14)
    light = ambient + (1 - ambient) * lit
    close = np.clip((4.62 - t) / 0.92, 0, 1)
    opacity = strength * light * close

    stamps = {}
    for i in np.flatnonzero(visible & (opacity > 0.036)):
        key = int(y[i]), int(x[i])
        old = stamps.get(key)
        if old is None or opacity[i] > opacity[old]:
            stamps[key] = i

    for (row, col), i in stamps.items():
        y0, y1 = int(top[i]), int(bottom[i])
        x0, x1 = 8 * col, 8 * (col + 1)
        patch = np.asarray(image.crop((x0, y0, x1, y1)), dtype=np.float32)
        dark = np.quantile(patch, 0.27, axis=(0, 1))
        warm = np.clip(sizes[i] / 0.022, 0.12, 1)
        ink = SILT + (CHIP - SILT) * warm
        stamp = GLYPHS[mark_for(sizes[i], 37 * col + 11 * row)]
        mask = np.asarray(Image.fromarray(stamp).resize((8, y1 - y0), Image.Resampling.BILINEAR))
        mask = np.clip(mask, 0, 1)[:, :, None]
        blend = min(0.97, opacity[i] * 1.62)
        if sizes[i] >= .070:
            particle = dark * .75 + mask * (ink - dark * .75)
            patch += blend * (particle - patch)
        else:
            patch += blend * mask * (np.maximum(patch, ink) - patch)
        image.paste(Image.fromarray(np.clip(patch, 0, 255).astype(np.uint8)), (x0, y0))
    return image
