"""First returns from steps, #72. Same axes as start.py, SI units."""
import math

import numpy as np

from study import dice


SPEED = 343.
# Plane z, lateral limits x and pressure gain including mix headroom.
# The opposite wall is inferred from the rail in room().
WALLS = ((4.40, -4., -.38, .30), (5.14, -.38, 21., .37), (.21, 2.8, 18., .29))


def _ear(C):
    return C[0], C[7] if len(C) > 7 else 1.55, C[1]


def bounces(source, C):
    """Yield (excess travel time in s, relative pressure, stereo pan)."""
    x, h, z = source
    u, v, w = _ear(C)
    direct = math.dist(source, (u, v, w))
    for plane, lo, hi, gain in WALLS:
        if (z - plane) * (w - plane) <= 0:
            continue
        dx, dz = x - u, 2 * plane - z - w
        fraction = (plane - w) / dz
        hit = u + fraction * dx
        height = v + fraction * (h - v)
        if not (lo <= hit < hi and 0 <= height <= 3.25):
            continue
        if plane == 4.40 and -2.32 < hit < -1.06 and height < 2.43:
            continue  # open doorway
        path = math.hypot(dx, h - v, dz)
        right = math.cos(C[2]) * dx - math.sin(C[2]) * dz
        yield (path - direct) / SPEED, gain * direct / path, right / path


def _contacts(t, steps, hunter, cam):
    for stamp, actor, point, _ in steps:
        if 0 < t - stamp < .68:
            yield t - stamp, point, (1. if actor.name == 'heavy' else .79)
    for stamp in hunter:
        if 0 < t - stamp < .68:
            origin = cam(stamp)
            yield t - stamp, (origin[0], 0., origin[1]), .91


def response(t, C, gx, gy, gz, reveal, steps, hunter, cam, mode='soft', *, path_weight=None):
    """Additive acoustic light on the nearest points returned by corridor()."""
    if mode not in ('soft', 'bare', 'walls'):
        raise ValueError(mode)
    level = np.zeros_like(gx, dtype=float)
    hits = list(_contacts(t, steps, hunter, cam))
    if not hits:
        return level
    x, y, z = _ear(C)
    outgoing = np.sqrt((gx-x)**2 + (gy-y)**2 + (gz-z)**2)
    floor = np.abs(gy) < 1.e-5
    # The far clip at 42 m is empty space. Keep the original occlusion.
    vertical = (~floor) & (outgoing < 41.99) & (gy > 0) & (gy <= 3.5)
    casing = ((np.abs(gz-4.91) < .002) | (np.abs(gz-4.95) < .002)
              | (np.abs(gz-4.32) < .002) | (np.abs(gz-4.28) < .002)
              | (np.abs(gz-4.23) < .002))
    skirting = np.exp(-((gy-.105)/.073)**2)
    # Exposed metal edges and the baseboard scatter more than the wall.
    material = vertical * (.23 + .64*casing + .87*reveal + .56*skirting)
    plaster = .75 + .25*np.sin(11*gx + 2*gz) * np.cos(7*gy - 3*gx)
    material *= plaster
    if mode != 'walls':
        ground = .15 * (.68 + .32*np.cos(6*gx + np.sin(7*gz))*np.sin(4*gz))
        if mode == 'soft':
            # Occasional transverse joints only, never a square lattice.
            gap = gx / 1.92
            ground += .056*np.exp(-((gap - np.rint(gap))/.024)**2)
        material += floor * ground

    for age, (u, v, w), power in hits:
        incoming = np.sqrt((gx-u)**2 + (gy-v)**2 + (gz-w)**2)
        path = incoming + outgoing
        elapsed = age - path/SPEED
        # Acoustic arrival is physical. Persistence is the visual afterimage.
        envelope = np.clip(elapsed/.022, 0, 1)*np.exp(-np.maximum(0., elapsed-.055)/.088)
        # Off-specular scatter around the shortest return from each plane.
        mirror = np.sqrt((x-u)**2 + (y-v)**2 + (2*gz-z-w)**2)
        patch = np.where(floor, np.exp(-.58*incoming**2),
                         .14 + .86*np.exp(-np.maximum(0., path-mirror)/1.24))
        if path_weight is not None:
            patch *= path_weight(t, incoming, floor)
        level += power * envelope * patch * (5.8 / np.maximum(path, 3.4))

    grain = (.39 + .92*dice) * (dice > .14)
    return .56 * np.tanh(level * material * grain / .56)
