"""Three coasting skiffs. Coordinates in m, Y up and Z towards the shore."""

from functools import lru_cache

import cv2
import numpy as np

from scenes.castle_lake.crossing_motion import _move
from .framing import HORIZON, WATER, BOATS, LEFT, SCALE

G, F, EYE, SKYLINE = 9.81, 790.0, 0.39, float(HORIZON)
DECK = HORIZON - 50
LAMPS = np.array([[-0.712, 0.546, -0.47], [0.712, 0.59, -0.47]])
START = np.array(
    [
        [155.0, 10.85, 0.012, 0.396],
        [338.0, 25.4, -0.050, 0.48],
        [449.0, 41.0, -0.085, 0.44],
    ]
)
START[:, 0] = BOATS
# The first three components are the long waves of roll_waves.LakeSwell.
SPECTRUM = (
    (0.022, 5.3, 1.18, 0.4),
    (0.016, 4.1, -1.32, 1.9),
    (0.012, 6.7, 0.91, 3.8),
    (0.014, 3.73, -0.5, 1.3),
)
rng = np.random.default_rng(52)
SPECTRUM += tuple(
    (0.00195 * length, length, rng.uniform(-1.3, 1.3), rng.uniform(0, 6.28))
    for length in np.geomspace(0.088, 2.8, 36)
)


def waves(x, z, t, footprint=0.0):
    """Linear deep-water gravity waves. Attenuate sub-pixel slopes."""
    h, dx, dz = 0.0, 0.0, 0.0
    for a, length, direction, phase in SPECTRUM:
        k = 2 * np.pi / length
        kx, kz = k * np.sin(direction), k * np.cos(direction)
        theta = kx * x + kz * z - np.sqrt(G) * np.sqrt(k) * t + phase
        amplitude = a / (1 + (footprint / length) ** 2)
        h = h + amplitude * np.sin(theta)
        slope = amplitude * np.cos(theta)
        dx = dx + kx * slope
        dz = dz + kz * slope
    return h, dx, dz


@lru_cache(maxsize=3)
def motion(hz=120, seconds=10):
    # Coasting after release. Analytic solution of m dv/dt = -C |v| v.
    time = np.arange(-6 * hz, seconds * hz + 1)[:, None] / hz
    u, z0, vx, vz = START.T
    q = np.hypot(vx, vz) * 42.0 / 300.0
    travel = np.log1p(time * q) / q
    x, z = (u - 270) * z0 / F + vx * travel, z0 + vz * travel
    yaw = np.arctan2(vx, vz)
    c, s = np.cos(yaw), np.sin(yaw)

    def at(a, b):
        return waves(x + c * a + s * b, z - s * a + c * b, time, 0.7)[0]

    left, right, back, front = at(-0.5, 0), at(0.5, 0), at(0, -0.9), at(0, 0.9)
    target = np.stack(
        (
            (left + right + back + front) / 4,
            0.49 * (right - left),
            0.55 * (front - back) / 1.8,
        ),
        axis=-1,
    )
    # Small-angle hydrostatic restoring moments and linear radiation damping.
    # Assume 0.63 m effective roll radius, GM 0.62 m for this loaded hull.
    omega = np.array([2 * np.pi / 0.97, np.sqrt(G * 0.62) / 0.63, 2 * np.pi / 1.26])
    damping = 2 * omega * np.array([0.39, 0.28, 0.34])
    out = np.empty((*x.shape, 6))
    out[:, :, 0], out[:, :, 2], out[:, :, 3] = x, z, yaw
    angle = target[0].copy()
    velocity = np.zeros_like(angle)
    for i, excitation in enumerate(target):
        out[i][:, [1, 4, 5]] = angle
        velocity += (omega**2 * (excitation - angle) - damping * velocity) / hz
        angle += velocity / hz
    return out[6 * hz :]


def poses(t, hz=120):
    pos = float(t) * hz
    i = int(pos)
    data = motion(hz)
    return data[i] + (data[i + 1] - data[i]) * (pos - i)


def project(points):
    x, y, z = np.moveaxis(points, -1, 0)
    return np.stack((270 + F * x / z, SKYLINE + F * (EYE - y) / z), axis=-1)


def state(t):
    """Image position of the port lanterns, nearest boat first."""
    return np.array([project(_move(LAMPS[0], p)) for p in poses(t)])


def water(image, boats, t, power):
    v, u = np.mgrid[WATER:960, :540].astype("f")
    depth = F * EYE / (v - SKYLINE)
    x = (u - 270) * depth / F
    h, sx, sz = waves(x, depth, t, 0.13 * depth / (v - SKYLINE))
    # Change in elevation of the reflected ray in the viewing plane.
    slope = sz + sx * (u - 270) / F
    reflected = (v - SKYLINE) / F - 2 * slope
    spec = np.exp(-(((reflected - 0.19) / 0.050) ** 2))
    distance = np.exp(-(v - WATER) / 42)
    cold = (
        0.074
        + 0.184 * distance
        + 0.07 * spec
        + 0.39
        * spec**5
        * (0.38 + distance)
        * (0.21 + 0.79 * np.exp(-(((u - 254 + sx * 150) / 120) ** 2)))
    )
    lake = cold[..., None] * np.float32([0.37, 0.69, 1.0])
    # Broad, rough reflections of the hall and the emerging upper windows.
    shore_x = (u - LEFT) / SCALE
    window = np.exp(-(((shore_x - 94 + sx * 240) / 44) ** 2))
    window += power * (
        0.44 * np.exp(-(((shore_x - 340 + sx * 240) / 64) ** 2))
        + 0.72 * np.exp(-(((shore_x - 440 + sx * 240) / 32) ** 2))
    )
    gold = np.float32([1.0, 0.615, 0.23])
    lake += (0.25 * window * spec**6)[..., None] * gold
    # The lower part of the full view sees steeper rays. Sample the
    # illuminated shore along the reflected direction of each wave facet.
    bank = cv2.GaussianBlur(image[:HORIZON], (0, 0), 2.4, sigmaY=4)
    source = cv2.remap(
        bank,
        np.float32(u + 2 * (v - SKYLINE) * sx),
        np.float32(SKYLINE - F * reflected),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_REPLICATE,
    )
    weight = np.clip((v - WATER - 36) / 85, 0, 1)
    lake += (0.33 * weight[..., None]) * source**1.25
    for p in boats:
        cx, cy = project(p[:3])
        scale = F / p[2]
        shadow = np.exp(
            -(((u - cx) / (0.82 * scale)) ** 4) - ((v - cy) / (0.20 * scale)) ** 2
        )
        lake *= 1 - 0.78 * shadow[..., None]
        for lamp in _move(LAMPS, p):
            lx, _ = project(lamp)
            # Mirror the source in the water plane. The reflected ray grazes
            # the surface, so unresolved facets spread it mostly vertically.
            mirror = SKYLINE + F * (EYE + lamp[1]) / lamp[2]
            delta = v - mirror
            radius = 1 + 0.103 * scale + 0.04 * abs(delta)
            across = (u - lx + sx * (1.65 * scale)) / radius
            below = np.clip((v - cy + 1.5) / 2.5, 0, 1)
            mask = np.exp(-(across**2) - (delta / (0.59 * scale)) ** 2) * below
            glint = np.exp(-(((slope - delta / (2 * F)) / 0.028) ** 2))
            lake += (mask * (0.062 + 1.84 * glint**2.5))[..., None] * gold
    mist = np.exp(-(v - WATER) / 10)[..., None]
    lake = lake * (1 - 0.50 * mist) + mist * np.float32([0.154, 0.173, 0.197])
    lake[0] = 0.5 * (image[WATER] + lake[0])
    image[WATER:] = cv2.GaussianBlur(lake.astype("f"), (5, 3), 0.88, sigmaY=0.49)


def skiff(image, p, t):
    # Rasterise in a small supersampled tile so the gunwale and the hooks
    # move continuously even on a boat only 30 pixels wide.
    scale = F / p[2]
    x0 = round(project(p[:3])[0]) - int(1.38 * scale) - 10
    x1 = x0 + 2 * int(1.38 * scale) + 20
    area = image[DECK : DECK + 110, x0:x1]
    ss = 4
    canvas = cv2.resize(area, None, fx=ss, fy=ss, interpolation=cv2.INTER_NEAREST)
    canvas *= 255

    def pixels(local):
        return np.rint((project(_move(np.array(local), p)) - [x0, DECK]) * ss).astype(
            "i"
        )

    def face(local, colour):
        cv2.fillPoly(canvas, [pixels(local)], colour)

    def line(local, colour, width):
        cv2.polylines(
            canvas, [pixels(local)], False, colour, max(1, round(ss * width * scale))
        )

    def oval(center, rx, ry, colour):
        a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        face(
            np.array(center) + np.array([rx * np.cos(a), ry * np.sin(a), 0 * a]).T,
            colour,
        )

    # Tapered clinker hull. Clip the wetted lower edge against the same waves.
    a = np.linspace(0, 2 * np.pi, 49)
    x, z = 0.777 * np.sin(a), -1.64 * np.cos(a)
    rail = np.stack([x, 0.354 + 0.060 * np.cos(a) ** 6, z], axis=-1)
    bottom = rail * np.array([0.835, 0, 0.96])
    wx, wy, wz = _move(bottom, p).T
    bottom[:, 1] = (waves(wx, wz, t, 0.21)[0] - wy) * 0.92
    face(rail, (22, 20, 19))
    line(rail, (151, 112, 69), 0.025)

    for side in (-1, 1):
        cx, cz = 0.218 * side, 0.045 * side

        def coat(path, col):
            face([(cx + side * r, y, cz) for r, y in path], col)

        # Seated figures looking toward the shore. Folded hoods and warm rims.
        oval((cx, 0.898, cz), 0.099, 0.119, (65, 48, 36))
        oval((cx - 0.009 * side, 0.89, cz), 0.096, 0.117, (15, 15, 18))
        if side == 1:
            coat(
                [(-0.085, 0.93), (0.087, 0.94), (0.132, 0.751), (-0.14, 0.735)],
                (18, 16, 16),
            )
        coat(
            [
                (-0.24, 0.30),
                (-0.175, 0.70),
                (-0.10, 0.81),
                (0.093, 0.81),
                (0.195, 0.70),
                (0.285, 0.29),
            ],
            (10, 13, 18),
        )
        coat([(0.195, 0.70), (0.285, 0.29), (0.19, 0.36), (0.135, 0.68)], (30, 27, 26))
        coat(
            [(-0.12, 0.75), (0.0, 0.67), (0.125, 0.76), (0.087, 0.57), (-0.04, 0.49)],
            (6, 9, 14),
        )
        coat(
            [
                (-0.125, 0.79),
                (-0.05, 0.835),
                (0.09, 0.817),
                (0.145, 0.753),
                (0.028, 0.703),
                (-0.155, 0.747),
            ],
            (23, 25, 28),
        )
        line(
            [
                (cx + side * 0.10, 0.8, cz),
                (cx + side * 0.189, 0.706, cz),
                (cx + side * 0.276, 0.37, cz),
            ],
            (92, 65, 39),
            0.012,
        )

    # Draw the visible half from the sides to the sternpost.
    indices = np.arange(-12, 13) % 48
    ring, keel = rail[indices], bottom[indices]
    bands = [0.0, 0.18, 0.54, 0.88, 1.0]
    for j, (lo, hi) in enumerate(zip(bands[:-1], bands[1:])):
        top = ring * (1 - lo) + keel * lo
        base = ring * (1 - hi) + keel * hi
        for i in range(len(ring) - 1):
            lum = (i / 24) ** 2 * 13 + 2 * abs(i - 12) / 12
            col = np.array([7.0, 11.0, 16.0]) + lum * np.array([1.0, 0.77, 0.5]) - j
            face([top[i], top[i + 1], base[i + 1], base[i]], tuple(col))
        line(base, (4, 7, 11), 0.014)
    line(ring, (82, 68, 54), 0.029)
    for end in (ring[:8], ring[-8:]):
        line(end, (197, 145, 79), 0.017)
    line([ring[12] + [0, 0.039, 0], keel[12]], (12, 16, 21), 0.08)
    for x, y, z in LAMPS:
        line([(x, 0.326, z), (x, y + 0.22, z)], (15, 14, 14), 0.030)
        face(
            [
                (x + r, y + h, z)
                for r, h in (
                    (-0.073, -0.106),
                    (0.073, -0.106),
                    (0.081, 0.095),
                    (0, 0.17),
                    (-0.081, 0.095),
                )
            ],
            (38, 28, 24),
        )
        face(
            [
                (x + r, y + h, z)
                for r, h in (
                    (-0.052, -0.07),
                    (0.052, -0.07),
                    (0.059, 0.075),
                    (-0.059, 0.075),
                )
            ],
            (255, 155, 36),
        )
        oval((x, y - 0.013, z), 0.04, 0.068, (255, 246, 177))
        oval((x, y + 0.167, z), 0.018, 0.021, (222, 177, 96))
    area[:] = (
        cv2.resize(canvas, (area.shape[1], area.shape[0]), interpolation=cv2.INTER_AREA)
        / 255
    )
    yy, xx = np.mgrid[DECK : DECK + 110, x0:x1].astype("f")
    for lx, ly in project(_move(LAMPS, p)):
        r2 = ((xx - lx) ** 2 + (yy - ly) ** 2) / (1 + 0.123 * scale) ** 2
        glow = 0.30 * np.exp(-r2) + 0.105 * np.exp(-r2 * 0.25) + 0.65 * np.exp(-r2 * 4)
        area += glow[..., None] * np.float32([1.0, 0.50, 0.115])


def paint(rgb, t, power):
    boats = poses(t)
    water(rgb, boats, t, power)
    for p in boats[::-1]:
        skiff(rgb, p, t)
    np.clip(rgb[DECK:], 0, 1, out=rgb[DECK:])
