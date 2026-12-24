"""Wet surface, lamp shadows and an anchored forest around the left turn."""

from math import sin, cos
import cv2
import numpy as np

from . import body
from .camera import CX, F, HORIZON, R, RIM, LAMPS, Camera, stations, strip, world

LENGTH = np.arange(-45.0, 83.0, 0.35)


def survey(distance, offset, z):
    # Existing trees are surveyed from the outside edge towards the road.
    return strip(distance, -offset, z) * [-1.0, 1.0, 1.0]


def make_forest():
    rng = np.random.default_rng(921)
    # Tree positions differ in depth. Branch sprays are fixed to the trunk.
    pos = []
    tops = []
    spots = []
    colors = []
    for side in [-1, 1]:
        for k in range(240):
            x, y, _ = survey(rng.uniform(-5, 67), side * rng.uniform(5.6, 20), 0)
            h = rng.uniform(8, 24)
            pos.append([x, y, 0])
            tops.append([x + rng.normal() * 0.28, y, h])
            off = rng.normal(size=(100, 3))
            off[:, 2] = rng.uniform(0.05, 8, 100)
            off[:, :2] *= 0.7
            spots.extend(off + [x, y, 0])
            colors.extend(rng.uniform(0.12, 0.96, len(off)) ** 2)
    return np.array(pos), np.array(tops), np.array(spots), np.array(colors)


def plant():
    pos, tips, points, colors = make_forest()
    rng = np.random.default_rng(2199)
    a = np.arange(0, len(pos), 3)
    d = survey(rng.uniform(-30, -4, len(a)), np.sign(a - 242) * rng.uniform(6, 19, len(a)), 0)
    dx = d - pos[a]
    pos[a] += dx
    tips[a] += dx
    points.reshape(len(pos), -1, 3)[a] += dx[:, None, :]

    mirror = np.array([-1.0, 1.0, 1.0])
    return pos * mirror, tips * mirror, points * mirror, colors


FOREST = plant()

noise = np.random.default_rng(283).standard_normal((1024, 1024)).astype("float32")


def texture(x, y):
    def lookup(dx, dy):
        return cv2.remap(noise, x * dx, y * dy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)

    return 0.29 * lookup(38, 53) + 0.48 * lookup(7, 37) + 0.18 * lookup(3, 6)


def glimmer(img, u, v, r, col):
    x, y = round(u), round(v)
    h, w = img.shape[:2]
    x0 = max(0, x - 3 * r)
    x1 = min(w, x + 3 * r)
    y0 = max(0, y - 3 * r)
    y1 = min(h, y + 3 * r)
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.ogrid[y0:y1, x0:x1]
    alpha = np.exp(-0.5 * ((xx - u) ** 2 + (yy - v) ** 2) / r**2)
    patch = img[y0:y1, x0:x1]
    patch[:] = np.minimum(255, patch + alpha[..., None] * col)


def forest(cam):
    img = np.zeros((648, 540, 3), "uint8")
    img[:] = (
        np.array([7, 29, 53])
        * (0.49 + 0.55 * np.exp(-(((np.arange(648)[:, None] - 159) / 84) ** 2)))[:, None, :]
    )
    foot, top, leaves, color = FOREST
    projection = cam.project(foot)
    high = cam.project(top)
    for idx in np.argsort(-projection[:, 2]):
        x, y, d = projection[idx]
        if not (-75 < x < 1155 and d > 2):
            continue
        faded = min(1, d / 52)
        w = max(2, int(205 / d))
        cv2.line(
            img,
            (int(x / 2), int(y / 2)),
            (int(high[idx, 0] / 2), int(high[idx, 1] / 2)),
            (2, int(4 + 17 * faded), int(9 + 28 * faded)),
            w,
        )
    spots = cam.project(leaves)
    valid = (
        (spots[:, 2] > 2)
        & (spots[:, 0] > 0)
        & (spots[:, 0] < 1080)
        & (spots[:, 1] > 0)
        & (spots[:, 1] < 720)
    )
    for (x, y, d), k in zip(spots[valid], color[valid]):
        shade = k * min(1, 17 / d)
        cv2.circle(
            img,
            (int(x / 2), int(y / 2)),
            max(1, int(37 / d)),
            (int(10 * shade), int(63 * shade + 5), int(122 * shade + 10)),
            -1,
        )
    return cv2.GaussianBlur(img, (5, 5), 0.85)


def railing(img, cam):
    def points(p):
        a = cam.project(p)
        return np.int32(np.clip(a[:, :2] * 0.5, -5000, 5000)), a[:, 2]

    def rail(p, c, width):
        xy, d = points(p)
        valid = (d > 1.4) & (xy[:, 0] > -500) & (xy[:, 0] < 1040)
        if valid.sum() > 1:
            cv2.polylines(img, [xy[valid]], False, c, width, cv2.LINE_AA)

    for side in (-1, 1):
        r = side * RIM
        ll = np.arange(-16.0, 75.0, 2.0)
        feet, d = points(strip(ll, r, 0))
        heads, _ = points(strip(ll, r, 0.79))
        for a, b, z in zip(feet, heads, d):
            if z > 1 and -20 < b[0] < 560:
                cv2.line(img, a, b, (19, 29, 39), max(1, int(115 / z)))
                cv2.line(img, a, b, (59, 73, 81), 1)
        bound, ds = points(strip(LENGTH, r, 0.72))
        bottom, _ = points(strip(LENGTH, r, 0.45))
        keep = (ds > 1) & (bound[:, 0] > -500) & (bound[:, 0] < 1040)
        if keep.sum() > 1:
            cv2.fillPoly(img, [np.vstack([bound[keep], bottom[keep][::-1]])], (13, 25, 40))
        for z, col, w in [
            (0.72, (95, 143, 173), 2),
            (0.68, (29, 65, 89), 2),
            (0.53, (41, 62, 76), 2),
            (0.45, (2, 6, 9), 2),
        ]:
            rail(strip(LENGTH, r, z), col, w)
        for (x, y), z in zip(heads, d):
            if z > 1 and -5 < x < 545:
                cv2.circle(
                    img,
                    (x, y),
                    max(1, min(4, int(27 / z))),
                    (255, 175, 64),
                    -1,
                    cv2.LINE_AA,
                )
                glimmer(img, x, y, 4, [78, 26, 4])


# Roof, sills, bumper and wheel envelopes, in metres.
SECTIONS = [
    (-2.12, 0.72, 0.71),
    (-1.65, 0.87, 0.81),
    (-0.93, 0.69, 1.14),
    (-0.41, 0.60, 1.21),
    (-0.12, 0.59, 1.17),
    (0.62, 0.80, 0.76),
    (1.35, 0.86, 0.714),
    (2.12, 0.72, 0.47),
]
SHELL = np.array(
    [(side * w, length, z) for length, w, h in SECTIONS for z in [0.115, h] for side in [-1, 1]]
)
TIRES = np.array(
    [
        (x + dx, y + dy, 0)
        for x, y, _ in body.WHEELS
        for dx in (-0.11, 0.11)
        for dy in (-0.10, 0.10)
    ]
)


def silhouette(s, source):
    xyz = world(s, body.sprung(SHELL, s))
    ratio = source[2] / (source[2] - xyz[:, 2:3])
    xy = source[:2] + (xyz[:, :2] - source[:2]) * ratio
    return cv2.convexHull(np.float32(np.vstack([xy, world(s, TIRES)[:, :2]])))[:, 0]


def shade(cam, s, source, first, h=648):
    poly = silhouette(s, source)
    screen = cam.project(np.column_stack((poly, np.zeros(len(poly)))))
    if np.min(screen[:, 2]) < 0.5:
        inside = []
        for a, b, za, zb in zip(
            poly, np.roll(poly, -1, axis=0), screen[:, 2], np.roll(screen[:, 2], -1)
        ):
            if za >= 0.5:
                inside.append(a)
            if (za >= 0.5) != (zb >= 0.5):
                inside.append(a + (b - a) * ((0.5 - za) / (zb - za)))
        if len(inside) < 3:
            return 1.0
        screen = cam.project(np.column_stack((inside, np.zeros(len(inside)))))
    opacity = np.zeros((h - first, 540), np.uint8)
    uv = (screen[:, :2] * 0.5 - [0, first]) * 16
    cv2.fillConvexPoly(opacity, np.int32(uv.round()), 255, cv2.LINE_AA, 4)
    spread = 2.3 + 0.17 * np.linalg.norm(source[:2] - [s["x"], s["y"]])
    return 1.0 - cv2.GaussianBlur(opacity, (0, 0), spread).astype("f") / 255.0


def rail(img, cam):
    bulbs = LAMPS
    railing(img, cam)
    for station, bulb in zip(stations, bulbs):
        model = np.vstack(
            [
                strip(station, RIM + 0.35, 0),
                strip(station, RIM + 0.35, 4.8),
                strip(station, RIM + 0.26, 5),
                strip(station, RIM - 0.12, 5.25),
                bulb,
            ]
        )
        q = cam.project(model)
        if np.min(q[:, 2]) < 0.7 or not -420 < q[-1, 0] < 1500:
            continue
        xy = np.int32(np.rint((q[:, :2] - [1, 0]) / 2))
        d = q[-1, 2]
        cv2.polylines(img, [xy], False, (99, 80, 56), max(1, int(55 / d)), cv2.LINE_AA)
        u, v = xy[-1]
        radius = max(2, int(105 / d))
        for factor, col in [(8, [55, 26, 8]), (3, [149, 73, 18]), (1, [255, 204, 122])]:
            glimmer(img, u, v, radius * factor, col)
        cv2.ellipse(img, (u, v), (radius, max(1, radius // 3)), 0, 0, 360, (255, 248, 202), -1)
    for side in (1, -1):
        ss = np.arange(-32.0, 76.0, 3.6)
        q = cam.project(strip(ss, side * RIM, 0.79))
        above = cam.project(strip(ss, side * RIM, 1.04))
        for station, (u, v, d), (x, y, _) in zip(ss, q, above):
            if d < 1 or not -30 < u < 1110 or not 0 < y < 1300:
                continue
            a, b = (round((u - 1) / 2), round(v / 2)), (round((x - 1) / 2), round(y / 2))
            size = max(1, round(F * 0.042 / d))
            cv2.line(img, a, b, (85, 92, 101), max(1, round(size * 0.67)), cv2.LINE_AA)
            exposure = 0.64 + 0.36 / (1 + float(min(abs(stations - station))) ** 2 / 22)
            col = np.array([244, 169, 72] if side > 0 else [158, 188, 217])
            cv2.ellipse(
                img,
                b,
                (size, max(1, round(size * 1.17))),
                0,
                0,
                360,
                tuple((exposure * col).tolist()),
                -1,
                cv2.LINE_AA,
            )
            glimmer(img, *b, max(2, round(size * 1.86)), 0.29 * col)


def pavement(img, cam, s, lamps):
    # The reduced ground raster uses the right sample of each horizontal pair.
    ys, xs = np.mgrid[165:648, 0:540].astype("f")
    u = xs * 2 + 1
    depth = F * float(cam.eye[2]) / (ys * 2 - HORIZON)
    lateral = (u - CX) / F * depth
    x = float(cam.eye[0]) + depth * cam.s + lateral * cam.c
    y = float(cam.eye[1]) + depth * cam.c - lateral * cam.s
    tangent = -(x + R) * sin(0.7) + y * cos(0.7)
    dist = np.where(tangent < 0, R * np.arctan2(y, R + x), R * 0.7 + tangent)
    off = np.where(tangent < 0, np.hypot(x + R, y) - R, (x + R) * cos(0.7) + y * sin(0.7) - R)
    inside = (np.abs(off) < RIM + 0.35) & (depth < 76)
    # Evaluate both layers of the wet surface in material coordinates.
    grain = texture(-x, y)
    wet = texture(-x * 0.17, y * 0.24)

    def gray(a):
        return a[..., None]

    base = gray(np.maximum(0.3, 1 + grain * 0.52)) * np.float32([7, 15, 26])
    base += gray((0.2 + 0.3 * grain) * (depth / 25).clip(0, 1)) * np.float32([14, 40, 76])
    stripe = np.exp(-(((abs(off) - 3.9) / 0.065) ** 2))
    base += gray(stripe * (0.67 + grain * 0.52)) * np.float32([88, 120, 157])
    jitter = -grain * 0.16
    for bulb in LAMPS:
        a, b, d = cam.project([bulb])[0]
        if d < 1:
            continue
        run = 1 / (1 + ((x - bulb[0]) ** 2 + (y - bulb[1]) ** 2) / 21)
        alpha = np.exp(-((((u - a) / F * depth + jitter) / (0.10 + depth * 0.021)) ** 2))
        hit = alpha * np.exp(-(((ys * 2 - (2 * HORIZON - b)) / (F * 6 / d + 40)) ** 2))
        base += gray(
            (0.16 * run + hit * 0.84)
            * shade(cam, s, bulb, 165)
            * np.clip(0.68 + grain * 1.45, 0, 2.6)
        ) * np.float32([190, 106, 41])
    lat = (x - s["x"]) * cos(s["yaw"]) - (y - s["y"]) * sin(s["yaw"])
    long = (x - s["x"]) * sin(s["yaw"]) + (y - s["y"]) * cos(s["yaw"])
    beam = (
        np.exp(-((lat / (0.58 + 0.24 * abs(long))) ** 2))
        * np.clip(long - 1.7, 0, 1)
        * np.exp(-np.maximum(0, long - 3) * 0.16)
    )
    base += gray(beam * np.maximum(0, 1 + grain)) * np.float32([119, 115, 86])
    base *= gray(1 - 0.96 * np.exp(-((lat / 1.06) ** 6 + (long / 2.35) ** 8)))
    for a, b, d in cam.project(lamps):
        width = 0.14 + np.minimum(0.17, abs(ys * 2 - (2 * HORIZON - b)) * 0.001)
        spec = np.exp(
            -((((u - a) * depth / F + jitter * 0.6) / width) ** 2)
            - ((ys * 2 - (2 * HORIZON - b)) / (F * 0.56 / d)) ** 2
        )
        base += gray(spec * np.clip(0.9 + grain * 1.37, 0, 2.4)) * np.float32([148, 12, 6])
    img[165:][inside] = np.clip(base[inside], 0, 255).astype("uint8")
    grit = np.clip(0.76 + grain * 0.58 + wet * 0.29, 0.05, 1.35)
    paint = np.clip((0.075 - abs(off)) / 0.034, 0, 1) * np.clip(
        (np.cos(dist * 1.36 + 0.6) - 0.26) * 9, 0, 1
    )
    studs = np.exp(
        -(((np.abs(off) - 3.68) / 0.09) ** 2 + (((dist + 1.75) % 3.6 - 1.8) / 0.115) ** 2)
    )
    energy = np.full_like(u, 0.28)
    for loc in stations:
        energy += 0.5 / (1 + ((dist - loc) / 4.9) ** 2 + ((off - 3.35) / 5.25) ** 2)
    energy *= np.clip((np.maximum(abs(lat) / 1.03, abs(long) / 2.34) - 0.69) * 3.2, 0, 1)
    energy *= np.clip(2 - depth / 23, 0, 1)
    rgb = gray(paint * grit) * [115, 134, 163] + gray(studs) * [328, 231, 134]
    surf = img[183:].astype("f")
    sheen = np.clip((16 - depth) / 9, 0, 1) * np.clip((4.3 - abs(off)) / 0.18, 0, 1)
    surf *= 1 + gray(sheen * wet * 0.40)[18:]
    surf += (rgb * gray(energy))[18:]

    def offset(j):
        c = Camera(j)
        dx = x[18:] - c.eye[0]
        dy = y[18:] - c.eye[1]
        z = np.maximum(0.4, dx * c.s + dy * c.c)
        pan = (CX - 1) * 0.5 + F * 0.5 * (dx * c.c - dy * c.s) / z
        tilt = HORIZON * 0.5 + F * 0.5 * c.eye[2] / z - 183
        return np.array([pan, tilt], dtype="f")

    du, dv = offset(cam.j + 1.55) - offset(cam.j - 1.55)
    smoothed = surf.copy()
    for a in (-0.46, -0.28, -0.13, 0.13, 0.28, 0.46):
        smoothed += cv2.remap(
            surf,
            xs[18:] + du * a,
            ys[18:] - 183 + dv * a,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
    img[183:] = np.uint8(np.clip(surf * 0.24 + smoothed * (0.76 / 7), 0, 255))
    wet = img[166:].astype("f")
    warm = np.clip((wet[:, :, 0] - wet[:, :, 2] - 9) / 46.0, 0, 1)
    light = (wet[:, :, 0] + 2 * wet[:, :, 1] + wet[:, :, 2]) * 0.25
    spec = warm * (-np.expm1(-np.maximum(light - 16.0, 0) / 52.0))
    wet *= 1.0 - 0.49 * gray(spec)
    wet[:, :, 0] *= 1.0 - 0.16 * spec
    img[166:] = np.uint8(np.round(wet))


def environment(camera, state, lamps):
    image = forest(camera)
    pavement(image, camera, state, lamps)
    rail(image, camera)
    return cv2.resize(image, (1080, 1296), interpolation=cv2.INTER_LINEAR)
