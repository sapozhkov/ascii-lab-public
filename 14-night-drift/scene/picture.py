"""Compose bodywork, spray, the spinning rim and the two moving light trails."""

from functools import lru_cache

import cv2
import numpy as np

from . import body, ink as p
from .camera import Camera, F, LAMPS, bulbs, local, pose, tick, tracks, world
from .coupe import WHEELS
from .road import environment

SIDE = np.array([-1.0, 1.0, 1.0])
cv2.setNumThreads(1)


@lru_cache(None)
def birth(k):
    # The order of the two emitters fixes their random streams.
    s = pose(k)
    rng = np.random.default_rng((k + 500) % 2**32)
    speed = s["slip_speed"]
    n = 95
    side = np.tile([1.0, -1.0], n)
    pt = np.tile(WHEELS[[3, 2]], (n, 1))
    pt[:, 2] = 0.02
    pt[:, :2] += rng.normal(0, 0.064, (2 * n, 2)) * SIDE[:2]
    v = rng.normal(size=(2 * n, 3))
    v[:, 0] = side * (1.36 + 0.15 * speed) - v[:, 0] * (0.79 + 0.25 * speed) + 0.18 * speed
    v[:, 1] = v[:, 1] * 1.28 - 1.46 - 0.22 * speed
    v[:, 2] = (1.1 + v[:, 2] * 0.7) * (0.72 + 0.18 * speed)
    return np.column_stack(
        (
            world(s, pt),
            world(s, v) - [s["x"], s["y"], 0],
            np.full(2 * n, k),
            rng.uniform(0.25, 1.5, 2 * n) * (0.11 + 0.098 * speed),
        )
    )


def spray(img, j, cam, car):
    cloud = np.concatenate([birth(k) for k in range(j - 180, j, 2)])
    dt = (j - cloud[:, 6]) / 300
    travel = -np.expm1(-dt * 2.3) / 2.3
    xyz = cloud[:, :3] + travel[:, None] * cloud[:, 3:6]
    xyz[:, 2] -= 9.81 * (dt - travel) / 2.3
    uv = cam.project(xyz)
    keep = (
        (xyz[:, 2] > 0)
        & (uv[:, 2] > 0.8)
        & (uv[:, 0] >= 0)
        & (uv[:, 0] < 1080)
        & (uv[:, 1] >= 0)
        & (uv[:, 1] < 1296)
    )
    u, v, z = uv[keep].T
    intensity = cloud[keep, 7] * np.exp(-dt[keep] * 2.7)
    field = np.zeros(p.SH, "float32")
    np.add.at(field, (v.astype(int), u.astype(int)), intensity * (12 / z) ** 1.35)
    sharp = cv2.GaussianBlur(field, (11, 11), 1.56)
    fog = p.soft(field, 19)
    water = 143 * (1 - np.exp(-(sharp * 5.4 + fog * 6.7)))
    water[car] *= 0.08
    img[:] = np.minimum(255, img + water[..., None] * np.float32([0.81, 0.89, 1.0]))


def right_flank(j, cam):
    s = pose(j).copy()
    for axle in ("front", "rear"):
        key = axle + "_spin"
        s[axle + "_omega"] = (pose(j + 0.5)[key] - pose(j - 0.5)[key]) * 300
    car = np.zeros((*p.SH, 3), "uint8")
    body.draw(car, cam.onboard, s, np.array([local(s, pt) for pt in LAMPS]), local(s, cam.eye))
    return car


def metal(j, cam):
    if cam.aspect >= 0:
        return right_flank(j, cam)
    # Reflect the symmetric construction in its own plane once *the eye*
    # crosses the centreline, while retaining all projected world positions.
    q = pose(j).copy()
    for axle in ("rear", "front"):
        key = axle + "_spin"
        q[axle + "_omega"] = (pose(j + 0.5)[key] - pose(j - 0.5)[key]) * 300
    q["roll"] *= -1
    q["steer"] *= -1
    q["yaw"] *= -1
    sign = np.array([-1.0, 1.0, 1.0])
    img = np.zeros((*p.SH, 3), "uint8")
    body.draw(
        img,
        lambda xyz: cam.onboard(np.asarray(xyz) * sign),
        q,
        np.array([local(pose(j), pt) * sign for pt in LAMPS]),
        local(pose(j), cam.eye) * sign,
    )
    return img


def ring(cam, radius):
    x, y, z = WHEELS[2]
    t = np.linspace(0, 2 * np.pi, 65)
    return cam.onboard(
        np.column_stack(
            (np.full_like(t, x - 0.128), y + radius * np.sin(t), z + radius * np.cos(t))
        )
    )[:, :2]


def rim_path(q):
    # Rasterize from the same side of the sample as the accepted wheel.
    return np.column_stack((np.ceil(q[:, 0]), np.trunc(q[:, 1]))).astype(np.int32)


def wheel(cam, marks, ink, bg):
    x, y, z = WHEELS[2]
    points = ring(cam, 0.231)
    front = points[48, 0] - points[16, 0]
    if front < 9:
        return
    edge = np.zeros(p.SH, "uint8")
    cv2.fillConvexPoly(edge, rim_path(ring(cam, 0.35)), 255)
    tyre = p.blocks(edge).mean((2, 3)) > 55
    bg[tyre] *= 0.13
    ink[tyre] *= 0.09
    edge.fill(0)
    cv2.polylines(edge, [rim_path(points)], True, 255, 5, cv2.LINE_AA)
    mask = p.blocks(edge).mean((2, 3)) / 255
    use = mask > 0.09
    row, col = np.indices(mask.shape)
    u = (col * 15 + 7 - points[:, 0].mean()) / (front / 2)
    v = (row * 24 + 12 - points[:, 1].mean()) / (np.ptp(points[:, 1]) / 2)
    # Brackets face the projected centre. Every covered cell stays, including
    # adjacent hits on the same side of the rim. No deduplication.
    arc = np.where(
        abs(u) > abs(v),
        np.where(u < 0, ord("("), ord(")")),
        np.where(v < 0, ord("^"), ord("_")),
    )
    marks[use] = arc[use]
    ink[use] = (
        np.minimum(1, mask[use, None] * 3.5)
        * np.float32([1, 0.70, 0.28])
        * np.clip((front - 9) / 13, 0, 1)
    )
    spoke = (u * u + v * v < 0.74) & ~use
    a = np.arctan2(u[spoke], -v[spoke])
    sweep = (pose(cam.j + 1.25)["rear_spin"] - pose(cam.j - 1.25)["rear_spin"]) * 3.5
    # Forward maps left on this face. Rolling phase is still positive in 3D.
    power = 0.54 + 0.43 * np.sinc(sweep / np.pi) * np.cos(7 * (a + cam.state["rear_spin"]))
    marks[spoke] = np.array([124, 47, 45, 92])[np.rint(a * 4 / np.pi).astype(int) % 4]
    ink[spoke] = power[:, None] * [1.0, 0.73, 0.36]
    hub = cam.onboard([[x - 0.13, y, z]])[0]
    i, j = int(hub[1] / 24), int((hub[0] + 0.5) // 15)
    if front > 30 and 0 <= i < marks.shape[0] and 0 <= j < marks.shape[1] and not use[i, j]:
        marks[i, j] = ord("*")
        ink[i, j] = [0.97, 0.57, 0.18]


def contact(cam, marks, ink, bg):
    x, y, _ = WHEELS[2]
    outside = -local(cam.state, cam.eye)[0]
    vis = np.clip((outside - 0.85) / 2.4, 0, 1)
    if vis <= 0:
        return
    ax, ay, depth = cam.onboard([[x - 0.06, y - 0.055, 0]])[0]
    if depth <= 0 or not 0 <= ay + 1 < 24 * marks.shape[0]:
        return
    half = max(10.0, 0.108 * F / depth)
    span = 15 + 0.13 * F / depth
    row, off = divmod(ay + 1, 24)
    key = "'" if off < 7 else "-" if off < 16 else "_"
    dist = abs(np.arange(72) * 15 + 7 - ax)
    power = (
        np.clip((dist - half + 6) / 10, 0, 1) * np.clip((half + span - dist) / 14, 0, 1) * vis
    )
    use = power > 0.16
    marks[int(row), use] = ord(key)
    ink[int(row), use] = power[use, None] * [0.69, 0.81, 0.88]
    bg[int(row), use] *= 0.52


def imprint(cam):
    points, strength = tracks(cam)
    mask = np.zeros(p.SH, np.uint8)
    energy = np.zeros(p.SH, np.float32)
    for path in points.transpose(1, 0, 2):
        valid = (path[:, 2] > 0.6) & (path[:, 1] < 1450) & (np.abs(path[:, 0]) < 3000)
        pts = np.int32(np.rint(path[valid, :2] * 16))
        cv2.polylines(mask, [pts], False, 255, 7, cv2.LINE_AA, 4)
        for a, b, w in zip(pts, pts[1:], strength[valid][1:]):
            cv2.line(energy, a, b, float(w), 9, cv2.LINE_8, 4)
    return mask.astype("float32") / 255, p.blocks(energy).max((2, 3))


def layers(i):
    j = tick(i)
    cam = Camera(j)
    plate = environment(cam, cam.state, bulbs(j))
    car = metal(j, cam)
    has = car.max(-1) > 0
    plate[has] = car[has]
    spray(plate, j, cam, has)
    marks, ink, bg = p.print_photo(plate)
    rgb = cv2.resize(plate, (72, 54), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
    auto = p.blocks(has).mean((2, 3)) > 0.2
    bg = np.maximum(bg, rgb * 0.36)
    bg[auto] = rgb[auto] ** 1.12 * 0.61
    ink[(~auto) & (rgb.max(-1) < 0.2)] *= 0.51
    wheel(cam, marks, ink, bg)
    contact(cam, marks, ink, bg)
    return cam, marks, ink, bg


def draw(i, *, terminal=False):
    cam, marks, ink, bg = layers(i)
    line, fade = imprint(cam)
    source, use, selected = p.glyphs(line, fade)
    lamps = cam.project(bulbs(cam.j))
    light_source = np.zeros_like(source)
    for x, y, d in lamps:
        a, b = int(x // 15), int(y // 24)
        if not (0 <= a < 72 and 0 <= b < 54):
            continue
        marks[b, a] = ord("O")

        ink[b, a] = [1, 0.87, 0.45]
        bg[b, a] = [0.23, 0.016, 0.003]
        use[b, a] = False
        source[b * 24 : b * 24 + 24, a * 15 : a * 15 + 15] = 0
        light_source[b * 24 : b * 24 + 24, a * 15 : a * 15 + 15] = p.atlas[ord("O") - 32] / 255
    use &= fade > 0.075
    if terminal:
        marks[use] = selected[use]
        ink[use] = np.array([1, 0.18, 0.08]) * fade[use, None] ** 0.5
        return marks, ink, bg
    marks[use] = 32
    source *= p.unfold(np.broadcast_to(use[:, :, None, None], (54, 72, 24, 15)))
    raw = p.unfold(p.render(marks, ink, bg))
    lit = p.light(raw, source + light_source)
    return cv2.resize(lit, (720, 864), interpolation=cv2.INTER_AREA)
