"""One beat. Distances are measured in rows, except for x in screen columns."""

from functools import lru_cache
from typing import NamedTuple

import cv2
import numpy as np

from stage import X, Y, noise
from material import clamp, heart, dense, engrave, line

ASPECT = 12 / 19
G = 247.0
X0 = 30


class Shot(NamedTuple):
    y0: int
    top: int
    slope: float
    radius: float
    height: float
    left: int = 49
    right: int = 79
    ramp: float = 7.55
    launch: float = 9.3
    drain: float = 2.78
    packets: tuple = (1.6, 2.46, 3.32)
    seal: float = 4.36


BURST = 0.45
FALL = 68.0


def intake_at(t, packets):
    return sum(clamp((t - start) / BURST) for start in packets) / len(packets)


def stretch(weight, drop, speed, dt):
    # Suspended lower wall, linear spring.
    force = 95 * weight - 20 * drop
    force -= 4 * speed
    speed += force * dt
    drop += speed * dt
    return drop, speed


def pressure(force, area):
    return force / area


def release(head, slope):
    # Unit density, gauge pressure.
    speed = np.sqrt(2 * head)
    vx = speed / np.hypot(ASPECT, slope)
    vy = -vx * slope
    return vx, vy


def flight(vx, vy, age, y0):
    x = X0 + vx * age
    y = y0 + vy * age + G * age**2 / 2
    return x, y


def arrival(vy, level, y0):
    # Positive root on the falling leg.
    return (np.sqrt(vy**2 + 2 * G * (level - y0)) - vy) / G


def head_for(shot, column):
    # Calibrate the two end stops of the spring.
    dx = column - X0
    vx2 = G * dx**2 / (2 * (shot.top - shot.y0 + shot.slope * dx))
    return (ASPECT**2 + shot.slope**2) * vx2 / 2


def limits(shot):
    return head_for(shot, shot.left - 0.45), head_for(shot, shot.right + 0.45)


def discharge(shot, age):
    # dP/dt proportional to -sqrt(P) for a compliant sac.
    lo, hi = limits(shot)
    rate = (np.sqrt(hi) - np.sqrt(lo)) / shot.drain
    return (np.sqrt(hi) - rate * np.clip(age, 0, shot.drain)) ** 2


@lru_cache(None)
def reservoir(shot):
    MIN, MAX = limits(shot)
    frames = []
    speed = drop = captured = 0.0
    dt = 1 / 120
    for i in range(2401):
        t = i * dt
        # Intercept moving surface. Captured mass cannot flow back out.
        distance = shot.y0 + 26 + drop - 19 * captured
        captured = max(captured, intake_at(t - distance / FALL, shot.packets))
        intake = captured
        force = max(0, t - shot.ramp) * MAX / (shot.launch - shot.ramp)
        load = pressure(force, 1.0)
        squeeze = min(1.0, load / MAX)
        head = min(load, discharge(shot, t - shot.launch))
        remaining = (discharge(shot, t - shot.launch) - MIN) / (MAX - MIN)
        mass = intake * remaining
        drop, speed = stretch(mass, drop, speed, dt)
        frames.append((mass, drop, head, squeeze))
    return frames


def paint(t, rgb, chars, shot, receiver, pulse=None):
    seal_time = shot.seal
    launch, end = shot.launch, shot.launch + shot.drain
    Y0 = shot.y0
    _, MAX = limits(shot)
    mass, drop, head, squeeze = reservoir(shot)[round(t * 120)]
    if pulse is not None:
        squeeze = pulse.load
        head = MAX * squeeze
    power = head / MAX
    radius = shot.radius - 5 * squeeze
    ry = shot.height + drop / 2
    x, y = X - X0, Y - (Y0 + 0.625 * shot.height + drop / 2)
    d = heart(x, y, radius, ry)
    lip = clamp((seal_time - t) * 2) + clamp((t - launch) * 6) * clamp((end - t) * 6)
    if pulse is not None:
        lip = max(lip, pulse.opening)
    # The two lips of the valve meet above the fluid.
    seal = np.minimum(5 - abs(x), np.minimum(Y - Y0 + 0.52, Y0 + 6 - Y))
    d = np.maximum(d, seal)
    cut = (abs(x) < 3.6 * lip) & (Y <= Y0 + 4)
    solid = (d > -0.3) & ~cut
    depth0 = 1.625 * shot.height
    level = Y0 + depth0 + drop - mass * (depth0 - 7 + 10 * squeeze)
    born = t - Y / FALL
    age = born[..., None] - shot.packets
    active = (age >= 0) & (age < BURST)
    light = np.max(np.where(active, np.exp(-7 * age), 0), axis=-1)
    shower = active.any(axis=-1) & (Y < level) & (abs(x) < 2.5)
    shower &= (abs(x) < 1.5) | (light > 0.32)
    rgb *= 0.55
    edge = np.exp(-abs(d - 1) / 2.2)
    # Convex glass skin, normals estimated from a softened height field.
    z = cv2.GaussianBlur(np.sqrt(np.maximum(d, 0) * 18), (13, 9), 2.5, sigmaY=1.65)
    sy, sx = np.gradient(z, 1 / ASPECT, 1.0)
    inv = 1 / np.sqrt(1 + sx * sx + sy * sy)
    diffuse = clamp((0.57 * sx + 0.72 * sy + 0.42) * inv)
    gloss = clamp((0.40 * sx + 0.45 * sy + 0.7984) * inv) ** 12
    fresnel = (1 - inv) ** 2
    rim = np.exp(-abs(d - 1) / 1.65)
    tint = 0.1 + 0.51 * diffuse + 0.63 * fresnel + 0.7 * rim
    tint *= 0.65 + 0.6 * noise
    gleam = 0.93 * gloss + 0.5 * rim**2
    base = [4, 254, 112]
    glass = tint[..., None] * base + gleam[..., None] * [214, 251, 230]
    rgb[solid] = glass[solid]
    dense(chars, solid & (gleam > 0.2))
    dense(chars, solid & (edge > 0.44))
    engrave(chars, d, 0.42)
    delay = t - (Y0 + depth0 - 19 * mass) / FALL - abs(x) / 25
    period = shot.packets[1] - shot.packets[0]
    phase = (delay - shot.packets[0]) % period
    ripple = (1 - phase / period) * np.sin(phase * 11) * np.exp(-abs(x) / 17)
    ripple *= clamp((seal_time + 0.72 - t) * 2) * clamp((delay - shot.packets[0]) * 6)
    if pulse is not None:
        ripple += pulse.wave
    depth = Y - level + 1.6 * ripple
    filled = (depth >= 0) & solid & (d > 1.65)
    meniscus = np.exp(-abs(depth) / 1.3)
    heat = (0.32 + 0.7 * noise) * (0.67 + 0.63 * meniscus)
    charge = [222, 204, 86]
    emission = heat[..., None] * charge
    emission += meniscus[..., None] * [157, 172, 129]
    rgb[filled] = 0.39 * rgb[filled] + emission[filled]
    dense(chars, filled & (heat > 0.49))
    ink = [249, 222, 145]
    stream = (0.46 + noise * 0.4 + light * 1.7)[..., None] * ink
    rgb[shower] = stream[shower]
    dense(chars, shower & (light > 0.45))
    # Keep an open lane after intake has stopped.
    lane = (
        clamp((t - (seal_time - 0.13)) * 2)
        * clamp((Y0 - Y) / 5)
        * clamp((31 - abs(x - 18)) / 11)
    )
    rgb *= 1 - 0.68 * lane[..., None] * ~solid[..., None]
    tip = (abs(x) < 6) & (Y == Y0) & ~cut
    rgb[tip] = [173, 251, 192]
    dense(chars, tip)
    rgb[(abs(x) < 1) & (Y > Y0) & (Y < Y0 + 3) & ~cut] = [22, 118, 92]
    # The outlet draws the compressed charge up from the reservoir.
    draw = squeeze * clamp((end - t) * 5)
    if pulse is not None:
        draw = max(draw, pulse.opening)
    front = level - (level - Y0 - 1) * draw
    width = 1.7 + 4 * clamp((Y - Y0) / 11)
    axis = np.exp(-((x / width) ** 2))
    core = axis * draw * clamp(1 + Y - front) * clamp(2 + level - Y)
    flow = (Y + 28 * max(0, t - launch)).astype(int) % 66
    core *= 0.43 + 0.69 * noise[flow, X.astype(int)]
    rgb += core[..., None] * [328, 292, 162]
    rgb += (axis * draw * clamp(1 + Y - level) * solid)[..., None] * [91, 78, 60]
    dense(chars, core > 0.46)
    # A spring clamp drives two opposing shoes.
    for side in [-1, 1]:
        shoe = X0 + side * radius
        contact = clamp((t - shot.ramp + 0.14) * 6) * clamp((launch + 0.3 - t) * 4)
        if pulse is not None:
            contact = pulse.contact
        hue = np.array([118, 190, 195]) * 0.5 + contact * np.array([245, 162, 58])
        spot = ((X - shoe) / 2.4) ** 2 + ((Y - Y0 - 5) / 2.9) ** 2
        rgb += (contact * np.exp(-spot))[..., None] * [300, 185, 64]
        line(rgb, chars, shoe, Y0 + 3, shoe, Y0 + 8, hue, "H")
        line(rgb, chars, shoe - side, Y0 + 1, shoe + side, Y0 + 3, hue, "/")
        line(rgb, chars, shoe + side, Y0 + 3, shoe + side, Y0 + 8, hue, "H")
        line(rgb, chars, shoe + side, Y0 + 8, shoe - side, Y0 + 10, hue, "/")
        if squeeze > 0:
            line(
                rgb,
                chars,
                X0 + side * (shot.radius + 1),
                Y0 + 5,
                shoe + side,
                Y0 + 5,
                hue,
                "=",
            )
            chars[Y0 + 5, round(shoe + side)] = ord(">" if side == -1 else "<")
    if seal_time - 0.25 <= t < launch and lip < 0.1:
        # The slanted closed inlet sends stray drops to the left.
        runoff = (Y - Y0 + 1 > 0) & (Y - Y0 < 4) & (abs(x + 1.7 * (Y - Y0)) < 0.9)
        rgb[runoff] = [112, 187, 156]
        chars[runoff] = ord("/")
        # A thin residual rain train slides off the closed cap.
        phase = (t - seal_time + 0.25) % 1.1
        dy = 15 * phase
        dx = -1.7 * max(0, dy - 7)
        py = round(Y0 - 7 + dy)
        px = round(X0 + dx)
        rgb[py, px] = [128, 255, 195]
        chars[py, px] = ord("8")
    receiver(t, rgb, chars, solid)
    np.minimum(rgb, 255, out=rgb)
    if t < shot.ramp and pulse is None:
        return f"CHARGE  {round(mass * 100):03d}%"
    if t > end:
        return "CHARGE  000%"
    return f"PRESSURE  {round(power * 100):03d}%"
