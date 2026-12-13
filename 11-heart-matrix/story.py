"""The first letter falls back into the heart. On the next beat it gets through."""

from typing import NamedTuple

import numpy as np

import jet
from material import clamp, dense
from stage import X, Y

MESSAGE = "I tried to tell you..."
INTRO = ["words = heart.collect(rain)", "if not send(words):", "    try_again()"]
START, FIRST = 4.4, 5.3
SHOT = jet.Shot(29, 44, 1.33, 27.5, 16)
PEAK = jet.limits(SHOT)[1]
LOAD = 0.69
SLOW = 0.63


def first_beat(t):
    # The valve barely tilts.
    pressure = LOAD * PEAK
    vx, vy = jet.release(pressure, 4.25)
    age = (t - FIRST) * SLOW
    return jet.flight(vx, vy, age, SHOT.y0)


def impact():
    # Intersect the free surface with the foot of the L.
    for i in range(round(FIRST * 120), round(SHOT.ramp * 120)):
        t = i / 120
        x, y = first_beat(t)
        mass, drop, _, _ = jet.reservoir(SHOT)[i]
        level = SHOT.y0 + 26 + drop - 19 * mass
        if y + 2 >= level:
            return t, x, level
    raise ValueError("letter missed the reservoir")


HIT, LAND, SURFACE = impact()


def ripple(t):
    # Travel outwards from the fallen letter.
    delay = abs(X - LAND) / 35
    age = t - HIT - delay
    decay = np.exp(-4 * abs(age) - delay)
    return np.where(age > 0, -3.5 * np.sin(14 * age) * decay, 0)


class Pulse(NamedTuple):
    load: float
    opening: float
    contact: float
    wave: np.ndarray


def first_press(t):
    force = LOAD * clamp((t - START) / (FIRST - START))
    # Release the clamp when the first letter escapes.
    load = force * clamp(1 - (t - FIRST) / 0.46)
    opening = clamp((t - FIRST + 0.16) / 0.16) * clamp((FIRST + 0.29 - t) / 0.22)
    contact = clamp((t - START) * 7) * clamp((FIRST + 0.35 - t) * 3)
    return Pulse(load, opening, contact, ripple(t))


def splash(t, rgb, chars):
    age = t - HIT
    for i in range(21):
        vx = (i - 10) * 2.6
        vy = -(34 + i * 13 % 33)
        x, y = jet.flight(vx, vy, age, SURFACE)
        if y < SURFACE:
            u, v = round(x + LAND - jet.X0), round(y)
            rgb[v, u] = [255, 217, 89]
            chars[v, u] = ord("@") if i % 3 == 1 else ord("*")
    glow = np.exp(-(((X - LAND) / 6) ** 2) - ((Y - SURFACE) / 4) ** 2 - 6 * age)
    rgb += glow[..., None] * [355, 200, 80]
    dense(chars, glow > 0.43)


def paint(t, rgb, chars, receiver, initial):
    first = START <= t < SHOT.ramp
    pulse = first_press(t) if first else None
    hud = jet.paint(t, rgb, chars, SHOT, receiver, pulse)
    if first:
        if FIRST <= t < HIT + 0.25:
            initial(t, rgb, chars)
        if t >= HIT:
            splash(t, rgb, chars)
    if HIT <= t < SHOT.launch:
        return "# One more try..." if t < SHOT.ramp + 0.55 else hud
    if t > SHOT.launch + SHOT.drain:
        return "SENT" if t >= SHOT.launch + 3.35 else "SENDING..."
    return hud
