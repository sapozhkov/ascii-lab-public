"""The chase camera, road survey and two lamp paths in world coordinates."""

from functools import lru_cache
from math import atan2, cos, exp, hypot, sin, sqrt

import numpy as np

from . import body, suspension
from .dynamics import initial

F = 1590.0
HORIZON = 322
RIM = 4.35
R = 17.3
CX = 539.0
stations = np.array([-28.0, -16.0, -4.0, 10.0, 26.0, 45.0, 70.0])
FPS = 30


def tick(i):
    # Physical motion runs continuously over the single opening shot.
    return -330 + round(12.31 * i)


COUNT = 81


def chase(t, settings):
    gap0, v0, end, k, b0, b1, rate, z0, vz0, zend, omega, gamma, off, panspeed = settings
    # Solution of dv/dt = k*(v_target - v), longitudinal separation.
    gap = gap0 + end * t + (v0 - end) * (-np.expm1(-k * t)) / k
    # Damped response of the altitude control to a low follow target.
    damp = sqrt(omega * omega - gamma * gamma)
    z = zend + exp(-gamma * t) * (
        (z0 - zend) * cos(damp * t) + (vz0 + gamma * (z0 - zend)) * sin(damp * t) / damp
    )
    side = b1 + (b0 - b1) * (1 + rate * t) * exp(-rate * t)

    # Horizontal spring. Follow the inside of the bend and unwind when
    # the camera sees the tangent. No body angle enters this control.
    def move(u):
        u = max(0.0, u)
        return 1.0 - (1 + u) * exp(-u)

    side += -0.97 * (move((t - 1.3) * 3.8) - move((t - 2.58) * 5.4))
    return gap, side, z, off * exp(-panspeed * t)


settings = [6, 6.45, 0.39, 2.65, 1.48, -0.75, 1.72, 3.5, -1.48, 2.44, 3.1, 0.98, -0.112, 3.26]


def strip(distance, offset, z):
    # Signed curvature. Offset is positive to the driver's right.
    station = np.asarray(distance)
    a = -np.minimum(station, R * 0.7) / R
    extra = np.maximum(station - R * 0.7, 0.0)
    x = -R * (1 - np.cos(a)) + extra * np.sin(a) + offset * np.cos(a)
    y = -R * np.sin(a) + extra * np.cos(a) - offset * np.sin(a)
    return np.stack(np.broadcast_arrays(x, y, z), axis=-1)


LAMPS = strip(stations, RIM - 1, 5.25)


def world(state, local):
    x, y, z = np.array(local).T
    a = state["yaw"]
    return np.stack(
        (state["x"] + x * cos(a) + y * sin(a), state["y"] - x * sin(a) + y * cos(a), z),
        -1,
    )


def local(s, pt):
    x, y, z = pt - [s["x"], s["y"], 0.0]
    a = s["yaw"]
    return np.array([x * cos(a) - y * sin(a), x * sin(a) + y * cos(a), z])


@lru_cache(None)
def pose(j):
    if j >= -480:
        return suspension.sample(j / 300)
    s = suspension.sample(-1.6).copy()
    a = j / 300 * initial.r
    r = hypot(initial.u, initial.v) / initial.r
    time = (j + 480) / 300
    s.update(
        x=r * (1 - cos(a)),
        y=r * sin(a),
        yaw=a + initial.yaw,
        heading=a,
        front_spin=time * suspension._inputs(initial)[2] / 0.32,
        rear_spin=time * initial.rim / 0.32,
    )
    return s


class Camera:
    def __init__(self, j):
        self.j = j
        gap, side, z, pan = chase((j + 330) / 300, settings)
        self.eye = strip(9.65 * j / 300 - gap, -side, z)
        self.state = pose(j)
        bearing = atan2(self.state["x"] - self.eye[0], self.state["y"] - self.eye[1])
        self.a = bearing - pan
        self.aspect = self.state["yaw"] - bearing
        self.s, self.c = sin(self.a), cos(self.a)

    def project(self, xyz):
        x, y, z = (np.asarray(xyz) - self.eye).T
        depth = x * self.s + y * self.c
        k = F / np.maximum(0.1, depth)
        return np.stack((CX + (x * self.c - y * self.s) * k, HORIZON - z * k, depth), -1)

    def onboard(self, local):
        return self.project(world(self.state, local))


@lru_cache(None)
def bulbs(j):
    s = pose(j)
    return world(s, body.sprung(body.LAMPS, s))


def pair(t):
    return bulbs(t)[[0, 2]]


def lamp_trails(t, life):
    age = np.arange(life, -1, -1)
    xyz = list(map(pair, t - age))
    a = age * np.pi / (2 * life)
    fade = np.cos(a) ** 2
    return np.array(xyz), fade


def life_ticks(cam):
    depth = cam.project(bulbs(cam.j))[:, 2].mean()
    return round(300 * np.clip(0.105 * depth, 0.68, 1.65))


def tracks(cam):
    # Reproject the entire history into today's camera.
    path, fade = lamp_trails(cam.j, life_ticks(cam))
    pixels = cam.project(path.reshape(-1, 3)).reshape(-1, 2, 3)
    return pixels, fade
