"""One-way sprung-body response and wheel phases on the accepted drift. SI."""

from functools import lru_cache
from math import cos, hypot, sin
from typing import NamedTuple

from . import dynamics as d

RADIUS = 0.32  # coupe.WHEELS centre height above the road
SPRUNG = 1090.0


class Mode(NamedTuple):
    inertia: float
    arm: float
    stiffness: float
    damping: float

    def rest(self, acceleration):
        return SPRUNG * self.arm * acceleration / self.stiffness, 0.0

    def step(self, state, a0, a1, dt):
        q, w = state

        def angular_accel(angle, rate, a):
            return (
                SPRUNG * self.arm * a - self.stiffness * angle - self.damping * rate
            ) / self.inertia

        mid_w = w + 0.5 * dt * angular_accel(q, w, a0)
        return q + dt * mid_w, w + dt * angular_accel(q + 0.5 * dt * w, mid_w, 0.5 * (a0 + a1))


ROLL = Mode(380, 0.39, 61000, 4260)
PITCH = Mode(1450, 0.44, 159000, 14100)


def _inputs(s):
    _, front, rx, ry = d._forces(s)
    # Body acceleration, *not* the derivatives of rotating-frame velocities.
    right = (front * cos(s.steer) + ry) / d.MASS
    forward = (rx - front * sin(s.steer)) / d.MASS
    # Free front wheel rolls along its steered axis. The rear is driven.
    vf = s.u * cos(s.steer) + (s.v + d.HALF_BASE * s.r) * sin(s.steer)
    slip = hypot(s.rim - s.u, s.v - d.HALF_BASE * s.r)
    return right, forward, vf, s.rim, slip


@lru_cache(maxsize=2)
def _history(hz):
    states = d._history(hz)
    ay, ax, vf, vr, slip = _inputs(states[0])
    roll, pitch = ROLL.rest(ay), PITCH.rest(ax)
    front = rear = 0.0
    result = [(roll[0], pitch[0], front, rear, slip)]
    for s in states[1:]:
        y, x, f, r, slip = _inputs(s)
        roll = ROLL.step(roll, ay, y, 1 / hz)
        pitch = PITCH.step(pitch, ax, x, 1 / hz)
        front += (vf + f) / (2 * hz * RADIUS)
        rear += (vr + r) / (2 * hz * RADIUS)
        result.append((roll[0], pitch[0], front, rear, slip))
        ay, ax, vf, vr = y, x, f, r
    return tuple(result)


def sample(t: float) -> dict:
    """Radians, right side up, nose up, positive forward spin. Slip magnitude in m/s."""
    pose = d.sample(t)
    history = _history(d.HZ)
    index = t * d.HZ + round(1.6 * d.HZ)
    i = min(int(index), len(history) - 2)
    roll, pitch, front, rear, slip = (
        a + (b - a) * (index - i) for a, b in zip(history[i], history[i + 1])
    )
    pose.update(roll=roll, pitch=pitch, front_spin=front, rear_spin=rear, slip_speed=slip)
    return pose
