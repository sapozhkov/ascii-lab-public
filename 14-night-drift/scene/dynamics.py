"""Single-track dynamics and combined slip. Clockwise yaw from world +Y."""

from functools import lru_cache
from math import atan2, cos, hypot, radians, sin, tan
from typing import NamedTuple

MASS, IZ, HALF_BASE = 1250.0, 1820.0, 2.425 / 2
LIMIT, STIFFNESS = 0.60 * MASS * 9.81 / 2, 78000.0
HZ = 500


class State(NamedTuple):
    x: float
    y: float
    yaw: float
    u: float  # forward speed in body axes
    v: float  # rightward speed in body axes
    r: float  # yaw rate
    steer: float
    rim: float  # rear rolling speed R * omega
    drive: float  # rear axle torque / R


def _brush(longitudinal, lateral):
    slip = hypot(longitudinal, lateral)
    if not slip:
        return 0.0, 0.0
    scale = LIMIT * (1 - max(0, 1 - STIFFNESS * slip / (3 * LIMIT)) ** 3) / slip
    return scale * longitudinal, scale * lateral


def _forces(s):
    front_dir = atan2(s.v + HALF_BASE * s.r, s.u)
    _, front = _brush(0, tan(s.steer - front_dir))
    rear_x, rear_y = _brush((s.rim - s.u) / s.rim, (HALF_BASE * s.r - s.v) / s.rim)
    return front_dir, front, rear_x, rear_y


def _equilibrium():
    # Equal lateral forces in body axes cancel the yaw moment. The resultant
    # is normal to velocity. Solve for the steering angle at rear saturation.
    beta = radians(35)
    u, v = 9.65 * cos(beta), -9.65 * sin(beta)
    low, high = -beta, 0.0
    for _ in range(55):
        steer = (low + high) / 2
        ratio = 2 * tan(beta) + tan(steer)  # rear Fx / Fy
        lateral = LIMIT / hypot(1, ratio)
        r = 2 * lateral / (MASS * u)
        rim = u + ratio * (HALF_BASE * r - v)
        state = State(0, 0, beta, u, v, r, steer, rim, lateral * ratio)
        if _forces(state)[1] * cos(steer) > lateral:
            high = steer
        else:
            low = steer
    return state


def _rates(s, drive_target):
    front_dir, front, rear_x, rear_y = _forces(s)
    fx = rear_x - front * sin(s.steer)
    front_y = front * cos(s.steer)
    beta = atan2(-s.v, s.u)
    target = front_dir + 0.18 * beta - 0.18 * s.r
    return State(
        s.u * sin(s.yaw) + s.v * cos(s.yaw),
        s.u * cos(s.yaw) - s.v * sin(s.yaw),
        s.r,
        fx / MASS + s.r * s.v,
        (front_y + rear_y) / MASS - s.r * s.u,
        HALF_BASE * (front_y - rear_y) / IZ,
        max(-1.4, min(1.4, (target - s.steer) / 0.05)),
        (s.drive - rear_x) / 55.0,
        (drive_target - s.drive) / 0.14,
    )


def _advance(s, rates, dt):
    return State(*(a + b * dt for a, b in zip(s, rates)))


# Hold time, steering time constant and feedback gains used in the opening shot.
GAINS = (
    0.26,
    0.06755228405256491,
    2.100378625034308,
    0.2640867454879768,
    0.18694582762108963,
    0.0996406076894068,
)


def other_hand(s):
    return s._replace(x=-s.x, yaw=-s.yaw, v=-s.v, r=-s.r, steer=-s.steer)


initial = other_hand(_equilibrium())


@lru_cache(None)
def _history(hz=HZ):
    from . import controller

    # Integrate the actual left turn. Positive longitudinal speed, torque and
    # wheel spin retain their signs. Only the steering law uses bend-local axes.
    s = initial
    radius = hypot(s.u, s.v) / s.r
    hist = []
    for i in range(-round(1.6 * hz), 0):
        a = s.r * i / hz
        hist.append(s._replace(x=radius * (1.0 - cos(a)), y=radius * sin(a), yaw=s.yaw + a))
    hist.append(s)
    t0 = None
    hold = None

    def deriv(q, t):
        # Evaluate the driver relative to the inside of the bend. Convert rates back to world axes.
        latch = None if hold is None else -hold
        return other_hand(controller.change(other_hand(q), t, latch, GAINS))

    for j in range(round(2.55 * hz)):
        if hold is None and controller.slip(s) > -radians(12):
            hold = s.steer
            t0 = j / hz
        elapsed = j / hz - (t0 or 0)
        mid = _advance(s, deriv(s, elapsed), 0.5 / hz)
        s = _advance(s, deriv(mid, elapsed + 0.5 / hz), 1.0 / hz)
        hist.append(s)
    return tuple(hist)


def sample(t: float) -> dict:
    """Centre position, body angle, velocity direction, front steer and speed."""
    if not -1.6 <= t <= 2.2:
        raise ValueError("drift sample outside [-1.6, 2.2] seconds")
    states = _history()
    index = t * HZ + round(1.6 * HZ)
    i = min(int(index), len(states) - 2)
    s = State(*(a + (b - a) * (index - i) for a, b in zip(states[i], states[i + 1])))
    return dict(
        x=s.x,
        y=s.y,
        yaw=s.yaw,
        heading=s.yaw + atan2(s.v, s.u),
        steer=s.steer,
        speed=hypot(s.u, s.v),
    )
