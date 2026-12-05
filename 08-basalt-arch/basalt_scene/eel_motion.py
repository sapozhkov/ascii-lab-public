"""Length-preserving axial motion of the moray at the basalt opening."""

import numpy as np


FPS = 24
FIRST, PEAK, RETREAT, HIDDEN = 136, 158, 162, 195
LENGTH = 3.12
RADIUS = np.array([.19, .21, .24, .26, .282, .28, .29, .281, .239, .211, .245, .206, .096])
ARC = np.linspace(-LENGTH, 0.0, 19)
RADII = np.interp(ARC, np.linspace(-LENGTH, 0.0, len(RADIUS)), RADIUS).astype(np.float32)
LIP = np.array([-.72, -.035, -.40])


def ease(start, end, value):
    u = np.clip((value - start) / (end - start), 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def axial_travel():
    """Integrate the change in swimming force and drag along the opening."""
    substeps = 8
    dt = 1 / (FPS * substeps)
    frames = np.arange((HIDDEN - FIRST + 1) * substeps) / substeps + FIRST
    emerge = ease(FIRST, FIRST + 4, frames) * (1 - ease(PEAK - 4, PEAK, frames))
    retreat = ease(RETREAT, RETREAT + 6, frames)
    thrust = 55.0 * emerge - 38.0 * retreat
    travel = np.empty((len(frames), 2))
    s, speed = -.50, 0.0
    for i, force in enumerate(thrust):
        travel[i] = s, speed
        drag = (2.4 + 2.8 * abs(speed)) * speed
        speed += dt * (force - drag)
        s += dt * speed
    return travel[::substeps]


TRAVEL = axial_travel()


def directions(s, material, frame, speed):
    """Tangents along the crevice, with one bend travelling toward the head."""
    # The rock guides the body beside the lip. Outside, the neck lengthens
    # along a wide arc and the head keeps a shallow pitch during the retreat.
    outside = ease(.20, 2.95, s)
    yaw = -.22 + .97 * outside
    pitch = .30 + .65 * ease(.53, 1.43, s) - .93 * ease(1.55, 3.11, s)

    # Backward motion drives a rear-to-front curvature wave. Its amplitude
    # falls inside the crevice and at the more rigid muzzle.
    envelope = ease(.0, .80, s) * (1 - .60 * ease(-.52, -.03, material))
    active = ease(0.0, 2.9, abs(speed))
    phase = (2 * np.pi / 2.45) * (material - 2.30 * (frame - RETREAT) / FPS)
    yaw += envelope * (.11 + .34 * active) * np.sin(phase + .7)
    pitch += envelope * (.09 + .29 * active) * np.sin(phase)
    c = np.cos(pitch)
    return np.column_stack((c * np.cos(yaw), c * np.sin(yaw), np.sin(pitch)))


def centerline(frame, burrow):
    if not FIRST <= frame < HIDDEN:
        return None
    extension, speed = TRAVEL[frame - FIRST]
    s = ARC + extension
    sample_s = (s[:-1] + s[1:]) / 2
    segments = directions(sample_s, sample_s - extension, frame, speed) * np.diff(ARC)[:, None]
    points = np.vstack((np.zeros(3), np.cumsum(segments, axis=0)))

    # The body slides through a fixed point on the lip. Determine the missing
    # arc from that point to the nearest joint, including when hidden.
    joint = int(np.argmin(np.abs(s)))
    steps = 16
    ds = s[joint] / steps
    mouth_arc = (np.arange(steps) + .5) * ds
    offset = ds * directions(mouth_arc, mouth_arc - extension, frame, speed).sum(axis=0)
    points += burrow + LIP + offset - points[joint]
    return points.astype(np.float32), RADII
