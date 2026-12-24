"""FD coupe for the rear chase camera, shots 3.1 and 3.2.

Local metres, +x driver's right, +y forward, road at z=0. Mazda Rotary
Press Information 2017, p.32 gives 2.425 m wheelbase and 1.46 m track.
Panel sections and reflected strips were fitted by eye.
"""

from math import cos, sin, pi

import cv2
import numpy as np

WHEELS = np.array([(x, y, 0.32) for y in (1.2125, -1.2125) for x in (-0.73, 0.73)])
LAMPS = np.array([(x, -2.12 + 0.13 * x * x, 0.625) for x in (-0.622, -0.412, 0.412, 0.622)])
INK = (4, 6, 12)
BLUE = (96, 171, 215)
SUN = (255, 232, 159)
GOLD = (245, 161, 27)
OCHRE = (142, 74, 7)
CIRCLE = np.arange(48) * (2 * pi / 48)


class _Paint:
    """Batch project the contours. Paint in occlusion order for a rear view."""

    def __init__(self, project):
        self.project = project
        self.paths = []
        self.styles = []

    def __call__(self, color, points, line=0):
        self.paths.append(points)
        self.styles.append((color, len(points), line))

    def ribbon(self, color, a, b):
        # Quads prevent folds at the crest from cutting holes in the panel.
        for i in range(1, len(a)):
            self(color, [a[i - 1], a[i], b[i], b[i - 1]])

    def finish(self, img):
        xyz = np.concatenate(self.paths)
        projected = self.project(xyz)
        pole = self.project(np.array([[0.0, 0, 1], [0.0, 0, 0]]))[:, :2]
        scale = np.linalg.norm(pole[1] - pole[0])
        xy = np.rint(projected[:, :2] * 16).astype(np.int32)
        start = 0
        for color, n, width in self.styles:
            path = xy[start : start + n]
            start += n
            if color is None:
                # Only restore the region around the wheel, in case the tire
                # projects onto a nearer body panel at a grazing camera angle.
                if width:
                    x, y, w, h = cv2.boundingRect(path // 16)
                    x0, y0 = max(0, x - 6), max(0, y - 6)
                    region = np.s_[y0 : max(0, y + h + 6), x0 : max(0, x + w + 6)]
                    before = img[region].copy()
                elif before.size:
                    mask = np.zeros(before.shape[:2], np.uint8)
                    cv2.fillPoly(mask, [path - (x0 * 16, y0 * 16)], 255, shift=4)
                    cv2.copyTo(before, cv2.bitwise_not(mask), img[region])
            elif width:
                cv2.polylines(
                    img, [path], False, color, max(1, round(width * scale)), cv2.LINE_AA, 4
                )
            else:
                cv2.fillPoly(img, [path], color, cv2.LINE_AA, 4)


# Stations along the sill. The two crests over the axles are higher than
# the middle of the hood. Keep the wheel openings below their own crests.
_Y = [-2.04, -1.89, -1.61, -1.25, -0.98, -0.6, 0, 0.55, 0.92, 1.19, 1.5, 1.82, 2.05, 2.145]
_X = [0.74, 0.823, 0.86, 0.88, 0.874, 0.85, 0.842, 0.847, 0.866, 0.88, 0.865, 0.82, 0.71, 0.51]
_Z = [
    0.765,
    0.796,
    0.81,
    0.817,
    0.799,
    0.773,
    0.755,
    0.75,
    0.744,
    0.74,
    0.712,
    0.647,
    0.539,
    0.445,
]


def _side(y, z, offset=0):
    return np.interp(y, _Y, _X) + offset, y, z


def _body(p):
    p(
        OCHRE,
        [
            (0.55, 1.3, 0.65),
            (0.826, 1.61, 0.61),
            (0.781, 1.938, 0.484),
            (0.776, 1.94, 0.172),
            (0.78, 1.51, 0.151),
        ],
    )
    for side in (-1, 1):

        def rail(f, drop):
            return [(side * f * x, y, z - drop) for x, y, z in zip(_X, _Y, _Z)]

        prev = rail(0, 0.044)
        for f, drop, color in [
            (0.48, 0.035, (172, 95, 9)),
            (0.65, 0.022, (199, 115, 14)),
            (0.75, 0.009, GOLD),
            (0.82, 0.002, (235, 146, 17)),
            (0.9, 0, (255, 201, 76)),
            (0.964, 0.022, GOLD),
            (1, 0.07, (219, 130, 10)),
        ]:
            edge = rail(f, drop)
            p.ribbon(color, prev, edge)
            prev = edge
        p(SUN if side == 1 else BLUE, rail(0.87, 0), 0.012)
        p((122, 66, 8), rail(0.65, 0.024)[7:], 0.009)

    # Sculpted flank, rocker panel and the scoop aft of the front wheel.
    prev = rail(1, 0.07)
    for fraction, bulge, color in [
        (0.09, 0.003, GOLD),
        (0.21, 0.006, (219, 132, 10)),
        (0.37, 0.002, (194, 110, 10)),
        (0.57, -0.009, (153, 81, 5)),
        (0.76, -0.022, (119, 60, 6)),
        (0.83, -0.026, (92, 43, 5)),
        (0.91, 0.006, (208, 115, 9)),
        (0.96, 0.012, (144, 78, 7)),
        (1, 0.01, (34, 22, 19)),
    ]:
        edge = [
            (
                x + bulge,
                y,
                (z - 0.07) * (1 - fraction) + (0.121 + 0.052 * abs(y / 2) ** 4) * fraction,
            )
            for x, y, z in zip(_X, _Y, _Z)
        ]
        p.ribbon(color, prev, edge)
        prev = edge
    p(SUN, rail(0.967, 0.028)[1:-2], 0.012)
    p((255, 204, 92), rail(1, 0.111)[2:-2], 0.008)
    p(
        (65, 31, 4),
        [
            _side(y, z)
            for y, z in [
                (-0.87, 0.735),
                (-0.771, 0.63),
                (-0.65, 0.31),
                (-0.565, 0.236),
                (0.437, 0.23),
                (0.49, 0.29),
                (0.535, 0.59),
                (0.476, 0.714),
            ]
        ],
        0.007,
    )
    p(
        (30, 16, 7),
        [_side(y, z) for y, z in [(0.47, 0.235), (0.62, 0.26), (0.712, 0.43), (0.531, 0.402)]],
    )
    p((255, 190, 66), [_side(0.49, 0.226), _side(0.636, 0.25), _side(0.71, 0.41)], 0.012)
    p((66, 34, 6), [_side(-0.605, 0.632), _side(-0.458, 0.63)], 0.034)
    p(GOLD, [_side(-0.6, 0.646), _side(-0.462, 0.641)], 0.018)
    p((255, 105, 4), [_side(0.66, 0.574), _side(0.759, 0.573)], 0.027)


def _wheel(p, center, angle, spin):
    x, y, z = center
    s, c = sin(angle), cos(angle)

    def ring(offset, r, t=CIRCLE):
        t = np.asarray(t)
        return np.column_stack(
            (
                x + offset * c + r * s * np.sin(t),
                y - offset * s + r * c * np.sin(t),
                z + r * np.cos(t),
            )
        )

    # Work out which rim is facing the camera, even under opposite lock.
    face = p.project(ring(0.12, 0.27, [0, pi / 2, pi]))[:, :2]
    u, v = face[1] - face[0], face[2] - face[0]
    outside = u[0] * v[1] - u[1] * v[0] > 0
    d = 1 if outside else -1
    left, right = ring(-0.127, 0.32), ring(0.127, 0.32)
    p(INK, ring(-d * 0.127, 0.32))
    quads = np.stack(
        [left, right, np.roll(right, -1, axis=0), np.roll(left, -1, axis=0)], axis=1
    )
    depths = p.project(quads.mean(axis=1))[:, 2]
    for i in depths.argsort()[::-1]:
        tone = int(34 * max(0, cos(CIRCLE[i] + 0.96)))
        p((9 + tone, 13 + tone, 19 + tone), quads[i])
    if abs(angle) > 0.02:
        grooves = np.arange(30) * pi / 15 + spin
        depth = p.project(ring(0, 0.32, grooves - 0.08))[:, 2]
        for t in grooves[depth < depth.mean()]:
            for sign in [-1, 1]:
                p(
                    INK,
                    ring(np.array([0, 0.058, 0.12]) * sign, 0.32, [t, t - 0.08, t - 0.17]),
                    0.012,
                )
    p((8, 8, 13), ring(d * 0.127, 0.32))
    if not outside:
        return
    for r, color in [(0.268, (62, 44, 29)), (0.253, GOLD), (0.24, (74, 43, 11)), (0.216, INK)]:
        p(color, ring(0.128, r))
    p(SUN, ring(0.128, 0.25, CIRCLE[:13]), 0.012)
    for t in np.arange(7) * 2 * pi / 7 + spin:
        p((227, 134, 28), ring(0.13, np.array([0.02, 0.145]), [t, t]), 0.026)
        for sign in (-1, 1):
            p((255, 185, 60), ring(0.13, np.array([0.123, 0.221]), [t, t + sign * 0.2]), 0.014)
    p((171, 85, 8), ring(0.13, 0.059))
    p(INK, ring(0.131, 0.032))


def _arch(p, center, steer, spin):
    _, y, z = center

    def lip(r):
        return [
            _side(y + r * sin(t), z + r * cos(t), 0.007) for t in np.linspace(-1.87, 1.87, 33)
        ]

    p(INK, lip(0.35) + [_side(y + 0.33, 0.12), _side(y - 0.33, 0.12)])
    p((87, 48, 9), lip(0.359), 0.024)
    p((255, 195, 75), lip(0.368)[3:-4], 0.014)
    p(SUN, lip(0.37)[9:16], 0.012)
    # Under countersteer the aft shoulder is outside the wheel arch.
    # Reveal this part as the contact patch swings around the kingpin.
    cut = lip(0.35)
    flare = max(0, -0.70 * sin(steer) - 0.016)
    cut = [(x - flare * max(0, (y - yp) / 0.35), yp, zp) for x, yp, zp in cut]
    cut.extend(
        [
            (0.86, y + 0.35, 0.128),
            (1.16, y + 0.5, 0.128),
            (1.16, y + 0.5, -0.25),
            (0.26, y - 0.53, -0.25),
            (0.26, y - 0.53, 0.128),
            (0.86 - flare, y - 0.35, 0.128),
        ]
    )
    p(
        None,
        [(x, y + dy, h) for x in (0.26, 1.16) for dy in (-0.53, 0.53) for h in (-0.25, 0.77)],
        1,
    )
    _wheel(p, center, steer, spin)
    p(None, cut)


def _cabin(p):
    # Pop-up headlamps. From behind we see black shells and a small lit edge.
    for sign in (-1, 1):
        foot = np.array([[sign * x, 1.46, 0.68] for x in (0.41, 0.695)])
        top = foot + [0, 0.124, 0.212]
        p(INK, [foot[1], top[1], foot[1] + [0, 0.25, -0.038]])
        p(INK, [*foot, *top[::-1]])
        p((36, 48, 64), [foot[0], top[0], top[1], (sign * 0.604, 1.53, 0.78)])
        p(BLUE, top, 0.012)
        p((255, 217, 119), [top[1], foot[1] + [0, 0.25, -0.038]], 0.021)
    # Loft a fastback from the hatch lip through the roof to the windshield.
    stations = [
        (-1.69, 0.672, 0.814),
        (-1.45, 0.659, 0.92),
        (-1.08, 0.63, 1.101),
        (-0.857, 0.61, 1.184),
        (-0.673, 0.602, 1.221),
        (-0.44, 0.592, 1.23),
        (-0.223, 0.589, 1.2),
        (-0.104, 0.607, 1.146),
        (0.597, 0.741, 0.748),
    ]

    def edge(sign, inset=0):
        return [(sign * (x - inset), y, z - 0.031) for y, x, z in stations]

    sill = [(0.773, 0.597, 0.737), (0.794, -0.732, 0.762), (0.753, -1.69, 0.777)]
    p((197, 105, 7), edge(1) + sill)
    p(
        (219, 132, 12),
        [
            edge(1)[0],
            edge(1)[1],
            edge(1)[2],
            (0.68, -0.88, 1.035),
            (0.745, -0.974, 0.821),
            (0.767, -1.389, 0.777),
        ],
    )
    p((255, 192, 77), [sill[1], sill[2]], 0.017)
    p.ribbon((244, 154, 23), edge(-1), edge(1))
    p.ribbon((198, 115, 10), edge(-1, 0.125), edge(1, 0.125))
    p(BLUE, edge(-1)[:6], 0.018)
    p(SUN, edge(1), 0.019)

    pane = [
        (0.724, -0.899, 0.874),
        (0.673, -0.858, 1.03),
        (0.638, -0.743, 1.13),
        (0.616, -0.58, 1.176),
        (0.613, -0.28, 1.145),
        (0.634, -0.14, 1.099),
        (0.738, 0.44, 0.795),
        (0.754, 0.36, 0.769),
        (0.77, -0.689, 0.779),
        (0.752, -0.818, 0.811),
    ]
    p(INK, pane)
    p((22, 36, 52), pane[:7])
    p((47, 72, 94), pane[2:6], 0.019)
    p(INK, [(0.65, -0.715, 1.114), (0.76, -0.665, 0.78)], 0.04)
    p(SUN, [pane[-2], pane[-3]], 0.011)
    # Convex rear glass and a narrow cool glint along the curved seal.
    glass = [
        (0.57, -1.606, 0.836),
        (0.626, -1.49, 0.902),
        (0.613, -1.101, 1.09),
        (0.583, -0.896, 1.163),
        (0.49, -0.824, 1.191),
        (0, -0.795, 1.207),
    ]
    back = glass + [(-x, y, z) for x, y, z in glass[-2::-1]] + [(0, -1.679, 0.833)]
    p((7, 13, 23), back)
    p((19, 35, 54), back[1:10])
    p((42, 68, 93), [back[2], back[3], (0.25, -1.155, 1.081), (-0.13, -1.532, 0.901)])
    p(BLUE, back[5:11], 0.012)
    p((255, 206, 105), back[:5], 0.011)
    p(INK, [(0.77, 0.303, 0.76), (0.922, 0.271, 0.838)], 0.05)
    mirror = [
        (0.842, 0.265, 0.78),
        (0.825, 0.261, 0.892),
        (0.929, 0.244, 0.892),
        (0.982, 0.232, 0.86),
        (0.958, 0.22, 0.789),
    ]
    p(INK, mirror)
    p(GOLD, mirror[1:4], 0.023)


def _tail(p):
    def strip(w, z, offset):
        return [
            (x, -2.12 + 0.13 * x * x + offset, z - 0.024 * x * x)
            for x in np.linspace(-w, w, 25)
        ]

    prev = strip(0.74, 0.765, 0.014)
    for w, z, offset, color in [
        (0.776, 0.71, 0.01, (185, 95, 9)),
        (0.77, 0.494, 0.002, (103, 46, 6)),
        (0.798, 0.427, -0.024, (199, 108, 14)),
        (0.8, 0.386, -0.027, (145, 69, 6)),
        (0.783, 0.242, -0.004, (84, 36, 4)),
        (0.713, 0.155, 0.044, (43, 24, 14)),
    ]:
        edge = strip(w, z, offset)
        p(color, prev + edge[::-1])
        prev = edge
    p((243, 163, 55), strip(0.78, 0.422, -0.022), 0.01)
    p(INK, strip(0.26, 0.345, -0.04) + strip(0.234, 0.17, -0.035)[::-1])
    p((68, 44, 22), strip(0.218, 0.311, -0.045) + strip(0.218, 0.2, -0.045)[::-1])
    p(
        (24, 11, 14),
        strip(0.707, 0.739, 0)
        + [(0.785, -2.026, 0.672), (0.799, -2.016, 0.559)]
        + strip(0.703, 0.515, 0)[::-1]
        + [(-0.799, -2.016, 0.559), (-0.785, -2.026, 0.672)],
    )
    p((96, 52, 46), strip(0.695, 0.724, 0), 0.012)

    def disc(x, y, z, r):
        return np.column_stack(
            (x + r * np.sin(CIRCLE), y + 0.26 * x * r * np.sin(CIRCLE), z + r * np.cos(CIRCLE))
        )

    for x in (-0.557, 0.557):
        p((119, 102, 82), disc(x, -2.102, 0.173, 0.082))
        p(INK, disc(x, -2.102, 0.173, 0.069))
    for x, y, z in LAMPS:
        for r, color in [
            (0.107, (90, 4, 2)),
            (0.092, (231, 6, 0)),
            (0.076, (255, 52, 13)),
            (0.062, (255, 210, 119)),
            (0.048, (255, 19, 0)),
            (0.028, (255, 90, 24)),
        ]:
            p(color, disc(x, y, z, r))

    # Hollow wing with two swept pedestals.
    for s in [-1, 1]:
        foot = [
            (s * 0.528, -1.944, 0.76),
            (s * 0.737, -1.959, 0.764),
            (s * 0.746, -2.093, 0.889),
            (s * 0.607, -2.093, 0.889),
        ]
        p(OCHRE, foot)
        p(GOLD, [foot[1], (s * 0.712, -1.801, 0.783), (s * 0.725, -1.95, 0.887), foot[2]])
    p((130, 65, 6), strip(0.759, 0.84, -0.009) + strip(0.76, 0.901, -0.006)[::-1])
    p(GOLD, strip(0.76, 0.901, -0.006) + strip(0.711, 0.889, 0.168)[::-1])
    p(SUN, strip(0.739, 0.903, -0.006), 0.015)
