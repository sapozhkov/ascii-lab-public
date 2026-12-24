"""RX-7 chase view: the approved sections of coupe, with sprung panels and wet paint.

Lighting follows the two-lobe idea in Filament, Clear coat, in display
space. The visible flank changes as the camera crosses the centreline. A proxy plane per
panel recovers local coordinates for smooth normals across the sections.
"""

from math import sin, cos

import cv2
import numpy as np

from . import coupe

WHEELS = coupe.WHEELS
LAMPS = coupe.LAMPS
PIVOT = np.array([0.0, 0.0, 0.32])
HOOD, FLANK, BACK, ROOF, HATCH, SIDE, PILLAR, WING = range(1, 9)


def _rotation(s):
    cr, sr = cos(s["roll"]), sin(s["roll"])
    cp, sp = cos(s["pitch"]), sin(s["pitch"])
    return np.array([[cr, 0, -sr], [-sp * sr, cp, -sp * cr], [cp * sr, sp, cp * cr]])


def sprung(points, s):
    """Positive roll lifts the right sill, positive pitch lifts the nose."""
    return np.einsum("ij,kj->ik", np.asarray(points) - PIVOT, _rotation(s)) + PIVOT


def _unit(x, y, z):
    m = 1 / np.sqrt(x * x + y * y + z * z + 1.0e-10)
    return x * m, y * m, z * m


def _gauss(x):
    return np.exp(-x * x)


def _surface(mat, u, v):
    """Return position and smooth local normal in the unrolled car."""
    if mat in (FLANK, SIDE, PILLAR):
        y, z = u, v
        if mat == FLANK:
            crest = (
                0.753
                - 0.021 * y
                + 0.042 * _gauss((abs(y) - 1.24) * 3)
                - 0.23 * np.clip(y - 1.61, 0, None)
            )
            t = crest - z
            dx = (
                0.11 * np.sin(4 * y)
                + 0.55 * np.clip(y - 1.42, 0, None)
                - np.clip(-1.68 - y, 0, None)
            )
            dz = (
                0.83 * _gauss((t - 0.058) * 13)
                + 0.19
                - 0.63 * t
                + 0.46 * _gauss((t - 0.52) * 32)
            )
            return 0.86, y, z, _unit(1, dx, dz)
        return (
            0.76 - (z - 0.77) * 0.37,
            y,
            z,
            _unit(1, 0.55 * (y + 0.27), 0.33 + 0.44 * (z - 0.78)),
        )
    if mat == BACK:
        x, z = u, v
        return (
            x,
            -2.12 + 0.13 * x * x,
            z,
            _unit(
                0.36 * x + 0.62 * x**7, -1, 0.86 * _gauss((z - 0.451) * 29) + 1.72 * (z - 0.387)
            ),
        )
    x, y = u, v
    if mat == HATCH:
        return (
            x,
            y,
            0.86 + 0.45 * (1.6 + y),
            _unit(0.83 * x + 0.64 * x**3, -0.43 + 0.34 * (1.24 + y) - 0.21 * x * x, 1),
        )
    if mat == ROOF:
        return x, y, 1.22, _unit(0.44 * x + 4 * x**5, 0.71 * (y + 0.52), 1)
    if mat == WING:
        return x, y, 0.89, _unit(0.24 * x, -0.24 + 4 * (y + 2.06), 1)
    return (
        x,
        y,
        0.75,
        _unit(
            0.15 * x + np.sign(x) * 1.3 * _gauss((abs(x) - 0.825) * 15),
            0.094 * np.sin(3 * y) + 0.45 * np.clip(y - 1.5, 0, None),
            1,
        ),
    )


def _forest():
    # Angular sky visibility, periodic across the rear seam. Large gaps
    # are cut by fine branches so reflections do not resemble pinstripes.
    rng = np.random.default_rng(92)
    field = np.zeros((256, 1024), np.float32)
    for w, h, gain in [(57, 7, 0.65), (170, 21, 0.4), (421, 84, 0.28)]:
        layer = rng.uniform(-1, 1, (h, w)).astype(np.float32)
        layer = np.pad(layer, ((0, 0), (1, 1)), mode="wrap")
        edge = round(1024 / w)
        field += (
            gain
            * cv2.resize(layer, (1024 + 2 * edge, 256), interpolation=cv2.INTER_CUBIC)[
                :, edge:-edge
            ]
        )
    return np.clip(0.26 + field, 0, 1.3)


_FOREST = _forest()


def _treeline(angle, elevation):
    # Pad to a compact image shape for OpenCV's remap size limit.
    n = len(angle)

    def grid(values):
        return np.pad(np.float32(values), (0, (-n) % 512)).reshape(-1, 512)

    return cv2.remap(
        _FOREST,
        grid(angle * (1024 / (2 * np.pi))),
        grid(127 + 126 * elevation),
        cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_WRAP,
    ).ravel()[:n]


def _shade(mat, u, v, lamp, eye, s, rotation):
    x, y, z, (nx, ny, nz) = _surface(mat, u, v)
    vx, vy, vz = _unit(eye[0] - x, eye[1] - y, eye[2] - z)
    nv = np.maximum(0.015, nx * vx + ny * vy + nz * vz)
    coat = direct = 0.0
    for point in lamp:
        lx, ly, lz = point[0] - x, point[1] - y, point[2] - z
        reach = 53 / (26 + lx * lx + ly * ly + lz * lz)
        lx, ly, lz = _unit(lx, ly, lz)
        hx, hy, hz = _unit(vx + lx, vy + ly, vz + lz)
        nl = np.maximum(0, nx * lx + ny * ly + nz * lz)
        nh = np.clip(nx * hx + ny * hy + nz * hz, 0, 1)
        # Broad flake response and the much narrower reflection in the top coat.
        coat += reach * nl * (95 / (1 + 26 * (1 - nh)) ** 2 + 420 / (1 + 440 * (1 - nh)) ** 2)
        direct += reach * nl
    # Reflected view in world axes: the treeline stays on the road as
    # the car yaws and pitches. Blue sky through gaps between trunks.
    rx, ry, rz = 2 * nv * nx - vx, 2 * nv * ny - vy, 2 * nv * nz - vz
    ax = rotation[0, 0] * rx + rotation[0, 2] * rz
    ay = rotation[1, 0] * rx + rotation[1, 1] * ry + rotation[1, 2] * rz
    az = rotation[2, 0] * rx + rotation[2, 1] * ry + rotation[2, 2] * rz
    a = np.arctan2(ax, ay) + s["yaw"]
    gaps = _treeline(a, az)
    sky = (0.23 + gaps) * _gauss((az - 0.34) * 2.8) + 0.14 * np.maximum(0, az)
    rail = _gauss((az - 0.025) * 49) * (0.27 + 0.73 * gaps)
    fresnel = 0.14 + 0.86 * (1 - nv) ** 4
    # Beads stay fixed on the panel. Their glints change with incidence.
    pattern = np.sin(np.floor(u * 145) * 31.7 + np.floor(v * 145) * 71.31) * 1345.31
    beads = np.clip(((pattern - np.floor(pattern)) - 0.976) * 44, 0, 1)
    wet = beads * (43 + 98 * direct)
    cool = (sky * 97 + rail * 145) * (0.35 + fresnel)
    if mat in (SIDE, HATCH):
        cool *= 1.56
        coat *= 1.23
        r = 4 + 0.34 * cool
        g = 8 + 0.69 * cool
        b = 14 + cool
    else:
        ambient = 0.47 + 0.28 * nz + 0.14 * sky
        light = ambient + 0.54 * direct
        if mat == BACK:
            light *= 0.57 + 0.38 * np.clip((z - 0.17) * 3.7, 0, 1)
            light *= 1 - 0.35 * _gauss((z - 0.748) * 30)
        if mat == FLANK:
            light *= 0.55 + 0.46 * np.clip((z - 0.13) * 2.23, 0, 1)
            light *= 1 - 0.35 * _gauss((np.hypot(abs(y) - 1.2125, z - 0.32) - 0.35) * 20)
        if mat == WING:
            light *= 0.92
        r = 213 * light + 0.44 * cool
        g = 139 * light**1.28 + 0.72 * cool
        b = 10 * light + cool
        if mat == BACK:
            spill = 61 * _gauss((abs(x) - 0.514) * 4.3) * _gauss((z - 0.535) * 7)
            r += spill
            g += 0.14 * spill
    return (
        np.stack(
            (r + coat + wet, g + 0.84 * coat + 0.85 * wet, b + 0.59 * coat + 0.72 * wet), -1
        )
        .clip(0, 255)
        .astype("uint8")
    )


# A basis for each screen-to-panel homography, metres.
PLANES = {
    HOOD: ((0, 0, 0.73), (1, 0, 0), (0, 1, 0)),
    FLANK: ((0.856, 0, 0), (0, 1, 0), (0, 0, 1)),
    BACK: ((0, -2.087, 0), (1, 0, 0), (0, 0, 1)),
    ROOF: ((0, 0, 1.207), (1, 0, 0), (0, 1, 0)),
    HATCH: ((0, 0, 1.58), (1, 0, 0), (0, 1, 0.45)),
    SIDE: ((1.047, 0, 0), (0, 1, 0), (-0.37, 0, 1)),
    WING: ((0, 0, 0.88), (1, 0, 0), (0, 1, 0)),
}
PLANES[PILLAR] = PLANES[SIDE]
UV = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])


class _Painter:
    def __init__(self, img, project, s, lamp, eye):
        self.img = img
        self.mask = np.zeros(img.shape[:2], np.uint8)
        self.project = project
        self.s = s
        self.rotation = _rotation(s)
        # Move the lamp and camera into the frame of the sprung body.
        self.lamp = ((np.atleast_2d(lamp) - PIVOT) @ self.rotation + PIVOT).astype(np.float32)
        self.eye = ((np.asarray(eye) - PIVOT) @ self.rotation + PIVOT).astype(np.float32)
        self.scale = np.linalg.norm(
            np.diff(project(np.array([[0.0, 0, 0], [0.0, 0, 1]]))[:, :2], axis=0)
        )
        self.part = 0
        self.clipping = False

    def screen(self, pts):
        return self.project(sprung(pts, self.s))[:, :2]

    def ribbon(self, color, a, b):
        part = self.part
        if part == HOOD and b[0][0] > 0.66 and b[0][2] < 0.693:
            self.part = FLANK
        for j in range(1, len(a)):
            self(color, [a[j - 1], a[j], b[j], b[j - 1]])
        self.part = part

    def __call__(self, color, pts, line=0):
        if color is None:
            self.clipping = bool(line)
            if not line:
                self.wheel(pts)
            return
        if self.clipping:
            return
        xy = np.rint(self.screen(pts) * 16).astype(np.int32)
        part = self.part
        if line:
            if color in (
                coupe.SUN,
                coupe.BLUE,
                (255, 204, 92),
                (255, 192, 77),
                (243, 163, 55),
                (255, 206, 105),
            ):
                return
            if color == (255, 195, 75):
                # Narrow wet edge of the lip faces up. Let the lamp travel
                # along the arch rather than drawing one white semicircle.
                positions = np.asarray(pts)
                dirs = self.lamp[:, None] - positions
                yz = positions[:, 1:] - [self.axle[0][1], 0.32]
                d = np.linalg.norm(dirs, axis=2)
                source = np.maximum(0, (dirs[:, :, 1:] * yz).sum(2) / (0.37 * d))
                levels = np.clip(np.sum(source * 53 / (26 + d * d), axis=0), 0, 1)
                for k, level in enumerate(levels[:-1]):
                    tone = (int(84 + 165 * level), int(37 + 146 * level), int(9 + 53 * level))
                    cv2.line(
                        self.img,
                        xy[k],
                        xy[k + 1],
                        tone,
                        max(1, round(0.009 * self.scale)),
                        cv2.LINE_AA,
                        4,
                    )
                    cv2.line(
                        self.mask,
                        xy[k],
                        xy[k + 1],
                        0,
                        max(1, round(0.009 * self.scale)),
                        cv2.LINE_8,
                        4,
                    )
                return
            width = max(1, round(line * self.scale))
            cv2.polylines(self.img, [xy], False, color, width, cv2.LINE_AA, 4)
            cv2.polylines(self.mask, [xy], False, 0, width, cv2.LINE_8, 4)
            return
        if part == ROOF:
            if color in ((197, 105, 7), (219, 132, 12)):
                part = PILLAR
            elif len(pts) == 10:
                part = SIDE
            elif len(pts) == 12:
                part = HATCH
            elif color in ((19, 35, 54), (42, 68, 93), (22, 36, 52)):
                return
            elif color not in ((244, 154, 23), (198, 115, 10)):
                part = 0
        elif part == BACK:
            if color in ((130, 65, 6), coupe.GOLD, coupe.OCHRE):
                part = WING
            elif len(pts) != 50 or color[0] < 70:
                part = 0
        elif part in (FLANK, HOOD) and color[0] < 45:
            part = 0
        cv2.fillPoly(self.img, [xy], color, cv2.LINE_AA, 4)
        cv2.fillPoly(self.mask, [xy], part, cv2.LINE_8, 4)

    def light(self, *, clip_roof=False):
        for part, (origin, a, b) in PLANES.items():
            inds = cv2.findNonZero(cv2.compare(self.mask, part, cv2.CMP_EQ))
            if inds is None:
                continue
            plane = origin + UV[:, :1] * a + UV[:, 1:] * b
            H = cv2.getPerspectiveTransform(self.screen(plane).astype(np.float32), UV)
            u, v = cv2.perspectiveTransform(inds.astype("float32"), H)[:, 0].T
            if clip_roof and part == ROOF and self.eye[2] < 1.207:
                # Seen from below the roof plane, a silhouette pixel near the
                # horizon can map kilometres away. Limit it to the cabin.
                u = np.clip(u, -0.66, 0.66)
                v = np.clip(v, -1.6, 0.1)
            i, j = inds[:, 0].T
            self.img[j, i] = _shade(part, u, v, self.lamp, self.eye, self.s, self.rotation)

    def wheel(self, clip):
        center, steer, spin = self.axle
        x, y, z = center
        box = np.array(
            [
                (x + i, y + j, z + k)
                for i in (-0.34, 0.34)
                for j in (-0.38, 0.38)
                for k in (-0.36, 0.36)
            ]
        )
        screen = self.project(box)[:, :2]
        x0, y0 = np.maximum(0, np.floor(screen.min(0) - 3).astype(int))
        x1, y1 = np.minimum(self.img.shape[1::-1], np.ceil(screen.max(0) + 3).astype(int))
        if x0 >= x1 or y0 >= y1:
            return

        def local(pts):
            return self.project(pts) - [x0, y0, 0]

        patch = np.zeros((y1 - y0, x1 - x0, 3), np.uint8)
        coverage = np.zeros(patch.shape[:2], np.uint8)
        path = np.rint((self.screen(clip) - [x0, y0]) * 16).astype("int32")
        cv2.fillPoly(coverage, [path], 255, shift=4)
        # 90 degree shutter at 30 fps. Rear wheel speed includes tyre slip.
        # If instantaneous omega is unavailable, estimate blur width only.
        # The center phase always comes from the integrated axle dynamics.
        speed = self.s["speed"] + (0.45 * self.s["slip_speed"] if y < 0 else 0)
        omega = self.s.get("rear_omega" if y < 0 else "front_omega", speed / 0.32)
        acc = np.zeros_like(patch, dtype="float32")
        for dt in np.arange(-3, 4) / 840:
            wheel = coupe._Paint(local)
            coupe._wheel(wheel, center, steer, spin + omega * dt)
            patch.fill(0)
            wheel.finish(patch)
            acc += patch
        coverage[acc[:, :, 0] == 0] = 0
        cy = local(np.array([center]))[0, 1]
        fy = (np.arange(y1 - y0)[:, None] - cy) / (0.32 * self.scale)
        # Ambient occlusion under the lip, lower edge catches road bounce.
        gain = 0.62 + 0.20 * np.tanh((fy + 0.35) * 3) + 0.18 * _gauss((fy - 0.64) * 6)
        gain *= 0.90 + 0.20 * min(
            1.0, np.sum(53 / (26 + np.sum((self.lamp - center) ** 2, axis=1)))
        )
        out = np.uint8(np.clip(acc * (gain[..., None] / 7), 0, 255))
        cv2.copyTo(out, coverage, self.img[y0:y1, x0:x1])
        self.mask[y0:y1, x0:x1][coverage > 0] = 0


def draw(img, project, s, lamp, eye):
    """Project into uint8 RGB. Lamp is a local xyz point or an array of such points."""
    p = _Painter(img, project, s, lamp, eye)
    far = coupe._Paint(project)
    coupe._wheel(far, WHEELS[2], 0, s["rear_spin"])
    far.finish(img)
    p(
        coupe.INK,
        [(-0.73, -1.94, 0.13), (0.725, -1.927, 0.1), (0.76, 1.78, 0.118), (-0.75, 1.78, 0.13)],
    )
    p(
        coupe.INK,
        [
            (-0.78, -1.96, 0.18),
            (-0.782, -1.7, 0.63),
            (0.725, -1.7, 0.68),
            (0.769, 1.7, 0.55),
            (0.762, 1.84, 0.138),
            (0.733, -1.9, 0.14),
        ],
    )
    p(coupe.INK, [(-0.77, 0.303, 0.76), (-0.922, 0.271, 0.838)], 0.05)
    p(coupe.OCHRE, [(-0.83, 0.261, 0.85), (-0.961, 0.221, 0.841)], 0.065)
    p.part = HOOD
    coupe._body(p)
    p.part = 0
    for axle in [(WHEELS[1], s["steer"], s["front_spin"]), (WHEELS[3], 0, s["rear_spin"])]:
        p.axle = axle
        coupe._arch(p, *axle)
    p.part = ROOF
    coupe._cabin(p)
    p.part = BACK
    coupe._tail(p)
    p.light()
