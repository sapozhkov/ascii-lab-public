"""Light transport for the fixed-view reveal. Units in the set are metres."""

from functools import lru_cache
import cv2
import numpy as np
from PIL import Image
from .reveal import OUT as REFS
from .framing import TOP, LEFT, SCALE
from .cliff import shore

FPS, COUNT = 24, 204
COLD = np.float32([0.09, 0.18, 0.295])
WARM = np.float32([1.0, 0.64, 0.28])
Y, X = np.indices((510, 540), dtype=np.float32)


def smooth(u):
    q = np.clip(u, 0, 1)
    return q * q * (3 - 2 * q)


def reveal(age, depth):
    sharp = np.exp(-depth)
    phase = (age + 0.19) / 0.48
    light = smooth(phase)
    glow = light * (1 - sharp)
    return light, sharp, glow


def dust(rng, h, w):
    return cv2.resize(
        rng.standard_normal((h, w)).astype("f"),
        (540, 510),
        interpolation=cv2.INTER_CUBIC,
    )


def shape(points):
    a = np.zeros_like(X)
    cv2.fillPoly(a, [np.int32(points)], 1.0)
    return cv2.GaussianBlur(a, (5, 5), 0.65)


class Veil:
    def __init__(self):
        rand = np.random.default_rng(5203)
        ref = np.asarray(Image.open(REFS / "ref.webp").convert("RGB"), dtype="f") / 255
        self.scene = ref[2:962, 1087:1627].copy()
        shell = ref[2:512, 1:541]
        wall = self.scene[:510]
        self.grain = (
            dust(rand, 8, 13) * 0.075
            + dust(rand, 31, 41) * 0.035
            + dust(rand, 80, 92) * 0.009
        )
        # Apertures in the ruined east wall. The broken masonry and later
        # gallery are fixed surfaces at different optical depths.
        block = shape(
            [
                (247, 315),
                (264, 323),
                (279, 330),
                (310, 314),
                (329, 318),
                (334, 361),
                (356, 377),
                (370, 378),
                (389, 343),
                (406, 318),
                (450, 316),
                (456, 357),
                (488, 363),
                (490, 321),
                (501, 324),
                (516, 347),
                (526, 397),
                (539, 409),
                (539, 509),
                (247, 509),
            ]
        )
        east = smooth((X - 248) / 7) * smooth((461 - Y) / 19)
        self.east = east
        sky = (COLD + (Y / 390)[..., None] * np.float32([0.12, 0.17, 0.21])) * (
            1 + self.grain[..., None] * 0.53
        )
        skyblend = smooth((X - 249) / 18) * smooth((Y - 126) / 65)
        # Retain the cloud bank of the west sky where neither tower exists.
        cloud = smooth((X - 254) / 26) * smooth((322 - Y) / 30)
        no_fire = (shell[..., 0] < shell[..., 2] * 0.78).astype("f")
        clear = cv2.GaussianBlur(no_fire, (13, 13), 3) * cloud
        sky = (
            sky
            + (shell - sky)
            * clear[..., None]
            * no_fire[..., None]
            * 0.64
            * smooth((220 - Y) / 70)[..., None]
        )
        veil = skyblend + (1 - skyblend) * smooth((X - 336) / 41)
        sky = sky * veil[..., None] + wall * (1 - veil[..., None])
        far = sky * (1 - block[..., None]) + shell * block[..., None]
        west = wall.copy()
        # Ruin light is blue skylight. The narrow mullions stay aligned.
        r, g, b = cv2.split(wall)
        stone = smooth((r - b * 0.6 + 0.012) * 13)
        dim = (0.043 + 0.135 * (g**0.74))[..., None] * np.float32([0.63, 0.90, 1.42])
        west += stone[..., None] * (dim - west)
        # A broken parapet instead of the cone, and a breach over the hall.
        # These are apertures in the foreground ruin, not rising roof vertices.
        gaps = shape(
            [
                (0, 0),
                (269, 0),
                (269, 305),
                (253, 296),
                (249, 239),
                (241, 237),
                (240, 218),
                (233, 219),
                (233, 231),
                (226, 233),
                (224, 242),
                (212, 242),
                (211, 236),
                (207, 236),
                (206, 257),
                (199, 258),
                (197, 250),
                (191, 251),
                (189, 228),
                (181, 228),
                (179, 235),
                (170, 235),
                (167, 160),
                (163, 159),
                (162, 152),
                (157, 153),
                (156, 166),
                (151, 167),
                (150, 217),
                (143, 214),
                (141, 229),
                (135, 230),
                (132, 238),
                (128, 237),
                (126, 227),
                (120, 227),
                (118, 241),
                (112, 241),
                (110, 235),
                (102, 236),
                (98, 226),
                (89, 227),
                (89, 201),
                (82, 200),
                (82, 186),
                (72, 190),
                (63, 194),
                (56, 209),
                (52, 209),
                (51, 199),
                (45, 202),
                (42, 147),
                (36, 147),
                (36, 139),
                (31, 144),
                (29, 183),
                (19, 197),
                (16, 194),
                (13, 208),
                (0, 207),
            ]
        )
        haze = COLD + np.float32([0.14, 0.20, 0.25]) * (Y / 345)[..., None]
        haze *= (1 + self.grain * 0.72)[..., None]
        blend = smooth((Y - 52) / 104) * smooth((283 - X) / 55)
        # Sample the intact cloud-field outside the existing towers.
        blend = np.maximum(blend, smooth((Y - 27) / 55) * smooth((280 - X) / 50))
        gaps *= blend
        west += gaps[..., None] * (haze - west)
        self.old = west * (1 - east[..., None]) + east[..., None] * far
        # Remove the bright metal flecks painted on the ruined edge from its albedo.
        old_hot = (east > 0.01) & (self.old[..., 0] > 0.33) & (Y < 352)
        self.old[old_hot] = dim[old_hot]
        self.new = wall
        # Arrival of a wave at separated masonry clusters, through a slower
        # cool upper stratum. Each sample is evaluated in the set, not advected on screen.
        height = (368 - Y) * 0.195
        depth = 52 + 17 * smooth((X - 247) / 18) + 11 * smooth((274 - Y) / 26) * east
        self.depth = depth
        self.arrival = np.full(X.shape, 99, dtype="f")
        for u, v, z, delay, speed in [
            (97, 306, 52, -0.17, 37),
            (200, 347, 52, 0.21, 33),
            (323, 347, 69, 0.57, 32),
            (498, 343, 69, 1.04, 32),
            (449, 219, 80, 1.54, 27),
            (389, 341, 69, 1.1, 27),
        ]:
            dist = np.sqrt(
                ((X - u) * 0.194) ** 2
                + ((Y - v) * 0.164) ** 2
                + ((depth - z) * 0.63) ** 2
            )
            self.arrival = np.minimum(self.arrival, delay + dist / speed)
        self.arrival += self.grain * 1.4 + 0.20 * smooth((height - 37) / 22) * east
        self.arrival -= 0.18 * np.exp(-(((X - 88) / 52) ** 2) - ((Y - 310) / 68) ** 2)
        # The dense pocket at the base of the east wing dissipates more
        # slowly. Only condensation has a different time scale in this take.
        self.duration = (
            2.80 + 0.78 * smooth((X - 238) / 56) * smooth((Y - 184) / 102)
        )
        self.soft = cv2.GaussianBlur(wall, (0, 0), 4.1, sigmaY=10.3)
        self.mild = cv2.GaussianBlur(wall, (0, 0), 1.4, sigmaY=4.5)
        self.lamps = cv2.GaussianBlur(
            np.maximum(r - b * 0.94 - 0.1, 0), (0, 0), 9, sigmaY=18
        )
        self.diff = np.max(abs(self.new - self.old), axis=-1)
        self.rock = smooth((Y - 416) / 58)
        self.lightmap = smooth((self.scene[..., 0] - self.scene[..., 2] + 0.025) * 6)
        # The second arch between stone piers has its own light source.
        self.arch = (
            smooth((X - 351) / 5)
            * smooth((372 - X) / 5)
            * smooth((Y - 327) / 7)
            * smooth((364 - Y) / 6)
        )
        self.rays = []
        for _ in range(7):
            self.rays.append(
                (
                    dust(rand, 7, 8) * 0.11 + dust(rand, 17, 19) * 0.043,
                    dust(rand, 8, 8) * 0.08,
                )
            )
        self.particles = Cloud(rand)
        # Analytic bank at the waterline. It contains no hulls or lanterns.
        yy, xx = np.indices((120, 540), dtype="f")
        fog = (
            0.45
            + 0.46 * smooth(yy / 103)
            + 0.08 * np.sin(xx / 52)
            + 0.09 * np.cos(xx / 24 + yy * 0.031)
        )
        f = smooth((yy - 14) / 46)[..., None]
        self.scene[720:840] = self.scene[720:840] * (1 - f) + f * fog[
            ..., None
        ] * np.float32([0.221, 0.301, 0.412])
        self.scene[840:] = [0.024, 0.05, 0.09]

    def transport(self, t):
        # Integrate transmittance through seven strata. Turbulence disperses
        # a travelling condensation front. Fog obscures details longer than light.
        local = t / self.duration
        d = local - self.arrival
        tau = np.zeros_like(X)
        for j, (p, q) in enumerate(self.rays):
            age = d - 0.043 * j + p + q * np.sin(local * 1.25 + j)
            tau += 0.73 * (1 - smooth((age + 0.19) / 0.62))
        light, sharp, energy = reveal(d, tau)
        mid = smooth((d - 0.12) / 0.40)
        source = self.soft + (self.mild - self.soft) * mid[..., None]
        final = self.new
        # Keep the unlit arch on the far wall. Before exposure the
        # opening in the foreground ruin must show unobstructed sky.
        unlit = self.arch * (1 - smooth((t - 4.60) / 0.64))
        transmission = 1 - unlit[..., None] * np.float32([0.89, 0.82, 0.60])
        final = final * transmission
        source *= transmission
        part = self.old + (source - self.old) * light[..., None]
        resolved = part + (final - part) * sharp[..., None]
        # The first visible light only catches the sill in the broken opening.
        ignition = smooth((t + 0.015) / 0.32)
        sill = smooth((Y - 275) / 65) * smooth((370 - Y) / 10)
        wick = (
            (1 - ignition)
            * smooth((160 - X) / 24)
            * smooth((Y - 209) / 30)
            * (1 - 0.44 * sill)
        )
        resolved = resolved * (1 - 0.77 * wick[..., None]) + self.old * (
            0.60 * wick[..., None]
        )
        resolved += (
            energy[..., None]
            * (self.lamps * 0.51 + 0.044 * self.diff)[..., None]
            * WARM
        )
        return resolved, sharp, energy

    def frame(self, t):
        visible, sharp, energy = self.transport(t)
        lamps = sharp * self.lamps
        lamps *= 1 - self.arch * (1 - smooth((t - 4.60) / 0.64))
        power = float(lamps.sum() / self.lamps.sum())
        pic = self.scene.copy()
        pic[:510] = (
            visible * (1 - self.rock[..., None]) + pic[:510] * self.rock[..., None]
        )
        pic[419:765] *= 1 - 0.52 * (1 - power) * self.lightmap[419:765, ..., None]
        sparks = self.particles.sample(t)
        self.particles.expose(pic, sparks)
        from . import lake

        pic = shore(pic)
        sparks[:, :2] = sparks[:, :2] * SCALE + (LEFT, TOP)
        lake.paint(pic, t, power)
        return pic.clip(0, 1), sharp, sparks, power


class Cloud:
    """Damped flight with a buoyant gas velocity field, sampled at 120 Hz."""

    def __init__(self, rng):
        groups = []
        emitters = [
            (14, 99, 234, 0.24, 0.12),
            (132, 99, 234, 0.66, 0.145),
            (59, 207, 218, 1.96, 0.41),
            (59, 334, 284, 3.39, 0.44),
            (42, 419, 237, 4.85, 0.43),
            (46, 448, 179, 5.96, 0.48),
        ]
        for count, mx, my, onset, spread in emitters:
            a = rng.normal(size=(count, 9))
            theta = rng.uniform(-1.5, 1.5, count)
            speed = rng.uniform(11, 42, count)
            u = (mx - 270 + 23 * a[:, 0]) * 0.2
            v = (my - 370 + 14 * a[:, 1]) * 0.2
            groups.append(
                np.stack(
                    [
                        u,
                        v,
                        100 + a[:, 2] * 4,
                        speed * np.sin(theta) + 2,
                        -speed * np.cos(theta),
                        a[:, 3] * 9,
                        onset + a[:, 4] * spread,
                        1.6 + a[:, 5] * 0.33,
                        rng.uniform(0.38, 1.25, count),
                        a[:, 7],
                    ],
                    1,
                )
            )
        initial = np.concatenate(groups)
        self.birth, self.life, self.scale, self.flare = initial[:, 6:].T
        pos, vel = initial[:, :3].copy(), initial[:, 3:6].copy()
        self.history = []
        for k in range(-60, round(120 * COUNT / FPS) + 1):
            step = ((k / 120 >= self.birth) / 120)[:, None]
            x, y, z = pos.T
            air = np.stack(
                [
                    3.4 + 3 * np.sin(y * 0.17 + z * 0.1),
                    -5.2 + 2.4 * np.cos(x * 0.24),
                    1.5 * np.cos(y * 0.24),
                ],
                1,
            )
            vel += (air - vel) * 1.38 * step
            pos += vel * step
            self.history.append(pos.copy())

    def sample(self, t):
        x, y, z = self.history[60 + round(t * 120)].T
        age = t - self.birth
        glow = (
            smooth(age / 0.105)
            * smooth((self.life - age) / 0.77)
            * self.scale
            * (0.86 + 0.14 * np.sin(age * 13 + self.flare * 4))
        )
        return np.stack((270 + 500 * x / z, 370 + 500 * y / z, glow, z), 1)

    @staticmethod
    def expose(pic, stars):
        x, y, p, z = stars.T
        ok = (x > 1) & (x < 538) & (y > 1) & (y < 485) & (p > 0.001)
        x, y = x[ok], y[ok]
        flux = np.zeros((498, 540), "f")
        for a in (0, 1):
            for b in (0, 1):
                u, v = x.astype(int) + a, y.astype(int) + b
                np.add.at(flux, (v, u), p[ok] * (1 - abs(u - x)) * (1 - abs(v - y)))
        core = cv2.GaussianBlur(flux, (0, 0), 0.91)
        halo = cv2.GaussianBlur(flux, (0, 0), 3.3)
        pic[:498] += core[..., None] * np.float32([7.0, 6.6, 4.2]) + halo[
            ..., None
        ] * np.float32([11, 8, 2.8])


@lru_cache(1)
def setup():
    cv2.setNumThreads(1)
    return Veil()
