from pathlib import Path
import numpy as np
import cv2 as cv
from printout import g, typography

D = Path(__file__).resolve().parent
cv.setNumThreads(1)
tex = cv.imread(str(D / "rear.png"))[:, :, ::-1].copy()
drive = dict(np.load(D / "drive.npz"))
V = 100 / 3.6
R = 0.33
WB = 1.62
S = drive["s"]
wet_start = S[581]
L = 59.5
W = V / R
assert abs(np.diff(S[581:]) * 60 - V).max() < 1e-6
rear = S - WB
assert np.searchsorted(rear, wet_start) == 585
rng = np.random.default_rng(935)
Y, X = np.indices(tex.shape[:2], dtype="f")
Y = (Y + 0.5) / 9.6
X = (X + 0.5) / 6


# Cross sections of the approved tyre, and of the fender occluding the rubber.
def interp(a, x, y):
    return np.interp(a, x, y).astype("f")


def leftedge(y):
    return interp(
        y,
        [18, 20, 23, 28, 32, 36, 40, 44, 48, 52, 55, 57, 59, 60, 61, 62],
        [21, 18, 14.3, 10.9, 9, 8.4, 8.65, 10, 12.3, 15.5, 19, 22.1, 26, 29, 35, 41],
    )


def rightedge(y):
    return interp(
        y,
        [39, 49, 52, 55, 57, 58, 59, 60, 61, 62],
        [56, 56.5, 55, 53.2, 51.6, 50.6, 49.1, 47, 42, 39],
    )


def ss(q):
    f = np.clip(q, 0, 1)
    return f * f * (3 - 2 * f)


def bell(q):
    return np.exp(-q * q)


blue = np.array([0.43, 0.62, 0.92], dtype="f")
amber = np.array([1, 0.525, 0.18], dtype="f")
silver = np.array([0.88, 0.92, 1.0], dtype="f")
background = X < interp(
    Y,
    [0, 5, 7, 9.7, 10, 11, 12, 14, 16, 17, 18, 19, 19.3, 22],
    [40, 36, 34.6, 33.5, 27, 21, 18.5, 15, 13, 13, 13.6, 14, 19, 16],
)
background &= Y < 20
# Water-free colour from the left shoulder of the tread at a range of heights.
road0 = (Y >= 20) & (X < leftedge(Y))
wheel0 = (Y >= 20) & (X >= leftedge(Y)) & (X < rightedge(Y))
# Inverse projection onto the road. Perspective parameters calibrated to the contact and horizon.
D0 = 2.35
H = 0.232
A0 = 0.61
B0 = np.sqrt(1 - A0**2)
sx = 110.0
sy = sx * 15 / 24
horizon = 61.28 - D0 * H * sy
depth = (61.28 - Y) / np.maximum(0.22, (Y - horizon) / D0)
screen = (X - 34) * (1 + depth / D0) / sx
xroad = screen * A0 + depth * B0
zroad = screen * B0 - depth * A0
noise = rng.standard_normal((256, 4096)).astype("f")


def fetch(u, v):
    return cv.remap(
        noise, u.astype("f"), v.astype("f"), cv.INTER_LINEAR, borderMode=cv.BORDER_WRAP
    )


# Fixed canyon wall surface seen at different ranges. Avoid sampling the rider.
cliff = np.uint8(tex.copy())
for j in range(192):
    n = (
        min(70, background[j].sum() - 3)
        if j >= 95
        else int(30 + np.clip(10 - j * 0.1, 0, 10)) * 6 - 5
    )
    if n < 3:
        continue
    n = min(n, background[j].sum() - 3)
    cliff[j] = tex[j, np.abs((np.arange(432) + n - 1) % (2 * n - 2) - (n - 1))]
# Sampling the DFSPH free stream for the lower side jet. Eliminate outliers.
sim = np.load(D / "side.npz")
P = sim["p"]
vel = sim["v"]
pick = vel[
    (P[:, 2] > 0.098)
    & (vel[:, 0] < -8)
    & (vel[:, 0] > -V * 1.1)
    & (vel[:, 2] > 4)
    & (vel[:, 2] < 17)
    & (vel[:, 1] > 1.8)
    & (vel[:, 1] < 13)
]
assert len(pick) > 100
# Coherent discharges along the grooves, with small spread in the release angle.
groups = 7480
group_size = 3
N = groups * group_size


def repeat(x):
    return x.repeat(group_size)


position = repeat(rng.uniform(0, L, groups)) + rng.uniform(0, 0.054, N)
position[:4] = [0.002, 0.005, 0.019, 0.024]
position[-4:] = L - np.array([0.07, 0.04, 0.023, 0.009])


# Wet film thickness varies with distance. Final metre catches a pool of water.
def coverage(d):
    return np.clip(
        0.54
        + 0.18 * np.cos(0.86 * d)
        + 0.14 * np.sin(3.4 * d)
        + 0.09 * np.cos(9.6 * d)
        + 0.28 * ss((d - 51) / 6),
        0.22,
        1.0,
    )


active = (position < L) & (rng.random(N) < coverage(position))
active[:4] = True
side = repeat(rng.random(groups) < 0.14)
angle = repeat(rng.triangular(0.37, 0.845, 1.32, groups)) + rng.normal(0, 0.032, N)
angle[side] = 0
z0 = repeat(rng.uniform(-0.065, 0.10, groups)) + rng.normal(0, 0.004, N)
z0[side] = 0.092
x0 = -R * np.sin(angle)
y0 = R * (1 - np.cos(angle)) + 0.006
vx = -V * np.cos(angle)
vy = V * np.sin(angle)
vz = rng.normal(0.32, 1.36, N)
vx[side], vy[side], vz[side] = pick[rng.integers(0, len(pick), side.sum())].T
diam = rng.uniform(0.16, 1.0, N)
drag = 3.7 + 12 * (1 - diam)


def project(x, y, z, dy):
    k = D0 / np.maximum(0.65, D0 + B0 * x - A0 * z)
    return 34 + sx * k * (x * A0 + z * B0), 61.28 + dy - sy * k * (
        y + H * (x * B0 - z * A0)
    )


def water(d, dy):
    # Advect the film with a rolling tread. Then linear drag relative to still air and gravity.
    t = (d - position) / V
    alive = active & (t >= 0) & (t < 0.079)
    n = np.where(alive)[0]
    a = t[n] - angle[n] / W
    free = np.maximum(0, a)
    w = -np.expm1(-drag[n] * free) / drag[n]
    x = x0[n] + vx[n] * w - V * (free - w)
    y = y0[n] + vy[n] * w - 9.81 * (free - w) / drag[n]
    z = z0[n] + vz[n] * w
    film = a < 0
    b = t[n[film]] * W
    x[film] = -R * np.sin(b)
    y[film] = R * (1 - np.cos(b)) + 0.006
    u, v = project(x, y, z, dy)
    live = (x > -0.84) & (y > 0) & (u > -2) & (u < 72) & (v > 8) & (v < 80)
    return n[live], u[live], v[live], a[live]


def light(s):
    return 1.0 - 0.54 * ss((s - 210.95) / 2.6) * ss((217.8 - s) / 2.41)


# Section sampled from the rear tyre lathe in bike-3d/build.py.
# Orthographic projection calibrated to the approved oblique view.
# Solve the visible rear half by depth testing stations across the entire carcass.
Apex = np.arange(-1.0, 1.0001, 1.0 / 75)
radii = np.interp(
    abs(Apex),
    [0, 0.2, 0.44, 0.65, 0.82, 0.96, 1],
    [0.33, 0.329, 0.324, 0.315, 0.3, 0.281, 0.263],
)


def cast():
    dep = np.full_like(X, -1e3)
    across = np.zeros_like(X)
    arc = np.zeros_like(X)
    z = (Y - 38.33) / 69.2
    for a, r in zip(Apex, radii):
        # At a projected height z, a circle at lateral position a
        # intersects the near half of the tread at negative longitudinal x.
        l = -np.sqrt(np.maximum(0, r * r - z * z))
        edge = 34.15 + 12.45 * a + l * 46.4
        depth = -l * 0.90 + a * 0.043
        hit = (abs(z) < r) & (X >= edge)
        dep[hit] = depth[hit]
        across[hit] = a
        arc[hit] = np.arctan2(z[hit], -l[hit])
    return cv.GaussianBlur(across, (11, 11), 2.5), cv.GaussianBlur(arc, (11, 11), 2.5)


T, Phi = cast()


def cam(i):
    # Independent tracking platform with a lateral speed of ~.022 m/s.
    return (rear[i] - rear[641]) * 0.086, (
        drive["rear"][i] - drive["body"][i] + 0.81 * drive["pitch"][i]
    ) * sy * 0.20


def surface(i):
    s = rear[i]
    d = s - wet_start
    theta = s / R
    body = drive["body"][i] - 0.81 * drive["pitch"][i]
    dy = (body - drive["rear"][i]) * sy
    dyroad = (body - drive["roadr"][i]) * sy
    # Fixed hardware near the camera. The hub and rotor respond to the axle.
    Yw = Y - float(dy)
    rim = ((X - 46.9) / 10.6) ** 2 + ((Yw - 38.35) / 17.25) ** 2
    hub = (rim < 1) & (X < 50.5)
    raw = tex.astype("f") / 255
    rgb = raw.copy()
    rgb[hub] = cv.remap(raw, (6 * X - 0.5), 9.6 * Yw - 0.5, cv.INTER_LINEAR)[hub]
    ids = np.ones(X.shape, "B") * 2
    # Large-scale moving rock strata. Closest edge passes fastest.
    far = float(s - rear[582]) * (0.28 + Y * 0.003)
    cliff_rgb = cv.remap(
        cliff,
        (X + far) * 6 - 0.5,
        Y * 9.6 - 0.5,
        cv.INTER_LINEAR,
        borderMode=cv.BORDER_REFLECT,
    )
    rgb[background] = cliff_rgb[background] / 255.0
    road = (
        ((Y >= 20) & (X < leftedge(Yw)))
        | ((Y > 49) & (X > rightedge(Yw)) & (Y > 51.6 - 0.16 * (X - 56)))
        | (Y > 61.18 + dyroad)
    )
    road &= ~((X > 68) & (Y < 51.1))
    # Terrain in road coordinates. Smooth directional texture approximates exposure over 80 mm.
    dist = d + xroad
    lateral = zroad
    shade = light(xroad + s)
    ripple = fetch(5.7 * dist, 118 * lateral)
    aggregate = fetch(2.3 * dist, 34 * lateral)
    band = ss((dist + 0.11 + 0.065 * aggregate) / 0.18) * ss(
        (L - dist + 0.145 + 0.045 * aggregate) / 0.17
    )
    band *= ss((Y - 34) / 14) * ss((1.04 - abs(lateral)) / 0.19)
    wetcol = (0.097 + 0.043 * ripple + 0.041 * aggregate).clip(0.012, 0.22)
    tar = (
        0.195
        + 0.020 * aggregate
        + 0.02 * ripple
        + 0.021 * np.cos(33 * lateral + 0.12 * dist)
    )
    dark = 1 - 0.74 * bell((X - 35) / 14) * bell((Y - 61) / 3.6)
    r = tar[..., None] * np.array([1.01, 0.92, 0.98], dtype="f")
    # Narrow sunset reflection crossing the watery strip. Warm reflection broken by road ripples.
    glint = bell((Y - 75.8 + 0.292 * X + 0.68 * aggregate) / 2.15)
    coat = wetcol[..., None] * (blue * 1.41 + silver * 0.20)
    coat += (
        (0.2 + 0.8 * shade)
        * glint
        * np.clip(0.64 + 0.62 * ripple + 0.24 * aggregate, 0, 1.42)
    )[..., None] * amber
    coat += (
        bell((Y - 68 + 0.19 * X) / 3.1)
        * np.clip(0.21 + 0.13 * aggregate + 0.13 * ripple, 0, 1)
    )[..., None] * blue
    r = (r * (1 - band[..., None]) + coat * band[..., None]) * dark[..., None]
    # The double centre line and far lane edge are seen left of the tyre.
    paint = bell((Y - 28.3 + 0.096 * X) / 0.37) + bell((Y - 29.55 + 0.096 * X) / 0.37)
    r += paint[..., None] * amber * (0.84 + 0.12 * aggregate[..., None])
    r += bell((Y - 24.4 + 0.043 * X) / 0.17)[..., None] * silver * 0.42
    r *= 0.47 + 0.53 * shade[..., None]
    rgb[road] = r[road]
    ids[road] = 0

    # Material frame on the rolling surface, evaluated through shutter.
    # Rearward-facing tread moves upward in the view.
    def warp(a):
        return cv.remap(
            a,
            6 * X - 0.5,
            9.6 * Yw - 0.5,
            cv.INTER_LINEAR,
            borderMode=cv.BORDER_REPLICATE,
        )

    yy = Yw - 38.33
    q = X - leftedge(Yw)
    belt = (Yw >= 19.85) & (q >= 0) & (X < 46.5) & ~road
    lit = light(s)
    tau = warp(T)
    phi = warp(Phi)
    sidewall = ((X - 46.6) / 10.95) ** 2 + (yy / 16.25) ** 2
    belt &= ~((sidewall < 1.03) & (X > 32))
    shoulder = ss((tau - 0.77) / 0.19)
    # Photometric texture of rubber. The angular high frequencies are
    # attenuated by the finite exposure. Two broad water stains remain visible.
    phase = theta + phi
    wet = ss(d / 0.48) * ss((L + 1.8 - d) / 1.15)
    rgh = (
        0.42 * np.cos(phase - 1.06 * tau)
        + 0.23 * np.sin(3 * phase + 0.82 * tau)
        + 0.21 * np.sin(4 * phase - 0.67 * tau)
    )
    line = np.cos(21 * tau + 0.74 * phi) * np.cos(5 * tau + 0.66 * phi)
    grooves = np.maximum(0, np.cos(12 * (phase - 0.31 * abs(tau)))) ** 5
    tread = (0.125 + 0.036 * line + 0.064 * rgh - 0.042 * grooves) * (
        0.66 + 0.38 * np.cos(phi)
    )
    rimlight = bell((q - 1.22) / 1.32) * bell((Yw - 27) / 13)
    hot = bell(
        (X - 32.1 - 0.012 * (Yw - 32) ** 2 - 0.6 * np.sin(s * 0.6)) / 3.5
    ) * bell((Yw - 32) / 8.8)
    red = bell((Yw - 20.5) / 3.4) * bell((X - 25) / 9.6)
    streak = bell((tau + 0.16) / 0.51) * bell(
        (np.sin((phase + 0.3 * tau) * 0.5)) / 0.17
    )
    spec = (hot * 0.56 + rimlight * 0.61) * (0.95 + 0.62 * rgh - 0.31 * grooves)
    rubber = tread[..., None] * silver + spec[..., None] * amber
    rubber += red[..., None] * np.array([0.26, 0.031, 0.012], dtype="f")
    rubber += (streak * (0.08 + wet * 0.14))[..., None] * silver
    rubber *= 1 - 0.39 * ss((yy - 14) / 8)[..., None]
    # Shadow under the rear mudguard.
    shadebelt = ss((Yw - 19.55 - 0.005 * (X - 27) ** 2) / 2.25) * ss((46.5 - X) / 5)
    rgb[belt] = ((1 - shadebelt[..., None]) * rgb + rubber * shadebelt[..., None])[belt]
    # Moving rim and axle. Swingarm carries the axle, spring is compressed
    # between the frame at the top and its lower moving eye.
    move = ss((Y - 20) / 14) * ss((54 - X) / 2) * ss((X - 37) / 3)
    up = (Y > 20) & ~road & ~belt & ((X < 55) | (Y > 50))
    moved = cv.remap(
        raw, 6 * X - 0.5, (9.6 * (Y - dy * move) - 0.5).astype("f"), cv.INTER_LINEAR
    )
    rgb[up] = moved[up]
    # Mask after lower rim occludes the original frozen splash.
    foot = (Yw > 53) & (X < 46) & ~road
    k = ss((Yw - 53) / 6) * ss((46 - X) / 4)
    rgb[foot] = ((1 - k[..., None]) * rgb + rubber * 0.71 * k[..., None])[foot]
    # Cherry spoke pairs and slotted rotor. Integrate 3 shutter samples
    # over 2.2 ms. Foreground axle nut, caliper and damper hide the far arc.
    ex = (X - 46.7) / 10.6
    ey = yy / 16.2
    rr = np.hypot(ex, ey)
    a = np.arctan2(ey, ex)
    sector = (rr < 1.08) & (rr > 0.205) & (X < 50.35 + 0.23 * (38 - Yw)) & ~road
    metallic = np.zeros_like(rr)
    for dt in [-0.00092, 0, 0.00092]:
        ang = a - theta - dt * W
        spoke = (
            np.maximum(np.cos(10 * (ang - 0.52 * rr)), 0) ** 4
            + np.maximum(np.cos(10 * (ang + 0.52 * rr)), 0) ** 4
        )
        hole = np.maximum(0, np.cos(13 * ang + rr * 4)) ** 4 * bell((rr - 0.55) / 0.055)
        carrier = np.maximum(0, np.cos(10 * ang)) ** 2
        broad = (
            0.39
            + 0.41 * np.cos(2 * a + 0.5)
            + 0.16 * np.cos(ang + rr)
            + 0.24 * np.cos(3 * ang)
        )
        metallic += (
            np.where(
                rr < 0.429,
                0.074 + 0.31 * carrier,
                np.where(
                    rr < 0.64,
                    0.16 + 0.51 * broad - 0.44 * hole,
                    np.where(
                        rr < 0.96, 0.052 + 0.39 * spoke * broad, 0.14 + 0.39 * broad
                    ),
                ),
            )
            / 3
        )
    metal = metallic[..., None] * np.array([1.0, 0.859, 0.738], dtype="f")
    metal += (bell((rr - 0.628) / 0.023) * 0.51 + bell((rr - 0.985) / 0.024) * 0.34)[
        ..., None
    ] * amber
    factor = ss((50.35 + 0.23 * (38 - Yw) - X) / 3) * ss((1.08 - rr) / 0.11)
    rgb[sector] = (metal * factor[..., None] + rgb * (1 - factor[..., None]))[sector]
    # Dark track remains directly behind the contact. Narrow broken edges
    # catch the sky, independent of the overlying jets.
    track = bell((lateral / 0.113) ** 2) * ss(-xroad * 12) * band
    rgb[road] *= 1 - 0.51 * track[road, None]
    rgb[road] += (bell((abs(lateral) - 0.11) / 0.021) * band * ss(-xroad * 12) * 0.18)[
        road, None
    ] * blue
    # Smooth reflections bend with the canister and upward-facing spring coils.
    chrome = np.zeros(X.shape, bool)
    for n, cy in enumerate([38.9, 46.2]):
        h = Y - cy + 0.075 * (X - 58.6)
        pipe = (
            (np.abs(h) < 3.22)
            & (X >= 58.0)
            & (((X - 58.3) / 4.9) ** 2 + (h / 3.06) ** 2 > 0.90)
        )
        chrome |= pipe
        ex = s + 0.098 * (X - 58) - 0.45 * n
        rock = 1.17 * np.sin(0.53 * ex) + 0.45 * np.cos(2.35 * ex)
        sky = bell((h + 1.65 - 0.21 * rock) / 0.75)
        reflection = bell((h + 0.74 - 0.24 * rock) / 0.29)
        ledge = bell((h + 0.37 - 0.17 * rock) / 0.16)
        new = (
            (0.10 + 0.022 * rock)[..., None] * silver
            + sky[..., None] * blue
            + reflection[..., None] * amber * 0.96
            + ledge[..., None] * silver
        )
        rgb[pipe] = 0.52 * rgb[pipe] + 0.48 * new[pipe]
    spring = (Y > 21) & (Y < 35) & (abs(X - 57.1 + 0.236 * (Y - 23)) < 2.2)
    springimg = cv.remap(
        raw,
        6 * X - 0.5,
        (9.6 * (Y - dy * ss((Y - 21) / 14)) - 0.5).astype("f"),
        cv.INTER_LINEAR,
    )
    rgb[spring] = springimg[spring]
    rgb[spring] *= (0.96 + 0.21 * np.sin(0.58 * s + 1.2 * Y[spring]))[:, None]
    chrome |= spring
    ids[chrome] = 1
    # The brake light emits even in shade.
    lamp = (
        (Y > 12.7)
        & (Y < 18.7)
        & (X > 14)
        & (X < 43)
        & (raw[..., 0] > 0.7)
        & (raw[..., 1] < 0.66)
    )
    mat = ~(lamp | background | road)
    rgb[mat] *= np.array(
        [0.35 + 0.73 * lit, 0.43 + 0.65 * lit, 0.62 + 0.48 * lit], dtype="f"
    )
    dxcam, dycam = map(float, cam(i))
    mq = 6 * (X + dxcam) - 0.5
    nq = 9.6 * (Y + dycam) - 0.5
    rgb = cv.remap(rgb, mq, nq, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    ids = cv.remap(ids, mq, nq, cv.INTER_NEAREST, borderMode=cv.BORDER_REPLICATE)
    band = cv.remap(band, mq, nq, cv.INTER_LINEAR, borderMode=cv.BORDER_REPLICATE)
    return np.uint8(np.clip(rgb * 255, 0, 255)), ids, d, dyroad, band


thin = np.zeros_like(g.atlas)
for c in "-_=,.`'|/\\()~^:!;%$+*xYo":
    thin[ord(c) - 32] = g.atlas[ord(c) - 32]


def spray(i):
    img, ids, d, dy, band = surface(i)
    out, marks, _ = typography(img, ids)
    grid = g.blocks(out).copy()
    n, u, v, a = water(d, dy)
    # Same physical trajectories in the print and the diagram.
    shutter = 0.0031
    n0, u0, v0, a0 = water(d - V * shutter, dy)
    xprev = np.full(N, np.nan)
    yprev = xprev.copy()
    xprev[n0] = u0
    yprev[n0] = v0
    xprev[n[np.isnan(xprev[n])]] = 34 + sx * B0 * z0[n[np.isnan(xprev[n])]]
    yprev[n[np.isnan(yprev[n])]] = 61.2 + dy
    dxcam, dycam = map(float, cam(i))
    u -= dxcam
    v -= dycam
    xprev -= dxcam
    yprev -= dycam
    jet = np.zeros((1920, 1080), np.uint8)
    fine = np.zeros_like(jet)
    for j, k in enumerate(n):
        xy = (int(u[j] * 15), int(v[j] * 24))
        if a[j] < 0.0028 + diam[k] * 0.0064:
            cv.line(
                jet,
                xy,
                (int(xprev[k] * 15), int(yprev[k] * 24)),
                int(83 + diam[k] * 150),
                int(3 + diam[k] * 4),
                cv.LINE_AA,
            )
        else:
            cv.circle(
                fine, xy, int(2 + diam[k] * 6), int(152 + 103 * diam[k]), -1, cv.LINE_AA
            )
    field = np.maximum(jet, fine)
    strength = g.blocks(field).mean(axis=(2, 3)) / 255
    crest = g.blocks(field).max(axis=(2, 3)) / 255
    current = g.blocks(jet).mean(axis=(2, 3)) / 255
    wet = (crest > 0.29) & (strength > 0.006)
    if wet.any():
        code = g.pixel_choose(
            cv.dilate(field, np.ones((7, 7), "B")) > 0.1,
            field.astype("f") / 255,
            thin,
            optical=False,
            black_first=True,
        )
        film = (current > 0.061) & (current >= strength * 0.62)
        # Horizontal portion of the jet bends as the wet tread leaves the ground.
        row = np.indices(wet.shape)[0]
        code = np.where(
            film & (row > 58),
            ord("-"),
            np.where(
                film,
                ord("\\"),
                np.where(
                    (strength - current) > 0.066,
                    ord("o"),
                    np.where((code == 32) | (code == 36), ord("'"), code),
                ),
            ),
        )
        marks[wet] = code[wet]
        y, x = np.where(wet)
        glint = 0.53 + 0.47 * np.sin(0.244 * x + 0.49 * y)
        lit = light(rear[i])
        tint = silver[None, :] + glint[:, None] * (amber - 0.63) * 0.36
        tint *= 0.61 + 0.39 * lit
        base = grid[wet].mean((1, 2)) / 255
        w = np.minimum(0.68, 0.040 * crest[wet] + strength[wet] * 0.71)[:, None]
        bg = base * (1 - w) + w * tint
        ink = np.clip(tint * (0.75 + 0.6 * crest[wet, None]), 0, 1)
        alpha = g.atlas[code[wet] - 32][..., None].astype("f") / 255
        grid[wet] = np.uint8(
            np.clip(
                (bg[:, None, None] + alpha * (ink - bg)[:, None, None]) * 255, 0, 255
            )
        )
    assert (marks >= 32).all() and (marks <= 126).all() and marks.shape == (80, 72)
    return g.unfold(grid), marks
