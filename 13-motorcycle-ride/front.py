from pathlib import Path
import numpy as np
import cv2 as cv
from printout import g, typography

D = Path(__file__).resolve().parent
cv.setNumThreads(1)
import ctypes as ct

speed = 100 / 3.6


def response(force, freq, damping):
    # base-excited single mode, units follow input
    w = 2 * np.pi * freq
    dt = 1 / 480
    x, v = force[0], 0.0
    out = []
    for f in force:
        for j in range(8):
            v += dt * (w * w * (f - x) - 2 * damping * w * v)
            x += v * dt
        out.append(x)
    return np.array(out)


def fork_mm(axle, body, pitch):
    arm = 0.81
    mount = body + arm * pitch
    rise = axle - mount
    rake = np.radians(30)
    return 1000 * rise / np.cos(rake)


d = dict(np.load(D / "drive.npz"))
s = d["s"]
bank = response(
    np.arctan(speed**2 * 0.00043 * np.cos((s - 7) * 0.045) / 9.81), 1.64, 0.81
)
# Relative velocity of the tracking camera is 4.6 cm/s.
state = np.stack(
    (
        s,
        fork_mm(d["front"], d["body"], d["pitch"]) * np.cos(np.pi / 6) / 1000,
        s * 0,
        d["pitch"],
        bank,
        (s - s[548]) * 0.73,
        np.full_like(s, s[581]),
        d["roadf"] - d["body"] - 0.81 * d["pitch"],
    ),
    1,
).astype("f")
tex = cv.cvtColor(
    cv.resize(cv.imread(str(D / "front.png")), (1080, 1920)), cv.COLOR_BGR2RGB
)
mask = np.zeros(tex.shape[:2], "B")


def poly(i, pts):
    cv.fillPoly(mask, [np.int32(pts) * 2], i)


poly(
    2,
    [
        (0, 354),
        (353, 319),
        (447, 433),
        (463, 505),
        (467, 568),
        (461, 633),
        (449, 696),
        (428, 749),
        (404, 788),
        (366, 830),
        (334, 851),
        (299, 864),
        (265, 868),
        (227, 866),
        (185, 854),
        (148, 832),
        (108, 797),
        (69, 751),
        (43, 708),
        (21, 662),
        (0, 668),
    ],
)
poly(
    5,
    [
        (0, 0),
        (198, 0),
        (209, 21),
        (214, 55),
        (209, 88),
        (193, 116),
        (169, 132),
        (148, 137),
        (175, 189),
        (214, 205),
        (114, 401),
        (0, 531),
    ],
)
poly(
    4,
    [
        (62, 260),
        (88, 231),
        (119, 211),
        (154, 198),
        (194, 191),
        (237, 189),
        (279, 195),
        (317, 207),
        (353, 228),
        (384, 256),
        (413, 292),
        (440, 339),
        (464, 395),
        (480, 462),
        (427, 421),
        (394, 460),
        (370, 437),
        (305, 372),
        (230, 326),
        (189, 317),
        (156, 321),
        (109, 342),
        (82, 360),
    ],
)
poly(
    3,
    [
        (0, 57),
        (27, 92),
        (74, 250),
        (149, 508),
        (160, 558),
        (139, 573),
        (105, 568),
        (82, 513),
        (18, 248),
        (0, 190),
    ],
)


def load(path):
    global lib
    lib = ct.CDLL(str(path))
    lib.wheel.argtypes = [ct.c_void_p] * 5
    lib.wheel.restype = None


def draw(i):
    rgb = np.empty((768, 432, 3), "B")
    ids = np.empty(rgb.shape[:2], "B")
    lib.wheel(*[v.ctypes.data for v in (tex, mask, state[i], rgb, ids)])
    ridge = (ids == 0) & (np.arange(768)[:, None] < 376)
    blur = cv.GaussianBlur(rgb, (21, 3), 5, sigmaY=0.85)
    edge = cv.erode(np.uint8(ridge), np.ones((3, 8), "B")).astype(bool)
    rgb[edge] = blur[edge]
    if i == 581:
        # The leading tread displaces the first thin sheet at entry.
        for j in range(20):
            r = 0.006 * (1 + 0.6 * np.sin(j * 3.6))
            t = 0.0025 + 0.00032 * j
            h = (2.5 + 1.3 * np.cos(j)) * t - 4.905 * t * t
            side = (5 + 1.95 * np.sin(j * 7)) * t
            x = 262 - state[i, 5] - 790 * side + 965 * r
            y = 870 - state[i, 5] * 0.43 + 337 * side - 640 * h
            cv.line(
                rgb,
                (int(x * 0.8), int(y * 0.8)),
                (int((x + 8) * 0.8), int((y + 4) * 0.8)),
                (144, 173, 197),
                1,
                cv.LINE_AA,
            )
    return rgb, ids
