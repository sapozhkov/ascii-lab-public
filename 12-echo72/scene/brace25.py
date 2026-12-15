"""Palm geometry and finger angles precomputed with MuJoCo."""
from functools import lru_cache
from math import atan2, cos, sin, sqrt
from pathlib import Path

import numpy as np
import support18 as body

CACHE = Path(__file__).with_name('brace.npz')
START, END, RATE = 12., 13.7, 240
UP = np.array([0., 1., 0.])
# Lengths and transverse placement from grip.py. Palm base, proximal,
# middle, distal, then the two visible links of the opposable thumb.
BASES = np.array([[-.036, -.001, .088], [-.012, .001, .094],
                  [.012, 0., .087], [.034, -.002, .077], [-.022, -.008, .036]])
LENGTHS = [np.array([.46, .30, .24])*length for length in (.087, .096, .087, .069)]
LENGTHS.append(np.array([.045, .036]))
RADII = (.0115, .0098, .0085)
PADS = (.007, .0073, .0068, .0061, .0096)
OPPOSE, THUMB_ROLL = .42, .88


def rotation(yaw, pitch):
    """Local Y abduction followed by flexion about the new X axis."""
    a, b, c, d = cos(yaw), sin(yaw), cos(pitch), sin(pitch)
    return np.array([[a, b*d, b*c], [0., c, -d], [-b, a*d, a*c]])


def frame(st, i, t):
    """Keep the two rigid links and swivel the elbow about shoulder-wrist."""
    s, old, w, _ = st[body.SIDES[i]]
    sign = 2*i-1
    hand = body.unit(w-s)
    along = (old-s)@hand
    pivot = s+along*hand
    # A slightly more posterior elbow opens up the diagonal to the wrist.
    pole = np.array([sign*.92, .08, -.62])
    bend = body.unit(pole-hand*(pole@hand))
    approach = 1.-body.decay(t-body.FREE-.078, 18.)
    axis = body.unit((1.-approach)*body.unit(old-pivot)+approach*bend)
    e = pivot+sqrt(body.UPPER**2-along**2)*axis
    f = body.unit(w-e)
    # Anticipatory extensor drive. With the heel planted the floor holds
    # the orientation. The restorative moment relaxes it after unloading.
    hit, off = body.CONTACTS[i], body.OFFS[i]
    settle = body.decay(.215, 22.)
    align = (1.-body.decay(min(t-hit+.215, .215), 22.))/(1.-settle)
    align *= body.decay(t-off, 19.)
    yaw = (1.-align)*atan2(f[0], f[2])-align*sign*np.radians((36., 40.)[i])
    pitch = (1.-align)*atan2(-f[1], np.hypot(f[0], f[2]))+align*.106
    return s, e, w, yaw, pitch


def tips(palm, angles, sign):
    """Chains in the same order as the MuJoCo joints, in wrist coordinates."""
    index = 0
    for j, lengths in enumerate(LENGTHS):
        point = palm @ (BASES[j]*[sign, 1., 1.])
        chain = [point]
        basis = palm
        yaw = angles[index]
        index += 1
        for k, length in enumerate(lengths):
            if j == 4 and k:
                # The thumb is pronated relative to the four long fingers.
                # Its final hinge turns toward the index as well as down.
                c, s = cos(THUMB_ROLL), sign*sin(THUMB_ROLL)
                roll = np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])
                basis = basis @ rotation(yaw, 0.) @ roll @ rotation(0., angles[index])
            else:
                basis = basis @ rotation(yaw, angles[index])
            index += 1
            yaw = sign*OPPOSE if j == 4 else 0.
            point = point+length*basis[:, 2]
            chain.append(point)
        yield np.asarray(chain)


@lru_cache(maxsize=1)
def track():
    with np.load(CACHE) as archive:
        return archive['angles']


def reach(st, i, t):
    """Drop-in replacement for floor18.reach. Same 21 tapered segments."""
    s, e, w, yaw, pitch = frame(st, i, t)
    palm = rotation(yaw, pitch)
    rods = [(e, w, .041, .029), (w, w+body.PALM*palm[:, 2], .03, .032)]
    data = track()[i]
    x = max(0., min((t-START)*RATE, len(data)-1))
    n = min(int(x), len(data)-2)
    angles = data[n]+(x-n)*(data[n+1]-data[n])
    for j, local in enumerate(tips(palm, angles, 2*i-1)):
        chain = local+w
        if j != 4:
            rods.append((w, chain[0], .024, .014))
        for k, (p, q) in enumerate(zip(chain, chain[1:])):
            r = (.018, .013)[k] if j == 4 else RADII[k]
            rods.append((p, q, r, r*(.74 if j == 4 else .82)))
    return rods+[(s, e, .057, .04)]
