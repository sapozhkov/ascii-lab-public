"""Local geometry and materials for the burrow, in world metres."""
import numpy as np

from .eel_motion import FIRST as NECK_START, PEAK as NECK_OUT, RETREAT as NECK_FOLD, HIDDEN as NECK_GONE, centerline
BURROW = np.array([-3.97, 11.57, 3.66], dtype=np.float32)
NECK_BOX = np.array([(-5.22, 10.70, 2.30), (-2.08, 14.10, 5.86)])


def norm(v):
    return np.linalg.norm(v, axis=-1)


def unit(v):
    return v / np.maximum(norm(v)[..., None], 1e-7)


def smooth(a, b, x):
    u = np.clip((x-a)/(b-a), 0, 1)
    return u*u*(3-2*u)


def axial_color(p, n, distance, state, frame, phase_term, shadows, absorb):
    """Soft rock bounce on wet skin, plus spill from the existing spots."""
    key = np.clip(n @ np.array([.68, -.48, .55]), 0, 1)
    crest = np.clip(n @ np.array([.48, -.12, .87]), 0, 1)**7
    x, y, z = (p-BURROW).T
    folds = .5 + .5*np.sin(15*z + 10*y + 3*np.sin(8*x+3*y))
    grain = .86 + .14*np.sin(33*z+22*x)*np.cos(28*y-12*x)
    skin = (.66 + .69*key + .17*folds)[:, None]*np.array([.29, .38, .32])
    skin += (crest*(.77+.23*folds))[:,None]*np.array([.37,.41,.30])
    spine, _ = neck_curve(frame)
    mid = spine[-3]
    jaw_axis = unit(spine[-1]-spine[-4])
    jaw_side = unit(np.cross(jaw_axis, [0., 0., 1.]))
    side = (p-mid) @ jaw_side
    along = (p-mid) @ jaw_axis
    hinge = np.exp(-((along-.05)/.32)**4)
    groove = hinge*np.exp(-((p[:,2]-mid[2]+.115-.25*along-.1*side)/.049)**2)
    skin *= (grain*(1-.44*groove))[:, None]
    for lamp, (source, axis) in enumerate(zip(*state[2:])):
        spot, length = phase_term(axis, p-source, lamp)
        diffuse = np.clip(np.sum(n*unit(source-p), axis=1), 0, 1)
        lit = spot*diffuse > .001
        spill = 29*spot[lit]*diffuse[lit]*shadows(source, p[lit])/(2+length[lit]**2)
        skin[lit] += spill[:, None]*np.array([.20,.38,.39])
    return skin*np.exp(-distance[:, None]*absorb)


def burrow_cut(p):
    x, y, z = (p-BURROW).T
    y = y - .16*x - .11*z - .052*np.sin(z*7.3)
    width = .43*(.68 + .32*np.cos(z*2.5))*(1+.10*np.sin(14*z+2*x))
    length = np.sqrt(((x+.53)/.96)**2 + (y/width)**2 + ((z+.035)/.96)**2)
    return (.98-length)*.37


def burrow_rock(p, terrain):
    x, y, z = (p-BURROW).T
    side = y - .15*x - .11*z - .052*np.sin(z*7.3)
    taper = np.maximum(1-((z+.035)/.91)**2, 0)
    ridge = .17*taper*np.exp(-((side+.37)/.125)**2-(x/.58)**2)
    ridge *= .76+.24*np.sin(8*z+.6)**2
    return np.maximum(terrain(p)-ridge, burrow_cut(p))


def burrow_bounce(p, surface):
    x, y, z = (p-BURROW).T
    side = y - .15*x - .11*z - .052*np.sin(z*7.3)
    taper = np.maximum(1-((z+.035)/.92)**2, 0)
    recess = np.exp(-(side/.36)**4)*taper*smooth(.06,.45,-x)
    crest = np.exp(-((side+.34)/.11)**2-(x/.34)**2)*taper
    crest *= .67+.33*np.sin(8.3*z+.9)**2
    return surface*(1-.90*recess[:,None])+crest[:,None]*np.array([.14,.255,.26])


def neck_curve(frame):
    return centerline(frame, BURROW)


def neck_distance(p, curve):
    if curve is None:
        return np.full(len(p), 20.)
    points, radii = curve
    # Flatten the cross section vertically. Interpolate radii along the spine.
    scale = np.array([1., 1., 1.19], dtype=np.float32)
    step = np.diff(points, axis=0)*scale
    offset = (p[:, None] - points[:-1])*scale
    t = np.clip(np.sum(offset*step, axis=2)/np.maximum(np.sum(step**2, axis=1), 1e-6), 0, 1)
    ds = norm(offset-t[..., None]*step) - radii[:-1] - t*np.diff(radii)
    return ds.min(axis=1)/1.19


def burrow_hits(eye, rays, depth, ids, frame, terrain):
    curve = neck_curve(frame)
    inv = 1/np.where(np.abs(rays) > 1e-7, rays, 1e-7)
    aa, bb = (NECK_BOX[:, None, :]-eye)*inv
    begin = np.maximum(np.minimum(aa, bb).max(axis=1), .19)
    end = np.maximum(aa, bb).min(axis=1)
    baseline = eye+depth[:, None]*rays
    near_mouth = np.all(np.abs(baseline-BURROW) < [.64, .59, .96], axis=1)
    cavity = (ids == 0) & near_mouth
    end = np.where(cavity, end, np.minimum(end, depth+.006))
    idx = np.flatnonzero(end > begin)
    if not len(idx):
        return None
    ray, travel, stop = rays[idx], begin[idx], end[idx]
    kinds = np.full(len(idx), -1, dtype=np.int8)
    active = np.arange(len(idx))
    for _ in range(98):
        p = eye+ray[active]*travel[active,None]
        rock = burrow_rock(p, terrain)
        skin = neck_distance(p, curve)
        d = np.minimum(rock, skin)
        hit = d < .010
        kinds[active[hit]] = np.where(skin[hit] < rock[hit], 9, 0)
        active = active[~hit]
        travel[active] += np.maximum(.016, .66*d[~hit])
        active = active[travel[active] <= stop[active]]
        if not len(active):
            break
    keep = (kinds >= 0) & ((kinds == 9) | cavity[idx])
    idx, travel, kinds = idx[keep], travel[keep], kinds[keep]
    p = eye+rays[idx]*travel[:, None]
    n = []
    for dv in np.eye(3)*.018:
        a, b = p+dv, p-dv
        d = burrow_rock(a, terrain)-burrow_rock(b, terrain)
        skin = kinds == 9
        d[skin] = neck_distance(a[skin], curve)-neck_distance(b[skin], curve)
        n.append(d)
    return idx, travel, kinds, unit(np.column_stack(n))
