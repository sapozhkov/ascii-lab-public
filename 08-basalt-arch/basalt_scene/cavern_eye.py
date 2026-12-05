"""Geometry, lids, and gaze for the cavern eye."""
import numpy as np

OPEN, WIDE, SACCADE, FIXED = 336, 348, 358, 362
EYE_X, EYE_Z, EYE_HALF = -1.85, 4.32, 4.20
GLOBE = np.array([EYE_X, 28.45, EYE_Z], dtype=np.float32)


def aperture(frame, smooth):
    return smooth(OPEN, WIDE, frame)


def lids(x, z, frame, smooth):
    u = (x-EYE_X)/EYE_HALF
    v = z-EYE_Z
    taper = np.maximum(1-u*u,0)**.83
    seam = taper*(.16 + .18*np.sin(2.6*u) + .065*np.sin(14*u + .8)) + .14*(x-EYE_X)
    gap = aperture(frame,smooth)*taper
    upper = seam + gap*(.78-.24*u+.13*np.cos(4.5*u))
    lower = seam - gap*(2.19+.37*u-.14*np.sin(5*u))
    return u, v, taper, upper, lower


def rear_depth(x, z):
    # Analytic y, with a small bounded fixed-point solve for the folds.
    base = (25.4 + 1.8*np.sin(x*.51) + .68*np.cos(z*.72+x*.31)
            + .70*np.cos(x*2.19+.55*np.sin(z*.56))
            + .21*np.cos(x*4.9+.72*np.sin(z*.73)) + .08*np.cos(x*11.2+z*1.7))
    y = base
    for _ in range(5):
        y = base + .15*np.sin(z*2.1+y*1.19)
    return y


def eye_shape(x, z, frame, smooth):
    u, v, taper, upper, lower = lids(x, z, frame, smooth)
    rock = rear_depth(x,z)
    opening = aperture(frame, smooth)
    skin = taper*(.92 + .08*np.cos(11*u + .4))
    top = v-upper
    bottom = lower-v
    exposed = (np.abs(u)<1) & (top<0) & (bottom<0)
    crest = np.where(top >= 0, top, bottom)
    bulk = np.where(top >= 0, .58, .43)
    # A rolled outer face, embedded in the basalt. Its outer depth blends back
    # to the original folded wall before the skin becomes stone.
    roll = np.exp(-((crest-.13)/bulk)**2)*(crest>=0)
    fold = np.exp(-((crest-.58)/.22)**2)*(crest>=0)
    edge = np.exp(-((crest-.02)/.105)**2)
    lip = rock - skin*((.15+.25*opening)*roll+(.052+.033*opening)*fold-.17*edge)
    dome = GLOBE[1]-np.sqrt(np.maximum(4.34**2-(x-EYE_X)**2-(z-EYE_Z)**2,.37))
    bed = rock+.32+.32*u*u
    blend = np.maximum(.65-np.abs(dome-bed), 0)/.65
    globe = np.maximum(dome, bed)+blend**2*.1625
    return np.where(exposed, globe, lip), exposed, skin*(roll+.17*fold), edge*skin


def eye_hits(origin, ray, depth, ids, frame, smooth, unit):
    p = origin+ray*depth[:,None]
    ix = np.flatnonzero((ids==0)&(p[:,1]>21.6)&(np.abs(p[:,0]-EYE_X)<EYE_HALF+.65)
                        &(np.abs(p[:,2]-EYE_Z)<3.7))
    r = ray[ix]
    start = depth[ix]-.78
    lo, hi = start.copy(), start.copy()
    done = np.zeros(len(ix), dtype=bool)

    def sample(travel):
        q = origin+r*travel[:,None]
        surface = eye_shape(q[:,0],q[:,2],frame,smooth)[0]
        return q[:,1]>=surface

    for step in range(1, 112):
        t = start+step*.065
        solid = sample(t)
        hi[~done] = t[~done]
        done |= solid
        lo[~done] = t[~done]
        if done.all():
            break
    for _ in range(7):
        mid = (lo+hi)*.5
        solid = sample(mid)
        hi = np.where(solid,mid,hi)
        lo = np.where(solid,lo,mid)
    q = origin+r*hi[:,None]
    x, y, z = q.T
    _, exposed, skin, edge = eye_shape(x,z,frame,smooth)
    mask = done & (exposed | (skin > .016) | (edge > .035))
    x, z = x[mask], z[mask]
    dx = eye_shape(x+.024,z,frame,smooth)[0]-eye_shape(x-.024,z,frame,smooth)[0]
    dz = eye_shape(x,z+.024,frame,smooth)[0]-eye_shape(x,z-.024,frame,smooth)[0]
    normal = unit(np.column_stack((dx,np.full_like(dx,-.048),dz)))
    return ix[mask], hi[mask], normal, exposed[mask], skin[mask], edge[mask]


def gaze_target(frame, position, smooth, unit):
    heading = unit(position-GLOBE)
    aimed = GLOBE + 4.34*heading
    shift = 1-smooth(SACCADE, FIXED, frame)
    return aimed[[0,2]] + shift*np.array([-1.52,1.05])


def eye_light(p, n, depth, state, frame, skin, edge, exposed, smooth, unit, absorb):
    x, y, z = p.T
    u, v, taper, upper, lower = lids(x,z,frame,smooth)
    pool = np.exp(-((x+.85)/5.4)**2-((z-2.6)/5.8)**2)*(1.05+.47*np.cos(x*1.55+z*.44))
    nx = np.maximum(np.sum(n*[.28,-.65,.70], axis=1),0)
    freckle = .74+.13*np.sin(x*29+z*14)+.13*np.cos(z*38-x*12)
    folds = .74+.26*np.cos(x*5.3+z*15+1.1*np.sin(x*7.2))
    lid = np.array([.205,.285,.247])*(pool*(.28+.92*nx)*freckle*folds)[:,None]
    lid += edge[:,None]*np.array([.19,.115,.065])*pool[:,None]

    aim = gaze_target(frame,state[0],smooth,unit)
    dx, dz = x-aim[0], z-aim[1]
    r = np.hypot(dx*.93,dz*1.16)
    a = np.arctan2(dz*1.16,dx*.93)
    flutes = .75+.16*np.sin(a*28+5.5*r+.8*np.sin(a*13))+.12*np.cos(a*43-9*r)
    ring = (1-smooth(1.43,1.92,r)) * (.84+.16*np.sin(r*16+np.cos(a*21)))
    iris = np.array([2.0,.79,.22])*(flutes*ring)[:,None]
    membrane = np.array([.25,.31,.24])*(.75+.25*np.cos(z*4-x*3))[:,None]
    # Horizontal slit with rounded shoulders, retained as gaze tracks the vehicle.
    pupil = ((dx/1.31)**4 + (dz/.35)**4)**.25
    iris = (iris + membrane*(1-.53*ring[:,None]))*(.050+.95*smooth(.91,1.10,pupil))[:,None]
    rimshade = smooth(.03,.45,np.minimum(upper-v,v-lower))
    light = pool*(.41+.98*rimshade)*(1-.62*smooth(.69,1.,np.abs(u)))
    iris *= light[:,None]
    # The catchlight stays with the curved wet surface when the pupil moves.
    glint = np.exp(-((x-(EYE_X+.19))/.24)**2-((z-(EYE_Z+.42))/.16)**2)
    iris += (3.10*glint*pool*rimshade)[:,None]*[.92,1.01,1.03]
    color = np.where(exposed[:,None],iris,lid)
    return color*np.exp(-depth[:,None]*absorb)
