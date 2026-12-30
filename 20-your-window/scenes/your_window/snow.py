"""Snow and window timing. Coordinates in metres. Camera faces +z, +y points down."""
import numpy as np

FPS = 30
N = 285
PERIOD = N / FPS
FOCAL = 1680
FACADE = 55.0
LAMP = 23.0
CENTER = np.array([540, 1233])
HEIGHT = (1250 - CENTER[1]) / FOCAL * FACADE
G = 9.81

def to_world(xy, z):
    return (xy - CENTER) * z / FOCAL

def project(p, shift=0.):
    return (p[:, :2] - [shift,0]) * FOCAL / p[:, 2:3] + CENTER

def acceleration(pos, vel, vt, t):
    x, y, z = pos.T
    phase = 2 * np.pi * t / PERIOD
    gust = np.sin(2*phase + .42*y - .38*x)
    drift = np.cos(2*phase - .56*y + .73*z)
    wind = np.zeros_like(vel)
    wind[:, 0] = .08 + .18*gust + .13*drift
    wind[:, 1] = .055 * np.sin(phase + x)
    slip = wind - vel
    speed = np.linalg.norm(slip, axis=1)
    drag = G * speed / vt**2
    return slip * drag[:, None] + [0, G, 0]

def snowfall():
    # Emit an identical population every period, then fold the complete
    # histories onto the exposure clock. A flake can live for >3 periods.
    rng = np.random.default_rng(2712)
    count = 690
    z = np.r_[rng.uniform(50,54.9,345), rng.uniform(18,29,345)]
    x = rng.uniform(-190,1220,count)
    x[345:435] = rng.uniform(-105,195,90)
    birth = rng.integers(N,size=count)
    vt = rng.uniform(.51,1.03,count)
    pos = np.c_[(x-CENTER[0])*z/FOCAL, -1273*z/FOCAL, z]
    vel = np.c_[np.zeros(count),vt,np.zeros(count)]
    # Reference tracer under right edge of shade. A second one near sill.
    pos[345] = [*to_world([185,755],23.3),23.3]
    pos[0] = [*to_world([859,1117],54.35),54.35]
    birth[[345,0]]=0
    # Spawn these two above the frame at negative time by rewinding
    # the same numerical integrator's horizontal/vertical displacement.
    vt[[345,0]]=[.62,.80]
    vel[[345,0],1] = vt[[345,0]]
    dt = 1 / (3*FPS)
    for a,lag in [(345,14),(0,49)]:
        goal=pos[a].copy()
        birth[a] = -lag*FPS
        pos[a,1] -= lag*vt[a]
        for _ in range(4):
            p,v = pos[a:a+1].copy(), vel[a:a+1].copy()
            for k in range(lag*FPS):
                v += acceleration(p,v,vt[a:a+1],(k/FPS-lag))*dt*3
                p += v*dt*3
            pos[a,:2] += goal[:2] - p[0,:2]
    samples = [[] for _ in range(N)]
    for i in range(97*FPS):
        live = (pos[:,1] < HEIGHT) & (project(pos)[:,1] < 1320)
        ix = np.flatnonzero(live)
        if len(ix)==0: break
        accel = acceleration(pos,vel,vt,(birth+i)/FPS)
        data = np.c_[pos,vel,accel,np.arange(count), i+np.zeros(count)]
        for j in ix[(ix%2 == 0) | (ix == 345)]:
            samples[(birth[j]+i)%N].append(data[j])
        for k in range(3):
            if k:
                accel = acceleration(pos,vel,vt,(birth+i+k/3)/FPS)
            vel += dt*accel
            pos += dt*vel
    return [np.array(a) for a in samples]

TWO = ('111','001','111','100','111')
ZERO = ('111','101','101','101','111')
SEVEN = ('111','001','001','001','001')
DATE = [a+'0'+b for a,b in zip(TWO,ZERO)]
DATE += ['0000000']
DATE += [a+'0'+b for a,b in zip(TWO,SEVEN)]
MASK = np.array([[c=='1' for c in row] for row in DATE])
R, C = np.indices(MASK.shape)
WINDOWS = np.c_[265 + C.ravel()*100, 344 + R.ravel()*80]

def controller():
    # A gated relay in (6,6) connects the stem to the horizontal bus.
    on = np.full(MASK.shape, np.inf)
    on[10,6] = 0.
    for row in (9, 8, 7, 6):
        on[row,6] = on[row+1,6] + 1/6
    for col in (5,4,3):
        on[6,col] = on[6,col+1] + 1/6
    # From the splitter the pulse is relayed through all dark cells too.
    for hop in range(1,10):
        targets = abs(R-6) + abs(C-3) == hop
        on[targets] = np.minimum(on[targets],on[6,3] + .520*hop + .042*(3-C[targets]) - .21*(9-hop)/8)
    off = 7.5 + .084*(R+C)
    off[-1,-1] = np.inf
    charge = np.zeros_like(on)
    powers = []
    for frame in range(2*N):
        t = frame % N / FPS
        signal = (t >= on) & (t < off) & MASK
        charge = light_step(charge, signal)
        powers.append(charge.copy().ravel())
    return np.array(powers[N:]), on, off


def light_step(level, target):
    dt = 1 / FPS
    lag = 0.065
    gain = 1 - np.exp(-dt / lag)
    gap = target - level
    return level + gain * gap
