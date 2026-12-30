"""#53/03. Parcels discharged by a V plough. SI units. See contact.md."""
from typing import NamedTuple
import numpy as np

G = 9.81


class Flight(NamedTuple):
    origin: np.ndarray     # track station at the instant of release
    forward: np.ndarray    # displacement along original tangent
    right: np.ndarray      # signed offset from track centre
    up: np.ndarray         # height above rail
    mass: np.ndarray       # kg represented by this parcel
    age: np.ndarray        # seconds since release
    dust: np.ndarray       # fragmented since release
    index: np.ndarray      # stable parcel index


def _integrate(pos, vel, drag, breakup, flakes, wind, ground, dt):
    """Gravity half-kick, exact relative quadratic drag, gravity half-kick."""
    history = [pos.astype('f')]
    landing = np.full(len(pos), np.inf)
    i = np.arange(len(pos))
    k = 0
    while i.size:
        if k*dt > 30:
            raise RuntimeError("Check ground level and particle flight time")
        v = vel[i]
        v[:, 2] -= .5*G*dt
        u = v-wind[i]
        c = np.where((k+.5)*dt >= breakup[i], flakes[i], drag[i])
        b = c*np.linalg.norm(u, axis=1)*dt
        # log1p(b)/b integrates u(t) = u0 / (1 + c |u0| t)
        advance = np.divide(np.log1p(b), b, out=np.ones_like(b), where=b>0)
        delta = dt*(wind[i]+u*advance[:, None])
        v = wind[i]+u/(1+b[:, None])
        v[:, 2] -= .5*G*dt
        vel[i] = v
        hit = pos[i, 2]+delta[:, 2] <= ground
        j = i[hit]
        alpha = (ground-pos[j, 2])/delta[hit, 2]
        landing[j] = (k+alpha)*dt
        delta[hit] *= alpha[:, None]
        pos[i] += delta
        pos[j, 2] = ground
        history.append(pos.astype('f'))
        k += 1
        i = i[~hit]
    return np.asarray(history), landing


class Snow:
    """Precompute once from a train simulation, then sample at arbitrary times."""
    def __init__(self, times, stations, depths, *, half_width=1.7, angle=120.,
                 density=100., wind=(-.5, .25), ground=0., spacing=.2,
                 dt=1/90, seed=5303):
        t, s, h = (np.asarray(x, dtype=float) for x in (times, stations, depths))
        if (t.ndim != 1 or t.size < 2 or t.shape != s.shape or t.shape != h.shape
                or not np.isfinite([t,s,h]).all() or np.any(np.diff(t)<=0)
                or np.any(np.diff(s)<0) or np.any(h<0)):
            raise ValueError("Supply increasing times, nondecreasing stations and nonnegative depths")
        if min(half_width,density,spacing,dt)<=0 or not 0 < angle < 180 or ground > 0:
            raise ValueError("Check width, density, spacing, dt, included angle and ground<=0")
        self.dt = dt
        # Each slice removes its volume once. Split during long frame intervals.
        ds = np.diff(s)
        count = np.maximum((ds>0).astype(int),np.ceil(ds/spacing-1e-10).astype(int))
        j = np.repeat(np.arange(len(ds)), count)
        frac = (np.arange(j.size) - (np.cumsum(count)-count)[j] + .5)/count[j]
        depth = h[j]+frac*np.diff(h)[j]
        covered = depth>0
        j, frac, depth = j[covered], frac[covered], depth[covered]
        section = half_width*density*depth*ds[j]/count[j]
        # In each half-section two coherent parcels, one bank load and one
        # parcel fragmenting in flight. The weights sum to one per side.
        self.mass = (section[:,None]*np.tile([.29,.29,.38,.04],2)).ravel()
        self.side = side = np.tile([-1]*4+[1]*4, j.size)
        self.kind = kind = np.tile([0,0,1,2]*2, j.size)
        self.born = np.repeat(t[j]+frac*np.diff(t)[j],8)
        self.origin = np.repeat(s[j]+frac*ds[j],8)
        # Integral of a linear cross-slope over each half of the blade.
        cross = .82 + .10*np.sin(.48*self.origin) + .06*np.cos(1.24*self.origin)
        factor = 1 + .5*side*cross
        self.mass *= factor
        speed = np.repeat(ds[j]/np.diff(t)[j],8)
        depth = np.repeat(depth,8)*factor
        rng = np.random.default_rng(seed)
        def spread(a,b):
            return rng.uniform(a,b,len(speed))
        # Inelastic normal impulse, including local surface-angle variation.
        bank = kind == 1
        fill = np.minimum(depth/.7,1.)
        pitch = np.deg2rad(7+32*fill**2.1+spread(-9,7))
        pitch[bank] *= .36
        az = np.clip(np.deg2rad(angle/2+spread(-7,7)),.02,np.pi/2-.02)
        normal = np.column_stack((np.sin(az)*np.cos(pitch),
                                  side*np.cos(az)*np.cos(pitch),np.sin(pitch)))
        transfer = spread(.80,1.05)
        transfer[bank] *= .34
        self.velocity = normal*(speed*normal[:,0]*transfer)[:,None]
        # Equal and opposite rate of momentum change over each train interval.
        self.reaction = np.zeros((len(t)-1,3))
        np.add.at(self.reaction,np.repeat(j,8),-self.velocity*self.mass[:,None])
        self.reaction /= np.diff(t)[:,None]
        z = .12+np.minimum(depth,.82)*spread(.35,1.)
        z[bank] *= .6
        self.start = np.column_stack((np.zeros_like(z),side*half_width,z))
        self.breakup = np.where(kind==2,spread(.22,.68),np.inf)
        # k = rho_air * Cd * A / (2*m), spheres approximating compact clumps.
        diameter = np.minimum(spread(.045,.14),np.maximum(depth,.005))
        drag = 3*1.25*.65/(4*180*diameter)
        flakes = G/spread(.55,1.15)**2
        self.landed = np.empty_like(speed)
        self.rest = np.empty_like(self.start)
        self.groups = []
        angle = (np.minimum(self.origin,130-self.origin)-26)/210
        wind_local = np.column_stack((1.6*np.sin(angle)-.5*np.cos(angle),
                                     1.6*np.cos(angle)+.5*np.sin(angle),np.zeros_like(angle)))
        # Separate long, light trajectories to bound the history buffer.
        for mask in (kind != 2,kind == 2):
            ix = np.flatnonzero(mask)
            if not ix.size:
                continue
            path, life = _integrate(self.start[ix],self.velocity[ix],drag[ix],
                                    self.breakup[ix],flakes[ix],wind_local[ix],
                                    ground,dt)
            self.landed[ix] = self.born[ix]+life
            self.rest[ix] = path[-1]
            self.groups.append((ix,path))

    def flight(self,t):
        """Full state. Use the original track basis for exact airborne points."""
        live = (self.born <= t) & (t < self.landed)
        ix = np.flatnonzero(live)
        p = np.empty((ix.size,3))
        for ids,path in self.groups:
            local = np.flatnonzero(live[ids])
            i = ids[local]
            age = t-self.born[i]
            step = (age/self.dt).astype(int)
            end = np.minimum((step+1)*self.dt,self.landed[i]-self.born[i])
            a = (age-step*self.dt)/(end-step*self.dt)
            p[np.searchsorted(ix,i)] = (path[step,local]*(1-a[:,None])
                                         +path[step+1,local]*a[:,None])
        age = t-self.born[ix]
        return Flight(self.origin[ix],*p.T,self.mass[ix],age,age>=self.breakup[ix],ix)

    def at(self,t):
        """Short form for a locally straight track. Only airborne particles."""
        f = self.flight(t)
        return f.origin+f.forward, f.right, f.up, f.mass

    def settled(self,t):
        """Cumulative deposits on the specified ground plane."""
        ix = self.landed<=t
        x,y,z = self.rest[ix].T
        return self.origin[ix]+x,y,z,self.mass[ix]
