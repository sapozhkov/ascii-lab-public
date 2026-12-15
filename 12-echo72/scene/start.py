"""Local acoustic projection for #72. x,z in metres, y is height."""
import numpy as np
import math
from pathlib import Path

import cv2
from dataclasses import dataclass
ROOT=Path(__file__).resolve().parent

import gait

import study as s
from study import X,Y,box,dice,shark_fill,blur
cv2.setNumThreads(2)
FPS=30
END=8.6
GLASS=3.445
CRASH=(-1.27,2.29)
CALL=[2.40,3.99,5.40,6.42,7.26,7.97]
@dataclass
class Actor:
    name:str
    height:float
    speed:float
    start:float
    x0:float
    z:float
    def __post_init__(self):
        self.run=gait.Runner(height=self.height,speed=self.speed,duration=5.2)
        self.shift=self.x0-self.run.pose(0)['hip'][0]
    def point(self,t):
        return self.x0+(t-self.start)*self.speed,self.z
    def pose(self,t):
        p=self.run.pose(max(0,t-self.start))
        # Two lanes, with transverse distances set from the central joint.
        out={}
        for k,(x,y) in p.items():
            lateral=.092 if k.endswith(('toe','heel','ankle','hip','knee')) else .18
            dev=-1 if k.startswith('l_') else 1 if k.startswith('r_') else 0
            out[k]=(x+self.shift,y,self.z+dev*lateral*self.height/1.76)
        return out
actors=[Actor('heavy',1.78,3.28,4.84,-.81,3.76),Actor('light',1.54,3.52,4.72,-.19,2.89)]
steps=[]
for a in actors:
    for i,c in enumerate(a.run.contacts):
        t=a.start+c
        if t>END:break
        p=a.pose(t)
        foot='l_toe' if i%2==0 else 'r_toe'
        steps.append((t,a,p[foot],i))
steps.sort(key=lambda r:r[0])
def clamp(v,lo,hi):return min(max(v,lo),hi)
HZ = 240
START = 5.55
AIR = 26                     # airborne ticks
G = gait.G


def source(t, a, hits, lead=0.):
    """Last return corrected by velocity inferred from the same footfall train."""
    s0, _, (x, _, z), _ = hits[-1]
    speed = 0. if len(hits) < 2 else (x - hits[-2][2][0]) / (s0 - hits[-2][0])
    if t > CALL[2] + .068:
        s0 = max(c for c in CALL if t >= c + .068)
        x, z = a.point(s0)
    return x + speed * (t - s0 + lead), z, speed


def push(x, z, vx, vz, target, launch):
    """Per-tick acceleration from the floor. One plant, then free flight."""
    tx, tz, speed = target
    v = math.hypot(vx, vz)
    stance = round(HZ * (.19 + .088 * max(0., 1. - v / 4.8)))
    # Aim just inside the runner's lane. Limit the drive along the ground.
    ax = (speed + clamp(.72 * (tx - x), 0., 1.65) - vx) / .34
    az = (1.23 * (tz - .94 - z) - vz) / .34
    scale = min(1., 3.18 / max(.01, math.hypot(ax, az)))
    u = (np.arange(stance) + .5) / stance
    load = np.sin(math.pi * u)
    if launch:
        load *= 2 * u       # stationary start: sink before the first push
    # Exact vertical impulse for +/- g * flight / 2 at lift-off and landing.
    load *= (stance + AIR * (.5 if launch else 1.)) / load.sum()
    # At steady speed the early braking and late propulsion integrate to zero.
    along = 2.9 * (2 * u - 1.) / max(1., v)
    return np.stack((load * (ax * scale + along * vx),
                     load * (az * scale + along * vz), G * load), axis=1)


def _simulate():
    dt = 1 / HZ
    x = z = vx = vz = yaw = omega = 0.
    y = 1.55
    vy = 0.
    f, horizon = 97., 41.
    out, contacts = [], []
    forces = np.zeros((round(END * HZ) + 2, 3))
    first = plant = round(START * HZ)
    for i in range(len(forces)):
        t = i * dt
        heard = [row for row in steps if row[0] < t - .096]
        if i <= first:
            # Keep the exact projection, cue timing and framing of probe 03.
            goal, target_f, horizon_goal = 0., 97., 41.
            if t > GLASS + .18:
                goal, horizon_goal = -.312, 34.
            if heard:
                bearings = []
                for a in actors:
                    hits = [row for row in heard if row[1] == a]
                    if not hits:
                        continue
                    pred, zs, _ = source(t, a, hits, lead=.12)
                    bearings.append(math.atan2(pred, zs))
                goal = sum(bearings) / len(bearings)
                if t > 5.1:
                    radius = math.hypot(*actors[0].point(t))
                    target_f = min(165, 60 * radius)
                    horizon_goal = 52 - .69 * f * .69 / max(2.25, radius)
            f += (target_f - f) * dt * 5.1
        else:
            # Chase the broad runner. Predict both source and listener for the
            # lag of the head; the sound locates the runner, not the camera.
            tx, tz, speed = source(t, actors[0], [r for r in heard if r[1] == actors[0]])
            dx = tx + .095 - x + .155 * (speed - vx)
            dz = tz - z - .155 * vz
            goal = math.atan2(dx, dz)
            horizon_goal = 52 - .665 * f * (.69 + .30 * (y - 1.55)) / math.hypot(dx, dz)
        acc = clamp(117 * (goal - yaw) - 19.3 * omega, -14, 14)
        omega = clamp(omega + acc * dt, -2.10, 2.10)
        yaw += omega * dt
        horizon += (horizon_goal - horizon) * dt * 6.2
        out.append([x, z, yaw, f, horizon, vx, vz, y])
        if i < first:
            forces[i,2] = G
            continue
        if i == plant:
            target = source(t, actors[0], [r for r in heard if r[1] == actors[0]])
            impulse = push(x, z, vx, vz, target, i == first)
            stop = min(len(forces), i + len(impulse))
            forces[i:stop] = impulse[:stop-i]
            plant = i + len(impulse) + AIR
            if i > first:    # The initial push starts with the foot on the floor.
                contacts.append(t)
        ax, az, normal = forces[i]
        ay = normal - G
        x += (vx + .5 * dt * ax) * dt
        z += (vz + .5 * dt * az) * dt
        y += (vy + .5 * dt * ay) * dt
        vx += ax * dt
        vz += az * dt
        vy += ay * dt
    return np.array(out), contacts, forces


def camera():
    """As in 03, return the trajectory. Column 7 adds the listener's height."""
    return _simulate()[0]


TRACK, hunter, REACTION = _simulate()
runlen = np.r_[0., np.cumsum(np.linalg.norm(np.diff(TRACK[:, :2], axis=0), axis=1))]


def cam(t):
    return TRACK[min(len(TRACK)-1,max(0,round(t*HZ)))]
def eye(C):
    return C[7] if len(C)>7 else 1.55

def project(point,C):
    a,h,b=point
    x,z,yaw,f,y0,*_=C
    dx=a-x;dz=b-z
    right=math.cos(yaw)*dx-math.sin(yaw)*dz
    d=max(.15,math.sin(yaw)*dx+math.cos(yaw)*dz)
    return np.array([68+f*right/d,y0+f*.665*(eye(C)-h)/d,d])
def room(C):
    x,z,yaw,f,y0,*_=C
    ux=(X-68)/f;uy=(Y-y0)/(.665*f)
    dx=np.cos(yaw)*ux+np.sin(yaw)
    dz=np.cos(yaw)-np.sin(yaw)*ux
    dep=np.full_like(X,42.)
    gain=np.zeros_like(X)
    def hit(d,keep,value):
        take=keep&(d>0)&(d<dep)
        gain[take]=np.broadcast_to(value,X.shape)[take]
        dep[take]=d[take]
    def panel(b,x0,x1,h0,h1,reflection):
        d=(b-z)/(dz+1e-8)
        u=x+dx*d;h=eye(C)-uy*d
        hit(d,(u>x0)&(u<x1)&(h>h0)&(h<h1),reflection)
    panel(4.4,-4,-2.32,0,3.5,.19)
    panel(4.4,-1.06,-.38,0,3.5,.22)
    panel(4.4,-2.32,-1.06,2.43,3.5,.23)
    for edge in [-2.39,-1.09]:
        panel(4.32,edge,edge+.11,0,2.49,.83)
        panel(4.28,edge,edge+.045,0,2.48,.35)
    panel(4.31,-2.39,-.98,2.39,2.51,.9)
    panel(4.29,-2.39,-.98,2.5,2.54,.48)
    panel(4.23,-.47,-.38,0,3.1,.65)
    panel(4.27,-1,-.4,.05,.14,.80)
    panel(4.27,-4,-2.4,.05,.14,.78)
    panel(4.28,-.89,-.76,1.12,1.28,.56)
    panel(2.75,-2,-.92,0,1.02,.27)
    panel(2.69,-2,-.88,.93,1.03,1.07)
    panel(2.70,-2,-.88,.81,.86,.55)
    for edge in (-1.75,-1.3,-.97):
        panel(2.73,edge,edge+.035,.04,.92,.61)
    # Window wall at the side of the corridor, intermittent returns from mullions.
    panel(5.14,-.38,21,0,3.25,.067)
    panel(5.02,-.38,21,.06,.14,.49)
    for edge in (.1,3.14,5.4,8.4,10.7,13.35,16.35):
        panel(4.95,edge,edge+.11,0,3.4,.44)
        panel(4.91,edge,edge+.036,0,3.4,.67)
        panel(4.91,edge,edge+1.52,2.31,2.4,.43)
    for b in (.21,.28):
        panel(b,2.8,18,.86,.93,.38)
    ground=eye(C)/np.maximum(uy,.00001)
    a=x+ground*dx;b=z+ground*dz
    seams=(abs(a/.43-np.round(a/.43))<.05)|(abs(b/.43-np.round(b/.43))<.05)
    hit(ground,uy>0,.108+.31*seams)
    distance=dep*np.sqrt(1+ux**2+uy**2)
    beam=np.exp(-.5*((ux/.46)**2+((uy-.11)/.5)**2))
    delay=2*distance/343
    window=np.exp(-.5*((delay-.023)/.013)**2)
    return gain*beam*window,delay,dep,x+dep*dx,eye(C)-dep*uy,z+dep*dz
