"""One opposed pull under the return of the second runner. World units, 240 Hz."""
from functools import partial
from types import SimpleNamespace
import math
import numpy as np
import world as w
import loadpack
import grip08
import motion08 as base
from motion08 import surface

START=10.835
END=12.53


def load():
    # Normalised recruitment of the two shoulders. The opposing effort
    # outlasts the start of the pull, yielding only under load.
    x=np.zeros(5)
    v=np.zeros_like(x)
    rate=np.array([10.,7.2,18.,12.5,13.])
    record=[]
    for i in range(w.index(START),w.index(END)+1):
        t=i/w.HZ
        reach,draw,loop,lean,bag=x
        held=t<w.FREE
        force=draw-.68*reach if held else 0.
        target=np.array([float(t<11.405),float(11.115<t<w.RING),force,
                         .88*loop+.12*force,lean])
        v+=(rate**2*(target-x)-1.68*rate*v)*w.dt
        x=x+v*w.dt
        record.append(x.copy())
    return np.array(record)


STATE=load()


def state(t):
    return STATE[w.index(t)-w.index(START)]


def pivot(p,t):
    # Rotate about the load-bearing pelvis. The feet stay in their old
    # contacts. The small lateral shift comes from rolling the shoulders.
    q=state(t)[3]
    c,s=math.cos(.137*q),math.sin(.137*q)
    u,v=math.cos(.088*q),math.sin(.088*q)
    rot=np.array([[c,-s,0.],[u*s,u*c,v],[-v*s,-v*c,u]])
    return lambda pt:p+rot@(pt-p),rot


def pose(a,t):
    p=base.pose(a,t)
    if a.name=='heavy' and START<t<END:
        move,_=pivot(p['hip'],t)
        for k in p:
            if k.split('_')[-1] in ('head','neck','shoulder','wrist','elbow'):
                p[k]=move(p[k])
    return p


def rig(a,t,C):
    raw=loadpack.rig(a,t,C)
    if a.name!='heavy' or not START<t<END:return raw
    top,axis,n,r,size,root,loop,seam,tug=raw
    move,rotate=pivot(w.pose(a,t)['hip'],t)
    _,_,grip,lean,bag=state(t)
    tension=np.array([-.018,-.044,-.008])*grip
    tension[2]-=.022*(grip-lean)
    # The webbing moves first, the top seam follows, the bottom swings.
    swing=rotate@axis+(bag-lean)*np.array([.072,0.,.045])
    swing*=np.linalg.norm(axis)/np.linalg.norm(swing)
    return (move(top)+.27*tension,swing,rotate@n,rotate@r,size,move(root),
            move(loop)+tension,move(seam)+.43*tension,tug)


def anchor(t,C):
    return w.project(rig(w.actors[0],t,C)[6],C)


def visibility(t,power):
    # Only amplify the existing return from the loaded webbing. The hand
    # stays dark in silence and the ring takes over at its original cue.
    if START<t<w.RING:
        power=min(1.,power*(1.+.65*max(0.,state(t)[2])))
    return base.visibility(t,power)


def effort(t):
    if not START<t<END:return np.zeros(3),0.
    reach,draw,loop,_,_=state(t)
    action=draw-.52*reach
    return np.array([.014,-.066,-.043])*action, action+13.*(action-loop)


def displacement(t):
    # Excess displacement from the extra pull in the release camera.
    C=w.cam(t)
    def metric(p):
        x,y,d=p
        return np.array([(x-68)*d/C[3],(C[4]-y)*d/(.665*C[3]),d])
    return metric(anchor(t,C))-metric(loadpack.anchor(t,C))


DELTA=displacement(w.FREE)
VELOCITY=(DELTA-displacement(w.FREE-.025))/.025


def recovery(age):
    # The base solver already adds the residual velocity of the 08 loop.
    # Unload the additional stretch with a critically damped response.
    k=20.
    return (DELTA+(VELOCITY+k*DELTA)*age)*math.exp(-k*age)-DELTA*(1+age/.025*math.exp(-13*age))


solve=partial(grip08.arm,effort=effort,recovery=recovery)
grip=SimpleNamespace(arm=solve,bones=partial(grip08.bones,solve=solve),
                     draw=partial(grip08.draw,solve=solve))
