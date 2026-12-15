"""The last step closes the gap. No translation of an isolated shoulder."""
import math
from functools import partial
from types import SimpleNamespace
import numpy as np
import grip08 as g
import pull09 as old
from pull09 import surface,visibility
import world as w

webbing=True
UPPER,FORE=.316,.282
ARM=UPPER+FORE
PALM=math.hypot(.100,.028)


def lean(t):
    # Forward tilt about the hips. Tension brakes the approach at contact.
    return g.step(t-8.735,10.8)-g.step(t-9.212,13.2)


def cam(t):
    C=w.cam(t)
    if not 8.735<t<10.66:return C
    C=C.copy()
    a=.288*lean(t)
    reach=.694*math.sin(a)+.047*lean(t)
    derivative=lambda age,k: max(0.,age)*k*k*math.exp(-max(0.,age)*k)
    speed=(.694*.288*math.cos(a)+.047)*(derivative(t-8.735,10.8)-derivative(t-9.212,13.2))
    C[5]+=speed*.964
    C[6]+=speed*.266
    # Follow the runner's line of travel and bring the torso behind the hand.
    C[0]+=reach*.964
    C[1]+=reach*.266
    C[7]-=.694*(1-math.cos(a))
    C[2]+=.095*lean(t)
    C[4]+=14.*lean(t)
    return C


def metric(a,C):
    u,v,d=a
    return np.array([(u-68)*d/C[3],(C[4]-v)*d/(.665*C[3]),d])


def world_point(q,C):
    x,y,d=q
    co,si=math.cos(C[2]),math.sin(C[2])
    return np.array([C[0]+co*x+si*d,C[7]+y,C[1]-si*x+co*d])


def shoulder(t,C):
    # Half shoulder width, head-to-clavicle height and fore/aft offset.
    # The chest turns under the head. Its angular drive precedes grip.
    load=g.step(t-8.755,10.)-g.step(t-w.FREE,13.)
    cross=g.step(t-9.91,9.)-g.step(t-w.FREE,12.)
    shift,swivel=old.effort(t)
    yaw=.53*load+.52*cross
    joint=np.array([.201*math.cos(yaw),-.19-.055*load+.033*lean(t),
                    -.05+.201*math.sin(yaw)-.018*lean(t)])+shift
    return joint,swivel


def rig(a,t,C):
    raw=old.rig(a,t,C)
    if a.name!='heavy':return raw
    top,axis,n,r,size,root,loop,seam,tug=raw
    # Fixed stitch. The lifted part folds back against the strap as it
    # takes the load, with a shallow inward deflection at the hand.
    up=axis/np.linalg.norm(axis)
    lift=g.step(t-9.18,21.)-g.step(t-w.FREE,23.)
    # The load-bearing run of the strap starts below the shoulder.
    seat=g.step(t-8.43,9.)-g.step(t-w.FREE,13.)
    loop=loop-(.030+.062*seat)*up+lift*(.036*g.unit(root-seam)-.026*up)
    # The sewn end and the other end at the shoulder have distinct
    # attachment points. They are visible on either side of the grip.
    seam=seam+seat*(.070*r-.111*up)
    root=root-seat*.041*r
    return top,axis,n,r,size,root,loop,seam,tug


def anchor(t,C):
    return w.project(rig(w.actors[0],t,C)[6],C)


def approach(t,C,a):
    # Maintain separation until the loop is within reach. The fist comes
    # from below, so it cannot appear closed on a distant target.
    q=metric(a,C)
    gap=max(0.,g.CONTACT-t)
    q*=min(1.,(.49+.145*g.step(t-8.885,11.))/q[2])
    q+=min(1.,gap/.36)*np.array([.047,-.216,-.09])
    return q


def offset(t):
    C=cam(t)
    return metric(anchor(t,C),C)-metric(old.anchor(t,C),C)


DELTA=offset(w.FREE)
VEL=(DELTA-offset(w.FREE-.025))/.025


def recovery(age):
    return old.recovery(age)+(DELTA+(VEL+20.*DELTA)*age)*math.exp(-20.*age)-DELTA*(1+age/.025*math.exp(-13*age))


body=SimpleNamespace(shoulder=shoulder,approach=approach)
solve=partial(g.arm,body=body,recovery=recovery,upper=UPPER,fore=FORE)
grip=SimpleNamespace(arm=solve,bones=partial(g.bones,solve=solve),draw=partial(g.draw,solve=solve))


def forearm(t):
    C=cam(t)
    u=min(t,w.FREE)
    r=solve(t,C,anchor(u,cam(u)))
    return tuple(world_point(pt,C) for pt in r[0][:2])


def pose(a,t):
    import runner11
    return runner11.pose(a,t)


contact_pose=pose


def measure(t):
    """Distances from the eye and shoulder. Fixed palm orientation on this ray."""
    C=cam(t)
    a=anchor(t,C)
    loop=metric(a,C)
    rods=solve(t,C,a)
    if not rods:return None
    shoulder0,elbow=rods[-1][:2]
    wrist,knuckle=rods[1][:2]
    direction=g.unit(knuckle-wrist)
    across=g.unit(np.cross(direction,[0.,0.,1.]))
    to_loop=.100*direction+.028*np.cross(across,direction)
    # A grip at distance d puts the wrist at d*ray - to_loop. Intersect
    # that line with the sphere of radius ARM, centred on the joint.
    ray=g.unit(loop)
    offset=shoulder0+to_loop
    axial=np.dot(offset,ray)
    limit=axial+math.sqrt(max(0.,ARM**2-np.dot(offset,offset)+axial**2))
    return np.array([np.linalg.norm(loop),limit,np.linalg.norm(loop-shoulder0),
                     np.linalg.norm(wrist-shoulder0),np.linalg.norm(wrist+to_loop-loop)])
