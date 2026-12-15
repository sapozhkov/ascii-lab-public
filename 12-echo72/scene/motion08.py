"""Damped body segments driven by observations of CMU 143_22, mirrored for the scene."""
import math
import numpy as np
from pathlib import Path
from acting import A, FORE, UPPER, Y, unit, response, visibility, surface
import world as w
import grip08 as grip

START, STOP = 10.14, 12.51
EVENT = 11.435
RATE = .77
REF = 866
# The reference is left handed. Transform it to the corridor and reflect
# across the median plane before fitting the two arm lengths to our figure.
F = np.array([-.79,0.,.6131])
R = np.array([-.6131,0.,-.79])
BASIS = np.stack([-F,Y,R])
NAMES = {'head':'Head','neck':'Neck1'}
for key,src in [('l_','Right'),('r_','Left')]:
    for end,bone in [('hip','UpLeg'),('knee','Leg'),('ankle','Foot'),('toe','ToeBase'),
                     ('shoulder','Arm'),('elbow','ForeArm'),('wrist','Hand'),('palm','HandIndex1')]:
        NAMES[key+end]=src+bone


def signals():
    # Only the measured interval, in local metres. Keep the original indices
    # so the control clock and the reference comparison have identical phases.
    with np.load(Path(__file__).with_name('throw08.npz')) as data:
        rate=int(data['rate'])
        first=int(data['first'])
        obs={k:np.pad(data[k],((first,0),(0,0)),mode='edge') for k in NAMES}
    for k in ('shoulder','hip'):
        obs[k]=.5*(obs['l_'+k]+obs['r_'+k])
    events=np.arange(w.index(START),w.index(STOP)+1)/w.HZ
    # Integrate muscle tracking: the recording supplies directions and
    # support changes. Only forces update the local joint state.
    ref=np.stack([obs[k] for k in obs],axis=1)
    resting=obs['hip'][REF].copy()
    freq=np.array([58 if k.endswith(('palm','wrist','elbow')) else 42 for k in obs])[:,None]
    phase=REF+(events-EVENT+.038)*RATE*rate
    def target(t):
        i=int(t)
        return ref[i]+(t-i)*(ref[i+1]-ref[i])
    q=target(phase[0])
    vel=np.zeros_like(q)
    samples=[]
    for k in phase:
        acc=freq**2*(target(k)-q)-1.63*freq*vel
        vel+=w.dt*acc
        q=q+w.dt*vel
        samples.append(q.copy())
    return dict(zip(obs,np.moveaxis(np.array(samples),1,0))),obs,resting

DRIVE, CAPTURE, ZERO=signals()
ROOT=np.array([15.80,.722,2.48])
def weight(t):
    return response(t,START,7.4)*(1-response(t,11.92,14))


def swivel(v,a):
    c,s=math.cos(a),math.sin(a)
    x,y,z=v
    return np.array([c*x+s*z,y,c*z-s*x])


def pose(actor,t):
    p=w.pose(actor,t,gesture06=False)
    if actor.name!='light' or not START<t<STOP:return p
    j=w.index(t)-w.index(START)
    goal={k:track[j] for k,track in DRIVE.items()}
    base={k:v.copy() for k,v in p.items()}
    b=weight(t)
    support=response(t,10.58,18)*(1-response(t,11.88,17))
    def blend(v,u):return unit((1-b)*unit(v)+b*unit(u))
    # Feet acquire the ground separately as the returning runner brakes.
    shift=goal['hip']-ZERO
    # Transient compression at contact, uncoil from the rear leg, follow-through.
    plant=response(t,10.96,19)-response(t,11.26,17)
    transfer=response(t,11.28,21)-response(t,11.84,14)
    center=ROOT+.87*shift-(.041+.054*plant+.062*transfer)*Y+(.044*plant-.052*transfer)*R
    k=base['hip']+support*(center-base['hip'])
    cross=blend(base['r_hip']-base['l_hip'],goal['r_hip']-goal['l_hip'])
    feet={}
    for sign,side in [(1,'r_'),(-1,'l_')]:
        offset=sign*.081*cross
        toe_dir=unit((goal[side+'toe']-goal[side+'ankle'])*[1,0,1])
        ankle=ROOT+.87*(goal[side+'ankle']-ZERO)
        ankle[1]=.078+max(0.,(goal[side+'ankle'][1]-.086)*.84)
        ankle+=sign*.111*R
        if side=='l_' and t>11.255:
            # The supporting foot sticks until the next turn.
            fixed=ROOT+.87*(DRIVE[side+'ankle'][w.index(11.255)-w.index(START)]-ZERO)+sign*.111*R
            fixed[1]=.078
            ankle+=response(t,11.255,55)*(fixed-ankle)
        ankle=base[side+'ankle']+support*(ankle-base[side+'ankle'])
        feet[side]=ankle,offset,toe_dir
        delta=ankle-k-offset
        ceiling=ankle[1]-offset[1]+math.sqrt(max(.001,(2*A.run.bone-.004)**2-delta[0]**2-delta[2]**2))
        k[1]=min(k[1],ceiling)
    p['hip']=k
    for side,(ankle,offset,toe_dir) in feet.items():
        hip=k+offset
        p[side+'hip']=hip
        p[side+'ankle']=ankle
        n=unit(ankle-hip)
        bend=unit(.68*toe_dir+.32*F)
        r=math.sqrt(max(.0001,A.run.bone**2-.25*np.dot(ankle-hip,ankle-hip)))
        knee=.5*(hip+ankle)+r*unit(bend-n*np.dot(n,bend))
        p[side+'knee']+=support*(knee-p[side+'knee'])
        for site,dist,height in [('toe',.158,.0),('heel',-.052,.014)]:
            sole=ankle+dist*toe_dir+Y*(height-.078)
            p[side+site]+=support*(sole-p[side+site])
    # Centre of mass and trunk lean respond to the braking step.
    strain=response(t,11.31,20)-response(t,11.82,11)
    spine=blend(base['shoulder']-base['hip'],goal['shoulder']-goal['hip']+.228*strain*F+(.057*plant-.129*strain)*R)
    shoulder=k+.428*spine
    p['shoulder']=shoulder
    bar=blend(base['r_shoulder']-base['l_shoulder'],goal['r_shoulder']-goal['l_shoulder'])
    carry=response(t,11.414,32)-response(t,11.555,15)
    winding=.50*plant-.26*strain
    bar=bar*math.cos(winding)-F*math.sin(winding)
    bar=swivel(bar,.31*carry)
    bar=unit(bar-spine*np.dot(bar,spine))
    neck=unit(.65*spine+.35*Y+.18*F)
    for site,h in [('head',.217),('neck',.102)]:
        p[site]+=b*(shoulder+h*neck-p[site])
    for sign,side in [(1,'r_'),(-1,'l_')]:
        key=side+'shoulder'
        p[key]=shoulder+sign*.16*bar
        def direction(parent,child):
            return blend(base[side+child]-base[side+parent],goal[side+child]-goal[side+parent])
        upper=direction('shoulder','elbow')
        fore=direction('elbow','wrist')
        if side=='r_':
            # Give the visible shoulder room under the raised arm.
            lift=response(t,11.04,17)-response(t,11.432,26)
            upper=unit(upper+.48*lift*Y-.20*plant*F)
            # The wrist clears the trunk as the upper arm travels across
            # it. The elbow follows the torso before the forearm drops.
            high=response(t,11.382,38)-response(t,11.443,42)
            upper=swivel(unit(upper+(.42*carry+.38*high)*Y),.68*carry)
            fore=swivel(unit(fore+(.29*carry+.60*high)*Y),.48*carry)
        else:
            recoil=response(t,11.265,22)-response(t,11.69,14)
            upper=unit(upper+recoil*np.array([.42,-.17,-.37]))
            fore=unit(fore+recoil*np.array([.17,-.14,-.67]))
        p[side+'elbow']=p[key]+UPPER*upper
        p[side+'wrist']=p[side+'elbow']+FORE*fore
        hand=unit(goal[side+'palm']-goal[side+'wrist'])
        p[side+'palm']=p[side+'wrist']+.089*unit(fore+.38*b*hand)
    return p
