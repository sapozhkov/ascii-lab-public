"""The caught runner finishes his stride, then pulls his right elbow back once."""
from math import atan2, sin, cos
import numpy as np
import world as w
import pull09
import runner11 as arm
from hold11 import anchor, cam, grip, measure, rig, surface, visibility, webbing

brace_palm=False
START=8.63
STOP=13.68


def response():
    # Same damped arm as 11. The load now drives joint angles, never a
    # hand target behind the runner. Fold the elbow on the final backswing.
    x=np.zeros(4)
    velocity=np.zeros_like(x)
    rate=np.array([17.,13.,16.,19.])
    samples=[]
    for i in range(w.index(START),w.index(STOP)+1):
        speed,phase,yaw,_,bend,twist=w.people[i,0,2:8]
        load=1-speed/arm.RUNNER.speed
        accel=(speed-w.people[i-1,0,2])*w.HZ
        # React to the reversal in chest rotation as the webbing tightens.
        recoil=max(0.,-twist)*load if bend<0 and speed<.4 and i/w.HZ<w.FREE else 0.
        target=np.array([float(i/w.HZ<w.FREE),load,-.022*accel,.46*recoil])
        velocity+=w.dt*(rate**2*(target-x)-1.78*rate*velocity)
        x=x+w.dt*velocity
        samples.append(x.copy())
    return np.array(samples)


STATE=response()


def pose(a,t):
    if a.name!='heavy' or not START<t<STOP:
        return arm.pose(a,t)
    p=arm.pose(a,t,skip_right=True)
    i=w.index(t)
    speed,phase,yaw,_,bend=w.people[i,0,2:7]
    yaw+=(1-speed/a.speed)*(.89+.98*bend)
    gait=a.run.pose(phase)
    sh,el,wr=[np.asarray(gait['l_'+k]) for k in ('shoulder','elbow','wrist')]
    pitch=atan2((el-sh)[0],-(el-sh)[1])
    flex=atan2((wr-el)[0],-(wr-el)[1])-pitch
    tense,load,lag,recoil=STATE[i-w.index(START)]
    # Arm still swings in opposition to the leg as the last foot lands.
    pitch+=tense*(.12-.35*pitch)
    flex+=tense*(1.55-.79*flex)
    pitch+=( -.31-pitch)*load+lag-.27*recoil
    flex+=(1.86-flex)*load+.21*recoil
    flare=.20*tense+.085*load+.57*recoil
    inward=.11*tense+.47*load+.27*recoil
    inward+=.57*max(0.,pitch+.45)*tense*(1-load)
    forward=np.array([cos(yaw),0.,-sin(yaw)])
    outside=np.array([-sin(yaw),0.,-cos(yaw)])
    upper=cos(flare)*(sin(pitch)*forward-cos(pitch)*arm.UP)+sin(flare)*outside
    tangent=cos(pitch)*forward+sin(pitch)*arm.UP
    lower=cos(flex)*upper+sin(flex)*(cos(inward)*tangent+sin(inward)*np.cross(upper,tangent))
    if pull09.START<t<pull09.END:
        _,rot=pull09.pivot(p['hip'],t)
        upper,lower=rot@upper,rot@lower
    p['l_elbow']=p['l_shoulder']+arm.UPPER*upper
    p['l_wrist']=p['l_elbow']+arm.FORE*lower
    p['l_palm']=p['l_wrist']+arm.PALM*lower
    return p
