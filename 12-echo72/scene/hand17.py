"""Left grip test. Arms in metres, driven by the pursuer's foot contacts."""
import math
import numpy as np
import grip08 as g
import hold11 as h
import pull09 as load
from probe16 import Sprint,w
from study import blur,box
from hearing import flash

MIRROR=np.array([-1.,1.,1.])
START,STOP=219,384


def oscillator():
    # Contralateral recruitment changes sign in flight. The upper arm
    # carries momentum into footfall. Lag of flexion differs from shoulder yaw.
    q=np.zeros(3)
    v=np.zeros(3)
    k=np.array([16.,13.,20.])
    out=[]
    for n in range(w.index(13.)+1):
        now=n/w.HZ
        foot=sum(s<=now+.223 for s in w.hunter[:11])
        target=(1 if foot%2 else -1) if foot and now<9.1 else 0.
        v+=w.dt*(k*k*(target-q)-1.61*k*v)
        q=q+w.dt*v
        out.append(q)
    return np.array(out)


SWING=oscillator()


class Arm:
    def __init__(self,left,velocity):
        self.left=left
        self.sign=1 if left else -1
        self.velocity=velocity*MIRROR

    def shoulder(self,t,C):
        load_on=g.step(t-8.755,10.)-g.step(t-w.FREE,13.)
        cross=g.step(t-9.91,9.)-g.step(t-w.FREE,12.)
        offset,swivel=load.effort(t)
        swing=SWING[w.index(t),2]
        yaw=self.sign*(.53*load_on-.52*cross+.13*swing*(1-load_on))
        joint=np.array([.201*math.cos(yaw),-.19-.055*load_on+.033*h.lean(t),
                        -.05+.201*math.sin(yaw)-.018*h.lean(t)])+self.sign*offset
        return joint,swivel-24.*load_on-39.*cross

    def stride(self,t,shoulder):
        pitch,flex,_=self.sign*SWING[w.index(t)]
        a=.15+(.581 if self.left else .537)*pitch
        b=1.19-.065*flex
        elbow=shoulder+h.UPPER*g.axis(a,.19)
        wrist=elbow+h.FORE*g.axis(a+b,-.32)
        seek=0.
        if self.left:
            seek=min(1.,g.step(t-8.785,13.)/g.step(g.CONTACT-8.785,13.))
        return elbow,wrist,seek,.85*(1-g.step(t-8.84,22.)) if self.left else .73

    def approach(self,t,C,a):
        point=h.metric(a,C)
        point*=min(1.,(.425+.22*g.step(t-8.886,13.))/point[2])
        return point+min(1.,(g.CONTACT-t)/.31)*np.array([.068,-.18,-.04])

    def release(self,age):
        # Velocity of the ACTUAL sewn loop in 14D, in the same handedness.
        return self.velocity*age*math.exp(-13*age)

    def solve(self,t,C,anchor):
        a=anchor.copy()
        if self.left:a[0]=136-a[0]
        rods=g.arm(t,C,a,body=self,upper=h.UPPER,fore=h.FORE)
        if not self.left:return rods
        return [(p*MIRROR,q*MIRROR,r,s) for p,q,r,s in rods]


class Pursuit(Sprint):
    def __init__(self):
        super().__init__()
        def point(t):
            C=self.cam(t)
            return h.metric(self.anchor(t,C),C)
        velocity=(point(w.FREE)-point(w.FREE-.025))/.025
        self.left=Arm(True,velocity)
        self.right=Arm(False,velocity)

    def joints(self,t):
        if not 7.6<=t<12.74:return []
        C=h.cam(t)
        u=min(w.FREE,t)
        goal=self.anchor(u,h.cam(u))
        arms=[self.left,self.right] if t<9.02 else [self.left]
        return [arm.solve(t,C,goal) for arm in arms]

    @staticmethod
    def visibility(t,power):
        # Local return of the two final steps on the open palm.
        if 8.78<t<9.48:
            power=max(power,.85*flash(t-8.78,.03,.15,.21),.91*flash(t-9.08,.028,.11,.16))
        return load.visibility(t,power)

    def webbing_return(self,t,C,light):
        if not 8.78<t<w.FREE:return light
        _,axis,_,_,_,root,loop,seam,_=self.rig(w.actors[0],t,C)
        points=[w.project(q,C) for q in [root,loop,seam,seam-.16*axis]]
        def band(k):
            return np.maximum.reduce([g.ridge(a[:2],b[:2],k*C[3]/a[2],k*C[3]/b[2])
                                      for a,b in zip(points,points[1:])])
        support=box(*points[0][:2],.135*C[3]/points[0][2],.095*C[3]/points[0][2])
        weight=g.step(t-8.78,18.)
        fabric=band(.0105)*(.24+.38*self.dust)
        # Keep the shoulder edge and seams behind the fingers. The proximity
        # response is gated by the same step and scrape envelope as the arm.
        return light+weight*(fabric+.20*support*blur(light,1.8)-.68*light*band(.023))

    def draw(self,t,C,light,anchor):
        result=self.webbing_return(t,C,light)
        for rods in self.joints(t):
            if max(r[1][2] for r in rods)<.115:continue
            # Only the acoustic return from a step or a call reveals the arm.
            presence=sum(math.exp(-(t-s)/.123) for s in w.hunter if 0<t-s<.42)
            voice=sum(math.exp(-(t-s)/.19) for s in w.CALL if 0<t-s<.61)
            power=min(.92,.79*presence+.60*voice) if t<8.91 else 1.
            result=g.draw(t,C,result,anchor,solve=lambda *_:rods,response=power)
        diff=result-light
        return np.maximum(0.,light+(.52*diff+.48*blur(diff,1.30))*(.76+.52*self.dust))
