"""Torso and arm drive for a rolling sprint start. Radians, metres, seconds."""
from math import atan2, cos
import numpy as np
from retarget15 import torso, ramp
import world as w

KEYS=('lean','head','bank','twist','l_arm','l_fore','r_arm','r_fore')


class Effort:
    def __init__(self,a,drive):
        self.a=a
        self.drive=drive
        self.arm=drive.base.runner.drives[a.name]
        self.states=np.zeros((w.index(w.END)+1,len(KEYS)))
        # Torso resists pitching. The lighter arms follow the faster stride.
        rate=np.array([20,16,28,27,43,46,43,46],float)
        for burst in drive.bursts[a.name]:
            start=w.index(burst.first)
            stop=min(w.index(burst.end)+2,len(self.states))
            # Include a short run-in to initialise angular velocities.
            for i in range(start-60,stop):
                t=i/w.HZ
                cue=burst.sample(max(burst.first,min(t+.035,burst.end-1e-6)))[2]
                phase=(cue.phase+.5*cue.hz*min(0,t+.035-burst.first))%1
                target=self.command(cue,phase)
                if i==start-60:
                    pos=target.copy()
                    velocity=np.zeros_like(pos)
                velocity+=w.dt*(rate**2*(target-pos)-1.61*rate*velocity)
                pos=pos+w.dt*velocity
                if i>=start:self.states[i]=pos

    def command(self,s,phase):
        q=self.arm.sample(phase)
        fast=ramp((s.hz-2.7)/1.5)
        push=max(0,s.accel)
        light=self.a.name=='light'
        # Net forward reaction tilts the line of support by atan(a/g).
        # The spine flexes independently over the hips under a loaded pack.
        lean=q['lean']+(.125 if light else .172)+atan2(push,w.G)*(.87 if light else 1.19)
        # The head stabilises relative to the horizon during trunk flexion.
        head=q['head']*.72+.56*lean
        # Counter-rotation measured in the side recording. Normalise the
        # opposed component to preserve the asymmetry in each half-cycle.
        split=(q['r_arm']-q['l_arm'])/.72
        reach=.87+.10*fast+.055*push
        if light:reach*=.93
        angles=[]
        for sign,side in ((-1,'l_'),(1,'r_')):
            sweep=sign*split
            arm=-.08-.61*lean+reach*sweep+.1*(q[side+'arm']+.62)
            # Open a trailing elbow, bring the opposing hand up near the cheek.
            bend=1.50+.29*sweep+.11*cos(2*np.pi*phase)*sign
            angles.extend([arm,arm+bend])
        return np.array([lean,head,1.27*q['bank'],q['twist']+.125*split,*angles])

    def pose(self,t,p):
        u=self.drive.state(self.a,t).weight
        if not u:return p
        q=dict(zip(KEYS,self.states[w.index(t)]))
        result=dict(p)
        torso(result,p,self.a,q,u)
        return result
