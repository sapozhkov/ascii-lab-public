"""19. Roll both running hands toward the chest, keeping the 18 grip and support."""
import math

import numpy as np
from grip import step, unit
from hand18 import Fall

TURN, READY = 8.875, 9.15


def inward(rods, t, left):
    wrist, knuckle = rods[1][:2]
    axis = unit(knuckle-wrist)
    # The original palm bends toward camera-forward projected onto its own
    # plane. The stride instead opposes the other hand, thumb uppermost.
    source = unit(np.array([0., 0., 1.])-axis*axis[2])
    chest = np.array([1. if left else -1., -.17, 0.])
    target = unit(chest-axis*(chest@axis))
    roll = math.atan2(axis@np.cross(source,target),source@target)
    if left and t>TURN:
        # Damped pronation as the reaching hand opens. It finishes before
        # contact and never changes the two-link IK or webbing attachment.
        roll *= 1.-step(t-TURN,20.)/step(READY-TURN,20.)
    x,y,z=axis
    skew=np.array([[0.,-z,y],[z,0.,-x],[-y,x,0.]])
    rotation=np.eye(3)+math.sin(roll)*skew+(1.-math.cos(roll))*(skew@skew)
    def rotate(p):
        return wrist+rotation@(p-wrist)
    return rods[:2]+[(rotate(p),rotate(q),a,b) for p,q,a,b in rods[2:-1]]+rods[-1:]


class Runner(Fall):
    def joints(self,t):
        arms=super().joints(t)
        if t>=READY:return arms
        return [inward(arm,t,j==0) for j,arm in enumerate(arms)]
