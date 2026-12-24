"""Driver response in local bend coordinates.

The input state uses positive yaw into the bend. Changing the sign on
entry and exit lets the left turn share one steering law with a right
turn. The position and yaw in world space are integrated continuously.

The following driver functions retain the typesetting of the on-screen code.
"""
# ruff: noqa: E701, E711
from math import atan2
from . import dynamics as d


def sat(a, limit):
    return min(limit, max(-limit, a))


def slip(s):
    return atan2(-s.v, s.u)


def steer_target(s,pars,t,hold):
    hold_time,rise,kyaw,kr,ka,kb=pars
    # As the rear tyres regain grip, finite driver response leaves a little
    # residual opposite lock. Driver unwinds towards the lane once it is felt.
    if t<hold_time:return hold
    front_dir=atan2(s.v+d.HALF_BASE*s.r,s.u)
    aim=.7-s.yaw
    desired=ka*front_dir+kyaw*aim-kr*s.r+kb*slip(s)
    return sat(desired,.47)
def change(s,t,hold,params):
    a=d._rates(s,1100.)
    if hold==None:return a
    goal=steer_target(s,params,t,hold)
    return a._replace(steer=sat((goal-s.steer)/params[1],1.65))
