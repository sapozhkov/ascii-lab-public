"""World-space support for both runners. Metres, radians, 240 Hz.

Dos'Santos et al. (2021), doi:10.3390/sports9060073, §4: lower the pelvis
under braking, turn on successive contacts and push off into the return.
Kovar, Schreiner & Gleicher, SCA 2002, Footskate Cleanup: pin the forefoot,
allow heel lift and solve for a reachable pelvis before knee IK. Here the
leg lengths are exact. Contact locations and gains are scene assumptions.
"""
from math import atan2, cos, sin, sqrt, pi
import numpy as np
import world as w
import elbow12 as base
from elbow12 import (anchor, brace_palm, cam, grip, measure, rig, surface,
                     visibility, webbing)

UP = np.array([0., 1., 0.])
SIDES = ('l_', 'r_')
# Touchdown / release / standing ankle x,z / shoe yaw. The braking step
# lands ahead of the hip. Short corrective steps are quiet scuffs, not
# additional sound cues. The returning runner's planted feet flank the
# measured CMU 143_22 weight shift (motion08). All times on the 06 clock.
PLANTS = (
    (((9.91, 12.55, 14.77, 3.63, .14),),
     ((9.54, 12.26, 14.45, 3.89, -.23),
      (12.59, 12.81, 15.02, 3.85, .00))),
    (((9.89, 10.31, 17.03, 2.66, 3.10),
      (10.63, 10.91, 16.22, 2.73, 3.40),
      (11.18, 12.04, 15.87, 2.71, 3.60),
      (12.23, 12.40, 15.90, 2.43, 5.90),
      (12.61, 12.91, 16.05, 2.58, 2*pi)),
     ((9.60, 9.96, 17.12, 2.39, 2.02),
      (10.25, 10.54, 16.71, 2.43, 3.18),
      (10.84, 11.54, 15.94, 2.28, 3.15),
      (11.88, 12.27, 15.68, 2.47, 4.45),
      (12.48, 12.72, 15.77, 2.73, 6.15))),
)


def forward(yaw):
    return np.array([cos(yaw), 0., -sin(yaw)])


def unit(v):
    return v / np.linalg.norm(v)


def _run(a, j, side, i):
    """Original spring-leg orbit. Keep the lane change in the free leg."""
    px, z, _, phase = w.people[i, j, :4]
    run = a.run
    p = run.pose(phase)
    toe = p[side+'toe']
    heel = p[side+'heel']
    pitch = atan2(heel[1]-toe[1], toe[0]-heel[0])
    lane = (.092*a.height/1.76) * (-1 if side == 'l_' else 1)
    # Before braking, lateral goal changes are set between toe-off and
    # the next contact. The fraction solves a zero-end-speed transfer.
    age = (phase + (run.step if side == 'r_' else 0.)) % run.stride
    if j:
        # Constant lane reference per support, even as the stride clock
        # slows at the first and last contacts of the turn.
        number = int((phase + (run.step if side == 'r_' else 0.))/run.stride)
        start = number*run.stride - (run.step if side == 'r_' else 0.)
        mid = np.searchsorted(w.people[:,j,3], start+.5*run.stance)
        z = w.people[mid, j, 1]
        if age > run.stance:
            u = (age-run.stance)/(run.stride-run.stance)
            nxt = np.searchsorted(w.people[:,j,3], start+run.stride+.5*run.stance)
            z += (w.people[nxt, j, 1]-z)*u*u*(3-2*u)
    return np.array([px+toe[0]-phase*a.speed, max(0., toe[1]), z+lane,
                     2*pi if j and i > w.index(12.5) else 0., pitch])


def _swing(track, start, stop, q, goal):
    """Hip/knee motor drives a free shoe to the next stationary contact."""
    dt = w.dt
    velocity = (q-track[start-1])/dt
    # Gravity and a launch impulse give toe clearance. Short recovery
    # steps use lower lift. Limit the impulse for long transfers.
    duration = (stop-start)*dt
    gravity = min(w.G, 1.20/duration**2)
    launched = q[1] < 1.e-5
    if launched:
        velocity[1] = (goal[1]-q[1])/duration + .5*gravity*duration
    for k in range(start, stop):
        remaining = (stop-k)*dt
        # Finite-horizon acceleration feedback as in gait.Runner._legs.
        acc = 6*(goal-q)/remaining**2 - 4*velocity/remaining
        if launched:
            acc[1] = -gravity
        else:
            acc[1] += 2*.65/remaining
        q = q + dt*(velocity + .5*dt*acc)
        velocity += dt*acc
        track[k+1] = q
    track[stop] = goal


def _shoe(a, j, side):
    run = a.run
    t0 = (9.245, 9.36)[j]
    first = w.index(t0)
    last = next(w.index(t) for t,actor,_,k in w.steps
                if actor is a and t > 12.89 and SIDES[k%2] == side)
    track = np.zeros((last+1, 5))
    track[first-1] = _run(a, j, side, first-1)
    track[first] = _run(a, j, side, first)
    prev = first
    contacts = list(PLANTS[j][SIDES.index(side)])
    if side == 'l_':
        # This foot has already landed in the steady running model.
        x, _, z, _, _ = track[first]
        contacts.insert(0, (t0, (9.43, 9.55)[j], x-run.fore, z, 0.))
    for on, off, x, z, yaw in contacts:
        begin, end = w.index(on), w.index(off)
        direction = forward(yaw)
        toe = np.array([x, 0., z]) + direction*run.fore
        target = np.array([*toe, yaw, 0.])
        if begin > prev:
            _swing(track, prev, begin, track[prev], target)
        # Ankle plantar flexion as the pelvis passes the planted foot.
        # The spring acts only at unloading, preserving both contacts
        # during the long hold. Pivot on the ball, never move its anchor.
        pitch = track[begin, 4]
        rate = 0.
        for i in range(begin, end+1):
            px, pz, v = w.people[i, j, :3]
            trail = (px-x)*direction[0] + (pz-z)*direction[2]
            push = min(1., abs(v)/a.speed + .20)
            want = max(0., min(1.13, 3.6*(trail-.06)))*push
            if (end-i)*w.dt > .20:
                want = 0.
            rate += w.dt*(45**2*(want-pitch)-80*rate)
            pitch = max(0., pitch + rate*w.dt)
            track[i] = [*toe, yaw, pitch]
        prev = end
    _swing(track, prev, last, track[prev], _run(a,j,side,last))
    # Restore normal leg recovery progressively as the motor resumes its
    # free-running orbit. Both solutions converge on the same landing.
    for i in range(prev, last):
        u = (i-prev)/(last-prev)
        track[i] += u*u*(3-2*u)*(_run(a,j,side,i)-track[i])
    return first, last, track


def _load(a, j):
    """Leg compression and lateral balance driven by deceleration and pull."""
    state = np.zeros(3)
    velocity = np.zeros(3)
    history = np.zeros((len(w.people), 3))
    for i in range(w.index(9.1), w.index(14.0)):
        v, _, _, _, bend, twist, spin = w.people[i, j, 2:]
        accel = (v-w.people[i-1, j, 2])*w.HZ
        braking = max(0., -np.sign(v)*accel)/w.G
        load = 1-abs(v)/a.speed
        # The light figure already has a weight transfer in motion08.
        crouch = (.018 if j else .060)*load + .105*braking
        if j:
            crouch += .004*abs(spin)
        target = np.array([-.005*accel, -crouch, .058*bend+.008*twist])
        velocity += w.dt*(24**2*(target-state)-42*velocity)
        state = state + w.dt*velocity
        history[i] = state
    return history


SHOES = [{side:_shoe(a,j,side) for side in SIDES} for j,a in enumerate(w.actors)]
LOAD = [_load(a,j) for j,a in enumerate(w.actors)]


def pose(a,t):
    p = base.pose(a,t)
    if not 8.10 < t < 13.7:
        return p
    j = int(a.name == 'light')
    i = w.index(t)
    run = a.run
    yaw = w.people[i,j,4]
    across = np.array([sin(yaw), 0., cos(yaw)])
    center = np.asarray(p['hip']) + LOAD[j][i]
    feet = {}
    for sign,side in zip((-1,1), SIDES):
        begin,end,track = SHOES[j][side]
        q = track[i] if begin <= i <= end else _run(a,j,side,i)
        x,h,z,angle,pitch = q
        axis = forward(angle)
        toe = np.array([x,max(0.,h),z])
        along = cos(pitch)*axis - sin(pitch)*UP
        normal = sin(pitch)*axis + cos(pitch)*UP
        ankle = toe - run.fore*along + run.sole*normal
        heel = toe - (run.fore+run.rear)*along
        offset = sign*.092*a.height/1.76*across
        delta = ankle-center-offset
        # Enforce a small residual knee bend. Both feet share one pelvis.
        limit = (2*run.bone-.002)**2 - delta[0]**2 - delta[2]**2
        center[1] = min(center[1], ankle[1]+sqrt(max(.001,limit)))
        feet[side] = (ankle, offset, axis)
        p[side+'toe'], p[side+'heel'], p[side+'ankle'] = toe, heel, ankle
    p['hip'] = center
    for side,(ankle,offset,axis) in feet.items():
        hip = center+offset
        n = unit(ankle-hip)
        pole = .65*forward(yaw)+.35*axis
        radius = sqrt(max(0.,run.bone**2-.25*np.dot(ankle-hip,ankle-hip)))
        p[side+'hip'] = hip
        p[side+'knee'] = .5*(hip+ankle) + radius*unit(pole-n*np.dot(n,pole))
    return p
