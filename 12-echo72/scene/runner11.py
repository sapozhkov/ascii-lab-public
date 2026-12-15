"""Runner's arms during braking. World axes and original gait proportions."""
from math import acos, atan2, cos, sin, sqrt
import numpy as np

import pull09
import world as w
from loadpack import relax

START = w.GRAB
END = 13.7
RUNNER = w.actors[0]
UPPER, FORE, PALM = .178 * RUNNER.height, .154 * RUNNER.height, .082
UP = np.array([0., 1., 0.])


def unit(v):
    return v / np.linalg.norm(v)


def response():
    """Damped angular deflection from braking and from the load on the pack."""
    # Elastic coupling of arm and torso after Pontzer et al., JEB 2009,
    # doi:10.1242/jeb.024927. Gains and resting angles are scene choices.
    x = np.zeros(3)
    vel = np.zeros(3)
    rate = np.array([17., 10., 13.])
    track = []
    for i in range(w.index(START), w.index(END)+1):
        speed, _, _, _, bend, twist = w.people[i, 0, 2:8]
        brake = (w.people[i-1, 0, 2] - speed) * w.HZ
        load = 1 - speed / RUNNER.speed
        draw = 0.
        if pull09.START < i/w.HZ < pull09.END:
            draw = pull09.state(i/w.HZ)[2]
        # Load transfers control from the stride to the supporting posture.
        # Inertia carries the upper arm forward, then the forearm catches up.
        target = np.array([load, .026*brake - .21*bend - .044*twist,
                           .25*bend + .16*draw])
        vel += w.dt * (rate**2*(target - x) - 1.68*rate*vel)
        x = x + w.dt*vel
        track.append(x)
    return np.array(track)


TRACK = response()


def press(shoulder, upper, lower, t):
    """Place the centre of the palm against the observer's forearm."""
    from hold11 import forearm
    elbow, wrist = forearm(t)
    axis = unit(elbow-wrist)
    normal = np.array([.15, .65, -.8])
    normal = unit(normal - axis*np.dot(axis, normal))
    contact = wrist + .38*(elbow-wrist) + .068*normal
    drive = min(1., (relax(t-9.35,10.4)-relax(t-10.27,9.))/ .90)
    # Round the last tenth of travel as the palm takes the load.
    if drive > .9:
        u = (drive-.9)*10
        drive = .9 + .1*u*(1+u-u*u)
    # The last running swing brings the hand close to the ribs. Keep the
    # elbow tucked during the turn. On release the feet are already still.
    braking = min(1., w.people[w.index(t),0,2]/.88)
    tuck = 4*drive*(1-drive)*braking
    delta = contact-shoulder
    ray = unit(delta)
    reach = np.clip(np.linalg.norm(delta), .241, UPPER+FORE+PALM-.014)
    along = (reach**2+UPPER**2-(FORE+PALM)**2)/(2*reach)
    pole = np.array([.14, -.95, -.68])
    side = unit(pole - ray*np.dot(pole, ray))
    arm = along*ray + sqrt(UPPER**2-along**2)*side
    target = arm/UPPER
    fore = unit(reach*ray-arm)
    # Rotate the flexion plane about the humerus. Interpolating the hand
    # position instead would take the elbow through a folded singularity.
    v = unit(upper + drive*(target-upper) + tuck*np.array([.10,-.38,.28]))
    a = unit(lower-v*np.dot(v, lower))
    b = unit(fore-v*np.dot(v, fore))
    twist = -drive*(atan2(-np.dot(v,np.cross(a,b)), np.dot(a,b))%(2*np.pi))
    flex = (1-drive)*acos(np.dot(upper, lower)) + drive*acos(np.dot(target, fore))
    flex += (2.44-flex)*tuck
    tangent = cos(twist)*a + sin(twist)*np.cross(v,a)
    return v, cos(flex)*v + sin(flex)*tangent


def pose(a,t,*,skip_right=False):
    p = pull09.pose(a,t)
    if a.name != 'heavy' or not START < t < END:
        return p
    i = w.index(t)
    speed, phase, yaw, _, bend = w.people[i, 0, 2:7]
    load, swing, flex = TRACK[i-w.index(START)]
    yaw += (1-speed/a.speed)*(.89+.98*bend)
    gait = a.run.pose(phase)
    # Runner travels along +X. In this camera convention -Z ('l_') is
    # his right side. The accepted torso and its shoulder roots never move.
    for key, sign in [('l_', 1.), ('r_', -1.)]:
        if key == 'l_' and skip_right:
            continue
        sh, el, wr = [np.asarray(gait[key+k]) for k in ('shoulder','elbow','wrist')]
        pitch = atan2((el-sh)[0], -(el-sh)[1])
        angle = atan2((wr-el)[0], -(wr-el)[1]) - pitch
        pitch += load*(-.31 - .06*sign - pitch) + swing
        angle += load*(1.29 + .07*sign - angle) + sign*flex
        f = np.array([cos(yaw), 0., -sin(yaw)])
        out = -sign*np.array([sin(yaw), 0., cos(yaw)])
        tilt = load*(.32 + .09*sign)
        down = sin(tilt)*out - cos(tilt)*UP
        upper = sin(pitch)*f + cos(pitch)*down
        lower = sin(pitch+angle)*f + cos(pitch+angle)*down
        shoulder = p[key+'shoulder']
        if key == 'l_':
            twist = -.42*load
            tangent = cos(pitch)*f - sin(pitch)*down
            lower = cos(angle)*upper + sin(angle)*(
                cos(twist)*tangent + sin(twist)*np.cross(upper,tangent))
        if key == 'l_' and 9.35 < t < 11.8:
            upper, lower = press(shoulder, upper, lower, t)
        if pull09.START < t < pull09.END:
            _, rot = pull09.pivot(p['hip'], t)
            upper, lower = rot@upper, rot@lower
        p[key+'elbow'] = shoulder + UPPER*upper
        p[key+'wrist'] = p[key+'elbow'] + FORE*lower
    return p
