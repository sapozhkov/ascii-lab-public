"""18. The listener braces after 17L releases the loop. SI units.

Borrelli et al. doi:10.1016/j.jbiomech.2023.111515 (PMID 36867953):
protective reach, then muscle co-activation before contact. DeGoede &
Ashton-Miller doi:10.1016/S0021-9290(02)00011-8: bent arms, asynchronous
contacts and unilateral loading. These are laboratory falls, not a fit
to the performer. Effective mass, strength, reach and delays are estimates.

One vertical degree of freedom stands for the upper body. The legs still
carry part of the load. The neck has its own inertia. A planted hand stays
fixed in world space provided the parent holds x, z and yaw while bracing.
"""
from math import atan2, cos, exp, sin, sqrt

import numpy as np


FREE, END = 11.90, 14.60
HZ, G, MASS = 960, 9.81, 42.
UPPER, FORE, PALM = .316, .282, .094
WRIST = .031                         # joint centre over the contact patch
REST = 1.535                         # world.cam after recovery
SIDES = ('left', 'right')

# 17L at FREE, before any camera rotation. The right (off screen) arm
# starts in Arm.stride. The left one starts on the actual sewn loop.
SEED = np.array([
    [[-.21237250, -.29866058, -.08295068], [-.11062787, -.45693869, .17092344],
     [-.10853902, -.27756451, .38851145], [-.12185534, -.19363892, .42870065]],
    [[.18960740, -.19133942, -.01704932], [.19852578, -.50379109, .02932332],
     [.11217014, -.56829938, .28990994], [.077, -.594, .373]]])
VELOCITY = np.array([[1.01277936, -.30373363, .13353095], [0., 0., 0.]])
# The free hand reaches further down. The hand just released reaches
# further forward. The floor intercepts each reach independently.
READY = np.array([[-.180, -.499, .202], [.184, -.576, .151]])


def decay(age, rate):
    """Remaining displacement under a critically damped spring at rest."""
    u = rate*max(age, 0.)
    return (1.+u)*exp(-u)


def wrist(i, age):
    lag = (.133, .066)[i]
    return (READY[i] + (SEED[i, 2]-READY[i])*decay(age-lag, 22.)
            + VELOCITY[i]*age*exp(-13.*age))


def simulate(hz):
    dt = 1./hz
    h, v = 1.502378704, .627285987   # actual 17L eye and upward recoil
    pitch = omega = 0.
    hits, offs = [None]*2, [None]*2
    previous = [None]*2
    track = []
    for n in range(round((END-FREE)*hz)+1):
        age = n*dt
        t = FREE+age
        forces = []
        for i in range(2):
            # Positive deflection shortens the reach by flexing the elbow.
            x = WRIST-h-wrist(i, age)[1]
            force = 0.
            if n:
                dx = (x-previous[i])*hz
                if x >= 0. and hits[i] is None:
                    hits[i] = float(t-x/dx)
                if x < 0. and hits[i] is not None and offs[i] is None:
                    offs[i] = float(t-x/dx)
                if x > 0. and offs[i] is None:
                    # Elbow extensors resist flexion, then unload. There
                    # is no tension across a palm/floor contact.
                    elastic = 1870.*x
                    force = max(.12*elastic, elastic+284.*dx)*min(1., (t-hits[i])/.020)
            previous[i] = x
            forces.append(force)

        settled = t-max(hits) if all(hits) else -1.
        push = min(1., max(0., (settled-.56)/.085))
        # The knees yield, brake descent, then bear weight again. The
        # strength-limited leg drive slows as the upright stance returns.
        brake = 11.*max(0., -v-1.65) if h < 1.20 else 0.
        knees = brake+1.7*min(1., max(0., settled/.09))
        drive = G+12.*(min(1.75, 7.3*(REST-h))-v)
        legs = MASS*((1.-push)*knees + push*min(18., max(0., drive)))
        accel = (legs+sum(forces))/MASS-G
        track.append((h, pitch, v, legs, *forces))
        # The listener initially keeps looking forward, then tracks the
        # floor between the palms. The gaze leads the upward leg drive.
        down = t >= 12.173 and settled < .50
        aim = min(1.125, atan2(h, .207)) if down else 0.
        rate = 15. if down else 11.
        nod = .42*sum(forces)/MASS
        omega += dt*(rate**2*(aim-pitch)-1.77*rate*omega+nod)
        pitch += dt*omega
        v += dt*accel
        h += dt*v
    return np.asarray(track), tuple(hits), tuple(offs)


TRACK, CONTACTS, OFFS = simulate(HZ)


def unit(v):
    return v / np.linalg.norm(v)


def arm(i, t, height):
    sign = 2*i-1
    age, lift = t-FREE, t-OFFS[i]
    shoulder0, elbow0, wrist0, knuckle0 = SEED[i]
    # Torque about the hips rolls the shoulder girdle forward. Undo
    # the asymmetric loading of the left shoulder as the strap slips.
    pitch = .64*(1.-decay(age-.07, 14.))*decay(t-max(OFFS), 9.)
    rest = np.array([sign*.201, -.19, -.05])
    shoulder = np.array([rest[0], -.19*cos(pitch)+.05*sin(pitch),
                         -.05*cos(pitch)-.19*sin(pitch)])
    shoulder += (shoulder0-rest)*decay(age, 14.)
    end = wrist(i, min(age, CONTACTS[i]-FREE))
    if lift > 0.:
        # Retract with the shoulders when the load transfers to the feet.
        end[1] = wrist(i, OFFS[i]-FREE)[1]
        carry = shoulder + np.array([sign*.062, -.440, .143])
        end += (carry-end)*(1.-decay(lift, 12.))
    elif t >= CONTACTS[i]:
        end[1] = WRIST-height

    # The swivel gradually transfers from the grip plane to a back-and-
    # out elbow pole. Solve the two rigid lengths on that plane.
    ray = unit(end-shoulder)
    old = unit(wrist0-shoulder0)
    initial = unit(elbow0-shoulder0-old*np.dot(old, elbow0-shoulder0))
    reach = 1.-decay(age-(.074 if i == 0 else .045), 16.)
    pole = (1.-reach)*initial + reach*np.array([sign*.86, .12, -.51])
    bend = unit(pole-ray*np.dot(ray, pole))
    span = np.linalg.norm(end-shoulder)
    along = (span**2+UPPER**2-FORE**2)/(2.*span)
    elbow = shoulder+along*ray+sqrt(UPPER**2-along**2)*bend

    # The pad under the middle knuckle and the heel of the palm meet
    # the floor together. Keep the palm angle fixed during support.
    flat = np.array([-sign*.184, -.012/PALM, sqrt(1.-.184**2-(.012/PALM)**2)])
    deploy = 1.-decay(min(t, CONTACTS[i])-FREE-.073, 21.)
    palm = unit((1.-deploy)*unit(knuckle0-wrist0)+deploy*flat)
    palm = unit(palm*decay(lift, 14.)+unit(end-elbow)*(1.-decay(lift, 14.)))
    return [shoulder, elbow, end, end+PALM*palm]


def state(t):
    """Eye height in m, pitch in rad down, arm points in unpitched eye axes.

    All pairs are (left, right). Each arm lists shoulder, elbow, wrist,
    middle knuckle. Contacts and offs are absolute seconds, forces in N.
    """
    t = max(FREE, min(END, t))
    index = (t-FREE)*HZ
    j = min(int(index), len(TRACK)-2)
    h, pitch, speed, legs, left, right = TRACK[j]+(index-j)*(TRACK[j+1]-TRACK[j])
    return dict(height=float(h), pitch=float(pitch), speed=float(speed),
                legs=float(legs), forces=(float(left), float(right)),
                contacts=CONTACTS, offs=OFFS,
                left=arm(0, t, h), right=arm(1, t, h))
