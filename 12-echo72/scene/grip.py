"""Listener's right hand. Metres in camera space, y up. Same rig for both views."""

import math

import cv2
import numpy as np

from study import X, Y, dice, blur

CONTACT = 9.18
RELEASE = 11.90
LENGTHS = (.087, .096, .087, .069)
OFFSETS = (-.036, -.012, .012, .034)


def step(age, rate):
    """Unit response to a new muscle target: q''=k²(1-q)-2k q'."""
    x = rate * max(0., age)
    return 1 - (1 + x) * math.exp(-x)


def unit(x):
    return x / max(1.e-9, np.linalg.norm(x))


def axis(angle, yaw):
    s = math.sin(angle)
    return np.array([s*math.sin(yaw), -math.cos(angle), s*math.cos(yaw)])


def lift():
    # Probe 04 crosses 2.63 m on tick 1878. Retain its joint integration.
    q = np.radians([4., 84., 59.])
    target = np.radians([56., 60., 14.])
    rate = np.array([12., 11., 15.])
    vel = np.zeros(3)
    out = []
    for _ in range(400):
        out.append(q.copy())
        vel += (rate**2*(target-q)-1.63*rate*vel)/240
        q += vel/240
    return np.array(out)


LIFT = lift()


def flexion(t, i, tension):
    # MCP, PIP, DIP. The middle hinge leads closure and trails extension.
    lead = (.009, 0., .005, .014)[i]
    squeeze = np.array([step(t-CONTACT-lead-delay, rate)
                        for delay, rate in ((.019, 29), (0, 33), (.027, 30))])
    release = np.array([step(t-RELEASE-lead-delay, 26)
                        for delay in (.027, .052, .021)])
    rest = np.array([3., 10., 5.])
    stop = np.array([38., 84., 43.]) + tension*np.array([4., 8., 7.])
    return np.radians(rest+(stop-rest)*squeeze*(1-release))


def arm(t, C, anchor):
    if not 7.9 <= t < 12.74:
        return []
    u, v, d = anchor
    f, horizon = C[3:5]
    a, b, c = LIFT[min(len(LIFT)-1, round(t*240)-1878)]
    shoulder = np.array([.201, -.19, -.05])
    elbow0 = shoulder+.316*axis(a, .16)
    start = elbow0+.282*axis(a+b, -.36)
    # Leave a projected gap to the left of the hand as the runner draws near.
    turn = step(t-8.61, 9.)
    start += step(t-8.08, 11)*np.array([.085, -.024, .018])
    start[0] += .060*turn
    drop = step(t-RELEASE-.052, 6.8)
    seek = step(t-8.69, 12.8)
    # Aim on the same ray when the webbing is too far to touch. Keeping
    # x and y at the remote depth would drag the fingertips below the pack.
    # Draw the slack loop outward along the viewing ray until taut.
    lift_loop = 0.  # The webbing now deforms in world space.
    depth = min(d, .578+.187*step(t-8.84, 18)) if t < CONTACT else d-lift_loop
    grip = np.array([(u-68.)*depth/f, (horizon-v)*depth/(.665*f), depth])
    # Effective strap extension controls pressure. Opposing force is taken
    # by the arm. Use the real depth variations of the shoulder strap.
    tension = min(1., max(0., (d-.62)/.20))*step(t-CONTACT, 15)
    roll = .42 + .17*tension
    pitch = 1.12 - .17*tension
    old = axis(2.51-c, -.45)
    direction = np.array([-math.cos(roll)*math.sin(pitch),
                           math.sin(roll)*math.sin(pitch), math.cos(pitch)])
    palm = unit((1-turn)*old + turn*direction)
    across = unit(np.cross(palm, (1-turn)*np.array([-.23, .03, 1.])
                           + turn*np.array([0., 0., 1.])))
    normal = np.cross(across, palm)
    # The strap runs between the palm and the returning fingertips. Contact
    # removes freedom of translation until the thumb opens.
    stop = grip - .100*palm - .028*normal
    wrist = (1-seek)*start + seek*stop
    if t >= CONTACT:
        wrist = stop
    wrist += drop*(np.array([.358, -.586, .209])-wrist)
    # Two-link inverse kinematics with scapular protraction at full reach.
    ray = unit(wrist-shoulder)
    span = min(.597-.014*turn, np.linalg.norm(wrist-shoulder))
    shoulder = wrist-span*ray
    pole = (1-turn)*(elbow0-shoulder) + turn*np.array([.19, -.9, -.1])
    bend = unit(pole-ray*np.dot(ray, pole))
    reach = (span**2+.316**2-.282**2)/(2*span)
    elbow = shoulder+reach*ray+math.sqrt(max(0., .316**2-reach**2))*bend
    knuckle = wrist+.094*palm
    rods = [(elbow, wrist, .051, .029), (wrist, knuckle, .029, .032)]
    for i, (off, length) in enumerate(zip(OFFSETS, LENGTHS)):
        base = knuckle + off*across - palm*(.008*(i-1.4)**2)*(1-turn)
        base += turn*(1-length/.096)*(.006*palm+.028*normal)
        rods.append((wrist, base, .023, .014))
        radii = (.0115, .0098, .0084, .0063)
        angles = np.cumsum(flexion(t, i, tension))
        spread = off*7.4*math.cos(angles[0])*(1-step(t-CONTACT, 24)+step(t-RELEASE, 23))
        for k, portion in enumerate((.46, .30, .24)):
            opening = axis(2.82-.18*abs(i-1)-c*(1+k*.4)-k*.24, -.43+off*15)
            vec = unit(math.cos(angles[k])*palm + math.sin(angles[k])*normal + spread*across)
            tip = base+length*portion*unit((1-turn)*opening+turn*vec)
            rods.append((base, tip, radii[k], radii[k+1]))
            base = tip
    p = wrist+.036*palm-.019*across
    for k, (yaw, length, r1, r2) in enumerate(((-1.31,.047,.021,.014),(-.99,.041,.014,.009))):
        lock = step(t-CONTACT-.036-k*.021, 27)*(1-step(t-RELEASE-(1-k)*.015, 32))
        out = unit(.39*palm-.91*across+.16*normal)
        inward = unit(.74*palm+(.54 if k else -.34)*across+(.41 if k else .69)*normal)
        vec = unit((1-turn)*axis(1.79-.05*k-c, yaw)+turn*((1-lock)*out+lock*inward))
        tip = p+length*vec
        rods.append((p, tip, r1, r2))
        p = tip
    # The humerus is visible during the struggle, when the listener looks
    # to the side and the elbow no longer projects beyond the right edge.
    rods.append((shoulder, elbow, .058, .051))
    return rods


def screen(p, C):
    scale = C[3]/max(.04, p[2])
    return np.array([68+scale*p[0], C[4]-.665*scale*p[1]])


def bones(t, C, anchor):
    return [[tuple(screen(p, C)), tuple(screen(q, C))]
            for p, q, _, _ in arm(t, C, anchor)]


def ridge(p, q, w1, w2):
    dx, dy = (q-p)*[1., 1.5]
    x, y = X-p[0], (Y-p[1])*1.5
    t = np.clip((dx*x+dy*y)/max(.01, dx*dx+dy*dy), 0., 1.)
    return np.exp(-.5*((x-dx*t)**2+(y-dy*t)**2)/((1.-t)*w1+t*w2)**2)


def draw(t, C, light, anchor):
    rods = arm(t, C, anchor)
    if not rods:
        return light
    mask = np.zeros((648, 540), np.uint8)
    fingers = np.zeros_like(mask)
    for j, (p, q, r1, r2) in enumerate(rods):
        if max(p[2], q[2]) < .08:
            continue
        a, b = screen(p, C)*[4, 6], screen(q, C)*[4, 6]
        r1 *= 4*C[3]/max(.04, p[2])
        r2 *= 4*C[3]/max(.04, q[2])
        if j == 20:
            r1 = min(r1, 1.47*r2)
        dx, dy = unit(b-a)
        nor = np.array([-dy, dx])
        pts = np.rint([a-r1*nor, a+r1*nor, b+r2*nor, b-r2*nor]).astype(np.int32)
        target = fingers if j in (18, 19) or (2 <= j < 18 and (j-2)%4) else mask
        cv2.fillConvexPoly(target, pts, 255)
        for center, radius in ((a,r1), (b,r2)):
            cv2.circle(target, tuple(np.rint(center).astype(int)), round(radius), 255, -1)
    core = cv2.resize(cv2.max(mask, fingers), (135,108), interpolation=cv2.INTER_AREA)/255
    digits = cv2.resize(fingers, (135,108), interpolation=cv2.INTER_AREA)/255
    power = 1.
    if t < 8.6:
        delta = t-7.97
        voice = np.clip(delta/.031,0,1)*math.exp(-max(0,delta-.18)/.21)
        thump = sum(math.exp(-(t-s)/.135) for s in (7.58333333, 7.88333333, 8.18333333, 8.48333333)
                    if 0 < t-s < .42)
        power = .96*voice+.41*thump
    rim = np.maximum(0, core-blur(core,1.85))
    detail = np.maximum(0, digits-blur(digits,1.38))*step(t-8.42, 7.3)
    # Distinct first knuckles should survive the occlusion of the distal
    # phalanges in a clenched hand. Their projected radius follows depth.
    knuckles = np.zeros_like(X)
    wrist = screen(rods[0][1], C)
    for j in (2, 6, 10, 14):
        p = rods[j][1]
        u,v = screen(p, C)
        r = max(.72,.0058*C[3]/max(.04,p[2]))
        knuckles += np.exp(-.5*((X-u)**2+(1.5*(Y-v))**2)/r**2)
        start = np.array([u,v])
        knuckles += .51*ridge(start, .33*start+.67*wrist, .73*r,.46*r)
        knuckles += .63*ridge(start, screen(rods[j+1][1], C), .52*r,.61*r)
    accent = .56 * step(t-CONTACT, 19) * (1-step(t-RELEASE, 17))
    sheen = np.zeros_like(X)
    for j in (0, 20):
        p,q,r1,r2 = rods[j]
        a,b = screen(p,C),screen(q,C)
        w2 = r2*C[3]/max(.04,q[2])
        w1 = min(1.47*w2 if j == 20 else 100.,r1*C[3]/max(.04,p[2]))
        tangent = unit((b-a)*[1,1.5])
        side = np.array([-tangent[1],tangent[0]/1.5])
        sheen = np.maximum(sheen, ridge(a+.44*w1*side, b+.44*w2*side, .33*w1, .33*w2))
    fill = .14 + .23*sheen*step(t-8.6, 14) + accent*knuckles
    return light*(1-.94*core)+power*(fill*core+1.58*rim+.72*detail)*(.65+.7*dice)
