"""07. Loaded wrist and staggered release. Camera frame in metres, y up."""
import math

import cv2
import numpy as np

from grip import CONTACT, RELEASE, LENGTHS, OFFSETS, LIFT, axis, unit, step, screen, ridge
from study import X, Y, dice, blur
from world import cam
from loadpack import anchor as loop_anchor


def flexion(t, i, tension):
    # MCP, PIP, DIP. The middle hinge leads closure and trails extension.
    lead = (.009, 0., .005, .014)[i]
    squeeze = np.array([step(t-CONTACT+.068-lead-delay, rate*.78)
                        for delay, rate in ((.019, 29), (0, 33), (.027, 30))])
    release = np.array([step(t-RELEASE-lead*4-delay, 11.)
                        for delay in (.035, .085, .048)])
    rest = np.array([3., 10., 5.])
    stop = np.array([38., 84., 43.]) + tension*np.array([4., 8., 7.])
    return np.radians(rest+(stop-rest)*squeeze*(1-release))


def arm(t, C, anchor):
    if not 7.9 <= t < 12.74:
        return []
    u, v, d = anchor
    f, horizon = (C if t <= RELEASE else cam(RELEASE))[3:5]
    a, b, c = LIFT[min(len(LIFT)-1, round(t*240)-1878)]
    shoulder = np.array([.201, -.19, -.05])
    elbow0 = shoulder+.316*axis(a, .16)
    start = elbow0+.282*axis(a+b, -.36)
    # Leave a projected gap to the left of the hand as the runner draws near.
    turn = step(t-8.61, 9.)
    start += step(t-8.08, 11)*np.array([.085, -.024, .018])
    start[0] += .060*turn
    drop = step(t-RELEASE-.173, 7.)
    seek = min(1., step(t-8.69, 12.8)/step(CONTACT-8.69, 12.8))
    # Match the approaching loop without switching depth at impact. Once
    # detached, the anchor is expressed in the camera frame at release.
    depth = min(d, .578+.275*step(t-8.84, 15.)) if t < CONTACT else d
    grip = np.array([(u-68.)*depth/f, (horizon-v)*depth/(.665*f), depth])
    if t > RELEASE:
        # Residual velocity of the loop, damped by the flexors. Sample
        # before the camera recoils, in the same metric coordinate frame.
        previous = cam(RELEASE-.025)
        x, y, z = loop_anchor(RELEASE-.025, previous)
        last = np.array([(x-68.)*z/previous[3], (previous[4]-y)*z/(.665*previous[3]), z])
        age = t-RELEASE
        grip += (grip-last)/.025 * age*math.exp(-13*age)
    pull = unit(grip-shoulder)
    tension = min(1., max(0., (np.linalg.norm(grip-shoulder)-.53)/.23))
    tension *= step(t-CONTACT, 15)*(1-step(t-RELEASE, 16))
    # The head turns right while the chest is still oriented towards the
    # load. The right shoulder moves forward in camera space.
    stretch = min(1., max(0., (np.linalg.norm(grip-shoulder)-.65)/.19))
    yaw = (.85*math.atan2(-pull[0], pull[2]) + .73*stretch) * seek * (1-drop)
    shoulder = np.array([.201*math.cos(yaw), -.19, -.05+.201*math.sin(yaw)])
    old = axis(2.51-c, -.45)
    pole = (1-turn)*(elbow0-shoulder) + turn*np.array([.26, -.9, -.1])
    palm = unit((1-turn)*old+turn*np.array([-.68, .44, .60]))
    # Solve wrist and elbow together. A compliant wrist extends in the
    # forearm plane. The elbow stays below the line of pull. Smooth
    # recruitment of the shoulder avoids a jerk at full extension.
    for iteration in range(6):
        across = unit(np.cross(palm, [0., 0., 1.]))
        normal = np.cross(across, palm)
        stop = grip - .100*palm - .028*normal
        wrist = (1-seek)*start + seek*stop
        wrist += drop*(np.array([.319, -.59, .24])-wrist)
        ray = unit(wrist-shoulder)
        excess = np.linalg.norm(wrist-shoulder)-.584
        slide = .5*(excess+math.hypot(excess, .041))
        joint = shoulder+slide*ray
        span = np.linalg.norm(wrist-joint)
        bend = unit(pole-ray*np.dot(ray, pole))
        reach = (span**2+.316**2-.282**2)/(2*span)
        elbow = joint+reach*ray+math.sqrt(max(0., .316**2-reach**2))*bend
        if iteration == 5:
            break
        forearm = unit(wrist-elbow)
        extension = unit(-.80*normal + .20*across)
        extension = unit(extension-forearm*np.dot(extension,forearm))
        relaxed = unit(forearm+.15*np.array([-.8,.4,0.]))
        aimed = unit(forearm+(.49+.11*tension)*extension)
        palm = unit((1-turn)*old+turn*((1-drop)*aimed+drop*relaxed))
    shoulder = joint
    knuckle = wrist+.094*palm
    rods = [(elbow, wrist, .051, .029), (wrist, knuckle, .029, .032)]
    for i, (off, length) in enumerate(zip(OFFSETS, LENGTHS)):
        base = knuckle + off*across + (1-length/.096)*(.006*palm+.028*normal)
        rods.append((wrist, base, .023, .014))
        radii = (.0115, .0098, .0084, .0063)
        angles = np.cumsum(flexion(t, i, tension))
        spread = off*7.4*math.cos(angles[0])*(1-step(t-CONTACT+.110, 19)+step(t-RELEASE-.065, 11))
        for k, portion in enumerate((.46, .30, .24)):
            opening = axis(2.82-.18*abs(i-1)-c*(1+k*.4)-k*.24, -.43+off*15)
            vec = unit(math.cos(angles[k])*palm + math.sin(angles[k])*normal + spread*across)
            tip = base+length*portion*unit((1-turn)*opening+turn*vec)
            rods.append((base, tip, radii[k], radii[k+1]))
            base = tip
    p = wrist+.036*palm-.019*across
    for k, (yaw, length, r1, r2) in enumerate(((-1.31,.047,.021,.014),(-.99,.041,.014,.009))):
        lock = step(t-CONTACT+.051-k*.021, 19)*(1-step(t-RELEASE-(1-k)*.015, 14))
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


def bones(t, C, anchor):
    return [[tuple(screen(p, C)), tuple(screen(q, C))]
            for p, q, _, _ in arm(t, C, anchor)]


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
