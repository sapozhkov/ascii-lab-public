"""08. Listener's right arm. Camera coordinates in metres, +X right, +Y up, +Z away."""
import math

import cv2
import numpy as np

from grip import CONTACT, RELEASE, LENGTHS, OFFSETS, LIFT, axis, unit, step, screen, ridge
from grip07 import flexion
from study import X, Y, dice, blur
from world import cam
from loadpack import anchor as loop_anchor


UP = np.array([0., 1., 0.])


def bend_direction(ray, raised, turn, tension, offset=0.):
    # Elbow swivel about the shoulder-wrist line. With +Z forward, UP x ray
    # points to the listener's right even when reaching across the body.
    right = unit(np.cross(UP, ray))
    down = np.cross(right, ray)
    # Abduction braces the right arm against the load. Tension lowers the
    # relaxed swivel target a little as the arm straightens.
    swivel = math.radians(49. - 5.*tension + offset)
    brace = math.sin(swivel)*right + math.cos(swivel)*down
    pole = (1-turn)*unit(raised) + turn*brace
    return unit(pole-ray*np.dot(ray, pole))


def arm(t, C, anchor, *, effort=None, recovery=None, upper=.316, fore=.282, body=None):
    stride = getattr(body, 'stride', None)
    if not (7.6 if stride else 7.9) <= t < 12.74:
        return []
    u, v, d = anchor
    f, horizon = (C if t <= RELEASE else cam(RELEASE))[3:5]
    a, b, c = LIFT[max(0, min(len(LIFT)-1, round(t*240)-1878))]
    shoulder = np.array([.201, -.19, -.05])
    # Approach targets from the original running rig. The solve below
    # fits each model to the same first palm appearance.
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
    if body is not None and t<CONTACT:
        grip=body.approach(t,C,anchor)
    if t > RELEASE and stride:
        grip += body.release(t-RELEASE)
    elif t > RELEASE:
        # Residual velocity of the loop, damped by the flexors. Sample
        # before the camera recoils, in the same metric coordinate frame.
        previous = cam(RELEASE-.025)
        x, y, z = loop_anchor(RELEASE-.025, previous)
        last = np.array([(x-68.)*z/previous[3], (previous[4]-y)*z/(.665*previous[3]), z])
        age = t-RELEASE
        grip += (grip-last)/.025 * age*math.exp(-13*age)
        if recovery is not None:
            grip += recovery(age)
    pull = unit(grip-shoulder)
    tension = min(1., max(0., (np.linalg.norm(grip-shoulder)-.53)/.23))
    tension *= step(t-CONTACT, 15)*(1-step(t-RELEASE, 16))
    # The head turns right while the chest is still oriented towards the
    # load. The right shoulder moves forward in camera space.
    stretch = min(1., max(0., (np.linalg.norm(grip-shoulder)-.65)/.19))
    yaw = (.85*math.atan2(-pull[0], pull[2]) + .73*stretch) * seek * (1-drop)
    # Release the running shrug as the arm takes the load.
    lower = (.060+.025*tension)*seek*(1-drop)
    shoulder = np.array([.201*math.cos(yaw), -.19-lower, -.05+.201*math.sin(yaw)])
    swivel = 0.
    if effort is not None:
        shift, swivel = effort(t)
        shoulder += shift
    if body is not None:
        shoulder,swivel=body.shoulder(t,C)
    curl = 0.
    if stride:
        elbow0,start,seek,curl = stride(t,shoulder)
        turn = 1.
    old = axis(2.51-c, -.45)
    palm = unit((1-turn)*old+turn*np.array([-.68, .44, .60]))
    # Solve wrist and elbow together. A compliant wrist extends in the
    # forearm plane. The elbow stays below the line of pull. Smooth
    # recruitment of the shoulder avoids a jerk at full extension.
    for iteration in range(6):
        # Radial to ulnar. Looking at the back of a right hand, the thumb
        # is on the negative side and the fingers curl away from the eye.
        across = unit(np.cross(palm, [0., 0., 1.]))
        normal = np.cross(across, palm)
        stop = grip - .100*palm - .028*normal
        wrist = (1-seek)*start + seek*stop
        wrist += drop*(np.array([.319, -.59, .24])-wrist)
        ray = unit(wrist-shoulder)
        excess = np.linalg.norm(wrist-shoulder)-(upper+fore-.014)
        slide = .5*(excess+math.hypot(excess, .041))
        if body is not None:
            # Fixed shoulder. Outside the reachable sphere only the
            # wrist stops. A held contact must never require this limit.
            joint=shoulder
            wrist=joint+min(upper+fore-.002,np.linalg.norm(wrist-joint))*ray
        else:
            joint = shoulder+slide*ray
        span = np.linalg.norm(wrist-joint)
        bend = bend_direction(ray, elbow0-shoulder, seek if stride else turn, tension, swivel)
        reach = (span**2+upper**2-fore**2)/(2*span)
        elbow = joint+reach*ray+math.sqrt(max(0., upper**2-reach**2))*bend
        if iteration == 5:
            break
        forearm = unit(wrist-elbow)
        extension = unit(-.80*normal + .20*across)
        extension = unit(extension-forearm*np.dot(extension,forearm))
        relaxed = unit(forearm+.15*np.array([-.8,.4,0.]))
        aimed = unit(forearm+(.49+.11*tension)*(seek if stride else 1.)*extension)
        palm = unit((1-turn)*old+turn*((1-drop)*aimed+drop*relaxed))
    shoulder = joint
    knuckle = wrist+.094*palm
    rods = [(elbow, wrist, .038, .029), (wrist, knuckle, .029, .032)]
    for i, (off, length) in enumerate(zip(OFFSETS, LENGTHS)):
        base = knuckle + off*across + (1-length/.096)*(.006*palm+.028*normal)
        rods.append((wrist, base, .023, .014))
        radii = (.0115, .0098, .0084, .0063)
        flex = flexion(t, i, tension)
        if curl:
            flex += curl*(.84+.06*i)*np.radians([24.,32.,13.])
        angles = np.cumsum(flex)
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
        if curl:
            folded=unit(.87*palm+(-.39 if k==0 else .25)*across+.52*normal)
            out=unit((1-curl)*out+curl*folded)
        inward = unit(.74*palm+(.54 if k else -.34)*across+(.41 if k else .69)*normal)
        vec = unit((1-turn)*axis(1.79-.05*k-c, yaw)+turn*((1-lock)*out+lock*inward))
        tip = p+length*vec
        rods.append((p, tip, r1, r2))
        p = tip
    # The humerus is visible during the struggle, when the listener looks
    # to the side and the elbow no longer projects beyond the right edge.
    rods.append((shoulder, elbow, .052, .038))
    return rods


def bones(t, C, anchor, *, solve=arm):
    return [[tuple(screen(p, C)), tuple(screen(q, C))]
            for p, q, _, _ in solve(t, C, anchor)]


def sections(rods):
    # The proximal forearm is wider than the joint. Keep one bone on the
    # rig and project each cross-section at its own depth.
    elbow, wrist, r1, r2 = rods[0]
    bulk = .73*elbow + .27*wrist
    yield 0, elbow, bulk, r1, .044
    yield 0, bulk, wrist, .044, r2
    for j, rod in enumerate(rods[1:], 1):
        yield j, *rod


def draw(t, C, light, anchor, *, solve=arm, response=None):
    rods = solve(t, C, anchor)
    if not rods:
        return light
    mask = np.zeros((648, 540), np.uint8)
    fingers = np.zeros_like(mask)
    for j, p, q, r1, r2 in sections(rods):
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
    if response is not None:
        power = response
    elif t < 8.6:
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
    for j, p, q, r1, r2 in sections(rods):
        if j not in (0, 20):
            continue
        a,b = screen(p,C),screen(q,C)
        w2 = r2*C[3]/max(.04,q[2])
        w1 = min(1.47*w2 if j == 20 else 100.,r1*C[3]/max(.04,p[2]))
        tangent = unit((b-a)*[1,1.5])
        side = np.array([-tangent[1],tangent[0]/1.5])
        sheen = np.maximum(sheen, ridge(a+.44*w1*side, b+.44*w2*side, .33*w1, .33*w2))
    fill = .14 + .23*sheen*step(t-8.6, 14) + accent*knuckles
    return light*(1-.94*core)+power*(fill*core+1.58*rim+.72*detail)*(.65+.7*dice)
