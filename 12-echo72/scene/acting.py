"""07, the returning figure. World-space constraints and joint drives at 240 Hz."""
from math import cos, sin, sqrt
import numpy as np
import world as w
import grip07 as grip

Y = np.array([0., 1., 0.])
START = 10.12
STOP = 12.54
A = w.actors[1]
UPPER, FORE = .178*A.height, .154*A.height


def unit(v):
    return v/max(np.linalg.norm(v), 1.e-8)


def response(t, start, rate):
    x = max(0.,t-start)*rate
    return 1. - (1.+x)*np.exp(-x)


def drives():
    # Damped joints. Foot loading, thorax, elevation, horizontal shoulder
    # rotation, elbow flexion, forearm plane, hand lag, counter-arm, lean.
    q = np.array([0.,0.,-1.18,.92,1.25,.45,0.,0.,.26])
    rates = np.array([12,16,17,18,18,19,21,17,18.])
    dq = q*0
    samples = []
    for frame in range(w.index(START),w.index(STOP)+1):
        t = frame/w.HZ
        samples.append(q.copy())
        # Support changes first. The chest follows the pelvis under load.
        load = -1. if t<11.08 else (1. if t<11.73 else 0.)
        twist = -.60 if t<11.185 else (.60 if t<11.73 else 0.)
        if t < 10.42:
            elevation, az, fold, plane = -1.14,.58,1.41,.65
        elif t < 10.87:
            elevation, az, fold, plane = -.68,.15,1.62,-.26
        else:
            elevation, az, fold, plane = .29,-.12,1.57,-.61
        rates[2:6] = [10,11,12,12]
        if t > 11.23:
            elevation,az = .84,1.86
            rates[2:4] = [17,17]
        if t > 11.34:
            fold,plane = .32,.96
            rates[4:6] = [25,24]
        if t > 11.423:
            az=2.55
        if t > 11.485:
            elevation,az = -.94,2.60
            rates[2:4] = [15,14]
            fold,plane = .74,1.30
        if t>11.73:
            az,elevation,fold,plane = 1.5,-1.18,1.09,.21
        hand = np.clip(-.035*dq[3]-.02*dq[2],-.55,.38)
        left = .94 if t<11.20 else (-.55 if t<11.73 else 0.)
        lean = .085 if t<11.25 else (.41 if t<11.68 else .20)
        target = np.array([load,twist+.16*q[0],elevation,az,fold,plane,hand,left,lean])
        ddq = rates**2*(target-q)-1.81*rates*dq
        dq += ddq/w.HZ
        q += dq/w.HZ
    return np.array(samples)


MOTION = drives()


def pose(actor,t):
    p=w.pose(actor,t,gesture06=False)
    if actor.name!='light' or t<=START or t>=STOP:
        return p
    load,twist,elev,az,fold,plane,lag,left,lean=MOTION[w.index(t)-w.index(START)]
    # Blend directions, never the endpoints of an arm. Both links remain rigid.
    weight=response(t,START,9.6)*(1-response(t,11.905,16))
    original={k:v.copy() for k,v in p.items()}
    ang=w.people[w.index(t),1,4]
    f=np.array([cos(ang),0.,-sin(ang)])
    r=np.array([sin(ang),0.,cos(ang)])
    # Step onto the supporting leg. The visible shoes stay planted.
    balance=response(t,10.58,17)*(1-response(t,11.85,14))
    center=p['hip']+balance*(.075*load*f-.057*load*r-(.044+.02*load)*Y)
    p['hip']=center
    for sign,side in [(1,'r_'),(-1,'l_')]:
        p[side+'hip']=center+sign*.080*(cos(.29*load*balance)*r+sin(.29*load*balance)*f)
        joint=p[side+'hip']
        ankle=p[side+'ankle']
        n=unit(ankle-joint)
        knee=.5*(ankle+joint)+sqrt(max(.001,actor.run.bone**2-.25*np.dot(ankle-joint,ankle-joint)))*unit(f-n*np.dot(n,f))
        p[side+'knee']+=balance*(knee-p[side+'knee'])
    spine=p['shoulder']-original['hip']
    axis=unit((1-weight)*unit(spine)+weight*(cos(lean)*Y+sin(lean)*f-.233*load*r))
    p['shoulder']=sh=center+axis*np.linalg.norm(spine)
    bar=cos(twist)*r+sin(twist)*f
    bar=unit(bar-axis*np.dot(axis,bar))
    # Preserve the look back while the shoulder line rotates under the neck.
    for name,height,reach in [('neck',.104,.016),('head',.222,.056)]:
        aim=sh+height*unit(.63*Y+.37*axis)+reach*f
        p[name]+=weight*(aim-p[name])
    for sign,side in [(1,'r_'),(-1,'l_')]:
        key=side+'shoulder'
        p[key]+=weight*(sh+sign*.161*bar-p[key])
    horizontal=cos(az)*r+sin(az)*f
    tangent=cos(az)*f-sin(az)*r
    upper=cos(elev)*horizontal+sin(elev)*Y
    up=cos(elev)*Y-sin(elev)*horizontal
    bend=cos(plane)*up+sin(plane)*tangent
    fore=cos(fold)*upper+sin(fold)*bend
    # The free arm counterbalances the moving shoulder and folds to the ribs.
    free=unit(-.48*r+(.26+.57*left)*f-(.80-.37*left)*Y)
    cross=unit(.56*r+.64*f+(.18+.20*left)*Y)
    for side,b,c in [('r_',upper,fore),('l_',free,cross)]:
        key=side+'shoulder'
        elbow=side+'elbow'
        wrist=side+'wrist'
        b0=unit(original[elbow]-original[key])
        c0=unit(original[wrist]-original[elbow])
        p[elbow]=p[key]+UPPER*unit((1-weight)*b0+weight*b)
        lower=unit((1-weight)*c0+weight*c)
        p[wrist]=p[elbow]+FORE*lower
        if side=='r_':
            p['r_palm']=p[wrist]+.083*unit(lower+lag*tangent)
    return p


def visibility(t,power):
    # A short decaying return from the opening palm, behind the white field.
    if t<=w.FREE: return power
    return max(power,.94*min(1.,(t-w.FREE)/.065)*np.exp(-max(0.,t-w.FREE-.43)/.14))


def surface(level, p, scale):
    """Keep the nearer arm legible as its return crosses the torso."""
    from grip import ridge
    from study import blur
    power = np.clip((p['head'][2]-p['r_wrist'][2]-.06)/.17,0.,1.)
    if power == 0:return level
    limb = np.maximum.reduce([
        ridge(p['r_'+a][:2],p['r_'+b][:2],r*scale,s*scale)
        for a,b,r,s in [('shoulder','elbow',.062,.047), ('elbow','wrist',.058,.034),('wrist','palm',.042,.04)]])
    rim = np.maximum(0.,blur(limb,1.55)-limb)
    return level*(1-power*np.minimum(.72,2.6*rim)) + .34*power*limb
