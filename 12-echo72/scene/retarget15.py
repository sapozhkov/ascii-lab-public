"""One side-view stride fitted to the two independent spring-leg clocks.

Peng et al., DeepMimic §5.1, doi:10.1145/3197517.3201311: phase plus
angular PD targets. This is a deterministic solver, no trained policy.
Pontzer et al., doi:10.1242/jeb.024927: elastic coupling of arm and trunk.
Kovar et al., Footskate Cleanup (SCA 2002): planted sole takes precedence.
Depth, gains, lateral foot separation and arm clearance are assumptions.
"""
import json
from math import atan2, cos, pi, sin, sqrt
from pathlib import Path

import numpy as np
import stance14
import world as w

DATA = Path(__file__).with_name('run15.json')
X, UP, Z = np.eye(3)
SIDES = ('l_', 'r_')


def unit(v):
    return v/np.linalg.norm(v)


def blend(a,b,u):
    return unit((1-u)*unit(a) + u*unit(b))


def ramp(x):
    x = min(1.,max(0.,x))
    return x*x*(3.-2.*x)


def weight(a,t):
    """The hand-on-strap interaction and the throw are exactly take 14B."""
    if t < a.start:
        return 0.
    close, resume = (8.94,12.82) if a.name == 'heavy' else (9.24,12.96)
    return ramp((close-t)/.44) + ramp((t-resume)/.52)


class Reference:
    def __init__(self,path=DATA):
        data = json.loads(Path(path).read_text())
        self.frames = data['frames']
        self.contacts = np.asarray(data['contacts'],float)
        self.fps = float(data['fps'])
        numbers = np.array([f['n'] for f in self.frames])
        if (len(numbers)<9 or not np.all(np.diff(numbers)>0) or self.fps<=0
                or self.contacts.shape!=(3,) or not np.all(np.diff(self.contacts)>0)
                or not np.array_equal(numbers[[0,-1]],self.contacts[[0,-1]])):
            raise ValueError('Expected one ordered stride between two l_ contacts')
        self.duration = (numbers[-1]-numbers[0])/self.fps
        self.phases = self.phase(numbers)

        def point(key,default=None):
            p = np.array([f[key] if key in f else f[default] for f in self.frames],float)
            if p.shape!=(len(numbers),2) or not np.isfinite(p).all():
                raise ValueError('Invalid video landmark: '+key)
            return p

        def angle(p,q,up=False):
            x,y = (q-p).T
            if np.min(np.hypot(x,y)) < 1.e-5:
                raise ValueError('Coincident video landmarks')
            return np.unwrap(np.arctan2(x,-y if up else y))

        # Use directions, so pan, crop and absolute pixel scale cancel.
        hip, sh = point('hip'), point('shoulder')
        self.observed = {'lean':angle(hip,sh,True)}
        if 'head' in self.frames[0]:
            self.observed['head'] = angle(sh,point('head'),True)
        for side in SIDES:
            shoulder, root = point(side+'shoulder','shoulder'), point(side+'hip','hip')
            elbow, knee = point(side+'elbow'), point(side+'knee')
            arm = angle(shoulder,elbow)
            thigh = angle(root,knee)
            self.observed.update({
                side+'arm':arm, side+'fore':angle(elbow,point(side+'wrist')),
                side+'thigh':thigh, side+'shin':angle(knee,point(side+'ankle'))})
            if side+'toe' in self.frames[0]:
                dx,dy = (point(side+'toe')-point(side+'ankle')).T
                self.observed[side+'shoe'] = np.unwrap(np.arctan2(dy,dx))
        # Yaw is unobservable in a single profile. Opposing limb motion
        # loads a slower trunk spring, rather than copying projected widths.
        q = self.observed
        split = np.sin(q['r_thigh'])-np.sin(q['l_thigh'])
        arms = np.sin(q['r_arm'])-np.sin(q['l_arm'])
        q['pelvis'] = .145*split
        q['twist'] = .21*arms - .112*split
        q['bank'] = -.096*split

        # Fit a small set of periodic motor commands to the WHOLE cycle.
        # Penalise high-frequency curvature in noisy manual measurements.
        count = min(4,(len(numbers)-2)//2)
        self.harmonics = np.arange(count+1)
        basis = np.exp(2j*pi*np.outer(self.phases,self.harmonics[1:]))
        A = np.column_stack((np.ones(len(numbers)),basis.real,basis.imag))
        penalty = .004*np.r_[0,self.harmonics[1:],self.harmonics[1:]]**4
        values = np.column_stack(list(q.values()))
        gram = np.einsum('ik,ij->kj', A, A)
        rhs = np.einsum('ik,ij->kj', A, values)
        fit = np.linalg.solve(gram + np.diag(penalty), rhs)
        self.commands = np.vstack((fit[0],fit[1:count+1]-1j*fit[count+1:]))

    def phase(self,n):
        return np.interp(n,self.contacts,(0.,.5,1.))


def balance(a,n=192):
    """Periodic lateral motion of the pelvis for the existing ground force.

    z'' = F_vertical/m * (z - z_foot) / height. In flight the lateral
    acceleration is zero. Solve both boundary conditions by linear shooting.
    """
    run = a.run
    dt = run.stride/n
    t = (np.arange(n)+.5)*dt
    foot = np.where(t<run.step,-1.,1.)*.092*a.height/1.76
    load = np.array([run.force(u)[1]*w.G/run._body(u)[1] for u in t])

    def integrate(initial):
        z,v = initial
        path = []
        for k, support in zip(load,foot):
            path.append(z)
            v += dt*k*(z-support)
            z += dt*v
        return np.array([z,v])-initial, np.array(path+[z])

    offset,_ = integrate(np.zeros(2))
    jac = np.column_stack([integrate(e)[0]-offset for e in np.eye(2)])
    residual,path = integrate(np.linalg.solve(jac,-offset))
    assert np.linalg.norm(residual) < 1.e-9
    return path


class Drive:
    def __init__(self,reference,a):
        self.balance = balance(a)
        self.keys = list(reference.observed)
        k = 2j*pi*reference.harmonics[:,None]/a.run.stride
        # Exact steady-state response of I*q'' = K*(target-q) - D*q'.
        # Anticipate part of the response delay. Frequencies in rad/s.
        rates = {'lean':34., 'head':30., 'pelvis':31., 'twist':24.,
                 'bank':23., 'thigh':50., 'shin':53., 'shoe':48., 'arm':39., 'fore':46.}
        omega = np.array([rates[key.split('_')[-1]] for key in self.keys])
        advance = np.where(omega < 32, .82, 1.43)/omega
        response = np.exp(k*advance)*omega**2/(omega**2+1.6*omega*k+k**2)
        self.modes = reference.commands*response
        self.angles = 2j*pi*reference.harmonics

    def sample(self,phase):
        state = np.einsum('i,ij->j',np.exp(phase*self.angles),self.modes)
        q = dict(zip(self.keys,state.real))
        z = phase*(len(self.balance)-1)
        i = min(int(z),len(self.balance)-2)
        q['sway'] = self.balance[i]+(z-i)*(self.balance[i+1]-self.balance[i])
        return q


def legs(p,a,t,phase,q,u):
    run = a.run
    center = p['hip'] + u*q['sway']*Z
    width = .092*a.height/1.76
    bar = cos(q['pelvis'])*Z+sin(q['pelvis'])*X
    axis = blend(p['r_hip']-p['l_hip'],bar,u)
    feet = []
    for k,side in enumerate(SIDES):
        offset = (2*k-1)*width*axis
        hip = center+offset
        ankle = p[side+'ankle']
        toe = p[side+'toe']
        heel = p[side+'heel']
        if t >= 13.7:
            # After the intervention, 14B falls back to world.pose, which
            # still mixes a little braking pose into the new running step.
            # Continue the same planted gait through the rest of the exit.
            j = int(a.name=='light')
            if t < w.END-run.stride-run.stance:
                x,y,z,_,pitch = stance14._run(a,j,side,w.index(t))
            else:
                # The last step has no future lane sample. The runner
                # has finished changing lanes and continues straight.
                px,lane,_,clock = w.people[w.index(t),j,:4]
                gait = run.pose(clock)
                (x,y),(hx,hy) = gait[side+'toe'],gait[side+'heel']
                pitch = atan2(hy-y,x-hx)
                x += px-clock*a.speed
                z = lane+(2*k-1)*width
            toe = np.array([x,y,z])
            along = cos(pitch)*X-sin(pitch)*UP
            heel = toe-(run.fore+run.rear)*along
            ankle = toe-run.fore*along+run.sole*(sin(pitch)*X+cos(pitch)*UP)
        age = ((phase+.5*k)%1)*run.stride
        # The shoe is constrained during stance. Transfer control to the
        # free knee and shin only after toe-off, and brake before landing.
        free = u*ramp((age-run.stance)/.067)*ramp((run.stride-age)/.103)
        if free > 0:
            thigh,shin = q[side+'thigh'], q[side+'shin']
            goal = hip + run.bone*((sin(thigh)+sin(shin))*X-(cos(thigh)+cos(shin))*UP)
            ankle = ankle+free*(goal-ankle)
            # Fit pitch only in swing, preserving the original planted sole.
            # Subtract the ankle-to-toe incline of the actor's level shoe.
            pitch = atan2(heel[1]-toe[1],toe[0]-heel[0])
            if side+'shoe' in q:
                desired = q[side+'shoe']-atan2(run.sole,run.fore)
                pitch += free*(desired-pitch)
            along = cos(pitch)*X-sin(pitch)*UP
            normal = sin(pitch)*X+cos(pitch)*UP
            clearance = min(toe[1],heel[1])
            toe = ankle+run.fore*along-run.sole*normal
            heel = toe-(run.fore+run.rear)*along
            lift = max(0.,.18*clearance-min(heel[1],toe[1]))*UP
            toe,heel,ankle = toe+lift,heel+lift,ankle+lift
        delta = ankle-hip
        reach = (2*run.bone-.002)**2 - delta[0]**2 - delta[2]**2
        center[1] = min(center[1],ankle[1]+sqrt(max(0.,reach)))
        p[side+'toe'],p[side+'heel'],p[side+'ankle'] = toe,heel,ankle
        feet.append((side,offset,ankle))
    p['hip'] = center
    for side,offset,ankle in feet:
        hip = center+offset
        ray = unit(ankle-hip)
        pole = X-.33*u*q['pelvis']*Z
        radius = sqrt(max(0.,run.bone**2-.25*np.dot(ankle-hip,ankle-hip)))
        p[side+'hip'] = hip
        p[side+'knee'] = .5*(hip+ankle)+radius*unit(pole-ray*np.dot(pole,ray))


def torso(p,old,a,q,u):
    h = a.height
    lean = q['lean']
    axis = blend(old['shoulder']-old['hip'],
                 sin(lean)*X+cos(lean)*UP-.33*q['bank']*Z,u)
    shoulder = p['hip']+.278*h*axis
    bar = cos(q['twist'])*Z + sin(q['twist'])*X + q['bank']*UP
    bar = unit(bar-axis*np.dot(bar,axis))
    p['shoulder'] = shoulder
    head = q.get('head',lean+.13)
    for key,angle,length in [('head',head,.123), ('neck',.5*(head+lean),.052)]:
        ray = sin(angle)*X+cos(angle)*UP
        p[key] = shoulder+length*h*blend(old[key]-old['shoulder'],ray,u)
    for sign,side in zip((-1,1),SIDES):
        sh,el,wr,hand = [side+tag for tag in ('shoulder','elbow','wrist','palm')]
        offset = old[sh]-old['shoulder']
        p[sh] = shoulder+(1-u)*offset+u*sign*.18*h/1.76*bar
        arm,fore = q[side+'arm'],q[side+'fore']
        # Small outward elbow flare on the backswing, wrist towards the
        # midline on the forward swing. Depth is not measured by the video.
        flare = .105+.22*max(0.,-sin(arm))
        tuck = .13+.31*max(0.,sin(arm)+.50)
        upper = sin(arm)*X - cos(arm)*UP + sign*flare*Z
        lower = sin(fore)*X - cos(fore)*UP - sign*tuck*Z
        for root,end,ray in ((sh,el,upper),(el,wr,lower)):
            bone = old[end]-old[root]
            p[end] = p[root]+np.linalg.norm(bone)*blend(bone,ray,u)
        if hand in old:
            bone = old[hand]-old[wr]
            p[hand] = p[wr]+np.linalg.norm(bone)*blend(bone,lower,u)


class Runner:
    def __init__(self,base,path=DATA):
        self.base = base
        self.reference = Reference(path)
        self.drives = {a.name:Drive(self.reference,a) for a in w.actors}

    def pose(self,a,t):
        old = self.base.pose(a,t)
        u = weight(a,t)
        if not u:
            return old
        clock = t-a.start if t<=8.1 else w.people[w.index(t),int(a.name=='light'),3]
        phase = (clock/a.run.stride)%1
        q = self.drives[a.name].sample(phase)
        p = dict(old)
        legs(p,a,t,phase,q,u)
        torso(p,old,a,q,u)
        return p
