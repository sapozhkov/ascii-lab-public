"""16. Contact-driven acceleration over the accepted 14C rig. SI units.

Nagahara et al. doi:10.1242/bio.20148284, figs 2-4: early frequency
increase, propulsion with a shorter forward reach, then longer strides.
The initial contacts of track starts are long relative to flight
(PMC8998119). Here both people already move and carry bags. Impulses,
cadence limits, knee drive and amount of crouch are scene assumptions.
"""
from bisect import bisect_right
from dataclasses import dataclass
from math import atan2, cos, pi, sin, sqrt

import numpy as np

from retarget15 import SIDES, UP, X, Z, ramp, unit
import world as w

START = 164/30


@dataclass(frozen=True)
class State:
    phase: float
    speed: float
    accel: float
    weight: float
    hz: float


@dataclass
class Step:
    k: int
    t: float
    duration: float
    stance: float
    speed: float
    dv: float
    x: float
    toe: float = 0.

    def travel(self, run, age):
        """Integrate a fore-aft impulse added to the spring leg of 14C.
        Thrust per kg = dv * pi/(2*T) * sin(pi*t/T) over contact only.
        The baseline spring brake and rebound cancel over that same contact.
        """
        u = min(age/self.stance, 1.)
        x, _, v = run._body(u*run.stance)[:3]
        recoil = (x-u*run.stance*run.launch_vx)*self.stance/run.stance
        push = .5*self.stance*(u-sin(pi*u)/pi) + max(0.,age-self.stance)
        return (self.x + self.speed*age + recoil + self.dv*push,
                self.speed + v-run.launch_vx + .5*self.dv*(1.-cos(pi*u)))


class Burst:
    def __init__(self, a, base, exit_run):
        self.a = a
        self.exit = exit_run
        j = int(a.name=='light')
        r = a.run
        if exit_run:
            # Take over at a real support after the lane change. Recover the
            # fraction of a tick by which world.steps trails the touchdown.
            t,_,toe,k = next(s for s in w.steps if s[1] is a and s[0]>13.3)
            t -= w.people[w.index(t),j,3]-k*r.step
            x = toe[0]-r.d
            self.z = 2.69 if j else a.z
            durations = [r.step*.91, .276, .259]+[.249]*31
            durations = np.array(durations)*(1-.057*j)
            impulses = [.56,.38,.24,.12]+[0.]*(len(durations)-4)
            speed = r.launch_vx
            self.end = w.END + .01
        else:
            self.z = a.z
            k = 2
            # One extra full cycle ends on the original side and beat.
            # The far runner keeps one preparatory step before pushing off.
            t = a.start+2*r.step if j else START
            x = a.point(t)[0] + (.035 if j else .02)
            count = 9+j
            self.end = a.start+count*r.step
            durations = np.array([.323,.295,.254,.237,.234,.237,.246,.265,.292] if j
                                 else [.323,.28,.254,.251,.258,.27,.293,.327])
            durations *= (self.end-t-r.step)/durations.sum()
            durations = np.r_[durations,r.step]
            speed = 2.18 if j else 1.49
            # Shoot for the 14C catch distance. Only the amplitude of the
            # excess impulse is unknown. No positional correction in flight.
            gain = np.zeros(count)
            loss = np.zeros(count)
            gain[j:j+3] = [.405,.343,.252]
            loss[j+4:j+8] = [.39,.34,.20,.07]
            def bearing(peak):
                dv = gain*(peak-speed) - loss*(peak-r.launch_vx)
                return dv, self.integrate(k,t,x,speed,durations,dv)[-1].x
            peak = 4.
            for _ in range(4):
                _,lo = bearing(peak)
                _,hi = bearing(peak+.001)
                peak += .001*(a.point(self.end)[0]-lo)/(hi-lo)
            impulses,_ = bearing(peak)

        self.steps = self.integrate(k,t,x,speed,durations,impulses)
        self.on = [s.t for s in self.steps]
        for i,s in enumerate(self.steps):
            # Positive horizontal impulse needs a foot closer to the pelvis.
            # The foot is planted in WORLD metres throughout stance.
            reach = .5*(s.travel(r,s.stance)[0]-s.x) - .056*max(s.dv,0.)
            if exit_run and i==0:
                reach = r.d
            s.toe = s.x+reach
        self.first = self.on[0]
        self.initial_toe = base.pose(a,self.first+.012)[SIDES[k%2]+'toe'] if exit_run else None

    def integrate(self,k,t,x,speed,durations,impulses):
        r = self.a.run
        result = []
        for i,(d,dv) in enumerate(zip(durations,impulses)):
            contact = d*r.stance/r.step
            if dv>0 and not self.exit:
                contact += .025*dv
            s = Step(k+i,t,d,contact,speed,dv,x)
            result.append(s)
            x,speed = s.travel(r,d)
            t += d
        result.append(Step(k+len(result),t,r.step,r.stance,speed,0.,x))
        return result

    def weight(self,t):
        if self.exit:
            return ramp((t-self.first)/.18)
        start = .78+.22*ramp((t-START)/.09) if self.a.name=='heavy' else ramp((t-5.51)/.20)
        return start*ramp((self.end-t)/.48)

    def sample(self,t):
        i = bisect_right(self.on,t)-1
        s = self.steps[i]
        age = t-s.t
        r = self.a.run
        flight = s.duration-s.stance
        # Phase is the phase of the observed stride, including toe-off.
        u = (age*r.stance/s.stance if age<s.stance else
             r.stance+(age-s.stance)*r.flight/flight)
        phase = .5*(s.k%2+u/r.step)
        x,speed = s.travel(r,age)
        # Low-pass the per-step effort for the upper body only.
        prev = self.steps[max(i-1,0)]
        acc = s.dv/s.duration
        accel = acc+(prev.dv/prev.duration-acc)*(1-ramp(age/.11))
        state = State(phase%1,speed,accel,self.weight(t),1./s.duration)
        return i,x,state

    def vertical(self,i,t):
        """Integrate a half-sine normal load and a zero-impulse redistribution.
        These satisfy both ballistic boundary velocities and the next height.
        """
        s = self.steps[i]
        prev = self.steps[max(0,i-1)]
        h = self.a.height
        start = .515*h-.021*h*self.weight(s.t)
        end = .515*h-.021*h*self.weight(s.t+s.duration)
        T = s.stance
        age = t-s.t
        flight = s.duration-T
        if age>=T:
            return end+.5*w.G*(age-T)*(s.duration-age)
        v0 = -.5*w.G*(prev.duration-prev.stance if i else self.a.run.flight)
        impulse = w.G*(T+.5*flight)-v0
        residual = end-start-(v0*T-.5*w.G*T*T+.5*T*impulse)
        u = age/T
        return (start+v0*age-.5*w.G*age*age + .5*T*impulse*(u-sin(pi*u)/pi)
                + residual*(u-sin(2*pi*u)/(2*pi)))


class Drive:
    def __init__(self,base):
        self.base = base
        self.bursts = {a.name:[Burst(a,base,exit_run) for exit_run in (False,True)]
                       for a in w.actors}
        self.steps = [s for s in w.steps if self.active(s[1],s[0]) is None]
        for pair in self.bursts.values():
            for b in pair:
                for s in b.steps[:-1]:
                    if s.t>=min(b.end-1e-8,w.END):
                        break
                    toe = self.pose(b.a,s.t)[SIDES[s.k%2]+'toe']
                    self.steps.append((s.t,b.a,toe,s.k))
        self.steps.sort(key=lambda e:e[0])

    def active(self,a,t):
        for b in self.bursts[a.name]:
            if b.first<=t<b.end:
                return b
        return None

    def state(self,a,t):
        b = self.active(a,t)
        if b:
            return b.sample(t)[2]
        v,clock = w.people[w.index(t),int(a.name=='light'),2:4]
        if t<=8.1:
            clock = t-a.start
        return State((clock/a.run.stride)%1,v,0.,0.,abs(v)/(a.speed*a.run.step))

    def pose(self,a,t):
        b = self.active(a,t)
        if not b:
            return self.base.pose(a,t)
        r = a.run
        i,x,state = b.sample(t)
        s = b.steps[i]
        # Sample the measured 14C motor response before any acting/turn.
        src = a.start+(2+state.phase)*r.stride
        p = self.base.pose(a,src)
        old = p['hip']
        center = np.array([x,b.vertical(i,t),old[2]+b.z-a.z])
        shift = center-old
        feet = []
        for j,side in enumerate(SIDES):
            hip = p[side+'hip']+shift
            toe = p[side+'toe'].copy()
            heel = p[side+'heel']
            pitch = atan2(heel[1]-toe[1],toe[0]-heel[0])
            planted = j==s.k%2
            # Extend the stationary reference from each end of swing,
            # releasing it to the tracked joint motors in the middle.
            if planted:
                plant = s
                off = s.t+s.stance
                lock = 1.-ramp((t-off)/.09)
                dt = t-s.t
                reference = min(dt/s.stance,1.)*r.stance
                reference += max(0.,dt-s.stance)*r.flight/(s.duration-s.stance)
            else:
                plant = b.steps[i+1]
                lock = 1.-ramp((plant.t-t)/.115)
                reference = ((state.phase*2)%1-1.)*r.step
            toe[0] += shift[0]
            toe[2] += b.z-a.z
            baseline = r._body(reference)[0]
            toe[0] += lock*(plant.toe-x+baseline-r.d)
            if b.exit and i==0 and planted:
                toe[2] += lock*(b.initial_toe[2]-toe[2])
            along = cos(pitch)*X-sin(pitch)*UP
            normal = sin(pitch)*X+cos(pitch)*UP
            ankle = toe-r.fore*along+r.sole*normal
            # A stronger hip flexor leads the leg forward. The hamstrings
            # fold the trailing shin before the knee opens for touchdown.
            free = state.weight*(1-lock)
            if free:
                thigh = p[side+'knee']-p[side+'hip']
                shin = p[side+'ankle']-p[side+'knee']
                angle = atan2(thigh[0],-thigh[1])
                lift = .38*ramp((angle+.45)/1.05)
                back = .22*ramp((-shin[0]/r.bone-.05)/.7)
                for bone,turn in ((thigh,lift),(shin,-back)):
                    dx,dy = bone[:2]
                    ankle[:2] += free*np.array([(cos(turn)-1)*dx-sin(turn)*dy,
                                               sin(turn)*dx+(cos(turn)-1)*dy])
                toe = ankle+r.fore*along-r.sole*normal
                clearance = max(0.,.35*p[side+'toe'][1]-toe[1])
                toe[1] += clearance
                ankle[1] += clearance
            delta = ankle-hip
            limit = (2*r.bone-.003)**2-delta[0]**2-delta[2]**2
            center[1] = min(center[1],ankle[1]+sqrt(max(0.,limit)))
            feet.append((side,toe,ankle,along))

        p = {key:z+center-old for key,z in p.items()}
        for side,toe,ankle,along in feet:
            hip = p[side+'hip']
            ray = unit(ankle-hip)
            pole = X-.33*(p['r_hip'][0]-p['l_hip'][0])/(.184*a.height/1.76)*Z
            radius = sqrt(max(0.,r.bone**2-.25*np.dot(ankle-hip,ankle-hip)))
            p[side+'knee'] = .5*(hip+ankle)+radius*unit(pole-ray*np.dot(pole,ray))
            p[side+'ankle'] = ankle
            p[side+'toe'] = toe
            p[side+'heel'] = toe-(r.fore+r.rear)*along
        return p
