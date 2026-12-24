"""Continuous 20-second approach of six lake skiffs, in metres and seconds."""

import numpy as np


class CrossingFleet:
    def __init__(self, original, *, slow_periods=None, swell=None):
        self.surface = original.surface
        self.start = original.start
        self.dt = original.dt
        self.clock = np.arange(round(20/self.dt)+1)*self.dt
        self.states = self._advance(original.states[0])
        quiet = self._float()
        self.attitude = quiet
        if slow_periods is not None:
            slow = self._float(slow_periods, swell)
            # Match the accepted typical amplitude separately for each hull.
            # Do not alter heave, which sets the waterline and buoyancy.
            old_amplitude = np.std(quiet[self.preroll:, :, 1:], axis=0)
            new_amplitude = np.std(slow[self.preroll:, :, 1:], axis=0)
            opening = slice(self.preroll, self.preroll + round(3/self.dt) + 1)
            opening_range = np.ptp(quiet[opening, 0, 1])
            self.attitude[:, :, 1:] = slow[:, :, 1:] * old_amplitude/new_amplitude
            # Keep the hero's visible range in the overhead opening, then
            # move smoothly to the scene-wide calibration during the crane.
            gain = opening_range / np.ptp(self.attitude[opening, 0, 1])
            visible_time = (np.arange(len(quiet))-self.preroll)*self.dt
            blend = np.clip((visible_time-3)/2, 0, 1)
            self.attitude[:, 0, 1] *= gain + (1-gain)*blend**2*(3-2*blend)
        self.float_clock = np.arange(-self.preroll, len(self.clock))*self.dt
        self.roll_rate = np.gradient(self.attitude[:, :, 1], self.dt, axis=0)

    def _advance(self, initial):
        # Bow-to and broadside waiting stations on the water side of the landing.
        berth = np.array([[-2.35,13.35],[-5.60,15.57],[-.20,18.50],
                          [-6.65,13.55],[4.41,12.95],[2.16,15.24]])
        approach_x = np.array([-.35,-2.13,.40,-3.60,4.05,2.45])
        turn_z = np.array([7.1,12.05,15.2,8.25,8.50,12.0])
        turn_span = np.array([4.4,3.10,3.30,4.10,3.80,3.55])
        cruise = np.array([.58,.52,.31,.46,.38,.44])
        braking = np.array([.21,.30,.13,.19,.17,.16])
        inertia = np.array([1.85,1.12,1.66,1.51,2.00,1.44])[:,None]
        frequency = np.array([.56,.47,.64,.51,.42,.58])
        phase = np.array([2.1,4.5,.3,1.3,3.8,5.8])
        pos = initial[:,:2].astype(float)
        velocity = np.column_stack((initial[:,2], [.50,.47,.33,.53,.39,.46]))
        states = np.empty((len(self.clock),len(pos),4),np.float32)
        for i,t in enumerate(self.clock):
            states[i,:,:2],states[i,:,2:] = pos,velocity
            progress = np.clip((pos[:,1]-turn_z)/turn_span,0,1)
            progress *= progress*(3-2*progress)
            target_x = approach_x+(berth[:,0]-approach_x)*progress
            # Bounded thrust plus drag. Near the quay the crew shortens its
            # stroke in proportion to the remaining distance; no common cue.
            demand = (np.column_stack((target_x,berth[:,1]))-pos)*braking[:,None]
            demand[:,1] *= [1.,1.85,1.05,1.,1.,1.]
            length = np.linalg.norm(demand,axis=1)
            demand *= (cruise/np.sqrt(cruise**2+length**2))[:,None]
            pull = 1+.115*np.sin(2*np.pi*frequency*t+phase)
            velocity += (demand*pull[:,None]-velocity)*(self.dt/inertia)
            pos += velocity*self.dt
        return states

    def _float(self, slow_periods=None, swell=None):
        # Hydrodynamic heave, roll and pitch: three linear damped modes forced
        # by the surface elevation across a finite waterplane. Integrate before
        # exposure so first-frame attitude and its derivative are already live.
        count = len(self.states[0])
        pre = round(6/self.dt)
        self.preroll = pre
        time = np.arange(-pre,len(self.clock))*self.dt
        before = np.repeat(self.states[0:1],pre,axis=0)
        before[:,:,:2] += time[:pre,None,None]*before[:,:,2:]
        path = np.concatenate((before,self.states))
        x,z,vx,vz = np.moveaxis(path,-1,0)
        yaw = np.arctan2(vx,vz)
        c,s = np.cos(yaw),np.sin(yaw)
        width = np.array([.41,.44,.40,.42,.39,.43])
        length = np.array([.80,.75,.76,.84,.77,.80])
        def water(local_x,local_z):
            wx = x+c*local_x+s*local_z
            wz = z-s*local_x+c*local_z
            return self.surface.sample(wx,wz,time[:,None],.13)[0]
        port,starboard = water(-width,0),water(width,0)
        stern,bow = water(0,-length),water(0,length)
        target = np.stack(((port+starboard+stern+bow)*.25,(starboard-port)/(2*width),
                           (bow-stern)/(2*length)),axis=-1)
        # A loaded hull follows only part of the waterplane motion. Scale
        # the forcing before integration so it also applies during pre-roll.
        target *= [.68, .40, .48]
        # Different load and waterplane dimensions change the natural period
        # and phase lag of each hull. These are artistic skiff-scale estimates.
        periods = np.array([[1.03,1.30,1.10],[.94,1.18,1.26],[.99,1.08,1.15],
                            [1.11,1.42,1.29],[.90,1.15,.98],[1.06,1.33,1.18]])
        if slow_periods is not None:
            periods[:, 1] = slow_periods
            periods[:, 2] *= 1.30
            # Broad hull response rejects the fine chop. The swell is also
            # present in the rendered surface at the same position and phase.
            def slope_pair(local_x, local_z):
                wx = x+c*local_x+s*local_z
                wz = z-s*local_x+c*local_z
                heights = swell.sample(wx, wz, time[:, None], 1.4)[0]
                return heights
            target[:, :, 1] = .40*(slope_pair(width,0)-slope_pair(-width,0))/(2*width)
            target[:, :, 2] = .48*(slope_pair(0,length)-slope_pair(0,-length))/(2*length)
        omega = 2*np.pi/periods
        damping = np.array([.37,.24,.32])
        attitude = target[0].copy()
        rate = np.zeros((count,3))
        samples = np.empty_like(target)
        for i,excitation in enumerate(target):
            rate += (omega**2*(excitation-attitude)-2*damping*omega*rate)*self.dt
            attitude += rate*self.dt
            samples[i] = attitude
        return np.float32(samples)

    def _sample(self, buf, time):
        index = np.clip(time/self.dt,0,len(buf)-1)
        left = min(int(index),len(buf)-2)
        f = index-left
        return buf[left]*(1-f)+buf[left+1]*f

    def at(self,time):
        return self._sample(self.states,time)

    def pose(self,time):
        x,z,vx,vz = self.at(time).T
        heave,roll,pitch = self._sample(self.attitude,time+self.preroll*self.dt).T
        return np.column_stack((x,heave,z,np.arctan2(vx,vz),roll,pitch,vx,vz))



GRAVITY = 9.81

class Surface:
    def __init__(self):
        rng = np.random.default_rng(52)
        self.waves = []
        for i, (length, amplitude) in enumerate([(2.40,.041),(1.51,.021),(.96,.017),(.62,.011),
                                                   (.41,.007),(.25,.005),(.16,.0038),(.105,.0027),
                                                   (.071,.0017),(.047,.0013)]):
            k = 2*np.pi/length
            direction = rng.uniform(-.85,.65) + (.65 if i % 3 == 2 else 0)
            omega = np.sqrt(9.81*k + .000074*k**3)
            self.waves.append(tuple(np.float32(v) for v in
                                    (amplitude, np.sin(direction)*k, np.cos(direction)*k,
                                     omega, rng.uniform(0,2*np.pi), length)))

    def sample(self, x, z, time, footprint=0.):
        h = np.zeros_like(x, dtype=np.float32)
        dx, dz = h.copy(), h.copy()
        for amp, kx, kz, omega, offset, length in self.waves:
            phase = kx*x + kz*z - omega*time + offset
            amplitude = amp / (1 + (footprint/length)**2)
            h += amplitude*np.sin(phase)
            slope = amplitude*np.cos(phase)
            dx += kx*slope
            dz += kz*slope
        return h, dx, dz

class LakeSwell:
    def __init__(self, surface):
        self.surface = surface

    def sample(self, x, z, time, footprint=0.):
        height, dx, dz = self.surface.sample(x, z, time, footprint)
        for amplitude, length, direction, phase in (
            (.022, 5.3, 1.18, .4), (.016, 4.1, -1.32, 1.9), (.012, 6.7, .91, 3.8)
        ):
            k = 2*np.pi / length
            kx, kz = k*np.sin(direction), k*np.cos(direction)
            value = kx*x + kz*z - np.sqrt(GRAVITY*k)*time + phase
            filtered = amplitude / (1 + (footprint/length)**2)
            height += filtered*np.sin(value)
            slope = filtered*np.cos(value)
            dx += kx*slope
            dz += kz*slope
        return height, dx, dz


def simulate():
    """Initial hull states and periods from the night crossing."""
    from types import SimpleNamespace

    surface = LakeSwell(Surface())
    initial = np.float32([[-0.5799999833106995, 3.6500000953674316, 0.06499999761581421, 0.4000000059604645], [-2.0999999046325684, 10.050000190734863, -0.017999999225139618, 0.4300000071525574], [0.15000000596046448, 14.079999923706055, 0.017999999225139618, 0.4399999976158142], [-3.700000047683716, 6.190000057220459, 0.029999999329447746, 0.4699999988079071], [4.309999942779541, 6.739999771118164, -0.07999999821186066, 0.38999998569488525], [2.569999933242798, 10.220000267028809, -0.03799999877810478, 0.47999998927116394]])
    periods = np.array([1.5858196399026285, 1.5920637611915778, 1.5892639587365534, 1.5784623406262628, 1.5917023124542724, 1.5829704217898444])
    base = SimpleNamespace(surface=surface.surface, states=[initial], dt=1/120, start=None)
    return CrossingFleet(base, slow_periods=periods, swell=surface)

if __name__ == "__main__":
    fleet = simulate()
    print("seconds,roll_degrees")
    for i in range(276):
        print(f"{i/24:.4f},{np.degrees(fleet.pose(i/24)[0, 4]):+.5f}")
