"""A midwater interception. Distances in total marlin lengths, time in seconds."""
from dataclasses import dataclass, replace

from .tail_reaction import tail_reaction
from .body import mouth_local, pectoral_trim
from .spine import AxialSwimmer
from .observations import MuscleObservation
from .fin_attitude import FinAttitude, frame_at
import numpy as np


# Vertical coordinates use the upper shoal layer as their datum. Absolute depth
# cannot be recovered from one moving camera. Leave room for the upward intercept.
SURFACE_Z = .90


def norm(vec):
    return np.linalg.norm(vec, axis=-1, keepdims=True)


def unit(vec):
    return vec / np.maximum(norm(vec), 1e-8)


def limit(vec, maximum):
    return vec * np.minimum(1, maximum / np.maximum(norm(vec), 1e-8))


def axes(heading):
    right = unit(np.cross(heading, [0, 0, 1.]))
    return np.stack([heading, right, np.cross(right, heading)])


@dataclass
class Pose:
    t: float
    center: np.ndarray
    axes: np.ndarray
    phase: float
    amplitude: float
    bend: float
    school: np.ndarray
    velocity: np.ndarray
    fish_phase: np.ndarray
    lengths: np.ndarray
    caught: int
    prey: int
    jaw_open: float
    remaining: float
    prey_axis: np.ndarray
    consumed: int
    mode: str
    speed: float
    spine: object
    thrust: float
    sweep: float
    pectoral: tuple = (0.,0.)
    fin_order: tuple = (0,1,2)


class Encounter:
    def __init__(self, n=168):
        rng = np.random.default_rng(49)
        # Start near the surface in a compact school. Centre motion and local
        # spacing then evolve freely from neighbour interactions.
        offset = unit(rng.normal(size=(n, 3))) * rng.random((n, 1))**(1/3)
        self.positions = np.array([.32, 1.35, -.32]) + offset * [.45, .39, .25]
        self.velocities = np.cross([0., 0., .8], self.positions - self.positions.mean(0)) + [.045, 0., .0]
        self.alarm = np.zeros(n)
        self.phase = rng.uniform(0, 2*np.pi, n)
        self.lengths = rng.uniform(.077, .116, n)
        self.center = np.array([-.22, -.10, -1.47])
        self.heading = unit(np.array([-.85, .38, .06]))
        self.swim_velocity = .52*self.heading
        self.beat = 3.5
        self.amplitude = .106
        self.bend = 0.
        self.bank = 0.
        self.pectoral = np.zeros(2)
        self.axial = AxialSwimmer(self.beat, self.amplitude, frequency=1.52)
        self.thrust = .88  # Already swimming when the shot opens.
        self.sweep = 0.
        self.observation = MuscleObservation()
        self.attitude = FinAttitude()
        # The camera first sees a swimmer already under load.
        for _ in range(24):
            self.attitude.step(0.,1/72,self.course_angles(),self.center,
                               self.axial.pose,self.pectoral,self.observation.track[0])
        self.glide = 0.
        self.skin_spine = self.axial.pose
        self.fin_pose = (*self.pectoral,self.attitude.spread,self.attitude.spread)
        self.mode = 'approach'
        self.caught = -1
        self.selected = None
        self.prey = -1
        self.consumed = -1
        self.mouthful = False
        self.remaining = 1.
        self.jaw_open = 0.
        self.head_yaw = 0.
        self.head_yaw_rate = 0.
        self.prey_roll = 0.
        self.prey_spin = 0.
        self.events = {}
        self.t = 0.
        self.turn_rate = np.zeros(2)
        self.escape_heading = None
        self.free = np.ones(n, bool)
        self.prey_heading = self.heading.copy()
        self.prey_position = np.zeros(3)
        self.prey_velocity = np.zeros(3)
        self.detached = -1
        self.slip = 0.
        self.bill_station = .55
        self.entry = None

    def school_step(self, dt):
        ids = np.flatnonzero(self.free)
        pos, vel = self.positions[ids], self.velocities[ids]
        offsets = pos[None, :, :] - pos[:, None, :]
        distance2 = np.einsum('ijk,ijk->ij', offsets, offsets)
        np.fill_diagonal(distance2, np.inf)
        nearest = np.argpartition(distance2, 8, axis=1)[:, :8]
        row = np.arange(len(ids))[:, None]
        dr = offsets[row, nearest]
        distance = np.sqrt(distance2[row, nearest])[..., None]
        clearance = (.100 - distance).clip(0) / .100
        separation = -np.sum(unit(dr)*clearance**2, axis=1)
        cohesion = dr.mean(1)
        alignment = vel[nearest].mean(1)-vel
        rel = pos - self.center
        along = np.clip(rel @ self.heading, -.32, .10)
        away = rel - along[:, None] * self.heading
        threat = np.clip(1 - norm(away)/.32, 0, 1)
        # Milling is maintained by each swimmer's propulsion along its
        # current course. Steering and collision avoidance can break the mill.
        neighbour_alarm = self.alarm[ids][nearest].mean(1)
        direct = np.clip(1 - norm(away)[:,0]/.95, 0, 1)
        self.alarm[ids] += (np.maximum(direct, neighbour_alarm*.9)-self.alarm[ids])*min(1, 7*dt)
        thrust = unit(vel)*(.44 + 1.35*self.alarm[ids,None]) - 2.6*norm(vel)*vel
        visibility = np.exp(-distance2/.60**2)
        local_center = np.einsum('ij,jk->ik', visibility, pos) / visibility.sum(axis=1, keepdims=True).clip(.001)
        force = (3.0*(local_center-pos) + .78*(pos.mean(0)-pos) + 3.0*cohesion + 2.5*separation + 1.3*alignment + thrust +
                 5.4*threat**1.4*unit(away - .15*self.heading))
        # The shoal holds its feeding depth. Gravity is balanced by buoyancy.
        force[:, 2] += 2.8*(-.30-pos[:, 2]) - 1.1*vel[:, 2]
        force[:, 2] -= np.maximum(pos[:, 2]+.12, 0)*28
        self.velocities[ids] = limit(vel + limit(force, 4.8)*dt, 1.4)
        self.positions[ids] += self.velocities[ids]*dt
        self.phase[ids] += (2.6 + 4.8*norm(self.velocities[ids])[:, 0])*2*np.pi*dt

    def step(self, dt):
        forward = self.body_axes()[0]
        old_forward = forward
        tip = self.center + .56*forward
        swarm = self.positions[self.free]
        target = swarm.mean(0)
        gap = norm(target-tip).item()
        if self.mode == 'approach' and gap < .70:
            self.mode = 'lunge'
            self.events['lunge'] = self.t
        if self.mode == 'lunge':
            # Commit to a single fish on the upper rim. Steering
            # pursues the individual, avoiding a last-second switch of target.
            if self.selected is None:
                upper_rim = target + [-.13, .28, .24]
                self.selected = int(np.argmin(norm(self.positions-upper_rim)))
            target = self.positions[self.selected] + .16*self.velocities[self.selected]
        if self.mode in ('approach', 'lunge', 'cross'):
            # Approach below the ball. During the dash steer the extended
            # rostrum toward an individual on the upper rim.
            if self.mode == 'cross':
                # Momentum carries the body past the prey touched by the bill.
                # Continue through the dense layer before turning out towards open water.
                desired = unit(np.array([.42, .90, max(-.25, -.31-self.center[2])]))
                if norm(self.center-self.entry) > .32:
                    self.mode = 'withdraw'
                    self.events['withdraw'] = self.t
            elif self.mode == 'approach':
                desired = unit(target-[0., 0., .20]-self.center)
            else:
                desired = unit(target-(self.center+.42*forward))
            effort = .48 if self.mode == 'approach' else 1.
            agility = 1.85 if self.mode == 'approach' else 2.8
        else:
            # Steer toward open, deeper water after crossing the school.
            # As the near-camera pass ends, return to cruising depth.
            desired = self.escape_heading.copy()
            # Once the prey starts slipping outward, bank into the toss.
            loose = self.caught >= 0 and self.slip > .0408
            clear = self.caught < 0 and norm(self.center-target) > 2.22
            if self.mode == 'withdraw' and (loose or clear):
                self.mode = 'depart'
                self.events.setdefault('depart', self.t)
            if self.consumed >= 0:
                self.mode = 'cruise'
            if self.mode == 'cruise':
                vertical = np.clip(1.1*(.20-self.center[2])-1.4*self.swim_velocity[2], -.36, .18)
                desired = unit(np.array([-.99, -.09, vertical]))
            if self.mode == 'depart':
                desired = unit(np.array([-.94, .63, 1.1 if self.center[2] < -.35 else .08]))
                if self.caught >= 0:
                    desired = unit(.48*desired + .52*self.heading + [0., 0., 0.72])
                if self.detached >= 0:
                    # Point the mouth into the prey's path. Compensate for
                    # the swimmer's sideways drift during the intercept.
                    relative_velocity = self.prey_velocity-self.swim_velocity
                    intercept = self.prey_position + .08*relative_velocity
                    jaw_offset = mouth_local(self.jaw_open)[2]*self.body_axes()[2]
                    desired = unit(intercept - self.center - jaw_offset)
            effort = {'withdraw': .62, 'depart': .85, 'cruise': .43}[self.mode]
            agility = 3.55 if self.mode == 'withdraw' else 3.60
        swim_course = desired.copy()
        if self.mode == 'withdraw':
            # Keep the tall dorsal and tail below the surface on the way out.
            desired = unit(desired - [0., 0., max(0., self.center[2]+.60)*1.15])
        if self.caught >= 0 and self.slip > .032 and 'flick' not in self.events:
            # Crosswise prey loads the bill. A brief head shake loosens the
            # fish and starts its rotation before the final upward turn.
            self.events['flick'] = self.t
            self.head_yaw_rate = 2.8
            self.prey_spin = 10.
        self.head_yaw_rate += (-135*self.head_yaw-4.2*self.head_yaw_rate)*dt
        self.head_yaw += self.head_yaw_rate*dt
        if self.mode == 'withdraw':
            desired = unit(desired + self.head_yaw*axes(self.heading)[1])
        weight = {'approach': .65, 'lunge': .14, 'cross': .12, 'withdraw': .69,
                  'depart': .54, 'cruise': .85}[self.mode]
        if self.detached >= 0:
            weight = .07
        opening = self.mode == 'approach' and self.t < 1.6
        if opening:
            weight = .98
            agility = 2.4
        lead = .10 if opening else .22
        desired = self.observation.bearing(self.t+lead, self.center, desired, weight, self.mode == 'approach')
        if self.mode == 'cruise':
            # The dorsal lobe needs clearance under the wave troughs.
            clearance = max(0., self.center[2]-SURFACE_Z+.45) + .8*max(0.,self.swim_velocity[2])
            desired = unit(desired - [0.,0.,2.6*clearance])
        yaw = np.arctan2(self.heading[1], self.heading[0])
        pitch = np.arcsin(self.heading[2])
        # The hunting controller aims the actual skull through the prey.
        # A banking animal can point a few degrees away from its swim course.
        guided = self.mode == 'lunge' or self.detached >= 0
        yaw_error = np.arctan2(desired[1], desired[0])-yaw - (self.attitude.trim[0] if guided else 0.)
        yaw_error = np.arctan2(np.sin(yaw_error), np.cos(yaw_error))
        pitch_error = np.arcsin(desired[2])-pitch - (self.attitude.trim[1] if guided else 0.)
        response = 7.0 if opening else 3.8
        rates = np.clip([response*yaw_error, (response-.6)*pitch_error], [-agility,-1.5], [agility,1.5])
        if self.caught >= 0 and self.mode == 'depart':
            rates[1] = min(4.2, 8*pitch_error)
        if self.detached >= 0:
            # Brief recoil between the upward flick and visual pursuit.
            since_release = self.t-self.events['release']
            rates = np.clip(8.*np.array([yaw_error,pitch_error]) - .72*self.attitude.rate[:2],
                            [-5.,-3.8],[5.,4.2])
            if since_release < .10:
                rates[1] -= 1.5*(1.-since_release/.10)
        response = 14. if self.detached >= 0 else 7.
        self.turn_rate += (rates-self.turn_rate)*min(1, response*dt)
        yaw, pitch = np.array([yaw,pitch])+self.turn_rate*dt
        self.heading = np.array([np.cos(yaw)*np.cos(pitch), np.sin(yaw)*np.cos(pitch), np.sin(pitch)])
        # In a turn the head takes the new bearing while the trunk follows.
        # Positive world yaw leaves the tail on the anatomical right.
        self.bend += (.095*self.turn_rate[0]-self.bend)*min(1, 6*dt)
        # During the lateral pass the fish carries the prey on the bill. The
        # shoulder steadies against the water as the stern continues stroking.
        glide_goal = float((self.mode == 'withdraw' and 'flick' not in self.events) or self.mode == 'cruise')
        glide_goal *= np.clip((2.8-abs(self.turn_rate[0]))/1.4, 0., 1.)
        self.glide += (glide_goal-self.glide)*(1.-np.exp(-6.*dt))
        bank_target = np.clip(.52*self.turn_rate[0]+self.observation.roll, -.95, .95)
        self.bank += (bank_target-self.bank)*min(1., 4.5*dt)
        row = self.observation.track[min(round(self.t*24),len(self.observation.track)-1)]
        self.attitude.step(self.t,dt,self.course_angles(),self.center,self.axial.pose,self.pectoral,row,self.glide)
        self.pectoral = pectoral_trim(self.pectoral, self.turn_rate, self.bank, dt)
        frequency = 1.00 + 1.09*effort
        target_amplitude = .112*2.09*np.sqrt(effort)/frequency
        swim_goal = {'approach': .80, 'lunge': 1.24, 'cross': 1.18,
                     'withdraw': .99, 'depart': 1.12, 'cruise': .80}[self.mode]
        speed = norm(self.swim_velocity).item()
        target_amplitude *= 1. - .38*self.glide
        target_amplitude *= np.clip(1.+.78*(swim_goal-speed), .63, 1.38)
        self.amplitude += (target_amplitude-self.amplitude)*min(1, 6*dt)
        self.beat += frequency*2*np.pi*dt
        (yaw_flex, pitch_flex), trim = self.observation.step(self.t, dt, self.center, self.body_axes(), self.axial.pose)
        spine = self.axial.step(self.beat, self.amplitude, self.bend+yaw_flex, dt,
                                pitch_bend=pitch_flex-.060*self.turn_rate[1], trim=trim, glide=self.glide)
        self.skin_spine = self.attitude.shoulder_pose(self.t,dt,self.center,self.body_axes(),spine,self.pectoral,self.glide)
        self.fin_pose = self.attitude.fins_under_load(self.t,dt,self.center,self.body_axes(),self.skin_spine,self.pectoral)
        forward, side, _ = self.body_axes()
        advance = float(self.swim_velocity @ forward)
        self.sweep = spine.tail_velocity[1]
        slope = -spine.tail_normal[0] / max(.45, spine.tail_normal[1])
        # Momentum flux at the moving trailing edge, delayed by wake loading.
        reaction = tail_reaction(self.sweep, slope, advance)
        load = np.clip(5.5*reaction, -1.0, 4.8*effort)
        self.thrust += (load - self.thrust)*min(1., 9.*dt)
        cross_flow = self.swim_velocity - advance*forward
        # The paired pectorals can change depth while the skull is banked.
        # Lift is normal to the oncoming flow and grows with swimming speed.
        stream = unit(self.swim_velocity)
        lift_request = swim_course - (swim_course@stream)*stream
        maneuver = 2.6 if self.mode in ('approach','lunge') else .60
        lift = maneuver*speed**2*lift_request
        recoil = -.20*self.sweep*abs(self.sweep)*side
        self.swim_velocity += (self.thrust*forward + lift + recoil - 1.18*speed*self.swim_velocity - 3.9*cross_flow)*dt
        self.center += self.swim_velocity*dt
        self.school_step(dt)
        new_tip = self.center + .56*forward
        if self.mode == 'lunge':
            # Test the swept tip against each prey body rather than triggering
            # capture on a scheduled frame. A glancing pass may miss.
            # Sweep the distal third of the tapered bill through the school.
            # Test the closest point of each sardine's finite body at every station.
            rear = .56 - (.56-.348)/3
            stations = np.linspace(rear,.56,6)
            previous = tip - (.56-stations[:,None])*old_forward
            present = new_tip - (.56-stations[:,None])*forward
            delta = present-previous
            axis = unit(self.velocities)
            length = self.lengths[None,:]*.38
            along = np.sum((previous[:,None]-self.positions)*axis,axis=2)
            nearest = self.positions + np.clip(along,-length,length)[:,:,None]*axis
            offset = nearest-previous[:,None]
            u = np.clip(np.sum(offset*delta[:,None],axis=2)/(np.sum(delta**2,axis=1)[:,None]+1e-10),0,1)
            distances = np.linalg.norm(offset-u[:,:,None]*delta[:,None],axis=2)
            hit,i = np.unravel_index(np.argmin(distances),distances.shape)
            miss = distances[hit]
            if miss[i] < .018 or self.center[2] >= -.21:
                if miss[i] < .018:
                    self.bill_station = stations[hit]
                    self.prey = self.caught = int(i)
                    self.free[i] = False
                    self.prey_position = self.positions[i].copy()
                    self.prey_velocity = self.velocities[i].copy()
                    self.prey_heading = axis[i].copy()
                    self.events['contact'] = self.t+dt
                self.mode = 'cross'
                self.entry = self.center.copy()
                self.escape_heading = unit(np.array([-.82, -.56, -.15]))
        if self.caught >= 0:
            # Finite grip gives under drag. The last head turn loads the
            # prey crosswise and lets it slip clear of the rostrum.
            load = .02*speed**2 + (.33*norm(self.turn_rate).item() if self.mode == 'depart' else 0.)
            self.slip += load*dt
            if self.slip > .118:
                self.detached = self.caught
                self.caught = -1
                self.events['release'] = self.t+dt
                # A rotating tapered bill sheds the fish with a component
                # along its shaft. Its own drag then brakes the free sardine.
                self.prey_velocity += forward * .56*norm(self.turn_rate).item()*.40
                self.prey_spin = -4.

        if self.detached >= 0:
            self.prey_velocity -= 3.*norm(self.prey_velocity)*self.prey_velocity*dt
            self.prey_position += self.prey_velocity*dt
            self.positions[self.detached] = self.prey_position
            self.velocities[self.detached] = self.prey_velocity
            # Fluid drag slows the sardine's tumble after the release.
            self.prey_spin *= np.exp(-1.2*dt)
            side = self.body_axes()[1]
            self.prey_heading = unit(self.prey_heading + dt*self.prey_spin*np.cross(side,self.prey_heading))
            self.update_mouth(dt)
        elif self.mouthful:
            self.transport_prey(dt)
        else:
            self.jaw_open = max(0., self.jaw_open-8*dt)
        if self.caught >= 0:
            # The caught fish remains on the tip. A damped elastic constraint
            # lets its mass lag the turn, then settle across the bill.
            anchor = self.center + min(.55,self.bill_station+.3*self.slip)*forward
            self.prey_velocity += (380*(anchor-self.prey_position) + 31*((new_tip-tip)/dt-self.prey_velocity))*dt
            self.prey_position += self.prey_velocity*dt
            self.positions[self.caught] = self.prey_position
            crosswise = unit(np.array([-.18, .1, .97])-forward*forward[2])
            self.prey_spin *= np.exp(-2.8*dt)
            self.prey_roll += self.prey_spin*dt
            spun = crosswise*np.cos(self.prey_roll) + np.cross(forward,crosswise)*np.sin(self.prey_roll)
            self.prey_heading = unit(self.prey_heading + 12*dt*(spun-self.prey_heading))
            self.velocities[self.caught] = self.prey_heading*.1
        self.t += dt

    def course_angles(self):
        return np.array([np.arctan2(self.heading[1],self.heading[0]),
                         np.arcsin(self.heading[2]),self.bank])

    def body_axes(self):
        return frame_at(*(self.course_angles()+self.attitude.trim))

    def mouth_position(self):
        return self.center + mouth_local(self.jaw_open) @ self.body_axes()

    def update_mouth(self, dt):
        mouth = self.mouth_position()
        offset = self.prey_position-mouth
        gap = norm(offset).item()
        # Ram feeding: the marlin overtakes the released sardine. The mouth
        # opens on approach. Contact is tested against the moving prey body.
        if self.body_axes()[0] @ offset > -.02 and gap < .40:
            self.jaw_open = min(1., self.jaw_open + 3.8*dt)
        half_length = .5*self.lengths[self.prey]
        nearest = offset - self.prey_heading*np.clip(offset @ self.prey_heading, -half_length, half_length)
        local = self.body_axes() @ nearest
        aperture = np.array([.041, .031, .045])*self.jaw_open
        if self.jaw_open > .55 and norm(local/np.maximum(aperture, .001)).item() <= 1.:
            self.events['bite'] = self.t + dt
            self.detached = -1
            self.mouthful = True

    def transport_prey(self, dt):
        # The jaws grip the sardine. Draw its trailing end past the lips
        # before closing. Keep only the exposed length in the print.
        length = self.lengths[self.prey]
        self.remaining = max(0., self.remaining - .85*dt/length)
        self.jaw_open = max(self.remaining, self.jaw_open - 9.*dt)
        exposed = length*self.remaining
        self.positions[self.prey] = self.mouth_position() + .5*exposed*self.prey_heading
        if self.remaining == 0.:
            self.consumed = self.prey
            self.mouthful = False
            self.events['swallow'] = self.t + dt

    def pose(self):
        return Pose(self.t, self.center.copy(), self.body_axes(), self.beat, self.amplitude, self.bend,
                    self.positions.copy(), self.velocities.copy(), self.phase.copy(), self.lengths,
                    self.caught, self.prey, self.jaw_open, self.remaining, self.prey_heading.copy(),
                    self.consumed, self.mode, norm(self.swim_velocity).item(),
                    self.skin_spine, self.thrust, self.sweep, self.fin_pose, self.attitude.order)


def simulate(fps=24, seconds=209/24):
    encounter = Encounter()
    frames = []
    for _ in range(round(fps*seconds)):
        frames.append(encounter.pose())
        for _ in range(3):
            encounter.step(1/(fps*3))
    return frames, encounter.events


PASSER_LENGTH = .53


@dataclass(frozen=True)
class PassingMarlin:
    center: np.ndarray
    axes: np.ndarray
    spine: object


def swim_past(times):
    """Integrate the second marlin from the approach through the downward turn."""
    # Fit to the bill, eye and tail fork around 5.18 s in the source footage.
    # With one camera, body length and depth are joint estimates.
    reference = 5.18
    entry, exit = 4.58, 5.84
    position = np.array([.315, -.204, -1.265])
    velocity = np.array([.633, -1.207, -.213])
    acceleration = np.array([.840, .833, -.869])
    acceleration_rate = np.array([.033, -.063, -.175])
    offset = entry - reference
    center = position + velocity * offset + acceleration * offset**2 / 2 + acceleration_rate * offset**3 / 6
    velocity = velocity + acceleration * offset + acceleration_rate * offset**2 / 2
    center -= velocity * entry
    approach_height, dive_time, dive_response = .08, 4.77, .095
    center[2] += approach_height
    frequency = 1.42
    phase = 3.051 - reference * 2 * np.pi * frequency
    amplitude = .055
    swimmer = AxialSwimmer(phase, amplitude, frequency=frequency)
    t = 0.
    mean_load = 0.
    for exposure in times:
        while t < exposure - 1e-9:
            dt = min(1 / 120, exposure - t)
            phase += 2 * np.pi * frequency * dt
            glide = .14 + .62 * -np.expm1(-3 * max(t - exit, 0.))
            spine = swimmer.step(phase, amplitude * (1.14 - glide), 0., dt, glide=glide)
            speed = np.linalg.norm(velocity)
            heading = velocity / speed
            sweep = PASSER_LENGTH * spine.tail_velocity[1]
            slope = -spine.tail_normal[0] / max(.45, spine.tail_normal[1])
            load = tail_reaction(sweep, slope, speed)
            mean_load += -np.expm1(-6 * dt) * (load - mean_load)
            if t < entry:
                maneuver = np.zeros(3)
            else:
                maneuver = acceleration + acceleration_rate * (min(t, exit) - reference)
                maneuver *= np.exp(-3 * max(0., t - exit))
            # Release the lift that held the approach slightly above the
            # downhill course. A damped trim response spreads it over frames.
            trim = 1. / (1. + np.exp((t - dive_time) / dive_response))
            maneuver[2] += approach_height / dive_response**2 * trim * (1 - trim) * (1 - 2 * trim)
            along = maneuver @ heading
            lift = maneuver - along * heading
            drag = .44 * speed**2
            thrust = max(0., drag * (1.14 - glide) + along + .08 * (load - mean_load))
            velocity += dt * ((thrust - drag) * heading + lift)
            center += dt * velocity
            t += dt
        heading = unit(velocity)
        clock = np.clip(exposure, entry, exit) - reference
        yaw = np.arctan2(heading[1], heading[0]) + .026
        pitch = np.arcsin(heading[2]) - .032 - .024 * clock
        attitude = frame_at(yaw, pitch, .016 - .239 * clock)
        yield PassingMarlin(center.copy(), attitude, replace(swimmer.pose, dorsal_rake=.74))
