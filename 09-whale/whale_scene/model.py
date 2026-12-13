"""A reduced-order humpback breach. SI units, x forward, y port, z up.

The body is integrated in translation and rotation. The mesh and contact
stations share the same elastic spine and caudal bend.
"""
from dataclasses import dataclass
from math import atan2, cos, pi, sin

import numpy as np

from .water import _swell, swell_velocity


# Axial envelope (x, half-width, half-depth, spine height), in metres.
PROFILE = np.array([
    [-6.05, .035, .04, .04], [-5.6, .18, .25, .02], [-5.1, .22, .39, .04],
    [-4.3, .28, .57, .10], [-3.45, .45, .76, .13], [-2.6, .72, .95, .14],
    [-1.5, 1.02, 1.15, .12], [-.1, 1.20, 1.26, .08], [1.2, 1.29, 1.23, .035],
    [2.35, 1.26, 1.08, .015], [3.30, 1.18, .91, -.02], [4.20, 1.02, .76, -.045],
    [4.9, .81, .56, -.065], [5.4, .49, .36, -.07], [5.65, .035, .045, -.07],
])
# Extra ventral depth below the original hull. The dorsal envelope is fixed.
VENTRAL_PROFILE = np.array([
    [-3.50, 0.], [-2.65, .05], [-1.40, .19], [-.20, .31], [.95, .35],
    [1.95, .30], [2.75, .16], [3.55, 0.],
])
STATIONS = np.linspace(PROFILE[0, 0], PROFILE[-1, 0], 33)
WIDTH, DEPTH, SPINE = (np.interp(STATIONS, PROFILE[:, 0], c) for c in PROFILE[:, 1:].T)
VENTRAL = np.interp(STATIONS, *VENTRAL_PROFILE.T)
DEPTH += .5*VENTRAL
SECTION_HEIGHT = SPINE - .5*VENTRAL
AREA = WIDTH * DEPTH * pi
COM_X = np.average(STATIONS, weights=AREA)
COM_Z = np.average(SECTION_HEIGHT, weights=AREA)
MASS = 1025 * AREA.sum() * (STATIONS[1] - STATIONS[0])
RADIUS = np.sqrt(WIDTH * DEPTH)
LOCAL_STATIONS = np.column_stack((STATIONS - COM_X, 0 * STATIONS, SECTION_HEIGHT - COM_Z))
DT = 1 / 120
GRAVITY = 9.81
WATER_DENSITY = 1025.
SECTION_SPAN = (STATIONS[1]-STATIONS[0]) * 2*RADIUS
FLUKE_AREA = 3.55
STROKE_HZ = .52
FLUKE_HINGE = np.array([-5.38, 0., .04]) - [COM_X, 0, COM_Z]
FLUKE_POINTS = np.array([[-5.62, 0., .04], [-5.58, -1.22, .075],
                         [-5.58, 1.22, .075]]) - [COM_X, 0, COM_Z]
# Aft degrees of freedom carry less tissue but accelerate surrounding water.
LUMBAR_INERTIA = 41000.
PEDUNCLE_INERTIA = 8100.
PITCH_INERTIA = MASS*np.average((STATIONS-COM_X)**2+(SECTION_HEIGHT-COM_Z)**2+.25*DEPTH**2, weights=AREA)
ROLL_INERTIA = .25*MASS*np.average(WIDTH**2+DEPTH**2, weights=AREA)
LUMBAR_ARM = np.maximum(0., -STATIONS+1.0)
PEDUNCLE_ARM = np.maximum(0., -STATIONS-2.3)
PECTORAL_AREA = 3.25
# Effective mass per flipper, including the water moving with it.
PECTORAL_MASS = 900.
PECTORAL_JOINT = np.array([1.45, 1.10, -.34])
# Coordinates are right-handed: positive y is port and negative y is starboard.
PECTORAL_SIDES = (-1, 1)
PECTORAL_ROOTS = np.array([PECTORAL_JOINT * [1, side, 1] for side in PECTORAL_SIDES]) - [COM_X, 0., COM_Z]
BREACH_SHOULDERS = np.radians([[72., 6.5, -78.], [72., -1.5, 76.]])


@dataclass(frozen=True)
class BreachMotion:
    """Initial conditions and pectoral rest angles for the source study (SI, degrees)."""

    depth: float = 9.10
    advance: float = 4.08
    rise: float = 7.15
    pitch: float = 53.0
    pitch_rate: float = .10
    roll_rate: float = .03
    stroke_phase: float = -1.0
    spread_right: tuple = (31., -14., -43.)
    spread_left: tuple = (29., 12., 42.)
    recovery_right: tuple = (12., -12., -18.)
    recovery_left: tuple = (55., 2., 64.)
    release: float = .35
    entry_added_mass: float = 0.
    pectoral_span_scale: float = 1.
    roll_inertia: float = 1.
    first_left: tuple = ()
    left_bank: tuple = (152., 205.)
    entry_tail_recoil: float = 0.


@dataclass
class State:
    pos: np.ndarray
    vel: np.ndarray
    pitch: float
    roll: float
    phase: float
    wet: float
    thrust: float
    effort: float
    lumbar: float = 0.
    peduncle: float = 0.
    tail_twist: float = 0.
    fin_load_right: float = 1.
    fin_load_left: float = 1.
    # Sweep aft, elevation in the body frame, rotation around the wing span.
    sweep_right: float = .90
    elevation_right: float = -.27
    feather_right: float = -.89
    sweep_left: float = .90
    elevation_left: float = -.12
    feather_left: float = -.68
    lateral_lumbar: float = 0.
    lateral_peduncle: float = 0.
    thrust_x: float = 0.
    thrust_y: float = 0.
    thrust_z: float = 0.
    fluke_pitch: float = 0.
    fluke_sweep: float = 0.
    fluke_alpha: float = 0.
    roll_rate: float = 0.
    fin_roll_torque: float = 0.
    fin_fold: float = 0.
    fin_scale: float = 1.

    def shoulder(self, side):
        if side < 0:
            return self.sweep_right, self.elevation_right, self.feather_right
        return self.sweep_left, self.elevation_left, self.feather_left


def _basis(pitch, roll):
    cp, sp, cr, sr = cos(pitch), sin(pitch), cos(roll), sin(roll)
    return np.array([[cp, 0, sp], [-sp*sr, cr, cp*sr], [-sp*cr, -sr, cp*cr]])


# Integrate unit tangents along the unloaded length. The shoulders and the
# skull share one stiff segment. Increasing curvature towards the tail does
# not stretch the spine or shear the elliptical body sections.
BACK = np.linspace(-6.5, 5.8, 65) - COM_X
FLEX_STATIONS = np.array([-6.5, -5.3, -2.3, 1.45, 5.8]) - COM_X


def _back_shape(lumbar, peduncle, twist, lateral_lumbar, lateral_peduncle):
    angle = np.interp(BACK, FLEX_STATIONS, [peduncle, peduncle, lumbar, 0., 0.])
    yaw = np.interp(BACK, FLEX_STATIONS,
                    [lateral_peduncle, lateral_peduncle, lateral_lumbar, 0., 0.])
    torsion = np.interp(BACK, FLEX_STATIONS, [twist, twist, .42*twist, 0., 0.])
    # Each vertebral link advances along a unit tangent in three dimensions.
    mid = (angle[1:]+angle[:-1])/2
    side = (yaw[1:]+yaw[:-1])/2
    tangent = np.stack((np.cos(mid)*np.cos(side), np.sin(side),
                        -np.sin(mid)*np.cos(side)), axis=1)
    links = tangent*np.diff(BACK)[:, None]
    spine = np.vstack((np.zeros(3), np.cumsum(links, axis=0)))
    spine += np.array([BACK[-1], 0., 0.])-spine[-1]
    return spine, angle, yaw, torsion


def _frames(angle, yaw, torsion):
    ca, sa = np.cos(angle), np.sin(angle)
    cb, sb = np.cos(yaw), np.sin(yaw)
    tangent = np.stack((ca*cb, sb, -sa*cb), axis=-1)
    lateral = np.stack((-ca*sb, cb, sa*sb), axis=-1)
    vertical = np.stack((sa, np.zeros_like(sa), ca), axis=-1)
    cr, sr = np.cos(torsion)[..., None], np.sin(torsion)[..., None]
    return tangent, cr*lateral+sr*vertical, cr*vertical-sr*lateral


def _skin_space(local, attachment, shape):
    spine, angle, yaw, torsion = shape
    a, b, r = (np.interp(attachment, BACK, values) for values in (angle, yaw, torsion))
    tangent, side, up = _frames(a, b, r)
    center = np.column_stack([np.interp(attachment, BACK, row) for row in spine.T])
    return (center + (local[:,0]-attachment)[:,None]*tangent
            + local[:,1:2]*side + local[:,2:3]*up)


def _body_frame(lumbar, peduncle, twist, lateral_lumbar, lateral_peduncle):
    shape = _back_shape(lumbar, peduncle, twist, lateral_lumbar, lateral_peduncle)
    centers = _skin_space(LOCAL_STATIONS, LOCAL_STATIONS[:,0], shape)
    center = np.average(centers, axis=0, weights=AREA)
    return shape, center, centers


def _transform(local, attachment, state):
    shape, center, _ = _body_frame(state.lumbar, state.peduncle, state.tail_twist,
                                   state.lateral_lumbar, state.lateral_peduncle)
    posed = _skin_space(local, attachment, shape)-center
    return np.einsum('ij,jk->ik', posed, _basis(state.pitch, state.roll)) + state.pos


def _unit(vectors):
    return vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-8)


def _fluke_pose(local, shape, center, basis, pos, pitch):
    """Pitch both lobes as one foil around the transverse caudal joint."""
    x = FLUKE_HINGE[0]
    hinge = _skin_space(FLUKE_HINGE[None], np.array([x]), shape)[0]
    angles = [np.interp(x, BACK, component) for component in shape[1:]]
    tail = np.einsum('ij,jk->ik', np.asarray(_frames(*angles)), basis)
    forward, span, dorsal = tail
    chord = cos(pitch)*forward + sin(pitch)*dorsal
    normal = cos(pitch)*dorsal - sin(pitch)*forward
    foil = np.stack((chord, span, normal))
    world = np.einsum('ij,jk->ik', local-FLUKE_HINGE, foil)
    joint = (hinge-center) @ basis + pos
    return world + joint, tail, foil, joint


def _hydrofoil(foil, velocities, submerged):
    """Signed section lift normal to relative flow, profile drag along it."""
    chord, span, normal = foil
    u = np.einsum('ij,j->i', velocities, chord)
    v = np.einsum('ij,j->i', velocities, normal)
    travel = _unit(u[:,None]*chord + v[:,None]*normal)
    alpha = np.arctan2(-v, u)
    # Finite aspect ratio, with soft stall once the section separates.
    lift = .98*np.tanh(4.2*np.sin(alpha)/.98)*np.cos(alpha)
    drag = .026 + .115*lift**2 + .61*np.sin(alpha)**2
    pressure = .5*WATER_DENSITY*(FLUKE_AREA/2)*submerged*(u*u+v*v)
    forces = pressure[:,None] * (lift[:,None]*np.cross(travel, span) - drag[:,None]*travel)
    return forces, alpha


def _pectoral_load(shoulders, bend, basis, pos, center, old_points, time, fin_scale=1.):
    """One wetted blade section per pectoral, at the effective lift centre."""
    frames = np.array([_fin_axes(side, *joint[:2]) for side, joint in zip(PECTORAL_SIDES, shoulders)])
    span, chord, normal = np.moveaxis(frames, 1, 0)
    points = PECTORAL_ROOTS + 1.86*fin_scale*span - .20*chord - (.20+.17*bend[:,None])*normal
    world = np.einsum('ij,jk->ik', points-center, basis)+pos
    relative = (world-old_points)/DT - swell_velocity(world,time)
    world_span = np.einsum('ij,jk->ik', span, basis)
    base_chord = np.einsum('ij,jk->ik', chord, basis)
    base_normal = np.einsum('ij,jk->ik', normal, basis)
    chord_speed = np.einsum('ij,ij->i', relative, base_chord)
    normal_speed = np.einsum('ij,ij->i', relative, base_normal)
    # Trim to the local flow line without reversing the joint in backflow.
    flow = (np.arctan2(normal_speed, chord_speed) + .5*pi) % pi - .5*pi
    twist = .075 + .12*bend
    alpha = shoulders[:,2] - twist - flow
    speed = np.linalg.norm(relative, axis=1)
    travel = _unit(relative)
    portward = np.array(PECTORAL_SIDES)[:,None]*world_span
    # Use the full incident stream. Its component normal to the swept foil
    # sets the lift coefficient, so nearly spanwise flow produces little lift.
    normal_incidence = np.sin(alpha)*np.hypot(chord_speed, normal_speed)/np.maximum(speed, 1e-8)
    lift = .91*np.tanh(2*pi*normal_incidence/.91)
    lift_direction = _unit(np.cross(travel, portward))
    drag = .023 + .10*lift**2 + .62*normal_incidence**2
    depth = _swell(world[:,0],world[:,1],time)-world[:,2]
    submerged = _ramp(depth, -.24, .36)
    # Further adduction shelters the flipper in the flow alongside the trunk.
    free_area = 1.-.60*_ramp(shoulders[:,0],1.20,1.36)
    pressure = .5*WATER_DENSITY*PECTORAL_AREA*fin_scale*free_area*submerged*speed**2
    force = pressure[:,None]*(lift[:,None]*lift_direction-drag[:,None]*travel)
    return world, force, submerged, flow+twist


class Model:
    def __init__(self, duration=12.0, *, stroke_drive=True, motion=None):
        """Set stroke_drive=False to keep the launch state and relax the tail muscles."""
        self.local, self.faces, self.colors, self.fin_strips, self.fluke_strips = _geometry()
        self.fluke_local = np.concatenate([self.local[strip] for strip in self.fluke_strips])
        self.fluke_samples = np.vstack((FLUKE_POINTS, self.fluke_local))
        self.attachment = self.local[:, 0].copy()
        for strip in self.fin_strips.values():
            self.attachment[strip] = 1.45 - COM_X
        self.duration = duration
        self.entry_tail_recoil = motion.entry_tail_recoil if motion is not None else 0.
        self._history = self._integrate(duration, stroke_drive, motion)

    def _integrate(self, duration, stroke_drive, motion):
        # Initial state is the end of the underwater approach, before the
        # nose appears. External forces determine the entire visible path.
        pos = np.array([-6.2, 0., -9.10])
        vel = np.array([4.08, 0., 7.15])
        pitch, roll = np.radians([53., 4.])
        pitch_rate, roll_rate, phase = .10, .03, -1.00
        fin_scale, roll_inertia_scale = 1., 1.
        if motion is not None:
            pos[2] = -motion.depth
            vel[[0, 2]] = motion.advance, motion.rise
            pitch = np.radians(motion.pitch)
            pitch_rate, roll_rate, phase = motion.pitch_rate, motion.roll_rate, motion.stroke_phase
            spread = np.radians([motion.spread_right, motion.spread_left])
            recovery = np.radians([motion.recovery_right, motion.recovery_left])
            fin_scale, roll_inertia_scale = motion.pectoral_span_scale, motion.roll_inertia
            first_left = np.radians(motion.first_left)
            left_bank = np.radians(motion.left_bank)
            joint_speed = np.zeros((2, 3))
        effort = float(stroke_drive)
        ascent = True
        flex = np.array([[.06, .06], [.16, .12]])
        flex_rate = np.array([[.55, 0.], [.80, 0.]])
        twist, twist_rate = -.02, 0.
        fluke_pitch, fluke_rate = .16, 0.
        caudal_recoil = np.zeros(4)
        recoil_rate = np.zeros(4)
        recoil_gain = self.entry_tail_recoil
        fin_load = np.ones(2)
        approach_pose = np.radians([67., 4., 16.])
        shoulders = np.tile(approach_pose, (2, 1))
        fin_trim = approach_pose[2]
        fold = 0.
        trim = 0.
        (prior_lumbar, prior_lat_lumbar), (prior_peduncle, prior_lat_peduncle) = flex-DT*flex_rate
        prior_shape, prior_center, prior_local = _body_frame(
            prior_lumbar, prior_peduncle, twist-DT*twist_rate, prior_lat_lumbar, prior_lat_peduncle
        )
        prior_basis = _basis(pitch-DT*pitch_rate, roll-DT*roll_rate)
        prior_pos = pos-DT*vel
        prior_centers = np.einsum('ij,jk->ik', prior_local-prior_center, prior_basis)+prior_pos
        prior_flukes, _, _, _ = _fluke_pose(
            FLUKE_POINTS, prior_shape, prior_center, prior_basis, prior_pos, fluke_pitch-DT*fluke_rate
        )
        prior_heave = (prior_flukes[0]-prior_pos) @ prior_basis[2]
        start_span, start_chord, start_normal = np.moveaxis(
            np.array([_fin_axes(side, *joint[:2]) for side, joint in zip(PECTORAL_SIDES, shoulders)]), 1, 0
        )
        start_fins = PECTORAL_ROOTS + 1.86*fin_scale*start_span - .20*start_chord - .37*start_normal
        prior_fins = np.einsum('ij,jk->ik', start_fins-prior_center, prior_basis)+prior_pos
        prior_coverage = np.ones_like(AREA)
        roll_momentum = roll_rate*(1.45*ROLL_INERTIA*roll_inertia_scale
                                   + PECTORAL_MASS*np.sum(start_fins[:,1:]**2))
        history = []
        for tick in range(int(np.ceil(duration/DT))+1):
            lumbar, lateral_lumbar = flex[0]
            peduncle, lateral_peduncle = flex[1] + caudal_recoil[:2]
            tail_twist = twist + caudal_recoil[2]
            foil_pitch = fluke_pitch + caudal_recoil[3]
            basis = _basis(pitch, roll)
            axis, side, up = basis
            shape, center, local_centers = _body_frame(
                lumbar, peduncle, tail_twist, lateral_lumbar, lateral_peduncle
            )
            centers = np.einsum('ij,jk->ik', local_centers-center, basis) + pos
            section_axes = _frames(*(np.interp(LOCAL_STATIONS[:,0],BACK,v)
                                     for v in shape[1:]))
            section_forward, section_side, section_up = (
                np.einsum('ij,jk->ik', frame, basis) for frame in section_axes
            )
            extent = np.maximum(np.hypot(WIDTH*section_side[:,2],
                                         DEPTH*section_up[:,2]), .015)
            h = np.clip(-centers[:,2]/extent, -1, 1)
            fractions = .5 + (np.arcsin(h)+h*np.sqrt(1-h*h))/pi
            submerged = AREA*fractions/AREA.sum()
            wet = submerged.sum()
            samples, tail_frame, foil_frame, joint = _fluke_pose(
                self.fluke_samples, shape, center, basis, pos, foil_pitch
            )
            flukes, tips = samples[:3], samples[3:]
            surface = _swell(tips[:,0],tips[:,1],tick*DT)
            foil_wet = np.mean(np.clip((surface-tips[:,2])/.28, 0., 1.).reshape(2,-1), axis=1)
            if vel[2]<0.:
                ascent = False
            drive = float(stroke_drive and ascent)*float(foil_wet.mean())
            effort += (drive-effort)*DT/.23
            local_vel = (centers-prior_centers)/DT
            fluke_vel = (flukes-prior_flukes)/DT
            prior_centers, prior_flukes = centers, flukes
            heave = (flukes[0]-pos) @ up
            fluke_sweep = (heave-prior_heave)/DT
            prior_heave = heave

            # Transverse drag of each wetted section opposes its own velocity.
            # Aft fluid loads bend the loaded segments even as the head rises.
            along = vel @ axis
            across = local_vel - np.sum(local_vel*section_forward,axis=1)[:,None]*section_forward
            section_drag = (-.35*WATER_DENSITY*SECTION_SPAN*fractions
                            *np.linalg.norm(across,axis=1))[:,None]*across
            entry = np.maximum(fractions-prior_coverage, 0.)/DT
            if motion is not None and not ascent:
                # New water accelerated with the sinking cross-section adds
                # a vertical reaction at the actual contact and a pitch moment.
                added_rate = motion.entry_added_mass * MASS*AREA/AREA.sum() * entry
                section_drag[:, 2] += added_rate * np.maximum(-local_vel[:, 2], 0.)
            relative_flow = fluke_vel[1:] - swell_velocity(flukes[1:], tick*DT)
            lobe_force, alpha = _hydrofoil(foil_frame, relative_flow, foil_wet)
            force_on_flukes = lobe_force.sum(axis=0)
            thrust = float(force_on_flukes @ axis)
            fluke_alpha = float(alpha.mean())
            fin_points, fin_forces, fin_wet, fin_feather = _pectoral_load(
                shoulders, fin_load, basis, pos, center, prior_fins, tick*DT, fin_scale
            )
            prior_fins = fin_points
            fin_moment = np.cross(fin_points-pos,fin_forces).sum(axis=0)
            fin_roll_torque = float(fin_moment @ axis)
            history.append([*pos,*vel,pitch,roll,phase,wet,thrust,effort,
                            lumbar,peduncle,tail_twist,*fin_load,*shoulders.ravel(),
                            lateral_lumbar,lateral_peduncle,*force_on_flukes,
                            foil_pitch,fluke_sweep,fluke_alpha,roll_rate,fin_roll_torque,fold,fin_scale])
            water_force = section_drag.sum(axis=0)+force_on_flukes+fin_forces.sum(axis=0)
            axial_drag = -.010*MASS*wet*along*abs(along)*axis
            acc = (water_force+axial_drag)/MASS
            acc[2] += GRAVITY*(wet-1.)
            buoyancy = np.zeros_like(centers)
            buoyancy[:,2] = MASS*GRAVITY*submerged
            moments = np.cross(centers-pos,section_drag+buoyancy).sum(axis=0)
            moments += np.cross(flukes[1:]-pos,lobe_force).sum(axis=0)
            moments += fin_moment
            flow_angle = atan2(vel[2], max(.02,vel[0]))
            attitude_error = atan2(sin(flow_angle-pitch),cos(flow_angle-pitch))
            pitch_inertia = PITCH_INERTIA*(1+.35*wet)
            pitch_acc = -moments[1]/pitch_inertia + wet*(.9*attitude_error-.85*pitch_rate)
            pectoral_inertia = PECTORAL_MASS*np.sum(np.cross(fin_points-pos,axis)**2)
            roll_inertia = ROLL_INERTIA*roll_inertia_scale*(1+.45*wet)+pectoral_inertia
            roll_damping = .03*wet*roll_rate*abs(roll_rate)
            roll_torque = (moments @ axis) - roll_damping*roll_inertia

            # Project tail moments on two elastic bending modes. The motor
            # applies a cyclic torque to the trunk while fluid force and the
            # more inertial posterior determine how much the caudal axis lags.
            local_drag = np.einsum('ij,kj->ik', section_drag, basis)
            torque = np.stack((
                np.einsum('i,ij->j', LUMBAR_ARM, local_drag[:,2:0:-1]),
                np.einsum('i,ij->j', PEDUNCLE_ARM, local_drag[:,2:0:-1]),
            ))*np.array([1., -1.])
            foil_load = force_on_flukes @ basis.T
            torque += np.array([[5.65], [2.50]])*foil_load[[2,1]]*[1.,-1.]
            # Force from the newly wetted strip during falling re-entry is
            # already present in drag. Added fluid inertia retards the tail.
            prior_coverage = fractions
            impact = entry*AREA*max(0.,-vel[2])*350
            torque += np.stack((LUMBAR_ARM@impact,PEDUNCLE_ARM@impact))[:,None]*[up[2],-side[2]]
            torque[0,0] += 680000.*effort*(.23+sin(phase))
            torque[1,0] += 180000.*effort*(.31+sin(phase-.70))
            stiffness = np.array([[490000.],[144000.]])
            hinge_rest = np.stack((.19*flex[1], 1.17*flex[0]))
            inertia = np.array([[LUMBAR_INERTIA],[PEDUNCLE_INERTIA]])
            aft_wet = np.average(fractions[:10],weights=AREA[:10])
            inertia = inertia*(1+.52*aft_wet)
            damping = np.array([[8.1],[9.3]]) + 2.4*aft_wet
            flex_rate += ((torque-stiffness*(flex-hinge_rest))/inertia-damping*flex_rate)*DT
            flex += flex_rate*DT
            twist_rest = -.24*roll_rate*(.3+.7*aft_wet)
            twist_rate += (36*(twist_rest-twist)-9*twist_rate)*DT
            twist += twist_rate*DT
            # Muscle feathers the blade into the local flow at each stroke
            # reversal. At speed a few degrees of incidence produce lift.
            foil_vel = relative_flow.mean(axis=0)
            span_flow = foil_vel - (foil_vel @ tail_frame[1])*tail_frame[1]
            flow = atan2(span_flow @ tail_frame[2], span_flow @ tail_frame[0])
            lift_direction = np.cross(_unit(span_flow), tail_frame[1])
            incidence = .23*effort*np.tanh((lift_direction @ axis)/.18)
            pitch_target = np.clip(foil_wet.mean()*flow + incidence, -.92, .92)
            hinge_moment = np.cross(flukes[1:]-joint,lobe_force).sum(axis=0) @ foil_frame[1]
            hinge_inertia = 80.+670.*foil_wet.mean()
            fluke_rate += (370*(pitch_target-fluke_pitch)-29*fluke_rate-hinge_moment/hinge_inertia)*DT
            fluke_pitch += fluke_rate*DT

            target_load = fin_wet*min(1.,along**2/45.)
            tau = np.where(target_load>fin_load,.115,.26)
            fin_load += (target_load-fin_load)*(1-np.exp(-DT/tau))
            nose = centers[-1]
            nose_depth = _swell(nose[0],nose[1],tick*DT)-nose[2]
            if recoil_gain and not ascent:
                # The forebody loads first. The less loaded peduncle lags the
                # roll, then sweeps across as the torso sinks. A damped mode
                # lets the span turn with a delay and settle under the water.
                load = _ramp(nose_depth, .32, .96)
                rotate = _ramp(nose_depth, 1.72, 2.78)
                sink = _ramp(nose_depth, 3.25, 4.45)
                target_recoil = recoil_gain * load * np.array([
                    -.22*(1. - rotate) + .15*rotate + .50*sink,
                    (-.67 + 1.37*rotate)*(1. - .20*sink),
                    (.18 + .59*_ramp(nose_depth, 1.52, 2.55))*(1. - .48*sink),
                    .53*(1. - rotate) - .14*rotate,
                ])
                frequency = 30.
                recoil_rate += DT*(frequency**2*(target_recoil - caudal_recoil)
                                   - 1.7*frequency*recoil_rate)
                caudal_recoil += DT*recoil_rate
            # Both shoulders settle underwater. Their opposed incidence
            # starts the roll; the joints hold that pose through the breach.
            trim = max(trim, 1.-_ramp(nose_depth,.45,3.20))
            stream_trim = np.clip(fin_feather.mean(),-1.25,1.25)
            fin_trim += (stream_trim-fin_trim)*DT/.055
            approach = np.array([*approach_pose[:2], fin_trim])
            target = (1.-trim)*approach + trim*BREACH_SHOULDERS
            if motion is None:
                fold = trim
                shoulders = target
            else:
                # The unloaded blades open at their individual shoulders. Drag
                # retards the joints while immersed and landing changes their trim.
                emerging = _ramp(1. - wet, motion.release, motion.release + .28)
                load = fin_wet[:, None]
                unfold = emerging * (1. - .44*load)
                landing = 1. - _ramp(pitch, np.radians(8.), np.radians(44.))
                open_target = (1. - landing)*spread + landing*recovery
                if first_left.size:
                    # The unloaded far blade first trails. As the body rolls,
                    # it sweeps at the joint before being loaded again on entry.
                    bank = _ramp(roll, *left_bank)
                    open_target[1] = (1. - bank)*first_left + bank*open_target[1]
                target += unfold * (open_target - target)
                joint_speed += DT * (185.*(target - shoulders) - (21. + 13.*load)*joint_speed)
                shoulders += DT * joint_speed
                fold += (trim*(1. - emerging) - fold) * (1. - np.exp(-DT/.10))
            vel += acc*DT
            pos += vel*DT
            pitch_rate += pitch_acc*DT
            pitch += pitch_rate*DT
            roll_momentum += roll_torque*DT
            roll_rate = roll_momentum/roll_inertia
            roll += roll_rate*DT
            phase += 2*pi*STROKE_HZ*DT
        return np.asarray(history)

    def thrust_vector(self, state):
        """Net signed lift and drag on both submerged fluke lobes, in N."""
        return np.array([state.thrust_x,state.thrust_y,state.thrust_z])

    def fluke_centers(self, state):
        """World positions of the force center and each lobe center, in metres."""
        return self._flukes(FLUKE_POINTS, state)[0]

    def fluke_vertices(self, state):
        """Vertices of both actual fluke lobes in world coordinates."""
        return self._flukes(self.fluke_local, state)[0]

    def fluke_chord(self, state):
        """Unit vector pointing forward along the pitched foil chord."""
        _, _, foil, _ = self._flukes(FLUKE_POINTS[:1], state)
        return foil[0]

    def _flukes(self, local, state):
        shape, center, _ = _body_frame(state.lumbar, state.peduncle, state.tail_twist,
                                       state.lateral_lumbar, state.lateral_peduncle)
        return _fluke_pose(local, shape, center, _basis(state.pitch,state.roll),
                           state.pos, state.fluke_pitch)

    def state(self, t):
        if t < -1e-10 or t > self.duration + 1e-10:
            raise ValueError(f"time {t} outside simulation [0, {self.duration}]")
        sample = np.clip(t / DT, 0, len(self._history)-1)
        lower = int(sample)
        upper = min(lower+1, len(self._history)-1)
        row = self._history[lower] + (sample-lower) * (self._history[upper]-self._history[lower])
        return State(row[:3], row[3:6], *row[6:])

    def sections(self, state):
        return _transform(LOCAL_STATIONS, LOCAL_STATIONS[:,0], state), RADIUS.copy()

    def section_axes(self, state):
        """World semiaxes of each elliptic body section, in metres."""
        shape = _back_shape(state.lumbar, state.peduncle, state.tail_twist,
                            state.lateral_lumbar, state.lateral_peduncle)
        _, lateral, vertical = _frames(*(np.interp(LOCAL_STATIONS[:, 0], BACK, v) for v in shape[1:]))
        axes = np.stack((WIDTH[:, None]*lateral, DEPTH[:, None]*vertical), axis=1)
        return axes @ _basis(state.pitch, state.roll)

    def shoulder_roots(self, state):
        """World shoulder roots in anatomical order: right, then left (metres)."""
        return _transform(PECTORAL_ROOTS, 1.45-COM_X, state)

    def flipper_edges(self, state):
        """World positions along both pectoral leading edges, from root to tip."""
        # Interpolate along the triangles of the posed mesh, including its bend.
        stations = np.linspace(0, 1, 17)
        edges = []
        for side in (-1, 1):
            edge = _pectoral(FIN_SPAN, FIN_ANGLE, side, state)[:, 0] - [COM_X, 0, COM_Z]
            attachment = _pectoral_attachment(edge[:, 0], FIN_SPAN[:, 0], state.fin_fold)
            edge = _transform(edge, attachment, state)
            edges.append(np.column_stack([np.interp(stations, FIN_SPAN[:, 0], c) for c in edge.T]))
        return np.array(edges)

    def mesh(self, state):
        local = self.local.copy()
        attachment = self.attachment.copy()
        for side, strip in self.fin_strips.items():
            fin = _pectoral(FIN_SPAN, FIN_ANGLE, side, state)
            # The mesh builder appends two cap centres after the rings.
            caps = fin[[0,-1]].mean(axis=1)
            local[strip] = np.vstack((fin.reshape(-1,3), caps)) - [COM_X, 0, COM_Z]
            span = np.r_[np.broadcast_to(FIN_SPAN, fin.shape[:2]).ravel(), 0., 1.]
            attachment[strip] = _pectoral_attachment(local[strip, 0], span, state.fin_fold)
        vertices = _transform(local, attachment, state)
        lobes = self.fluke_vertices(state).reshape(2,-1,3)
        for strip, lobe in zip(self.fluke_strips, lobes):
            vertices[strip] = lobe
        return vertices, self.faces, self.colors


class _Skin:
    """Join closed ring strips with consistent outward winding."""
    def __init__(self):
        self.vertices, self.faces, self.colors = [], [], []
        self.size = 0

    def strip(self, rings, rgb, flip=False):
        n, m = rings.shape[:2]
        index = self.size + np.arange(n*m).reshape(n, m)
        a, b = index[:-1], index[1:]
        c, d = np.roll(b, -1, axis=1), np.roll(a, -1, axis=1)
        faces = np.stack((a, d, b, d, c, b), axis=-1).reshape(-1, 3)
        if flip:
            faces = faces[:, ::-1]
        self.vertices.append(rings.reshape(-1, 3))
        self.faces.append(faces)
        self.colors.append(np.repeat(np.broadcast_to(rgb, (n-1, m, 3)).reshape(-1, 3), 2, 0))
        self.size += n*m
        # Close finite sections at the two ends of every loft. Latitude
        # poles of ellipsoids already collapse to a single location.
        ring_colors = np.broadcast_to(rgb, (n-1, m, 3))
        for k in (0, -1):
            end = rings[k]
            if np.linalg.norm(np.ptp(end, axis=0)) < 1e-8:
                continue
            self.vertices.append(end.mean(axis=0, keepdims=True))
            edge = index[k]
            cap = np.column_stack((edge, np.roll(edge, -1), np.full(m, self.size)))
            if (k == 0) != flip:
                cap = cap[:, ::-1]
            self.faces.append(cap)
            self.colors.append(ring_colors[k])
            self.size += 1


def _tone(dark, light, mix):
    q = np.clip(mix, 0, 1)[..., None]
    return np.array(dark)*(1-q) + np.array(light)*q


def _ellipsoid(skin, center, scale, color):
    lat = np.linspace(-pi/2, pi/2, 6)[:, None]
    a = np.arange(10)[None, :] * 2*pi/10
    xyz = np.stack(np.broadcast_arrays(np.sin(lat), np.cos(lat)*np.cos(a),
                                       np.cos(lat)*np.sin(a)), axis=-1)
    skin.strip(xyz * scale + center, color)


FIN_SPAN = np.linspace(0, 1, 28)[:, None]
FIN_ANGLE = np.arange(16)[None, :] * 2*pi/16


def _ramp(value, lo, hi):
    u = np.clip((value-lo)/(hi-lo), 0., 1.)
    return u*u*(3.-2.*u)


def _fin_axes(side, sweep, elevation):
    """Orthonormal span/chord/up frame at the anatomical shoulder."""
    h = np.array([-sin(sweep), side*cos(sweep), 0.])
    z = np.array([0., 0., 1.])
    return (cos(elevation)*h + sin(elevation)*z,
            np.array([cos(sweep), side*sin(sweep), 0.]),
            cos(elevation)*z - sin(elevation)*h)


def _pectoral_attachment(x, span, fold):
    """Let a folded distal blade follow the flex of the flank under it."""
    shoulder = PECTORAL_JOINT[0] - COM_X
    return shoulder + (fold*_ramp(span,.08,.27))*(x-shoulder)


def _fold_to_flank(fin, span, fold):
    """Bend the fin at each spanwise section until its inner edge fits the flank."""
    x, y, z = np.moveaxis(fin, -1, 0)
    width, depth, spine = _head_profile(x)
    ventral = np.interp(x, *VENTRAL_PROFILE.T)
    radius = np.stack((width, depth+.5*ventral), axis=-1)
    radial = np.stack((y, z-spine+.5*ventral), axis=-1)
    out = _unit(radial.mean(axis=1, keepdims=True))
    # Move the whole section along its radial line. The first point to touch
    # stops the section, so the blade keeps its chord and thickness.
    point = radial / radius
    ray = out / radius
    square = np.sum(ray*ray, axis=-1)
    projection = np.sum(point*ray, axis=-1)
    discriminant = projection**2 - square*(np.sum(point*point, axis=-1)-1.025**2)
    reach = (projection-np.sqrt(np.maximum(0.,discriminant))) / square
    reach = np.where(discriminant >= 0., reach, np.inf).min(axis=1, keepdims=True)
    reach = np.where(np.isfinite(reach), reach, 0.)
    fin[..., 1:] -= (fold*_ramp(span,.08,.27)*reach)[..., None]*out
    return fin


def _pectoral(s, a, side, state=None):
    """Turn the intact hydrofoil about its shoulder, then bend the distal span."""
    sweep, elevation, feather = state.shoulder(side) if state is not None else (0., 0., 0.)
    load = (state.fin_load_right if side < 0 else state.fin_load_left) if state is not None else 0.
    span, chord_axis, up = _fin_axes(side, sweep, elevation)
    # The wetted wing trails and bends aft under pressure. Once unloaded its
    # slightly sickled tip recovers; the rotating shoulder remains attached.
    sweep_back = .43*np.sin(pi*s) - (.76 + .43*load)*s**2.65
    camber = -.27*np.sin(pi*s) + (.20-.55*load)*s*s
    twist = feather - (.13 + .23*load)*s
    half_chord = np.interp(s, [0,.12,.32,.53,.75,.9,1], [.50,.67,.76,.61,.38,.18,.02])
    leading = np.maximum(0., np.cos(a))**4
    tubercle = .13*(.5+.5*np.cos(15*pi*s))*np.sin(pi*s)**.65 * leading
    u = half_chord*np.cos(a) + tubercle
    v = .22*(1-.94*s)*np.sin(a)
    chord = sweep_back + u*np.cos(twist) - v*np.sin(twist)
    height = camber + u*np.sin(twist) + v*np.cos(twist)
    root = PECTORAL_JOINT * [1, side, 1]
    reach = 3.65 if state is None else 3.65*state.fin_scale
    fin = (root + (reach*s)[...,None]*span
           + chord[...,None]*chord_axis + height[...,None]*up)
    return _fold_to_flank(fin, s, state.fin_fold) if state is not None and state.fin_fold else fin


def _head_profile(x):
    return tuple(np.interp(x, PROFILE[:, 0], c) for c in PROFILE[:, 1:].T)


def _geometry():
    skin = _Skin()
    fin_strips = {}
    fluke_strips = []
    x = np.linspace(PROFILE[0, 0], PROFILE[-1, 0], 67)[:, None]
    theta = np.arange(80)[None, :] * 2*pi/80
    w, d, z = _head_profile(x)
    ventral = np.interp(x, *VENTRAL_PROFILE.T)
    st = np.sin(theta)
    ct = np.cos(theta)
    # Lower jaw has two full lateral rims, separated from the rostrum by
    # the curved lip. Broad throat pleats stand out in shallow relief.
    head = np.clip((x+.7)/2.8, 0, 1)
    jaw_height = -.01 + .19 * np.sin(pi*np.clip((x-2.)/3.65, 0, 1))
    lip = np.exp(-((st-jaw_height)/.115)**2)
    ridges = np.cos(19*(theta-1.5*pi) * (.93+.05*x/5))
    grooves = np.clip((-st+.16)*1.6,0,1)*head
    radial = 1 + .014*grooves*ridges - .073*head*lip
    y = w*ct*radial
    height = z + d*st*radial*(1-.12*head*np.maximum(st,0)) - .5*ventral*(1-st)
    surface = np.stack(np.broadcast_arrays(x, y, height), axis=-1)
    xc = (x[:-1] + x[1:]) / 2
    a = theta + pi/80
    lower = -np.sin(a)
    # Longitudinal furrows diverge towards the widest part of the throat.
    curves = np.cos(19 * (a - 1.5*pi) * (.93 + .05 * xc / 5))
    throat = np.clip((xc+1.85)/1.55, 0, 1) * np.clip((lower-.23)*2.4+.13*np.sin(2.3*xc+4*a), 0, 1)
    mottle = .09*np.cos(3.3*xc+4*a) + .08*np.sin(4*xc-9*a)
    upper = _tone([42, 63, 74], [106, 136, 142], .39 + mottle + .18*np.sin(a))
    belly = _tone([80, 99, 102], [236, 237, 224], .83 - .34*np.maximum(0.,-curves)**2 + .34*mottle)
    # Asymmetric flank pigmentation continues over the near lower jaw.
    # The narrow unpigmented pleats still catch light across this boundary.
    margin = -.36 - .17*np.sin(.64*xc) + .055*np.sin(6*xc+12*a)
    flank = np.clip((margin - np.cos(a))*2.9, 0, 1)
    throat *= 1 - .91*flank
    rgb = upper * (1-throat[...,None]) + belly * throat[...,None]
    # The lower jaw line runs back from the broad rostrum towards the eye.
    jaw_y = -.01 + .19*np.sin(pi*np.clip((xc-2.)/3.65, 0, 1))
    jaw = (xc > 2.0) & (abs(np.sin(a) - jaw_y) < .10)
    lip = (xc > 2.0) & (abs(np.sin(a) - jaw_y + .16) < .075)
    rgb[lip] = [187, 193, 175]
    rgb[jaw] = [23, 38, 45]
    skin.strip(surface, rgb)

    for side in [-1, 1]:
        # Pectoral: span 28% of body length, sweep and anterior tubercles.
        s, a = FIN_SPAN, FIN_ANGLE
        fin = _pectoral(s, a, side)
        fc = s[:-1] + 1/54
        angle = a + pi/16
        pigment = (.82 + .13*np.sin(angle) - .15*np.exp(-fc*8)
                   - .50*np.exp(-((1-fc)/.095)**2) + .10*np.cos(26*fc + 2*angle))
        first_vertex = skin.size
        skin.strip(fin, _tone([76, 94, 100], [250, 245, 222], pigment), flip=side==1)
        fin_strips[side] = slice(first_vertex, skin.size)

        # Crescent fluke with a medial notch and gently scalloped rear edge.
        s = np.linspace(0, 1, 21)[:, None]
        a = np.arange(14)[None, :] * 2*pi/14
        lead = np.interp(s, [0,.17,.48,.78,1], [-5.10,-4.97,-5.05,-5.37,-5.86])
        rear = np.interp(s, [0,.16,.44,.72,1], [-5.72,-6.17,-6.28,-6.12,-5.90])
        xx = (lead+rear)/2 + (lead-rear)/2*np.cos(a)
        xx += .04*np.sin(s*21*pi)*np.maximum(0.,-np.cos(a))
        yy = side * 2.12*s
        zz = .025 + .15*s*s + .14*(1-.9*s)*np.sin(a)
        fin = np.stack(np.broadcast_arrays(xx, yy, zz), axis=-1)
        pigment = .28 + .57*(np.sin(a + pi/14)<0) + .07*np.cos(16*s[:-1]+3*a)
        first_vertex = skin.size
        skin.strip(fin, _tone([36, 58, 68], [178, 188, 182], pigment), flip=side==1)
        fluke_strips.append(slice(first_vertex,skin.size))
        _ellipsoid(skin, [2.33, side*1.238, .16], [.185,.075,.13], [131,136,120])
        _ellipsoid(skin, [2.36, side*1.291, .175], [.117,.055,.089], [19,27,29])
        for idx, xx in enumerate(np.linspace(3.03, 5.36, 6)):
            ww, dd, zz = _head_profile(xx)
            a = .49 + .15*idx/5
            _ellipsoid(skin, [xx, side*ww*cos(a), zz+dd*sin(a)], [.17,.14,.13],
                       [115,131,132])
    for xx in [3.3,3.77,4.22,4.66,5.09,5.42]:
        _, dd, zz = _head_profile(xx)
        _ellipsoid(skin, [xx,0,zz+.88*dd], [.17,.14,.11], [113,132,136])

    # Low swept dorsal fin on a raised hump, set well aft of the flippers.
    s = np.linspace(0,1,10)[:,None]
    a = np.arange(16)[None,:]*2*pi/16
    chord = .76*(1-s)**.8 + .012
    fin = np.stack(np.broadcast_arrays(-2.2-.55*s+chord*np.cos(a),
                                       (.19*(1-s)+.007)*np.sin(a),
                                       1.10+.72*s), axis=-1)
    skin.strip(fin, [65,84,93])
    vertices = np.concatenate(skin.vertices)
    vertices -= [COM_X, 0, COM_Z]
    colors = np.uint8(np.clip(np.concatenate(skin.colors), 0, 255))
    return vertices, np.concatenate(skin.faces), colors, fin_strips, fluke_strips
