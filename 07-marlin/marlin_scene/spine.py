"""Muscle-driven axial links and a compliant caudal blade, in total lengths.

Di Santo et al. (2021, doi:10.1073/pnas.2113206118) measured travelling body
waves in swimming fishes. The extent of the wave and joint response here
are artistic estimates for the filmed marlin. The fin has two symmetric
lobes and one spring-loaded articulation at the peduncle.
"""
from dataclasses import dataclass
from functools import lru_cache
import math

import numpy as np


SHOULDER, PEDUNCLE, FORK = .18, -.335, -.376
N_TRUNK = 16
REST_X = np.r_[np.linspace(SHOULDER, PEDUNCLE, N_TRUNK+1), FORK]
LENGTHS = -np.diff(REST_X)
SPAN = SHOULDER - PEDUNCLE
U = (SHOULDER - (REST_X[:N_TRUNK] + REST_X[1:N_TRUNK+1])/2)/SPAN
# Local lateral displacement grows toward the peduncle; near the head the
# power law leaves room for the narrow shoulder to move without wagging the bill.
ENVELOPE = 1.13*U**1.38
GRADIENT = 1.13*1.38*U**.38
PHASE_LAG = 4.60*U
# A fish holding its course stiffens the middle trunk. The travelling wave
# remains continuous and reaches its greatest amplitude at the peduncle.
GLIDE_ENVELOPE = U**2.55
GLIDE_GRADIENT = 2.55*U**1.55
STIFFNESS = (38.-10.*U)[:,None]


def _neutral(phase, amplitude, bend, pitch_bend, trim=None, glide=0.):
    wave = phase-PHASE_LAG
    # Derivative of a travelling displacement along the rest arc gives a
    # muscle's requested tangent; differences give the individual joint angles.
    envelope = ENVELOPE + glide*(GLIDE_ENVELOPE-ENVELOPE)
    gradient = GRADIENT + glide*(GLIDE_GRADIENT-GRADIENT)
    slope = amplitude/SPAN*(gradient*np.sin(wave)-4.60*envelope*np.cos(wave))
    yaw = np.arctan(slope) + np.arcsin(np.clip(2*bend*U/SPAN,-.96,.96))
    pitch = np.arcsin(np.clip(2*pitch_bend*U/SPAN,-.85,.85))
    target = np.column_stack((yaw,pitch))
    if trim is not None:
        target += trim*(1. - .48*glide*(1.-U))[:,None]
    return np.diff(target, axis=0, prepend=np.zeros((1,2)))


def _axes(angles):
    yaw, pitch = angles.T
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    forward = np.column_stack((cy*cp,-sy*cp,-sp))
    right = np.column_stack((sy,cy,np.zeros_like(yaw)))
    up = np.column_stack((cy*sp,-sy*sp,cp))
    return forward, right, up


@dataclass(frozen=True)
class Backbone:
    nodes: np.ndarray
    angles: np.ndarray
    tail_position: np.ndarray
    tail_velocity: np.ndarray
    tail_normal: np.ndarray
    thoracic_roll: float = 0.
    caudal_twist: float = 0.  # Radians about the local forward axis.
    dorsal_rake: float = 0.  # Positive angles fold the dorsal rays aft.

    def deform(self, points):
        """Skin each point around its station on the articulated centreline."""
        points = np.asarray(points, dtype=float)
        shape = points.shape
        x, side, height = points.reshape(-1,3).T
        # Torsion rolls the shoulder and its fins around the vertebral axis.
        # It dies out before the rigid skull and the propulsive caudal blade.
        if self.thoracic_roll:
            front = np.clip((.26-x)/.10,0.,1.)
            back = np.clip((x+.31)/.17,0.,1.)
            twist = self.thoracic_roll*front*back
            c,s = np.cos(twist),np.sin(twist)
            side,height = c*side-s*height, s*side+c*height
        if self.caudal_twist:
            # The peduncle transmits torsion progressively to the two lobes.
            # Both lobes then turn together, retaining their radii and fork angle.
            u = np.clip((-.29-x)/(-.29-PEDUNCLE), 0., 1.)
            twist = self.caudal_twist*u*u*(3.-2.*u)
            c,s = np.cos(twist),np.sin(twist)
            side,height = c*side-s*height, s*side+c*height
        # One-dimensional attachments are fixed in the material rest pose.
        indices = np.clip(np.searchsorted(-REST_X, -x, side='right')-1, 0, N_TRUNK)
        along = (REST_X[indices]-x)/LENGTHS[indices]
        base = self.nodes[indices] + along[:,None]*(self.nodes[indices+1]-self.nodes[indices])
        # Use symmetric tangents for skin between joints. The anterior skull
        # is rigid, and the straight blade beyond the peduncle has a single pitch.
        ring_angles = np.vstack(([0.,0.], (self.angles[:-1]+self.angles[1:])/2, self.angles[-1]))
        t = np.clip(along, 0., 1.)[:,None]
        local_angles = (1-t)*ring_angles[indices] + t*ring_angles[indices+1]
        forward_head = x >= SHOULDER
        base[forward_head] = np.column_stack((x[forward_head],np.zeros((np.sum(forward_head),2))))
        local_angles[forward_head] = 0.
        local_angles[x <= PEDUNCLE] = self.angles[-1]
        _, right, up = _axes(local_angles)
        return (base + side[:,None]*right + height[:,None]*up).reshape(shape)


class AxialSwimmer:
    """Successive yaw/pitch joints with angular inertia, damping and tail loading."""

    def __init__(self, phase, amplitude, turn_bend=0., pitch_bend=0., frequency=1.8):
        self._joints = np.zeros((N_TRUNK,2))
        self._rates = np.zeros_like(self._joints)
        self._blade = np.zeros(2)
        self._blade_rate = np.zeros(2)
        self._peduncle = np.array([PEDUNCLE,0.,0.])
        self._fork = np.array([FORK,0.,0.])
        self._phase = phase
        # The opening frame is already swimming. Warm up the joint springs at
        # the requested frequency and phase just as for subsequent timesteps.
        omega = 2*np.pi*frequency
        dt = 1/120
        for i in range(120):
            self._advance(phase-(119-i)*omega*dt, amplitude, turn_bend, pitch_bend, dt)

    @classmethod
    def resume(cls, pose, previous, phase, dt):
        """Continue a registered skeleton with its existing angular momentum."""
        swimmer = cls.__new__(cls)
        angles = pose.angles
        point_rates = (angles - previous.angles) / dt
        swimmer._joints = np.diff(angles[:-1], axis=0, prepend=np.zeros((1, 2)))
        swimmer._rates = np.diff(point_rates[:-1], axis=0, prepend=np.zeros((1, 2)))
        swimmer._blade = angles[-1].copy()
        swimmer._blade_rate = point_rates[-1].copy()
        swimmer._peduncle = pose.nodes[-2].copy()
        swimmer._fork = pose.nodes[-1].copy()
        swimmer._phase = phase
        swimmer.pose = pose
        return swimmer

    def _advance(self, phase, amplitude, bend, pitch_bend, dt, trim=None, glide=0.):
        target = _neutral(phase, amplitude, bend, pitch_bend, trim, glide)
        self._rates += (STIFFNESS**2*(target-self._joints)-1.43*STIFFNESS*self._rates)*dt
        self._joints += dt*self._rates
        trunk_angles = np.cumsum(self._joints, axis=0)
        trunk_forward = _axes(trunk_angles)[0]
        shoulder = np.array([SHOULDER,0.,0.])
        nodes = np.vstack((shoulder, shoulder-np.cumsum(LENGTHS[:N_TRUNK,None]*trunk_forward,axis=0)))
        sweep = (nodes[-1]-self._peduncle)/dt
        self._peduncle = nodes[-1].copy()
        # A lateral sweep loads the trailing blade opposite the velocity. Its
        # hinge springs back towards the peduncle's direction as load drops.
        # The elastic attachment and pressure of the oncoming flow oppose
        # excessive blade pitch. Their moment balance feathers the chord.
        blade_target = .50*trunk_angles[-1] - np.arctan(.075*sweep[1:])
        self._blade_rate += (30.**2*(blade_target-self._blade) - 1.55*30.*self._blade_rate)*dt
        self._blade += dt*self._blade_rate
        blade_forward, blade_normal, _ = _axes(self._blade[None,:])
        fork = nodes[-1] - LENGTHS[-1]*blade_forward[0]
        self.pose = Backbone(np.vstack((nodes,fork)), np.vstack((trunk_angles,self._blade)),
                             fork, (fork-self._fork)/dt, blade_normal[0])
        self._fork = fork

    def step(self, phase, amplitude, turn_bend, dt, pitch_bend=0., trim=None, glide=0.):
        if dt <= 0.:
            return self.pose
        # Continuous interpolation also accepts a caller wrapping its phase at 2π.
        change = math.remainder(phase-self._phase, 2*math.pi)
        steps = max(1,math.ceil(dt*100))
        start_fork = self._fork
        for i in range(steps):
            self._advance(self._phase+change*(i+1)/steps, amplitude, turn_bend, pitch_bend, dt/steps, trim, glide)
        self._phase = phase
        pose = self.pose
        self.pose = Backbone(pose.nodes,pose.angles,pose.tail_position,
                             (self._fork-start_fork)/dt,pose.tail_normal)
        return self.pose


@lru_cache(maxsize=8)
def steady_pose(phase, amplitude, turn_bend):
    """Steady-swimming pose for stand-alone body previews without a time history."""
    return AxialSwimmer(phase, amplitude, turn_bend).pose
