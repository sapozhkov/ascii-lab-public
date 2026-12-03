"""Infer underwater attitude from the measured base-to-tip rays of visible fins."""
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
import csv

import numpy as np

from .body import fin_vectors
from .observations import screen_axes


@dataclass(frozen=True)
class FinFrame:
    ends: np.ndarray
    weights: np.ndarray
    sides: tuple


@lru_cache(maxsize=1)
def load_fins():
    rows = []
    with Path(__file__).with_name('fin-track.csv').open() as stream:
        for r in csv.DictReader(stream):
            fins = ('dorsal','pec_a','pec_b')
            ends = np.array([[[float(r[f'{f}_{part}_{axis}'] or 'nan') for axis in 'xy']
                              for part in ('base','tip')] for f in fins])
            weights = np.array([float(r[f+'_confidence'] or 0.) for f in fins])
            rows.append(FinFrame(ends, weights, tuple(r[f+'_side'] for f in fins)))
    return tuple(rows)


def frame_at(yaw, pitch, bank):
    """Rows point forward, to anatomical right, and dorsally."""
    cy, sy = np.cos(yaw), np.sin(yaw)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cb, sb = np.cos(bank), np.sin(bank)
    forward = np.array([cp*cy,cp*sy,sp])
    right = np.array([sy,-cy,0.])
    up = np.array([-sp*cy,-sp*sy,cp])
    return np.stack((forward,cb*right+sb*up,cb*up-sb*right))


class FinAttitude:
    def __init__(self):
        self.track = load_fins()
        self.trim = np.zeros(3)
        self.spread = .30
        self.rate = np.zeros(4)
        self.feather = np.zeros(4)
        self.shoulder_roll = 0.
        self.order = (0,1,2)

    def step(self, t, dt, base_angles, center, spine, pectoral, row, glide=0.):
        fins = self.track[min(round(t*24),len(self.track)-1)]
        rays = (fins.ends[:,1]-fins.ends[:,0])*[1.,16/9]
        weights = np.where(np.isfinite(rays).all(axis=1), fins.weights, 0.)
        state = np.r_[self.trim,self.spread]
        neutral = np.array([0.,0.,0.,.30])
        goal = neutral
        if np.any(weights):
            rays = np.nan_to_num(rays)
            # The longitudinal ray distinguishes a pitched fish from a banked
            # one with a nearly identical dorsal silhouette.
            neck = np.zeros(2)
            if row.head is not None and row.mid is not None:
                neck = (row.head-row.mid)*[1.,16/9]
            observation = np.vstack((rays,neck))
            strength = np.linalg.norm(observation,axis=1)
            weights = np.r_[weights*np.clip(strength[:3]/.035,0.,1.), 2.6 if strength[3] else 0.]
            observation /= np.maximum(strength[:,None],1e-6)
            def local_rays(spread):
                pair = fin_vectors(spine,(*pectoral[:2],spread))
                return np.vstack((pair[:,1]-pair[:,0], [.285,0.,0.]-spine.nodes[8]))
            vectors = local_rays(self.spread)
            screen = screen_axes(center,t)

            def predict(angles, rays=vectors):
                image = rays @ frame_at(*angles) @ screen
                lengths = np.linalg.norm(image,axis=1)
                return image/np.maximum(lengths[:,None],.009), lengths

            angles = base_angles+self.trim
            current, spans = predict(angles)
            def score(order):
                mismatch = np.sum((observation[:3]-current[list(order)])**2,axis=1)
                return weights[:3]@mismatch + (.11 if order!=self.order else 0.)
            self.order = min(((0,1,2),(0,2,1)),key=score)
            idx = [*self.order,3]
            # The relative lengths of the three projected rays constrain
            # foreshortening independently of the camera focal length.
            def features(direction, lengths):
                unit = direction[idx]
                size = np.log(np.maximum(lengths[idx][:3],.012)/max(lengths[3],.035))
                return np.r_[unit.ravel(),size]

            data = features(current,spans)
            derivatives = [features(*predict(angles+.001*step))-data for step in np.eye(3)]
            derivatives.append(features(*predict(angles,local_rays(self.spread+.001)))-data)
            jacobian = np.stack(derivatives,axis=1)/.001
            ratio = np.log(np.maximum(strength[:3],.006)/max(strength[3],.015))
            residual = np.r_[(observation-current[idx]).ravel(),np.clip(ratio-data[-3:],-.8,.8)]
            weight = np.r_[np.repeat(weights,2), .13*weights[:3]*bool(weights[3])]
            # High residuals often mark an edge-on ray or an uncertain root.
            weight /= np.maximum(1.,abs(residual)/.55)
            jw = jacobian.T*weight
            prior = np.array([.16,.13,.045+.16*glide,.075])
            delta = np.linalg.solve(jw@jacobian+np.diag(prior+.12),
                                     jw@residual - prior*(state-neutral))
            goal = np.clip(state + delta,[-.76,-.65,-1.36,-.14],[.76,.65,1.36,1.16])
        # The body responds to the inferred moment with angular inertia. On
        # occlusion the paired fins retain their load and then return to trim.
        response = 19. if np.any(weights) else 5.
        # Paired pectorals can still trim independently during a glide; the
        # more massive torso cannot follow small sign reversals each frame.
        response *= 1. - glide*np.array([.30,.30,.66,.28])
        self.rate += dt*(response**2*(goal-state)-2.*response*self.rate)
        state += dt*np.clip(self.rate,-3.8,3.8)
        self.trim, self.spread = state[:3], state[3]

    def shoulder_pose(self,t,dt,center,axes,spine,prior,glide=0.):
        # The skull can hold the bill on its target while the shoulder rolls
        # underneath. The dorsal ray carries most weight here because it has
        # no independent pectoral hinge. The caudal blade keeps its own load.
        row = self.track[min(round((t+.045)*24),len(self.track)-1)]
        visible = np.isfinite(row.ends[:,0,0]) & (row.weights>0.)
        goal = 0.
        if visible[0]:
            screen = axes @ screen_axes(center,t)
            measured = np.nan_to_num((row.ends[:,1]-row.ends[:,0])*[1.,16/9])
            measured /= np.maximum(np.linalg.norm(measured,axis=1,keepdims=True),1e-8)
            fin_pose = (*prior,self.spread)
            def rays_at(roll):
                pairs = fin_vectors(replace(spine,thoracic_roll=roll),fin_pose)
                rays = ((pairs[:,1]-pairs[:,0]) @ screen)[list(self.order)]
                return rays/np.maximum(np.linalg.norm(rays,axis=1,keepdims=True),.008)
            roll = self.shoulder_roll
            image = rays_at(roll)
            deriv = (rays_at(roll+.002)-image)/.002
            weights = (row.weights*visible*np.array([4.,.24,.24]))[:,None]
            moment = np.sum(weights*deriv*(measured-image))
            stiffness = np.sum(weights*deriv**2)+.11
            goal = np.clip(roll+(moment-.09*roll)/stiffness,-.77,.77)
        response = 12. - 7.5*glide
        self.shoulder_roll += dt*np.clip(response*(goal-self.shoulder_roll),-5.,5.)
        return replace(spine,thoracic_roll=self.shoulder_roll)

    def fins_under_load(self, t, dt, center, axes, spine, prior):
        """Resolve each pectoral hinge after the shared body attitude is known.

        The torso fit above uses the common deployment to avoid explaining roll
        with two independently adjustable fins. Residuals can then move the
        individual rays without rotating the skull away from its target.
        """
        base = np.array([*prior,self.spread,self.spread])
        row = self.track[min(round((t+.045)*24),len(self.track)-1)]
        visible = np.isfinite(row.ends[:,0,0]) & (row.weights>.20)
        target = np.zeros(4)
        if visible[1:].any():
            screen = axes @ screen_axes(center,t)
            def project(hinges):
                pairs = fin_vectors(spine,hinges)
                rays = (pairs[:,1]-pairs[:,0]) @ screen
                return rays / np.maximum(np.linalg.norm(rays,axis=1,keepdims=True),.008)
            current = base+self.feather
            image = project(current)
            # Hinge pairs occupy separate shoulders. Both Jacobians can be
            # sampled in the same two evaluations.
            elevations = (project(current+[.002,.002,0.,0.])-image)/.002
            sweeps = (project(current+[0.,0.,.002,.002])-image)/.002
            for observed in (1,2):
                if not visible[observed]:
                    continue
                side = self.order[observed]
                joint = 2-side
                indices = [joint,joint+2]
                measured = (row.ends[observed,1]-row.ends[observed,0])*[1.,16/9]
                measured /= max(np.linalg.norm(measured),1e-6)
                jac = np.column_stack((elevations[side],sweeps[side]))
                tangent = np.array([-image[side,1],image[side,0]])
                error = np.arctan2(tangent@measured,image[side]@measured)
                residual = tangent*np.clip(error,-1.5,1.5)
                delta = np.linalg.solve(jac.T@jac+.10*np.eye(2),jac.T@residual)
                target[indices] = self.feather[indices]+delta
        target = np.clip(target,[-.70,-.70,-.60,-.60],[.70,.70,.60,.60])
        self.feather += np.clip((target-self.feather)*19.,-7.,7.)*dt
        return tuple(np.clip(base+self.feather,[-.85,-.85,-.2,-.2],[.85,.85,1.42,1.42]))
