"""Screen-space measurements of the original shot. Missing anatomy stays missing."""
from __future__ import annotations
import csv
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .spine import U


@dataclass(frozen=True)
class Observation:
    t: float
    confidence: float
    head: np.ndarray | None
    mid: np.ndarray | None
    peduncle: np.ndarray | None
    tail_tip: np.ndarray | None
    bend: float | None
    point_confidence: tuple
    fore: np.ndarray | None
    rear: np.ndarray | None


@lru_cache(maxsize=1)
def load_track():
    def point(row, name):
        x, y = row[name+'_x'], row[name+'_y']
        return np.array([float(x), float(y)]) if x and y else None

    with Path(__file__).with_name('reference-track.csv').open() as stream:
        return tuple(Observation(float(r['t']), float(r['confidence']), *(point(r, name) for name in
                                 ('head','mid','peduncle','tail_tip')),
                                 float(r['bend']) if r['bend'] else None,
                                 tuple(float(r[name+'_confidence'] or 0.) for name in
                                       ('head','mid','peduncle','tail_tip')),
                                 point(r,'fore'), point(r,'rear'))
                     for r in csv.DictReader(stream))


def screen_axes(center, t):
    # Position of the observing diver in the encounter world. The optical
    # axis through the animal gives its local image plane independently of zoom.
    eye = np.array([1.-.90*np.exp(-.4*t), -1.92, -.91])
    view = center-eye
    view /= np.linalg.norm(view)
    right = np.cross(view, [0.,0.,1.])
    right /= np.linalg.norm(right)
    return np.column_stack((right, np.cross(view,right)))


def projected_bow(head, mid, tail):
    chord = tail-head
    squared = chord @ chord
    normal = np.array([-chord[1],chord[0]]) / max(.001, squared)
    return float(normal @ (mid-head)), normal


class MuscleObservation:
    """Use visible curvature to steer muscle activation between tail strokes."""

    def __init__(self):
        self.track = load_track()
        self.bias = np.zeros(2)
        self.trim = np.zeros((3,2))
        self.roll = 0.
        stations = [0., .24, .63, .88, 1.]
        modes = [[0.,1.,0.,0.,0.], [0.,0.,1.,0.,0.], [0.,0.,0.,1.,1.]]
        self.weights = np.column_stack([np.interp(U,stations,m) for m in modes])

    def bearing(self, t, center, desired, weight, approach):
        # Preserve the unobservable velocity along the line of sight. The
        # camera measures the direction of the anterior trunk in its own plane.
        row = self.track[min(round(t*24), len(self.track)-1)]
        if row.head is None or row.mid is None:
            return desired
        direction = (row.head-row.mid)*[1.,16/9]
        span = np.linalg.norm(direction)
        direction /= max(span, 1e-6)
        projection = screen_axes(center, t)
        apparent = desired @ projection
        strength = np.linalg.norm(apparent)
        if approach:
            # During the opening wide shot the lens is fixed. Shortening of
            # the head-to-midbody chord constrains the turn into depth.
            camera = np.array([1.-.90*np.exp(-.4*t), -1.92, -.91])
            strength = np.clip(span*np.linalg.norm(center-camera)/(.36*1.07), .12, .98)
        view = np.cross(projection[:,1], projection[:,0])
        depth = np.copysign(np.sqrt(max(0.,1.-strength**2)), desired @ view)
        measured = strength*direction @ projection.T + depth*view
        result = desired + weight*(measured-desired)
        return result/max(1e-6,np.linalg.norm(result))

    def step(self, t, dt, center, body_axes, spine):
        row = self.track[min(round(t*24), len(self.track)-1)]
        projection = body_axes @ screen_axes(center, t)
        fore = np.array([.285, 0., 0.]) @ projection
        middle = spine.nodes[8] @ projection
        stem = spine.nodes[-2] @ projection
        current, normal = projected_bow(fore, middle, stem)
        if row.bend is None:
            # Behind the bait ball the swimmer follows its internal drive.
            self.bias *= np.exp(-5.*dt)
        else:
            # Lateral and vertical muscle flexion move the stern relative to
            # the mid-trunk. Weight lateral flexion more heavily, as in billfish.
            sensitivity = -.32 * (projection[1:] @ normal)
            mobility = np.array([1., .32])
            gradient = sensitivity*mobility
            error = np.clip(row.bend-current,-.45,.45)
            adjustment = gradient*error/(gradient@sensitivity + .055)
            self.bias += dt*(13.*adjustment*(.50 + .50*row.confidence)-1.4*self.bias)
            self.bias = np.clip(self.bias,[-.225,-.17],[.225,.17])
        self.trim *= np.exp(-2.8*dt)
        self.roll *= np.exp(-2.*dt)
        # Segment orientations relative to the anterior chord isolate a hook
        # of the rear trunk from pitch or translation of the whole animal.
        if row.head is not None and row.mid is not None:
            ref = [row.head, row.fore, row.mid, row.rear, row.peduncle, row.tail_tip]
            anchors = np.vstack(([.285,0.,0.], spine.nodes[[3,8,12,-2]],
                                 spine.deform(np.array([-.439,0.,.151]))))
            pixels = anchors @ projection
            def angle(v):
                return np.arctan2(v[1],v[0])
            aspect = np.array([1.,16/9])
            ref_axis = angle((row.mid-row.head)*aspect)
            model_axis = angle(pixels[2]-pixels[0])
            for k,(a,b) in enumerate(((1,2),(2,3),(3,4),(4,5))):
                if ref[a] is None or ref[b] is None:
                    continue
                d = pixels[b]-pixels[a]
                if np.linalg.norm(d) < .025:
                    continue
                error = angle((ref[b]-ref[a])*aspect)-ref_axis-angle(d)+model_axis
                error = np.clip(np.arctan2(np.sin(error),np.cos(error)), -.85,.85)
                normal = np.array([-d[1],d[0]])/(d@d)
                if k == 3:
                    # Roll the two lobes together about the long axis.
                    lever = anchors[b]-anchors[a]
                    deriv = (lever[1]*projection[2]-lever[2]*projection[1])@normal
                    self.roll += 6.*dt*error*deriv/(deriv**2+.4)
                else:
                    length = np.linalg.norm(anchors[b]-anchors[a])
                    deriv = length*(projection[1:]@normal)
                    gain = deriv*[1.,.45]
                    self.trim[k] += 12.*dt*error*gain/(gain@deriv+.18)
        np.clip(self.trim,-.85,.85,out=self.trim)
        self.roll = np.clip(self.roll,-.85,.85)
        return self.bias, self.weights@self.trim
