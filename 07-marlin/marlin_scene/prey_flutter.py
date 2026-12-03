"""A restrained sardine's muscle wave, with a fixed contact on the bill."""
from dataclasses import dataclass

import cv2
import numpy as np

from .body import LANDMARKS
from .model import unit


@dataclass(frozen=True)
class Flutter:
    spine: np.ndarray
    stations: np.ndarray
    anchor: np.ndarray
    dorsal: np.ndarray
    length: float


def struggle(pose, events):
    if pose.caught < 0:
        return None
    center = pose.school[pose.caught]
    length = pose.lengths[pose.caught]
    forward = unit(pose.prey_axis)
    bill = np.array(LANDMARKS["bill_tip"])
    bill[0] = np.clip((center-pose.center) @ pose.axes[0], .49, bill[0])
    contact = pose.center + bill @ pose.axes
    joint = np.clip((contact-center) @ forward / length, -.25, .25)

    # Load and unload the temporary contact smoothly. The accepted free
    # trajectory takes over after release, with its measured launch velocity.
    age = pose.t - events["contact"]
    weight = np.clip(min(age/.12, (events["release"]-pose.t)/.09), 0., 1.)
    weight = weight**2*(3-2*weight)
    anchor = center + joint*length*forward
    anchor = anchor + weight*(contact-anchor)
    side = unit(np.cross(forward, pose.axes[0]))
    dorsal = unit(np.cross(side, forward))
    beat = 2*np.pi*(4.65*age + .13*np.sin(2*np.pi*.81*age))
    roll = .56*np.sin(beat-.48)
    stroke = np.cos(roll)*side + np.sin(roll)*dorsal
    fore = np.linspace(.50, joint, 5)
    aft = np.linspace(joint, -.44, 9)
    u = (np.arange(8)+.5)/8
    angle = 1.60*weight*u**.84*np.sin(beat-3.15*u)
    direction = np.cos(angle)[:,None]*forward + np.sin(angle)[:,None]*stroke
    head = anchor + (fore-joint)[:,None]*length*forward
    aft_spine = anchor + np.cumsum(direction*np.diff(aft)[:,None]*length, axis=0)
    return Flutter(np.vstack((head, aft_spine)), np.r_[fore, aft[1:]], anchor,
                   unit(np.cos(roll)*dorsal - np.sin(roll)*side), length)


def draw_flutter(plate, skin, camera, origin=(0, 0)):
    spine = skin.spine
    forward = -unit(np.gradient(spine, axis=0))
    side = unit(np.cross(forward, skin.dorsal))
    up = np.cross(side, forward)
    section = np.clip(1.-((skin.stations-.065)/.51)**2, 0., 1.)
    profile = skin.length*(.012+.110*section**.72)
    a = np.arange(8)*np.pi/4
    ribs = spine[:,None,:] + profile[:,None,None]*(
        .57*np.cos(a)[None,:,None]*side[:,None,:] + np.sin(a)[None,:,None]*up[:,None,:])
    bands = []
    for ring, following in zip(ribs[:-1], ribs[1:]):
        bands.extend(np.stack((ring, np.roll(ring,-1,axis=0),
                               np.roll(following,-1,axis=0),following),axis=1))
    fork = spine[-1]
    tail = fork - .138*skin.length*forward[-1]
    lobes = tail + np.array([-1.,1.])[:,None]*.141*skin.length*up[-1]
    notch = fork - .048*skin.length*forward[-1]
    bands.extend([np.array([fork, lobe, notch, notch]) for lobe in lobes])
    faces = np.array(bands)
    center = faces.mean(axis=1)
    normal = unit(np.cross(faces[:,1]-faces[:,0], faces[:,2]-faces[:,0]))
    view = unit(camera.location-center)
    specular = unit(view + [-.24,.10,.96])
    glint = np.abs(np.sum(specular*normal, axis=1))**12
    light = np.abs(np.sum(view*normal,axis=1))
    tint = np.array([112.,159.,177.]) + light[:,None]*[37.,44.,47.] + glint[:,None]*[88.,72.,53.]
    tint[-2:] *= .81
    colors = np.column_stack((np.clip(tint,0,255),np.full(len(faces),255))).astype(int).tolist()
    points = np.rint((camera.project(faces)-origin)*16).astype("int32")
    depth = np.einsum("ij,j->i", center-camera.location, camera.look)
    for i in np.argsort(-depth, kind="stable"):
        cv2.fillConvexPoly(plate, points[i], colors[i], shift=4)
