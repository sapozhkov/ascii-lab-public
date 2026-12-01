"""Lake growth, snow on branches and a stronger winter thermal plume."""

from math import cos, pi, sin

import numpy as np

from .world import smooth
from .year_environment import DECLINATIONS, LATITUDE, sun_direction
from .year_smoke import ChimneyPlume


SUN_WINDOWS = ((.2,4.85),(9.25,15.7),(22.45,27.25),(33.2,36.85))


def sweep_direction(state):
    """Stage an off-camera arc while keeping the local seasonal sun altitude."""
    time = state.edit_time
    for first,last in SUN_WINDOWS:
        if not first<time<last:
            continue
        u = (time-first)/(last-first)
        altitude_hour = (u-.5)*1.68
        weights = np.array((state.autumn,state.winter,state.spring,state.summer))
        dec = float(weights@DECLINATIONS)
        up = sin(LATITUDE)*sin(dec)+cos(LATITUDE)*cos(dec)*cos(altitude_hour)
        horizontal = np.sqrt(1.-up*up)
        azimuth = (u-.5)*pi*.92
        sun = np.array((horizontal*sin(azimuth),-horizontal*cos(azimuth),up))
        amount = smooth((time-first)/.49)*smooth((last-time)/.51)
        normal = sun_direction(state)*(1.-amount)+sun*amount
        return (normal/np.linalg.norm(normal)).astype(np.float32)
    return None


def long_sweep_direction(state):
    """Two continuous back-and-forth passes around the full 42-second loop."""
    phase = 2.*pi*((state.edit_time%42.)/21.+.13)
    weights = np.array((state.autumn,state.winter,state.spring,state.summer))
    dec = float(weights@DECLINATIONS)
    hour = .69*cos(phase)
    up = sin(LATITUDE)*sin(dec)+cos(LATITUDE)*cos(dec)*cos(hour)
    horizontal = np.sqrt(1.-up*up)
    azimuth = .43*pi*sin(phase)
    return np.array((horizontal*sin(azimuth),-horizontal*cos(azimuth),up),np.float32)


class OpenSkyPlume(ChimneyPlume):
    def at(self, time):
        age = time-self.born
        active = (age>=0.)&(age<2.35)
        age,eddy = age[active],self.eddy[active]
        points = self.origin+age[:,None]*(-1.24,.09,.19)
        points[:,2] += 3.43*(1.-np.exp(-age/.46))
        points += (.032+.179*age[:,None])*eddy
        width = .091+.185*age
        opacity = (.86-.53*age/2.35)*smooth(age/.12)*smooth((2.35-age)/.48)
        return points,width,opacity


class BranchPowder:
    def __init__(self, tree, motion):
        self.tree = tree
        self.motion = motion
        faces = tree.rest_mesh[:len(tree.wood_points)]
        vector = np.cross(faces[:,1]-faces[:,0],faces[:,2]-faces[:,0])
        up = vector[:,2]/np.maximum(1e-6,np.linalg.norm(vector,axis=1))
        radius = np.linalg.norm(tree.wood_points,axis=-1).mean(axis=1)
        height = faces[...,2].mean(axis=1)-tree.root[2]
        self.selected = np.flatnonzero((up>.29)&(radius>.035)&(height>1.24))
        x,y,z = faces[self.selected].mean(axis=1).T
        self.delay = .45+.24*np.sin(x*.85-z*.55)
        self.drift = 4.5+3.1*np.sin(.66*x+.58*y-1.2*z)**2+1.9*(1.-up[self.selected])
        self.depth = .052+.067*up[self.selected]
        tone = .79+.19*up[self.selected]
        self.color = np.array((216.,232.,239.))*tone[:,None]

    def mesh(self, time, snow, heat):
        amount = smooth((snow/.155-self.delay)/.55)*(1.-smooth((heat-self.drift)/3.2))
        keep = amount>.015
        if not keep.any():
            return None
        i = self.selected[keep]
        tree = self.tree
        response,_ = tree._wind(self.motion)
        points = tree._pose(time,self.motion,response)
        mesh = tree.wood_points[i]+points[tree.wood_nodes[i]]
        center = mesh.mean(axis=1,keepdims=True)
        mesh = center+(mesh-center)*np.sqrt(amount[keep,None,None])
        mesh[...,2] += (.016+self.depth[keep]*amount[keep])[:,None]
        n = len(mesh)
        return mesh.astype(np.float32),self.color[keep],np.zeros(n,np.float32)


def lake_ice(freezing, shore_distance, shelter):
    """Conductive thickness after cooling the local shallow-water column."""
    lag = .55+1.10*shore_distance**1.44*(.62+.88*shelter)
    return .022*np.sqrt(np.maximum(0.,freezing-lag))
