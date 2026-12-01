"""Slate, snow patches, local slab failure and thaw at the cottage eaves.

The cold edge can freeze runoff from a warmer roof, as described in the PNNL
guide to ice dams. The thermal doses and short time intervals are staging
parameters. Slab acceleration and the roof coordinates come from winter_roof.
"""

from __future__ import annotations

from math import cos, sin

import numpy as np

from .cottage import _Mesh
from .model import GRASS, GRAVITY
from .orchard_cottage import LEFT_RAKE, RAKE_DEPTH, RIGHT_RAKE, _roof_height
from .winter_roof import (CENTER_Y, EAVE_TIME, IMPACT_TIME, RELEASE_TIME,
                          SETTLE_TIME, SLAB_END, SLAB_FAR, SLAB_NEAR, SLAB_START,
                          SNOW, _pile, _route, _sheet, _to_world, _track,
                          _world_mesh)


def _ease(value):
    t = np.clip(value,0.,1.)
    return t*t*(3.-2.*t)


def _make_tiles():
    rng = np.random.default_rng(56461)
    bounds, swept, slope = [], [], []
    for edge in (LEFT_RAKE,RIGHT_RAKE):
        strips = ((.035,RAKE_DEPTH-.035,False),) if edge<0. else (
            (.028,SLAB_NEAR,False),(SLAB_NEAR,SLAB_FAR,True),
            (SLAB_FAR,RAKE_DEPTH-.027,False))
        xs = np.linspace(min(edge,0.)+.008,max(edge,0.)-.008,17)
        for y0,y1,track in strips:
            ys = np.linspace(y0,y1,max(2,round((y1-y0)/.128)+1))
            for west,east in zip(xs[:-1],xs[1:]):
                for near,far in zip(ys[:-1],ys[1:]):
                    bounds.append((west,east,near,far))
                    swept.append(track)
                    slope.append(abs(.5*(west+east)/edge))
    patches = np.asarray(bounds)
    x,y = patches[:,(0,2)].T
    variation = .63*rng.random(len(x))+.19*np.sin(12.5*x+8.2*y)+.18*np.cos(11.7*y-5.2*x)
    start = .035+.37*np.clip(variation+.18,.0,1.)
    warmth = 2.0+16.1*np.asarray(slope)+2.60*variation
    albedo = np.asarray(SNOW)*(1.+.035*np.cos(15.*x+8.*y))[:,None]
    return patches,np.asarray(swept),start,warmth,np.clip(albedo,0,255)


class RoofWeather:
    """Keep four separate geometry groups for the renderer's materials."""

    def __init__(self, scene):
        self.scene = scene
        self.tiles,self.crosses_slab,self.start,self.heat_needed,self.white = _make_tiles()
        rng = np.random.default_rng(6561)
        self.chunks = np.column_stack((rng.uniform(-.12,.09,23),rng.uniform(.17,.87,23),
                                       rng.uniform(.034,.10,23),rng.uniform(-.9,1.6,23),
                                       rng.uniform(-1.1,1.1,23),rng.uniform(.03,.72,23)))
        self.icicles = tuple((edge,y,length) for edge,parts in ((LEFT_RAKE,
            ((.035,.28),(.125,.45),(.26,.35),(.43,.19),(.96,.31),(1.10,.19))),
            (RIGHT_RAKE,((.055,.27),(.14,.46),(.29,.34),(.51,.20),(.82,.35),
                         (.91,.29),(1.09,.20),(1.59,.28),(1.73,.35),(2.02,.17))))
            for y,length in parts)
        self.drops = tuple((29.55+.247*i+float(rng.uniform(-.049,.049)),
                            self.icicles[index % len(self.icicles)])
                           for i,index in enumerate((7,1,8,6,2,11,8,1,7,0,11,3,8,9,6)))

    def _settled(self, time, load, heat):
        spread = _ease((load-self.start)/.48)*(1.-_ease((heat-self.heat_needed)/4.25))
        visible = spread>.009
        x0,x1,y0,y1 = self.tiles[visible].T.copy()
        size = spread[visible]
        if time>=RELEASE_TIME:
            swept,_ = _track(_route(SLAB_END,CENTER_Y,.04),time)
            strip = self.crosses_slab[visible]
            # Clip tiles against the clean path travelled by the moving slab.
            west = np.maximum(0., np.minimum(x1,SLAB_START)-x0)
            east = np.maximum(0., x1-np.maximum(x0,swept[0]))
            left = strip&(west>0.)
            right = strip&(east>0.)
            x1[left] = np.minimum(x1[left],SLAB_START)
            x0[right] = np.maximum(x0[right],swept[0])
            size[strip&~(left|right)] = 0.
        halfx = .5*(x1-x0)*size
        halfy = .5*(y1-y0)*size
        cx,cy = .5*(x0+x1),.5*(y0+y1)
        mask = size>.009
        xx = cx[mask,None]+halfx[mask,None]*np.array((-1.,1.,1.,-1.))
        yy = cy[mask,None]+halfy[mask,None]*np.array((-1.,-1.,1.,1.))
        # Neighbouring tiles share a height field once their edges meet.
        fluff = 1.+.055*np.sin(15.3*xx+14.5*yy)+.034*np.cos(28.*yy)
        thickness = .035+(.028+.084*load)*np.sqrt(size[mask,None])*fluff
        zz = np.array([[_roof_height(x,y) for x,y in zip(a,b)] for a,b in zip(xx,yy)])
        if len(zz)==0:
            return None
        points = np.stack((xx,yy,zz+thickness),axis=-1)
        triangles = points[:,((0,1,2),(0,2,3))].reshape(-1,3,3)
        colors = np.repeat(self.white[visible][mask],2,axis=0)
        return _to_world(self.scene,triangles),colors,np.zeros(len(colors))

    def _loose_clumps(self, mesh, time, load):
        for delay,y,radius,kick,slip,lift in self.chunks:
            age = time-EAVE_TIME-delay
            if not 0.<age<.47:
                continue
            route = _route(SLAB_START+.34,y,.09)
            x = RIGHT_RAKE+(.84*route.exit_x_velocity+kick)*age
            y = y+slip*age
            z = (_roof_height(RIGHT_RAKE,y)+.055+radius
                 +(.59*route.exit_z_velocity+lift)*age-.5*GRAVITY*age*age)
            if z<=.39:
                continue
            r = radius*load
            center = np.array((x,y,z))
            angle = 16.0*age+140.*radius
            rim = [center+r*np.array((cos(angle+i*1.57),sin(angle+i*1.57),0.)) for i in range(4)]
            for i,point in enumerate(rim):
                nxt = rim[(i+1)%4]
                mesh.triangle(point,nxt,center+(0.,0.,r*.83),SNOW)
                mesh.triangle(nxt,point,center-(0.,0.,r*.65),(182,203,226))

    def _eave_ice(self, time, heat):
        scale = float(_ease((time-8.42)/2.85)*(1.-_ease((heat-3.4)/13.8)))
        mesh = _Mesh()
        if scale<=.015:
            return mesh,scale
        for i,(edge,y,length) in enumerate(self.icicles):
            x = edge+(.031 if edge>0. else -.031)
            z = _roof_height(edge,y)+.016
            long = length*scale
            r = (.045+.025*(i%4)/3.)*np.sqrt(scale)
            width = ((-r,-r*.55),(r,-r*.66),(r*.89,r*.65),(-r*.8,r*.59))
            cap = [(x+u,y+v,z) for u,v in width]
            neck = [(x+.57*u,y+.57*v,z-.30*long) for u,v in width]
            point = x+.036*long,y-.050*long,z-long
            for j in range(4):
                k = (j+1)%4
                color = ((193,231,246),(146,193,229),(152,202,232),(218,244,250))[j]
                mesh.quad(cap[j],cap[k],neck[k],neck[j],color,.17)
                mesh.triangle(neck[j],neck[k],point,color,.33)
        return mesh,scale

    def _drips(self, edit_time, heat, ice_scale):
        mesh = _Mesh()
        if not 2.1<heat<23.7:
            return mesh
        for born,(edge,y,length) in self.drops:
            age = edit_time-born
            if not 0.<=age<=.59:
                continue
            x = edge+(.039 if edge>0. else -.039)
            z = _roof_height(edge,y)-ice_scale*length-.034-.5*GRAVITY*age*age-.29*age
            if z<.46:
                continue
            width = .033+.012*min(1.,age*4.)
            tail = .035+.143*min(1.,age*3.5)
            a,b,c,d = (x-width,y,z),(x,y,z+tail),(x+width,y,z),(x,y,z-tail*.38)
            mesh.quad(a,b,c,d,(194,231,250),.67)
            mesh.quad((x,y-width,z),b,(x,y+width,z),d,(181,222,246),.53)
        return mesh

    def meshes(self, source_time, weather):
        heat = weather.heat
        load = 1. if heat>0. else weather.roof_load
        if load<=0. or heat>=24.8:
            return None,None,None,None
        snow = self._settled(source_time,load,heat)
        pile,moving = _Mesh(),_Mesh()
        if RELEASE_TIME<=source_time<SETTLE_TIME:
            fracture = .067*np.clip((source_time-EAVE_TIME+.035)/.20,0.,1.)
            parts = ((SLAB_START,SLAB_END),)
            if fracture>.008:
                split = .57*SLAB_END+.43*SLAB_START
                parts = ((SLAB_START,split-fracture/2),(split+fracture/2,SLAB_END))
            for start,end in parts:
                _sheet(moving,start,end,SLAB_NEAR,SLAB_FAR,load,slide_time=source_time)
            self._loose_clumps(moving,source_time,load)
        pile_left = float(1.-_ease((heat-3.5)/17.))
        if source_time>=IMPACT_TIME-.12 and pile_left>.012:
            _pile(pile,source_time,load)
        if pile.triangles:
            vertices = np.asarray(pile.triangles)
            center = np.r_[vertices[..., :2].mean(axis=(0,1)),GRASS]
            pile.triangles = (center+(vertices-center)*np.sqrt(pile_left)).tolist()
            pile_mesh = _world_mesh(self.scene,pile)
            snow = pile_mesh if snow is None else tuple(np.concatenate((a,b)) for a,b in zip(snow,pile_mesh))
        ice,scale = self._eave_ice(source_time,heat)
        drops = self._drips(weather.edit_time,heat,scale)
        return (snow,*(_world_mesh(self.scene,mesh) if mesh.triangles else None
                       for mesh in (moving,ice,drops)))
